"""Monitor-mode cron support — hash-suppressed change detection.

A monitor job attaches a cheap source (``monitor_script`` / ``monitor_url``) to an LLM cron job.
Each tick runs the source FIRST and hashes its EXACT output bytes (no timestamp/whitespace
normalization — scripts must emit stable output) against the hash from the last agent-triggering
tick: unchanged → agent run suppressed (silent ``no_change`` run); changed/first run → a "MONITOR
CHANGE DETECTED" block (capped unified diff + new output) is injected into the prompt; source
failure → an ERROR, never a change, and the stored hash is left untouched. State:
``job["monitor_state"]`` in jobs.json (hash + last_changed_at) and
``OUTPUT_DIR/<job_id>/monitor_last_output.txt`` (for the diff).
"""

from __future__ import annotations

import difflib
import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# Prompt-injection caps: unified diff, and new-output block (mirrors the 8k context_from truncation
# in cron/scheduler.py). Then bounded-GET limits for monitor_url sources.
MAX_DIFF_CHARS = 4000
MAX_OUTPUT_CHARS = 8000
URL_TIMEOUT_SECONDS = 30
MAX_URL_BYTES = 262_144  # 256 KiB
MAX_URL_REDIRECTS = 5
MAX_REPLAY = 3
REPLAY_WINDOW = timedelta(hours=1)

_SNAPSHOT_FILENAME = "monitor_last_output.txt"


@dataclass
class MonitorOutcome:
    """Result of one monitor-source evaluation."""

    ok: bool
    changed: bool = False
    first_run: bool = False
    context_block: Optional[str] = None
    error: Optional[str] = None
    staged: Optional[dict] = None  # commit=False: the change to commit once the run is admitted


def hash_monitor_output(output: str) -> str:
    """Hash the monitor output as exact UTF-8 bytes (no normalization)."""
    return hashlib.sha256(output.encode("utf-8", errors="replace")).hexdigest()


def build_monitor_diff(old: str, new: str) -> str:
    """Unified diff of old vs new monitor output, capped at MAX_DIFF_CHARS."""
    diff = "\n".join(
        difflib.unified_diff(
            old.splitlines(), new.splitlines(), fromfile="previous", tofile="current", lineterm="",
        )
    )
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n... [diff truncated]"
    return diff


def _snapshot_path(job_id: str):
    from cron.jobs import _job_output_dir

    return _job_output_dir(job_id) / _SNAPSHOT_FILENAME


def _read_last_output(job_id: str) -> str:
    try:
        path = _snapshot_path(job_id)
        if path.exists():
            return path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        logger.warning("Monitor: failed to read last output for %r: %s", job_id, exc)
    return ""


def _write_last_output(job_id: str, output: str) -> None:
    try:
        from cron.jobs import _ensure_cron_dir

        path = _snapshot_path(job_id)
        _ensure_cron_dir(path.parent)
        path.write_text(output, encoding="utf-8")
    except Exception as exc:
        logger.warning("Monitor: failed to persist last output for %r: %s", job_id, exc)


def _fetch_monitor_url(url: str) -> tuple[bool, str]:
    """Bounded GET of a monitor URL. Returns (ok, body-or-error).

    The URL can come from the agent's own cronjob tool call and the body is fed back into the
    agent's prompt, so every hop (initial URL and each redirect target) passes the shared SSRF
    policy, and the connection itself goes through the connect-time-guarded client.
    """
    from urllib.parse import urljoin

    from utils.url_safety import create_ssrf_safe_client, is_safe_url

    current_url = str(url)
    if not current_url.lower().startswith(("http://", "https://")):
        return False, f"monitor_url must be http(s): {url!r}"
    try:
        with create_ssrf_safe_client(timeout=URL_TIMEOUT_SECONDS, follow_redirects=False,
                                     headers={"User-Agent": "hermes-cron-monitor",
                                              "Accept-Encoding": "identity"}) as client:
            for _ in range(MAX_URL_REDIRECTS + 1):
                if not is_safe_url(current_url):
                    return False, ("monitor_url blocked: private/internal or unsafe destination "
                                   "(intranet monitors need security.allow_private_urls: true)")
                with client.stream("GET", current_url) as resp:
                    if resp.is_redirect:
                        location = resp.headers.get("location")
                        if not location:
                            return False, "monitor_url redirect without a Location header"
                        current_url = urljoin(current_url, location)
                        continue
                    resp.raise_for_status()
                    body = bytearray()
                    # Raw bytes, as urllib read them: decoding happens before this cap sees a
                    # chunk, and one read of a hostile br/gzip body inflates to GBs.
                    for chunk in resp.iter_raw():
                        body += chunk
                        if len(body) > MAX_URL_BYTES:
                            break
                return True, bytes(body[:MAX_URL_BYTES]).decode("utf-8", errors="replace")
        return False, f"monitor_url exceeded {MAX_URL_REDIRECTS} redirects"
    except Exception as exc:
        return False, f"monitor_url fetch failed: {exc}"


def _field(job: dict, key: str) -> str:
    return (job.get(key) or "").strip()


def _run_monitor_source(job: dict) -> tuple[bool, str]:
    """Run the job's monitor source (script or URL). Returns (ok, output)."""
    monitor_script = _field(job, "monitor_script")
    if monitor_script:
        # Same containment + interpreter rules as the existing `script` field.
        from cron.scheduler_script import _run_job_script

        return _run_job_script(monitor_script, workdir=_field(job, "workdir") or None,
                               interpreter=job.get("interpreter"))
    monitor_url = _field(job, "monitor_url")
    if monitor_url:
        return _fetch_monitor_url(monitor_url)
    return False, "monitor job has neither monitor_script nor monitor_url"


def job_has_monitor(job: dict) -> bool:
    return bool(_field(job, "monitor_script") or _field(job, "monitor_url"))


def _pending_replay(job: dict, state: dict) -> Optional[int]:
    """Keep the local recovery window for a change its agent never consumed."""
    sequence = state.get("reported_run_seq")
    last_run = job.get("last_run_at")
    if not sequence or (last_run and str(last_run) != str(sequence)):
        return None
    try:
        replays = int(state.get("replays") or 0)
        changed_at = datetime.fromisoformat(str(state.get("last_changed_at")))
    except (TypeError, ValueError, OverflowError):
        return None
    if changed_at.tzinfo is None:
        changed_at = changed_at.replace(tzinfo=timezone.utc)
    age = datetime.now(timezone.utc) - changed_at
    if not 0 <= replays < MAX_REPLAY or not timedelta() <= age <= REPLAY_WINDOW:
        return None
    return replays + 1


def _record_replay(job_id: str, job: dict, state: dict, replays: int) -> bool:
    from cron.jobs import _with_job, save_jobs

    def owner(row):
        claim = row.get("fire_claim")
        return claim.get("by") if isinstance(claim, dict) else None

    def apply(jobs, _index, current):
        if (current.get("monitor_state") != state
                or current.get("last_run_at") != job.get("last_run_at")
                or owner(current) != owner(job)):
            return False
        current["monitor_state"] = {**state, "replays": replays}
        save_jobs(jobs)
        return True

    return _with_job(job_id, apply, False)


def check_monitor(job: dict, *, commit: bool = True) -> MonitorOutcome:
    """Run the monitor source and decide whether the agent should run.

    On change (or first run) the new hash + snapshot are persisted BEFORE the agent runs — detection
    time is the state boundary. If no run reached its terminal state, the local recovery window
    permits at most three replays without extending the original window.
    On failure nothing is persisted.
    """
    job_id = str(job.get("id") or "")
    ok, output = _run_monitor_source(job)
    if not ok:
        return MonitorOutcome(ok=False, error=output)

    new_hash = hash_monitor_output(output)
    raw_state = job.get("monitor_state")
    state = raw_state if isinstance(raw_state, dict) else {}
    last_hash = state.get("last_output_hash")

    shown_output = output
    if len(shown_output) > MAX_OUTPUT_CHARS:
        shown_output = shown_output[:MAX_OUTPUT_CHARS] + "\n... [output truncated]"

    current = f"### Current output\n\n```\n{shown_output}\n```"
    if last_hash is not None and new_hash == last_hash:
        replay = _pending_replay(job, state)
        if replay is None:
            return MonitorOutcome(ok=True, changed=False)
        if commit:
            try:
                recorded = _record_replay(job_id, job, state, replay)
            except Exception as exc:
                logger.warning("Monitor: failed to record replay for %r: %s", job_id, exc)
                return MonitorOutcome(ok=False, error="Monitor replay state could not be saved")
            if not recorded:
                return MonitorOutcome(ok=True, changed=False)
        logger.warning("Job %r: replaying unconsumed monitor change (%d/%d)", job_id, replay, MAX_REPLAY)
        context_block = (
            f"## MONITOR CHANGE REPLAY ({replay}/{MAX_REPLAY})\n\n"
            "The earlier run did not reach a terminal state. Reprocess this unchanged "
            "monitor result as a replay of that pending change.\n\n"
            f"{current}"
        )
        if not commit:
            return MonitorOutcome(ok=True, changed=True, context_block=context_block,
                                  staged={"hash": new_hash, "output": output, "baseline": last_hash,
                                          "replay": True, "state": state, "last_run_at": job.get("last_run_at"),
                                          "replays": replay, "reported_run_seq": state["reported_run_seq"],
                                          "changed_at": state["last_changed_at"]})
        return MonitorOutcome(ok=True, changed=True, context_block=context_block)

    first_run = last_hash is None
    if first_run:
        context_block = (
            "## Monitor Baseline (first run)\n\n"
            "This is the first observation of the monitored source — there is "
            "no previous output to diff against.\n\n" + current
        )
    else:
        diff = build_monitor_diff(_read_last_output(job_id), output)
        context_block = (
            "## MONITOR CHANGE DETECTED\n\n"
            "The monitored source's output changed since the last run.\n\n"
            f"### Diff (previous → current)\n\n```diff\n{diff}\n```\n\n" + current
        )

    staged_state: Optional[dict] = None
    if not commit:  # a pure observation: the owner commits it when it accepts the run
        staged_state = {"hash": new_hash, "output": output, "baseline": last_hash,
                        "replays": 0, "reported_run_seq": str(job.get("last_run_at") or "")}
        return MonitorOutcome(ok=True, changed=True, first_run=first_run, context_block=context_block,
                              staged=staged_state)
    _persist_monitor_state(job_id, new_hash, output, job.get("last_run_at"))
    return MonitorOutcome(ok=True, changed=True, first_run=first_run, context_block=context_block)


def commit_staged_monitor_state(job_id: str, staged: dict, claim_by: Optional[str] = None) -> bool:
    """Publish an observed change (snapshot and hash) only for the fire that still owns the job's
    claim (``claim_by``, the firer's original ``fire_claim.by``; None: unclaimed) and only over the
    baseline it was diffed against. False: this run is stale and must not alert.

    The snapshot is written to a temp file beside its destination first; the jobs-store lock is
    held only to validate, rename it into place and record the hash."""
    import contextlib
    import os
    import uuid

    from cron.jobs import _ensure_cron_dir, _hermes_now, _jobs_lock, get_job, update_job

    path = _snapshot_path(job_id)
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:  # best-effort, as _write_last_output: a failed snapshot never blocks the alert
        _ensure_cron_dir(path.parent)
        temp.write_text(staged["output"], encoding="utf-8")
    except OSError as exc:
        logger.warning("Monitor: failed to persist last output for %r: %s", job_id, exc)
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)
        temp = None
    published = False
    try:
        with _jobs_lock():
            job = get_job(job_id) or {}
            claim = job.get("fire_claim")
            owner = claim.get("by") if isinstance(claim, dict) else None
            raw_state = job.get("monitor_state")
            current = raw_state.get("last_output_hash") if isinstance(raw_state, dict) else None
            replay_fenced = bool(staged.get("replay")) and (
                raw_state != staged.get("state") or job.get("last_run_at") != staged.get("last_run_at"))
            if (claim_by is None or owner == claim_by) and current == staged["baseline"] and not replay_fenced:
                published = True
                if temp is not None:
                    try:
                        os.replace(temp, path)
                    except OSError as exc:
                        logger.warning("Monitor: failed to persist last output for %r: %s", job_id, exc)
                try:  # best-effort, as _persist_monitor_state: a jobs.json write failure still alerts
                    monitor_state = {"last_output_hash": staged["hash"],
                                     "last_changed_at": staged.get("changed_at") or _hermes_now().isoformat()}
                    if "replays" in staged:
                        monitor_state["replays"] = staged["replays"]
                    if "reported_run_seq" in staged:
                        monitor_state["reported_run_seq"] = staged["reported_run_seq"]
                    update_job(job_id, {"monitor_state": monitor_state})
                except Exception as exc:  # same boundary as _persist_monitor_state, traceback logged
                    logger.warning("Monitor: failed to persist state for %r: %s", job_id, exc, exc_info=True)
    finally:  # outside the lock: a rejected (or unrenamed) temp is discarded
        if temp is not None:
            with contextlib.suppress(OSError):
                temp.unlink(missing_ok=True)
    return published


def _persist_monitor_state(
    job_id: str, new_hash: str, output: str, reported_run_seq: Optional[str] = None,
) -> None:
    from cron.jobs import _hermes_now, update_job

    _write_last_output(job_id, output)
    try:
        update_job(
            job_id,
            {
                "monitor_state": {
                    "last_output_hash": new_hash,
                    "last_changed_at": _hermes_now().isoformat(),
                    "replays": 0,
                    "reported_run_seq": str(reported_run_seq) if reported_run_seq else "",
                }
            },
        )
    except Exception as exc:
        logger.warning("Monitor: failed to persist state for %r: %s", job_id, exc)
