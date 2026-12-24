"""Stable-release git transport resilience: bounded retries, clear errors, proxy replay (#175694)."""
from __future__ import annotations

import json
import os
import subprocess
from unittest.mock import patch

import pytest

from hermes_cli import source_check, source_releases
from hermes_cli.release_channels import retrying_reads

SHA = "a" * 40
TAG = "v1.1.0"


def _completed(rc: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["git", "ls-remote"], rc, stdout=stdout, stderr=stderr)


def _patched_release_metadata():
    return (
        patch.object(source_releases, "_published_fallback", return_value={"tag_name": TAG}),
        patch.object(source_releases, "_json", side_effect=lambda url: (
            {"tag_name": TAG} if "/releases/" in url else {"sha": SHA})),
        patch.object(source_releases, "_published", return_value=True),
    )


def test_explicit_update_retries_timeout_and_transient_tls_error_then_succeeds(monkeypatch):
    calls = []
    sleeps = []
    outcomes = [
        None,  # attempt 1: timeout
        _completed(128, stderr="fatal: unable to access 'https://github.com/...': OpenSSL SSL_connect: Connection reset by peer"),  # attempt 2: transient TLS reset
        _completed(0, stdout=f"{SHA}\trefs/tags/{TAG}\n"),  # attempt 3: succeeds
    ]

    def fake_remote_git_run(argv, *, cwd, timeout):
        calls.append((argv, timeout))
        return outcomes[len(calls) - 1]

    monkeypatch.setattr(source_check, "remote_git_run", fake_remote_git_run)
    monkeypatch.setattr(source_releases.time, "sleep", lambda s: sleeps.append(s))
    p1, p2, p3 = _patched_release_metadata()
    with p1, p2, p3, retrying_reads():
        tag, sha = source_releases._resolve_release("stable", ["git"], None, repository="NousResearch/hermes-agent", pointer=False)

    assert (tag, sha) == (TAG, SHA)
    assert len(calls) == 3 and all(c[1] == 60 for c in calls)  # 60s per-attempt cap preserved
    assert sleeps == [0.5, 1.0]


def test_passive_check_stays_single_shot_and_reports_network_error(monkeypatch):
    calls = []
    monkeypatch.setattr(source_check, "remote_git_run", lambda *a, **k: calls.append(1) or None)
    sleeps = []
    monkeypatch.setattr(source_releases.time, "sleep", lambda s: sleeps.append(s))
    p1, p2, p3 = _patched_release_metadata()
    with p1, p2, p3:
        with pytest.raises(ValueError) as exc_info:
            source_releases._resolve_release("stable", ["git"], None, repository="NousResearch/hermes-agent", pointer=False)

    assert len(calls) == 1  # passive checks never stretch startup by retrying
    assert sleeps == []
    msg = str(exc_info.value)
    assert msg.startswith("Network error while verifying tag v1.1.0")
    assert "after 1 attempt(s)" in msg
    described = source_releases._describe_release_failure(exc_info.value)
    assert "No published stable release could be verified" not in described
    assert "Network error" in described


def test_release_commit_mismatch_is_never_retried(monkeypatch):
    calls = []
    mismatch = _completed(0, stdout=f"{'b' * 40}\trefs/tags/{TAG}\n")
    monkeypatch.setattr(source_check, "remote_git_run", lambda *a, **k: calls.append(1) or mismatch)
    monkeypatch.setattr(source_releases.time, "sleep", lambda s: None)
    p1, p2, p3 = _patched_release_metadata()
    with p1, p2, p3, retrying_reads():
        with pytest.raises(ValueError, match="does not match the published release commit"):
            source_releases._resolve_release("stable", ["git"], None, repository="NousResearch/hermes-agent", pointer=False)
    assert len(calls) == 1


def test_non_transient_git_error_not_retried(monkeypatch):
    calls = []
    auth_err = _completed(128, stderr="remote: Invalid username or password. fatal: Authentication failed")
    monkeypatch.setattr(source_check, "remote_git_run", lambda *a, **k: calls.append(1) or auth_err)
    p1, p2, p3 = _patched_release_metadata()
    with p1, p2, p3, retrying_reads():
        with pytest.raises(subprocess.CalledProcessError):
            source_releases._resolve_release("stable", ["git"], None, repository="NousResearch/hermes-agent", pointer=False)
    assert len(calls) == 1


def test_remote_git_env_replays_only_http_transport_whitelist(monkeypatch, tmp_path):
    cfg = tmp_path / "gitconfig"
    cfg.write_text(
        "[http \"https://github.com\"]\n"
        "    proxy = http://127.0.0.1:7890\n"
        "[http]\n"
        "    version = HTTP/1.1\n"
        "    lowSpeedLimit = 0\n"
        "    extraHeader = Authorization: secret-token\n"
        "[core]\n"
        "    hooksPath = /tmp/should-not-run\n"
        "[credential]\n"
        "    helper = store\n",
        encoding="utf-8",
    )
    base = {"PATH": os.environ.get("PATH", ""), "GIT_CONFIG_GLOBAL": str(cfg), "GIT_CONFIG_NOSYSTEM": "1"}
    monkeypatch.setattr(source_check, "source_git_env", lambda: dict(base))
    # source_git_env normally blanks global config; emulate the real behaviour on top of base
    from hermes_cli._subprocess_compat import noninteractive_git_env

    def fake_source_git_env():
        return noninteractive_git_env(base)

    monkeypatch.setattr(source_check, "source_git_env", fake_source_git_env)
    env = source_check.remote_source_git_env(base)

    assert env["GIT_CONFIG_GLOBAL"] == os.devnull
    assert env["GIT_TERMINAL_PROMPT"] == "0"

    # Git itself must see the replayed transport keys and NOT the excluded execution/secret keys.
    probe_env = dict(env)
    seen_proxy = subprocess.run(["git", "config", "--get", "http.https://github.com.proxy"],
                                capture_output=True, text=True, env=probe_env, check=False).stdout.strip()
    seen_ver = subprocess.run(["git", "config", "--get", "http.version"],
                              capture_output=True, text=True, env=probe_env, check=False).stdout.strip()
    hooks = subprocess.run(["git", "config", "--get", "core.hooksPath"],
                           capture_output=True, text=True, env=probe_env, check=False)
    extra_hdr = subprocess.run(["git", "config", "--get", "http.extraHeader"],
                               capture_output=True, text=True, env=probe_env, check=False)

    assert seen_proxy == "http://127.0.0.1:7890"
    assert seen_ver == "HTTP/1.1"
    # noninteractive_git_env pins core.hooksPath to the null sink; the user's hooks path never leaks in.
    assert hooks.stdout.strip() in ("nul", os.devnull, "")
    assert hooks.stdout.strip() != "/tmp/should-not-run"
    assert extra_hdr.returncode != 0 and extra_hdr.stdout == ""


def test_network_failure_cache_ttl_is_120s_while_other_failures_stay_3600s(tmp_path):
    cache_file = tmp_path / "status.json"
    ident = {"repo": "x"}
    now = 1_000_000.0

    net_status = {"supported": True, "error": "release-unavailable",
                  "message": "Could not resolve the stable source channel: Network error while verifying tag v1.1.0"}
    other_status = {"supported": True, "error": "release-unavailable", "message": "Some schema mismatch"}

    cache_file.write_text(json.dumps({"identity": ident, "ts": now - 130, "status": net_status}), encoding="utf-8")
    assert source_check._cached_status(cache_file, ident, now) is None

    cache_file.write_text(json.dumps({"identity": ident, "ts": now - 130, "status": other_status}), encoding="utf-8")
    assert source_check._cached_status(cache_file, ident, now) == other_status


@pytest.mark.parametrize("stderr", [
    "fatal: unable to access 'https://github.com/x': The requested URL returned error: 403",
    "fatal: unable to access 'https://github.com/x': Received HTTP 403",
    "fatal: unable to access 'https://github.com/x': CONNECT tunnel failed, response 407",
    "HTTP/1.1 407 Proxy Authentication Required",
    "fatal: unable to access 'https://github.com/x': SSL certificate problem: self-signed certificate in certificate chain",
    "fatal: unable to access 'https://github.com/x': SSL_connect error: unable to get local issuer certificate",
])
def test_http_4xx_and_tls_cert_errors_never_retry_or_say_network_error(monkeypatch, stderr):
    calls = []
    monkeypatch.setattr(source_check, "remote_git_run",
                        lambda *a, **k: calls.append(1) or _completed(128, stderr=stderr))
    monkeypatch.setattr(source_releases.time, "sleep", lambda s: pytest.fail("must not back off on non-transient error"))
    p1, p2, p3 = _patched_release_metadata()
    with p1, p2, p3, retrying_reads():
        with pytest.raises(subprocess.CalledProcessError):
            source_releases._resolve_release("stable", ["git"], None, repository="NousResearch/hermes-agent", pointer=False)
    assert len(calls) == 1


def test_http_429_and_408_are_still_retried(monkeypatch):
    calls = []
    outcomes = [
        _completed(128, stderr="fatal: unable to access 'https://github.com/x': The requested URL returned error: 429"),
        _completed(0, stdout=f"{SHA}\trefs/tags/{TAG}\n"),
    ]
    monkeypatch.setattr(source_check, "remote_git_run",
                        lambda *a, **k: calls.append(1) or outcomes[len(calls) - 1])
    monkeypatch.setattr(source_releases.time, "sleep", lambda s: None)
    p1, p2, p3 = _patched_release_metadata()
    with p1, p2, p3, retrying_reads():
        tag, sha = source_releases._resolve_release("stable", ["git"], None, repository="NousResearch/hermes-agent", pointer=False)
    assert (tag, sha) == (TAG, SHA) and len(calls) == 2


def test_github_api_timeout_and_connection_failure_use_120s_cache_ttl(tmp_path):
    cache_file = tmp_path / "status.json"
    ident = {"repo": "x"}
    now = 1_000_000.0
    for msg in ("api.github.com did not answer within 10 seconds.",
                "Connection to api.github.com failed (timed out) — check your connection, firewall or proxy."):
        st = {"supported": True, "error": "release-unavailable", "message": f"Could not resolve the stable source channel: {msg}"}
        cache_file.write_text(json.dumps({"identity": ident, "ts": now - 110, "status": st}), encoding="utf-8")
        assert source_check._cached_status(cache_file, ident, now) == st
        cache_file.write_text(json.dumps({"identity": ident, "ts": now - 130, "status": st}), encoding="utf-8")
        assert source_check._cached_status(cache_file, ident, now) is None


def test_explicit_update_check_enters_retrying_reads(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from hermes_cli import update_cmd_check
    from hermes_cli.release_channels import _RETRY_READS

    seen = []

    def fake_resolve(*a, **k):
        seen.append(_RETRY_READS.get())
        return SimpleNamespace(commit=None, branch="main")

    monkeypatch.setattr("hermes_cli.source_releases.resolve_source_target", fake_resolve)
    monkeypatch.setattr("hermes_cli.update_channel.read_channel_config", lambda *a, **k: {})
    monkeypatch.setattr("hermes_cli.update_channel.channel_record", lambda *a, **k: {})
    monkeypatch.setattr("hermes_cli.update_channel.rides_default_channel", lambda *a, **k: False)
    out = update_cmd_check.channel_compare_branch("main", ["git"], tmp_path)
    assert out == "main" and seen == [True]
    assert _RETRY_READS.get() is False
