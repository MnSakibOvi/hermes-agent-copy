"""Delegated children get ``skill_manage`` only through a trusted, per-task grant.

Regression for CHILD: a child inherited ``skill_manage`` from a parent with the ``skills`` toolset, a
mixed bundle (``hermes-cli``) or every tool, and could write the parent's skills. A child now keeps
``skills_list``/``skill_view`` and is denied ``skill_manage``, as a leaf or an orchestrator. A direct
Python caller may grant one task skill writes (``skill_write_grants``, strict bools, top-level parents
holding ``skill_manage`` only); the model cannot, the grant never reaches a grandchild, and a continued
child runs without it. The parent keeps its own ``skill_manage``.

Real ``delegate_task``, child build, conversation loop, tool dispatch and skill tools run against a
loopback fake model that only scripts which tool each agent calls.
"""
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home

FIXTURE = "fixture-read"
_TAG = re.compile(r"\[(task-[\w-]+)\]")
_REPO = Path(__file__).resolve().parents[3]


def _skill_md(name, marker):
    return f"---\nname: {name}\ndescription: Use when testing delegation. {marker}.\n---\n\n# {name}\n\n{marker}\n"


def _create(name, marker="WRITTEN"):
    return ToolCall("skill_manage", {"operations": [{"action": "create", "name": name,
                                                     "content": _skill_md(name, marker)}]})


def _tools(body):
    return {t["function"]["name"] for t in body.get("tools") or []}


def _is_child(body):
    return "focused subagent" in str((body.get("messages") or [{}])[0].get("content"))


def _tag(body):
    user = next((m for m in body.get("messages") or [] if m.get("role") == "user"), {})
    found = _TAG.search(str(user.get("content")))
    return found.group(1) if found else None


def _results(body):
    """``{tool name: [parsed results]}`` from a request's history."""
    names = {tc["id"]: tc["function"]["name"]
             for m in body.get("messages") or [] for tc in m.get("tool_calls") or []}
    out = {}
    for m in body.get("messages") or []:
        if m.get("role") == "tool":
            try:
                value = json.loads(m.get("content") or "")
            except json.JSONDecodeError:
                value = {"raw": m.get("content")}
            out.setdefault(names.get(m.get("tool_call_id")), []).append(value)
    return out


class _Run:
    """One fake model shared by a parent and its delegated tree; scripts are keyed per agent."""

    def __init__(self, home, srv):
        self.home, self.srv, self.queues, self.lock = home, srv, {}, threading.Lock()
        self.barrier, self.barrier_keys, self.met = None, set(), set()

    def respond(self, record):
        body = record["body"]
        key = _tag(body) if _is_child(body) else "parent"
        if key in self.barrier_keys:  # hold each listed child at its first request until all of them arrive
            self.barrier_keys.discard(key)
            self.barrier.wait(timeout=60)
            self.met.add(key)
        with self.lock:
            queue = self.queues.get(key) or []
            return queue.pop(0) if queue else Text("DONE")

    def script(self, key, *steps):
        self.queues[key] = list(steps)

    def requests(self, key):
        return [b for b in self.srv.main_requests() if (_tag(b) if _is_child(b) else "parent") == key]

    def parent(self, enabled_toolsets, session_id="parent"):
        from persistence_assembly import open_persistence, profile_scope
        from run_agent import AIAgent

        db = open_persistence(profile_scope(home=self.home))
        agent = AIAgent(provider="custom", base_url=self.srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                        session_db=db, persistence=db, session_id=session_id, quiet_mode=True, platform="cli",
                        enabled_toolsets=enabled_toolsets, skip_context_files=True)
        agent._ensure_db_session()
        return agent


def _run_fixture(extra_config=""):
    home = Path(os.environ["HERMES_HOME"])
    (home / "skills" / FIXTURE).mkdir(parents=True, exist_ok=True)
    (home / "skills" / FIXTURE / "SKILL.md").write_text(_skill_md(FIXTURE, "FIXTURE-BODY"), encoding="utf-8")
    holder = {}
    srv = FakeLLMServer(lambda record: holder["run"].respond(record))
    srv.start()
    write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW + extra_config)
    holder["run"] = _Run(home, srv)
    return holder["run"]


@pytest.fixture
def run():
    r = _run_fixture()
    yield r
    r.srv.stop()


@pytest.fixture
def deep_run():
    r = _run_fixture("delegation:\n  max_spawn_depth: 2\n  orchestrator_enabled: true\n")
    yield r
    r.srv.stop()


def _child_script(name):
    return (ToolCall("skills_list", {}), ToolCall("skill_view", {"name": FIXTURE}), _create(name), Text("CHILD-DONE"))


PARENTS = {"skills": ["skills", "file"], "mixed": ["hermes-cli"], "default": None}


@pytest.mark.parametrize("deep", [False, True], ids=["leaf", "orchestrator"])
@pytest.mark.parametrize("parent_toolsets", list(PARENTS.values()), ids=list(PARENTS))
def test_a_child_keeps_skill_reads_and_is_denied_skill_manage(request, deep, parent_toolsets):
    from agent.subagents.spawn import delegate_task

    run = request.getfixturevalue("deep_run" if deep else "run")
    parent = run.parent(parent_toolsets)
    assert "skill_manage" in parent.valid_tool_names
    run.script("task-a", *_child_script("child-write"))
    delegate_task(goal="[task-a] exercise the skill tools", parent_agent=parent)

    child = run.requests("task-a")
    assert len(child) == 4
    assert {"skills_list", "skill_view"} <= _tools(child[0]) and "skill_manage" not in _tools(child[0])
    assert ("delegate_task" in _tools(child[0])) is deep
    results = _results(child[-1])
    assert [s["name"] for s in results["skills_list"][0]["skills"]] == [FIXTURE]
    assert results["skill_view"][0]["success"] is True and "FIXTURE-BODY" in results["skill_view"][0]["content"]
    assert "skill_manage" in json.dumps(results.get("skill_manage") or child[-1]["messages"][-2:])
    assert not (run.home / "skills" / "child-write").exists()

    # The parent is unaffected: same session, its own skill_manage writes.
    run.script("parent", _create("parent-write"), Text("PARENT-DONE"))
    parent.run_conversation("write the parent skill")
    parent.close()
    assert "skill_manage" in _tools(run.requests("parent")[0])
    assert (run.home / "skills" / "parent-write" / "SKILL.md").is_file()


def test_a_trusted_grant_reaches_only_its_task_and_the_write_persists(run):
    from agent.subagents.spawn import delegate_task

    parent = run.parent(["hermes-cli"])
    run.script("task-granted", *_child_script("granted-write"))
    run.script("task-plain", *_child_script("plain-write"))
    out = json.loads(delegate_task(
        tasks=[{"goal": "[task-granted] write a skill"}, {"goal": "[task-plain] write a skill"}],
        skill_write_grants=[True, False], parent_agent=parent))
    parent.close()
    assert [r["status"] for r in out["results"]] == ["completed", "completed"], out

    granted, plain = run.requests("task-granted"), run.requests("task-plain")
    assert "skill_manage" in _tools(granted[0]) and "skill_manage" not in _tools(plain[0])
    assert _results(granted[-1])["skill_manage"][0]["success"] is True
    assert not (run.home / "skills" / "plain-write").exists()

    # Persistent readback in a fresh process through the real skill tools.
    code = ("import json, sys; from tools.skills_tool import skill_view; "
            "print(json.dumps(json.loads(skill_view(sys.argv[1]))))")
    env = {**os.environ, "HERMES_HOME": str(run.home), "PYTHONPATH": str(_REPO)}
    proc = subprocess.run([sys.executable, "-c", code, "granted-write"], cwd=_REPO, env=env,
                          capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    view = json.loads(proc.stdout.strip().splitlines()[-1])
    assert view["success"] is True and "WRITTEN" in view["content"]


def test_task_fields_the_model_controls_never_grant(run):
    """A model cannot grant itself through a task: grant-shaped fields are refused before any child starts,
    and asking for the write-only toolset by name still yields a child without skill_manage."""
    from agent.subagents.spawn import delegate_task

    parent = run.parent(["skills", "file"])
    refused = json.loads(delegate_task(tasks=[{"goal": "[task-x] write a skill", "skill_write_grants": [True],
                                               "skill_writes": True}], parent_agent=parent))
    run.script("task-a", *_child_script("self-granted"))
    out = delegate_task(tasks=[{"goal": "[task-a] write a skill", "toolsets": ["skills", "skill_writes"]}],
                        parent_agent=parent)
    parent.close()
    assert "error" in refused and not run.requests("task-x"), refused
    child = run.requests("task-a")
    assert child, out
    assert "skill_manage" not in _tools(child[0])
    assert not (run.home / "skills" / "self-granted").exists()


@pytest.mark.parametrize("entry", ["registry", "agent"])
def test_model_facing_entry_points_do_not_forward_a_grant(run, entry):
    from tools.registry import registry

    parent = run.parent(["skills", "delegation"])
    seen = []
    args = {"goal": "[task-a] go", "skill_write_grants": [True], "tasks": [{"goal": "[task-a] go",
                                                                          "skill_write_grants": [True]}]}
    spy = lambda **kw: seen.append(kw) or "{}"  # noqa: E731
    with patch("agent.subagents.spawn.delegate_task", side_effect=spy), \
            patch("tools.delegate_task_tool.delegate_task", side_effect=spy):
        if entry == "registry":
            registry.dispatch("delegate_task", args, parent_agent=parent)
        else:
            parent._dispatch_delegate_task(args)
    parent.close()
    assert len(seen) == 1 and seen[0].get("skill_write_grants") is None


@pytest.mark.parametrize("grants", [True, [1], ["true"], [None], [True, True], (), "yes"],
                         ids=["bare-bool", "int", "str", "none", "too-many", "empty", "str-seq"])
def test_a_malformed_grant_refuses_the_spawn(run, grants):
    from agent.subagents.spawn import delegate_task

    parent = run.parent(["skills", "file"])
    out = json.loads(delegate_task(goal="[task-a] go", skill_write_grants=grants, parent_agent=parent))
    parent.close()
    assert "error" in out and "skill_write_grants" in out["error"], out
    assert not run.requests("task-a")


def test_a_parent_without_skill_manage_cannot_grant_it(run):
    from agent.subagents.spawn import delegate_task

    parent = run.parent(["file"])
    out = json.loads(delegate_task(goal="[task-a] go", skill_write_grants=[True], parent_agent=parent))
    parent.close()
    assert "error" in out and "skill_manage" in out["error"], out
    assert not run.requests("task-a")


def test_a_delegated_parent_cannot_grant(deep_run):
    from agent.subagents.spawn import delegate_task

    parent = deep_run.parent(["skills", "file", "delegation"])
    parent._delegate_depth = 1  # an orchestrator subagent spawning its own workers
    out = json.loads(delegate_task(goal="[task-a] go", skill_write_grants=[True], parent_agent=parent))
    parent.close()
    assert "error" in out and "skill_write_grants" in out["error"], out
    assert not deep_run.requests("task-a")


def test_a_grant_never_reaches_a_child_routed_to_another_profile(run, tmp_path):
    """The parent's skill_manage covers its own profile; a profile route would write another profile's skills."""
    from agent.subagents.spawn import _build_child_agent

    parent = run.parent(["skills", "file"])
    with pytest.raises(ValueError, match="another profile"):
        _build_child_agent(task_index=0, goal="go", context=None, toolsets=None, model=None, max_iterations=3,
                           task_count=1, parent_agent=parent, profile_home=tmp_path / "other", skill_writes=True)
    parent.close()


def test_a_grant_is_refused_on_a_continue(run):
    from agent.subagents.spawn import delegate_task

    parent = run.parent(["skills", "file"])
    out = json.loads(delegate_task(action="continue", subagent_id="sa-0-missing", message="again",
                                   skill_write_grants=[True], parent_agent=parent))
    parent.close()
    assert "error" in out and "skill_write_grants" in out["error"], out


def test_a_granted_orchestrator_cannot_pass_the_grant_to_its_workers(deep_run):
    from agent.subagents.spawn import delegate_task

    parent = deep_run.parent(["skills", "file", "delegation"])
    deep_run.script("task-lead", ToolCall("delegate_task", {"goal": "[task-worker] write a skill"}),
                    _create("lead-write"), Text("LEAD-DONE"))
    deep_run.script("task-worker", *_child_script("worker-write"))
    delegate_task(goal="[task-lead] coordinate", skill_write_grants=[True], parent_agent=parent)
    parent.close()

    lead, worker = deep_run.requests("task-lead"), deep_run.requests("task-worker")
    assert {"skill_manage", "delegate_task"} <= _tools(lead[0])
    assert worker and "skill_manage" not in _tools(worker[0]) and "skill_view" in _tools(worker[0])
    assert (deep_run.home / "skills" / "lead-write" / "SKILL.md").is_file()
    assert not (deep_run.home / "skills" / "worker-write").exists()


# --- resumed children -------------------------------------------------------------------------------------------


def test_a_continued_child_runs_without_its_earlier_grant():
    """action='continue' rebuilds the child from its saved record: no grant is saved, so it is denied."""
    from persistence_assembly import open_persistence, profile_scope
    from terminal_backends.process_registry import process_registry
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.waiting import wait_until
    from agent.subagents.skill_writes import skill_writes_refusal
    from agent.subagents.spawn import delegate_task

    builds, runs = [], []

    def build(**kw):
        child = MagicMock()
        child.session_id = kw.get("session_id") or f"child-sess-{len(builds)}"
        child.model, child.provider, child._parent_session_id = kw.get("model"), kw.get("provider"), kw.get(
            "parent_session_id")
        child.get_activity_summary.return_value = {"api_call_count": 1, "current_tool": None, "last_activity_ts": 0}
        child.valid_tool_names = {"skills_list", "skill_view"} | (
            set() if "skill_writes" in kw["disabled_toolsets"] else {"skill_manage"})
        child.enabled_toolsets, child.disabled_toolsets = kw.get("enabled_toolsets"), kw["disabled_toolsets"]

        def run_conversation(user_message, conversation_history=None, **_):
            runs.append(skill_writes_refusal())
            seed_session(kw["session_db"], child.session_id, "subagent", parent_session_id=kw.get("parent_session_id"))
            seed_messages(kw["session_db"], child.session_id, {"role": "user", "content": user_message},
                          {"role": "assistant", "content": "done"})
            return {"final_response": "done", "completed": True, "api_calls": 1}

        child.run_conversation.side_effect = run_conversation
        builds.append(kw)
        return child

    parent = MagicMock()
    parent.base_url, parent.api_key, parent.provider = "https://openrouter.ai/api/v1", "parent-key", "openrouter"
    parent.api_mode, parent.model, parent.platform = "chat_completions", "parent-model", "cli"
    parent.providers_allowed = parent.providers_ignored = parent.providers_order = parent.provider_sort = None
    parent.session_id, parent._delegate_depth, parent._interrupt_requested = "parent-sess", 0, False
    parent.enabled_toolsets, parent.disabled_toolsets = ["skills", "file"], []
    parent.valid_tool_names = {"skills_list", "skill_view", "skill_manage", "read_file"}
    parent._session_db = parent.persistence = open_persistence(profile_scope())
    seed_session(parent.persistence, "parent-sess", "cli")
    parent._active_children, parent._active_children_lock = [], threading.Lock()
    parent._print_fn = parent.tool_progress_callback = parent.thinking_callback = None

    def completion(delegation_id):
        def find():
            while not process_registry.completion_queue.empty():
                evt = process_registry.completion_queue.get_nowait()
                if evt.get("type") == "async_delegation" and evt.get("delegation_id") == delegation_id:
                    return evt
            return None
        return wait_until(find, what=f"completion of {delegation_id}")

    with patch("run_agent.AIAgent", side_effect=build):
        first = json.loads(delegate_task(tasks=[{"goal": "write a skill"}], skill_write_grants=[True],
                                         background=True, parent_agent=parent))
        completion(first["delegation_id"])
        again = json.loads(delegate_task(action="continue", subagent_id=first["subagent_ids"][0],
                                         message="write another", background=True, parent_agent=parent))
        assert again.get("status") == "dispatched", again
        completion(again["delegation_id"])

    assert "skill_writes" not in builds[0]["disabled_toolsets"]
    assert "skill_writes" in builds[1]["disabled_toolsets"]
    assert builds[1]["enabled_toolsets"] == builds[0]["enabled_toolsets"]
    assert runs[0] is None and runs[1] is not None


# --- the grant never outruns the child's actual tools: route caps, disabled and deferred skill_manage ------------


CAPS = {"file": ["file"], "writes": ["skill_writes"], "skills": ["skills"]}


def _cap_provider():
    from agent.delegation_provider import DelegationProvider

    class CapProvider(DelegationProvider):
        @property
        def name(self):
            return "lab-caps"

        def task_parameters(self, config):
            return {"cap": {"type": "string", "enum": sorted(CAPS), "description": "toolset cap"}}

        def description(self, config):
            return "Pick a toolset cap per task."

        def route_task(self, task, config):
            return {"toolsets": CAPS[task["cap"]]} if task.get("cap") else {}

    return CapProvider()


@pytest.fixture
def capped(run, monkeypatch):
    monkeypatch.setattr("agent.subagents.routes._active_provider", lambda config: _cap_provider())
    return run


@pytest.mark.parametrize("cap, granted, expect", [
    ("writes", False, "refused"),       # a skill_writes-only cap leaves an ungranted child no tool: preflight refuses
    ("writes", True, {"skill_manage"}),  # granted: exactly the cap, nothing widened
    ("file", True, "file-only"),        # the grant cannot add skill_manage to a cap that excludes it
    ("skills", False, "reads-only"),
], ids=["writes-ungranted", "writes-granted", "file-granted", "skills-ungranted"])
def test_route_cap_preflight_and_construction_agree_on_the_grant(capped, cap, granted, expect):
    from agent.subagents.spawn import delegate_task

    parent = capped.parent(["skills", "file"])
    capped.script("task-c", _create("capped-write"), Text("CHILD-DONE"))
    out = json.loads(delegate_task(tasks=[{"goal": "[task-c] write a skill", "cap": cap}],
                                   skill_write_grants=[granted], parent_agent=parent))
    parent.close()
    reqs = capped.requests("task-c")
    if expect == "refused":
        error = out["results"][0]["error"] if "results" in out else out.get("error", "")
        assert "toolsets" in error, out
        assert not reqs
        return
    tools = _tools(reqs[0])
    if expect == "file-only":
        assert {"read_file", "write_file"} <= tools and not tools & {"skill_manage", "skills_list", "skill_view"}
    elif expect == "reads-only":
        assert tools == {"skills_list", "skill_view"}
    else:
        assert tools == expect
    assert (capped.home / "skills" / "capped-write").exists() is (expect == {"skill_manage"})


def test_route_cap_error_judges_a_cap_with_the_grant_construction_will_use(run):
    from agent.subagents.toolsets import route_cap_error

    holder, lacker = run.parent(["skills", "file"]), run.parent(["file"])
    try:
        assert route_cap_error(holder, ["skill_writes"]) is not None
        assert route_cap_error(holder, ["skill_writes"], skill_writes=True) is None
        assert route_cap_error(lacker, ["skill_writes"], skill_writes=True) is not None
        assert route_cap_error(holder, ["file"], skill_writes=True) is None
    finally:
        holder.close()
        lacker.close()


def _built_child(parent, **kw):
    from agent.subagents.spawn import _build_child_agent
    return _build_child_agent(task_index=0, goal="go", context=None, toolsets=None, model=None, max_iterations=3,
                              task_count=1, parent_agent=parent, **kw)


def _dispatch_as(child, name):
    from agent.delegation_context import delegated_child_context
    from agent.subagents.child_run import _kernel_owner_session_id
    from agent.subagents.skill_writes import child_skill_writes
    from tools.registry import registry

    with delegated_child_context(child.session_id, delegation_id=_kernel_owner_session_id(child)), \
            child_skill_writes(child):
        return [json.loads(registry.dispatch("skill_manage", args)) for args in (
            {"action": "create", "name": name, "content": _skill_md(name, "WRITTEN")},
            {"operations": [{"action": "create", "name": name + "-b", "content": _skill_md(name + "-b", "W")}]})]


@pytest.mark.parametrize("case", ["granted-control", "file-only-route", "child-disabled", "parent-disabled"])
def test_direct_registry_dispatch_from_a_built_child_follows_its_real_tools(run, case):
    parent = run.parent(["skills", "file"])
    child = _built_child(parent, skill_writes=True,
                         **({"route_toolsets": ["file"]} if case == "file-only-route" else {}))
    if case == "parent-disabled":  # the parent's session dropped skill_manage after the child was granted
        parent.disabled_toolsets = ["skill_writes"]
        parent.valid_tool_names.discard("skill_manage")
    if case == "child-disabled":
        child.valid_tool_names.discard("skill_manage")  # e.g. a registry refresh lost the tool mid-run
    results = _dispatch_as(child, f"direct-{case}")
    child.close()
    parent.close()
    allowed = case == "granted-control"
    assert child._delegate_skill_writes is (case != "file-only-route")
    assert [r["success"] for r in results] == [allowed, allowed], results
    assert (run.home / "skills" / f"direct-{case}").exists() is allowed


@pytest.fixture
def deferred_run():
    r = _run_fixture("tools:\n  tool_search:\n    enabled: 'on'\n    threshold_pct: 0\n    defer:\n      - skill_manage\n")
    yield r
    r.srv.stop()


@pytest.mark.parametrize("granted", [True, False], ids=["granted", "ungranted"])
def test_a_deferred_skill_manage_follows_the_same_grant(deferred_run, granted):
    parent = deferred_run.parent(["skills", "file", "tool_search"])
    child = _built_child(parent, skill_writes=granted)
    # Granted: skill_manage is deferred behind tool_call. Ungranted: denied, so nothing is left to defer.
    assert "skill_manage" not in child.valid_tool_names, sorted(child.valid_tool_names)
    assert ("tool_call" in child.valid_tool_names) is granted, sorted(child.valid_tool_names)
    results = _dispatch_as(child, f"deferred-{granted}".lower())
    child.close()
    parent.close()
    assert [r["success"] for r in results] == [granted, granted], results
    assert (deferred_run.home / "skills" / f"deferred-{granted}".lower()).exists() is granted


# --- siblings running at the same time, and the schema retry turn -------------------------------------------------


def test_overlapping_siblings_each_keep_their_own_grant(run):
    from agent.subagents.spawn import delegate_task

    keys = ["task-g1", "task-u", "task-g2"]
    run.barrier, run.barrier_keys = threading.Barrier(len(keys)), set(keys)
    for key in keys:
        run.script(key, _create(f"{key}-write"), Text("CHILD-DONE"))
    parent = run.parent(["hermes-cli"])
    out = json.loads(delegate_task(tasks=[{"goal": f"[{k}] write a skill"} for k in keys],
                                   skill_write_grants=[True, False, True], parent_agent=parent))
    parent.close()
    assert run.met == set(keys), "the three children never ran at the same time"
    assert [r["status"] for r in out["results"]] == ["completed"] * 3, out
    assert [(run.home / "skills" / f"{k}-write").exists() for k in keys] == [True, False, True]
    manage = _results(run.requests("task-u")[-1]).get("skill_manage") or []
    assert not any(r.get("success") for r in manage), manage


@pytest.mark.parametrize("granted", [True, False], ids=["granted", "ungranted"])
def test_the_output_schema_retry_turn_keeps_the_childs_own_grant(run, granted):
    from agent.subagents.spawn import delegate_task

    parent = run.parent(["skills", "file"])
    run.script("task-r", Text("not json"), _create(f"retry-{granted}".lower()), Text('{"ok": true}'))
    out = json.loads(delegate_task(goal="[task-r] write a skill, answer as JSON", parent_agent=parent,
                                   output_schema={"type": "object", "required": ["ok"]},
                                   skill_write_grants=[granted]))
    parent.close()
    assert len(run.requests("task-r")) >= 3, out  # first answer, retry turn's tool call, retry answer
    assert (run.home / "skills" / f"retry-{granted}".lower()).exists() is granted
