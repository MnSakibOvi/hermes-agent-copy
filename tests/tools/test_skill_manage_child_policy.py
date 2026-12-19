"""skill_manage refuses delegated children unless their trusted caller granted skill writes.

The refusal is enforced where the call runs, not only by hiding the schema: the flat and the batch
shapes through the real registry dispatch, in the child's own context and on a thread the child's tools
fan out to. A grant covers only the child it was given to. A granted child still meets locks and staged
approval.
"""
import json
from pathlib import Path

import pytest

from tests.tools.test_skill_manager_tool import VALID_SKILL_CONTENT, _skill_dir
from tools.registry import registry


@pytest.fixture
def skills(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cfg = {"skills": {"guard_agent_created": False, "write_approval": False}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    root = tmp_path / "skills"
    root.mkdir()
    with _skill_dir(root):
        yield root, cfg


def _dispatch(args):
    return json.loads(registry.dispatch("skill_manage", args))


def _create(name="test-skill"):
    return {"action": "create", "name": name, "content": VALID_SKILL_CONTENT}


def _batch(name="test-skill"):
    return {"operations": [{"action": "create", "name": name, "content": VALID_SKILL_CONTENT}]}


FULL = frozenset({"skills_list", "skill_view", "skill_manage"})


class _Agent:
    """The attributes the policy reads from a parent or child agent (weakref-able, like AIAgent)."""

    def __init__(self, names=FULL, enabled=None, disabled=()):
        self.valid_tool_names, self.enabled_toolsets, self.disabled_toolsets = set(names), enabled, list(disabled)


def _child(granted=False, session="child-session", child=None, parent=None):
    """The context a delegated child's tools run in, as child_run enters it. The child carries what
    _build_child_agent stamps: its grant and a weak reference to the parent that granted it."""
    import weakref
    from contextlib import ExitStack

    from agent.delegation_context import delegated_child_context
    from agent.subagents.skill_writes import child_skill_writes

    parent = parent or _Agent()
    child = child or _Agent()
    child._delegate_skill_writes = granted
    child._delegate_skill_grantor = weakref.ref(parent)
    stack = ExitStack()
    stack.callback(lambda keep=(parent, child): None)  # the run holds both agents alive
    stack.enter_context(delegated_child_context(session))
    stack.enter_context(child_skill_writes(child))
    return stack


def test_outside_a_child_skill_manage_writes(skills):
    root, _ = skills
    assert _dispatch(_create())["success"] is True
    assert (root / "test-skill" / "SKILL.md").is_file()


@pytest.mark.parametrize("args", [_create(), _batch()], ids=["flat", "batch"])
def test_an_ungranted_child_is_refused_every_shape(skills, args):
    root, _ = skills
    with _child():
        out = _dispatch(args)
    assert out["success"] is False and "skill_manage" in out["error"] and "subagent" in out["error"]
    assert not (root / "test-skill").exists()


@pytest.mark.parametrize("action", [
    {"action": "patch", "name": "test-skill", "old_string": "Do the thing.", "new_string": "Changed."},
    {"action": "delete", "name": "test-skill"},
    {"operations": [{"action": "delete", "name": "test-skill"}]},
], ids=["patch", "delete", "batch-delete"])
def test_an_ungranted_child_cannot_change_an_existing_skill(skills, action):
    root, _ = skills
    assert _dispatch(_create())["success"] is True
    before = (root / "test-skill" / "SKILL.md").read_bytes()
    with _child():
        assert _dispatch(action)["success"] is False
    assert (root / "test-skill" / "SKILL.md").read_bytes() == before


def test_reads_stay_available_to_an_ungranted_child(skills):
    assert _dispatch(_create())["success"] is True
    with _child():
        listed = json.loads(registry.dispatch("skills_list", {}))
        viewed = json.loads(registry.dispatch("skill_view", {"name": "test-skill"}))
    assert [s["name"] for s in listed["skills"]] == ["test-skill"]
    assert viewed["success"] is True and "Do the thing." in viewed["content"]


def test_the_refusal_follows_the_child_onto_a_tool_worker_thread(skills):
    from concurrent.futures import ThreadPoolExecutor

    from tools.context import propagate_context_to_thread

    root, _ = skills
    with _child(), ThreadPoolExecutor(1) as pool:
        out = pool.submit(propagate_context_to_thread(_dispatch), _create()).result()
    assert out["success"] is False
    assert not (root / "test-skill").exists()


def test_a_grant_lets_that_child_write(skills):
    root, _ = skills
    with _child(granted=True):
        assert _dispatch(_batch())["success"] is True
    assert (root / "test-skill" / "SKILL.md").is_file()


@pytest.mark.parametrize("granted", [1, "true", None, object()])
def test_only_a_real_true_grants(skills, granted):
    root, _ = skills
    with _child(granted=granted):
        assert _dispatch(_create())["success"] is False
    assert not (root / "test-skill").exists()


def test_a_grant_ends_with_the_child_that_held_it(skills):
    root, _ = skills
    with _child(granted=True):
        with _child(session="grandchild-session"):  # a grandchild runs inside its granted parent's context
            assert _dispatch(_create("from-grandchild"))["success"] is False
        assert _dispatch(_create("from-child"))["success"] is True
    assert not (root / "from-grandchild").exists() and (root / "from-child" / "SKILL.md").is_file()


def test_a_grant_does_not_cover_another_child_that_never_scoped_its_own(skills):
    """A child turn entered without child_skill_writes (any future run path) inherits no grant."""
    from agent.delegation_context import delegated_child_context

    root, _ = skills
    with _child(granted=True), delegated_child_context("other-session"):
        assert _dispatch(_create())["success"] is False
    assert not (root / "test-skill").exists()


def test_a_granted_child_still_meets_a_user_lock(skills):
    from tools.skill_usage import set_locked

    root, _ = skills
    assert _dispatch(_create())["success"] is True
    assert set_locked("test-skill", True)
    before = (root / "test-skill" / "SKILL.md").read_bytes()
    with _child(granted=True):
        out = _dispatch({"action": "patch", "name": "test-skill", "old_string": "Do the thing.",
                         "new_string": "Changed."})
    assert out["success"] is False and "locked" in out["error"]
    assert (root / "test-skill" / "SKILL.md").read_bytes() == before


def test_a_granted_childs_write_is_staged_and_the_users_approval_applies_it(skills):
    from approval import write_approval as wa
    from tools.skill_manager_tool import apply_skill_pending

    root, cfg = skills
    cfg["skills"]["write_approval"] = True
    with _child(granted=True):
        staged = _dispatch(_batch())
    assert staged["success"] is True and staged.get("staged") is True, staged
    assert not (root / "test-skill").exists()
    pending = wa.get_pending(wa.SKILLS, staged["pending_id"])
    out = json.loads(apply_skill_pending(pending["payload"], origin=pending.get("origin", "foreground")))
    assert out["success"] is True, out
    assert Path(root / "test-skill" / "SKILL.md").is_file()


# --- the grant holds only while the child and its parent actually hold skill_manage -----------------------------


@pytest.mark.parametrize("child_tools", [
    {"read_file", "write_file", "patch", "search_files"},  # a file-only route cap
    {"skills_list", "skill_view"},                         # skill writes disabled for this child
    set(),
], ids=["file-only-route", "disabled", "no-tools"])
def test_a_granted_child_without_skill_manage_is_refused_at_dispatch(skills, child_tools):
    root, _ = skills
    with _child(granted=True, child=_Agent(child_tools)):
        for args in (_create(), _batch()):
            out = _dispatch(args)
            assert out["success"] is False and "subagent" in out["error"], out
    assert not (root / "test-skill").exists()


def test_a_granted_child_is_refused_once_its_parent_no_longer_holds_skill_manage(skills):
    root, _ = skills
    parent = _Agent()
    with _child(granted=True, parent=parent):
        assert _dispatch(_create("while-held"))["success"] is True
        parent.valid_tool_names.discard("skill_manage")  # e.g. the parent's session disabled the skills toolset
        assert _dispatch(_create("after-drop"))["success"] is False
    assert (root / "while-held").is_dir() and not (root / "after-drop").exists()


def test_a_granted_child_whose_parent_is_gone_is_refused(skills):
    import gc
    import weakref

    from agent.delegation_context import delegated_child_context
    from agent.subagents.skill_writes import child_skill_writes

    root, _ = skills
    child = _Agent()
    child._delegate_skill_writes = True
    child._delegate_skill_grantor = weakref.ref(_Agent())  # dead at once: nothing else holds the parent
    gc.collect()
    with delegated_child_context("child-session"), child_skill_writes(child):
        assert _dispatch(_create())["success"] is False
    assert not (root / "test-skill").exists()


@pytest.mark.parametrize("in_scope", [True, False], ids=["deferred-in-scope", "deferred-out-of-scope"])
def test_a_deferred_skill_manage_counts_only_when_the_session_can_reach_it(skills, monkeypatch, in_scope):
    """Tool Search can defer skill_manage behind tool_call: the child then holds tool_call, and skill_manage
    counts only when it is in the session's deferred scope (same set tool_call validates against)."""
    root, _ = skills
    seen = []

    def scoped(agent):
        seen.append(agent)
        return frozenset({"skill_manage"}) if in_scope else frozenset()

    monkeypatch.setattr("agent.tool_executor._tool_search_scoped_names", scoped)
    child = _Agent({"skills_list", "skill_view", "tool_call"})
    with _child(granted=True, child=child, parent=_Agent({"skills_list", "skill_view", "tool_call"})):
        out = _dispatch(_create())
    assert out["success"] is in_scope, out
    assert (root / "test-skill").is_dir() is in_scope
    assert child in seen


def test_an_ungranted_childs_write_is_refused_before_anything_is_staged(skills):
    from approval import write_approval as wa

    root, cfg = skills
    cfg["skills"]["write_approval"] = True
    with _child():
        for args in (_create(), _batch()):
            assert _dispatch(args)["success"] is False
    assert wa.list_pending(wa.SKILLS) == [] and wa.pending_count(wa.SKILLS) == 0
    assert not (root / "test-skill").exists()


def test_a_granted_child_without_skill_manage_stages_nothing(skills):
    from approval import write_approval as wa

    root, cfg = skills
    cfg["skills"]["write_approval"] = True
    with _child(granted=True, child=_Agent({"read_file", "write_file"})):
        assert _dispatch(_batch())["success"] is False
    assert wa.pending_count(wa.SKILLS) == 0
