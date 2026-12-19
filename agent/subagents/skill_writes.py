"""Skill writes from delegated children: denied unless the trusted caller granted that one task.

A child keeps ``skills_list`` and ``skill_view`` and loses ``skill_manage``. Only a direct Python caller
of :func:`agent.subagents.spawn.delegate_task` can grant a task skill writes (``skill_write_grants``):
the model-facing ``delegate_task`` schema has no such field and its dispatchers never forward one.

The deny is enforced twice. The child's tool list drops ``skill_manage`` through the single-tool
``skill_writes`` deny toolset (subtracted after composite expansion, so ``hermes-cli`` and every-tool
parents lose it too), and ``skill_manage`` itself refuses any call made in a delegated child's context
unless, at that moment, the child holds a grant AND both the child and the parent that granted it
actually hold ``skill_manage`` (in ``tools[]`` or deferred behind ``tool_call`` within the session's scope).
So a grant never outruns a route's toolset cap, a disabled toolset or a tool dropped mid-run, and the
refusal holds for a call that reaches the handler some other way (a stale tools[] pin, ``execute_code``'s
RPC, a direct registry dispatch). It is checked before any staging, lock or approval step.

A grant is bound to the child it was given to: it is recorded for that child's delegation id when its
turn starts, so a grandchild (its own delegation id) and a continued or rebuilt child (built without
it) run denied. Locks, write approval, the content scan and the other skill_manage guards still apply.

write_file and patch refuse every delegated child's writes into a skills directory, granted or not
(tools/skill_lock.py), so skill changes from a child always pass through skill_manage. What this does not
cover: ``terminal`` and ``execute_code`` run arbitrary commands and code, which can still write files,
including skill files on disk; a process a child starts is governed by its own config. This is a
tool-policy boundary, not a sandbox.
"""

from __future__ import annotations

import logging
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

SKILL_WRITE_TOOL = "skill_manage"
SKILL_WRITE_DENY_TOOLSET = "skill_writes"  # tools/toolsets.py: exactly [skill_manage]


@dataclass(frozen=True)
class _Grant:
    delegation_id: str  # the child whose turn holds it; any other child running in this context has none
    child: Callable[[], Any]  # weak reference: re-checked at every call


_GRANT: ContextVar[Optional[_Grant]] = ContextVar("hermes_child_skill_write_grant", default=None)

_REFUSAL = (
    "skill_manage is not available to a subagent: skill writes change the parent's skills, so they stay with "
    "the parent. Use skills_list/skill_view to read skills, and return any proposed skill change in your "
    "final summary for the parent to apply."
)


def child_skill_write_disabled_toolsets(granted: bool) -> list[str]:
    """The extra deny toolset for a child's ``disabled_toolsets``: none when this child is granted."""
    return [] if granted is True else [SKILL_WRITE_DENY_TOOLSET]


def agent_holds_skill_manage(agent: Any) -> bool:
    """Whether ``agent`` can call ``skill_manage`` right now: in its tool list, or deferred behind its
    ``tool_call`` bridge within the session's scope (the set ``tool_call`` itself validates against)."""
    names = getattr(agent, "valid_tool_names", None) or ()
    if SKILL_WRITE_TOOL in names:
        return True
    if "tool_call" not in names:
        return False
    try:
        from agent.tool_executor import _tool_search_scoped_names
        return SKILL_WRITE_TOOL in _tool_search_scoped_names(agent)
    except Exception:  # an unknown scope is not a grant: fail closed, keep the traceback
        logger.exception("skill_manage scope check failed; treating skill_manage as not held")
        return False


def grant_skill_writes(child: Any, parent_agent: Any, requested: bool) -> bool:
    """Stamp a freshly built child with its effective grant: the trusted request, and only when the child it
    produced actually holds ``skill_manage`` (route caps and disabled toolsets applied). Returns the grant."""
    granted = requested is True and agent_holds_skill_manage(child)
    from tools.skill_lock import _child_skill_roots
    # The builder's skill roots, read now in its own scope: a profile route later moves the child's active home.
    child._delegate_parent_skill_roots = tuple(_child_skill_roots())
    child._delegate_skill_writes = granted
    child._delegate_skill_grantor = weakref.ref(parent_agent) if granted else None
    return granted


@contextmanager
def child_skill_writes(child: Any) -> Iterator[None]:
    """Scope a child's turn: its grant (``child._delegate_skill_writes is True``) covers only this child.
    The file guard also keeps refusing the skill roots of the parents that built it (inside a profile route too).
    Enter it inside the child's ``delegated_child_context``."""
    from agent.delegation_context import current_delegation_id
    from tools.skill_lock import _INHERITED_CHILD_ROOTS

    grant = None
    if getattr(child, "_delegate_skill_writes", False) is True:
        try:
            grant = _Grant(current_delegation_id(), weakref.ref(child))
        except TypeError:  # an object that cannot be weakly referenced holds no grant
            grant = None
    token = _GRANT.set(grant)
    roots_token = _INHERITED_CHILD_ROOTS.set(
        tuple(dict.fromkeys((*_INHERITED_CHILD_ROOTS.get(), *getattr(child, "_delegate_parent_skill_roots", ())))))
    try:
        yield
    finally:
        _INHERITED_CHILD_ROOTS.reset(roots_token)
        _GRANT.reset(token)


def _grant_holds(grant: Optional[_Grant]) -> bool:
    from agent.delegation_context import current_delegation_id

    if grant is None or not grant.delegation_id or grant.delegation_id != current_delegation_id():
        return False
    child = grant.child()
    if child is None or getattr(child, "_delegate_skill_writes", False) is not True:
        return False
    grantor = getattr(child, "_delegate_skill_grantor", None)
    parent = grantor() if callable(grantor) else None
    return parent is not None and agent_holds_skill_manage(child) and agent_holds_skill_manage(parent)


def skill_writes_refusal() -> Optional[str]:
    """Why a ``skill_manage`` call made now is refused, or None. Outside a delegated child nothing changes."""
    from agent.delegation_context import is_delegated_child_context

    if not is_delegated_child_context():
        return None
    return None if _grant_holds(_GRANT.get()) else _REFUSAL


def validate_skill_write_grants(grants: Any, task_count: int, parent_agent: Any) -> tuple[list[bool], Optional[str]]:
    """``(per-task grants, None)`` or ``([], error)``. ``None`` grants nothing. Otherwise a list or tuple of
    exactly one real ``bool`` per task; any ``True`` needs a top-level parent that holds ``skill_manage``."""
    if grants is None:
        return [False] * task_count, None
    if not isinstance(grants, (list, tuple)) or len(grants) != task_count or not all(type(g) is bool for g in grants):
        return [], (f"skill_write_grants must be a list of {task_count} booleans (true/false), one per task, "
                    f"in task order; got {grants!r}.")
    if any(grants):
        from agent.delegation_context import is_delegated_child_context

        if getattr(parent_agent, "_delegate_depth", 0) or is_delegated_child_context():
            return [], "skill_write_grants: a subagent cannot grant skill writes to its own subagents."
        if not agent_holds_skill_manage(parent_agent):
            return [], ("skill_write_grants: the parent does not hold skill_manage, so it cannot grant it to a "
                        "subagent.")
    return list(grants), None
