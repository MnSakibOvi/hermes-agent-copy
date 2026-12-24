"""Tests for delegation.max_concurrent_children_by_model (per-route cap)."""
import json
import time
import types
import unittest
from unittest.mock import patch

from agent.subagents.config import _get_max_concurrent_children, _get_max_concurrent_children_ceiling


def _drain_pool():
    """Wait for async pool threads to finish and clear their state so sibling tests see a clean pool."""
    from agent.subagents import background as ad
    from terminal_backends.process_registry import process_registry
    deadline = time.time() + 10
    while time.time() < deadline:
        with ad._records_lock:
            active = [r for r in ad._records.values() if r.get("status") in ad._ACTIVE_STATES]
            if not active:
                ad._records.clear()
                break
        time.sleep(0.05)
    while not process_registry.completion_queue.empty():
        try:
            process_registry.completion_queue.get_nowait()
        except Exception:
            break


def _make_mock_parent(depth=0):
    parent = types.SimpleNamespace()
    parent.session_id = "test-session"
    parent.iteration = types.SimpleNamespace(budget=types.SimpleNamespace(limit=100, used=0))
    parent.get_current_session_title = lambda: "test"
    parent._default_model = None
    parent._default_provider = None
    parent.model = "test-model"
    parent.provider = "test-provider"
    parent.requested_provider = None
    parent.platform = "cli"
    parent._child_depth = depth
    return parent


class TestPerModelConcurrency(unittest.TestCase):
    """delegation.max_concurrent_children_by_model overrides the global cap per route."""

    CFG = {
        "max_concurrent_children": 2,
        "max_concurrent_children_by_model": {
            "custom:Router:ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF": 10,
            "Router:unsloth/gemma-4-12b-it-GGUF": 4,
            "bare/model": 3,
        },
    }

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_provider_model_key_wins(self, mock_cfg):
        self.assertEqual(
            _get_max_concurrent_children(
                "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "custom:Router"
            ),
            10,
        )

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_custom_prefix_is_normalized(self, mock_cfg):
        self.assertEqual(
            _get_max_concurrent_children("unsloth/gemma-4-12b-it-GGUF", "custom:Router"), 4
        )
        self.assertEqual(
            _get_max_concurrent_children(
                "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "Router"
            ),
            10,
        )

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_bare_custom_runtime_provider_matches(self, mock_cfg):
        # Runtime identity: agent.provider is the bare class "custom"; the named
        # provider lives in requested_provider (lowercased).
        self.assertEqual(
            _get_max_concurrent_children(
                "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "custom:router"
            ),
            10,
        )

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_bare_model_key_and_global_fallback(self, mock_cfg):
        self.assertEqual(_get_max_concurrent_children("bare/model", "custom:Router"), 3)
        self.assertEqual(_get_max_concurrent_children("other/model", "custom:Router"), 2)
        self.assertEqual(_get_max_concurrent_children(), 2)

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_pool_admits_per_route_not_per_model(self, mock_cfg):
        import threading
        from agent.subagents import background as ad
        ev = threading.Event()
        def blocker():
            ev.wait(timeout=30)
            return {"status": "completed", "summary": "x"}
        # Same model, two providers, independent caps.
        r1 = ad.dispatch_async_delegation(goal="task a", context=None, toolsets=None, role="leaf",
            model="m", provider="openrouter", cap=2, session_key="", runner=blocker, max_async_children=2)
        r2 = ad.dispatch_async_delegation(goal="task b", context=None, toolsets=None, role="leaf",
            model="m", provider="custom", cap=1, session_key="", runner=blocker, max_async_children=2)
        self.assertEqual(r1["status"], "dispatched")
        self.assertEqual(r2["status"], "dispatched")
        # openrouter route now full (cap 2, 1 active) -> one more admitted; custom route full (cap 1).
        r3 = ad.dispatch_async_delegation(goal="task c", context=None, toolsets=None, role="leaf",
            model="m", provider="openrouter", cap=2, session_key="", runner=blocker, max_async_children=2)
        r4 = ad.dispatch_async_delegation(goal="task d", context=None, toolsets=None, role="leaf",
            model="m", provider="custom", cap=1, session_key="", runner=blocker, max_async_children=2)
        self.assertEqual(r3["status"], "dispatched")
        self.assertEqual(r4["status"], "rejected")
        ev.set()
        _drain_pool()

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_pool_groups_inherited_routes_by_resolved_provider(self, mock_cfg):
        import threading
        from agent.subagents import background as ad
        ev = threading.Event()
        def blocker():
            ev.wait(timeout=30)
            return {"status": "completed", "summary": "x"}
        # Parent A on local (cap 2) has one unit; parent B on openrouter (cap 5) sends four.
        a1 = ad.dispatch_async_delegation(goal="a1", context=None, toolsets=None, role="leaf",
            model="m", provider="local", cap=2, session_key="", runner=blocker, max_async_children=5)
        for i in range(4):
            ad.dispatch_async_delegation(goal=f"b{i}", context=None, toolsets=None, role="leaf",
                model="m", provider="openrouter", cap=5, session_key="", runner=blocker, max_async_children=5)
        # A's second unit must be admitted (local group 1+1=2 <= 2), not blocked by B's four.
        a2 = ad.dispatch_async_delegation(goal="a2", context=None, toolsets=None, role="leaf",
            model="m", provider="local", cap=2, session_key="", runner=blocker, max_async_children=5)
        self.assertEqual(a1["status"], "dispatched")
        self.assertEqual(a2["status"], "dispatched")
        # A third local unit exceeds cap 2.
        a3 = ad.dispatch_async_delegation(goal="a3", context=None, toolsets=None, role="leaf",
            model="m", provider="local", cap=2, session_key="", runner=blocker, max_async_children=5)
        self.assertEqual(a3["status"], "rejected")
        self.assertIn("on route", a3["error"])
        self.assertIn("cap 2", a3["error"])
        ev.set()
        _drain_pool()

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_pool_counts_children_not_records(self, mock_cfg):
        import threading
        from agent.subagents import background as ad
        ev = threading.Event()
        def blocker():
            ev.wait(timeout=30)
            return {"status": "completed", "summary": "x"}
        route = [{"model": "m", "provider": "openrouter", "cap": 2}] * 2
        r1 = ad.dispatch_async_delegation_batch(goals=["a", "b"], context=None, toolsets=None,
            role="leaf", model="m", session_key="", runner=blocker, max_async_children=5,
            provider="openrouter", cap=2, routes=route)
        self.assertEqual(r1["status"], "dispatched")
        # A second single-child unit on the same route must be rejected: 2 children already active.
        r2 = ad.dispatch_async_delegation(goal="g2", context=None, toolsets=None, role="leaf",
            model="m", provider="openrouter", cap=2, session_key="", runner=blocker, max_async_children=5,
            routes=[{"model": "m", "provider": "openrouter", "cap": 2}])
        self.assertEqual(r2["status"], "rejected")
        ev.set()
        _drain_pool()

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_inherited_route_cap_uses_parent_provider(self, mock_cfg):
        from agent.subagents.config import _route_provider, _get_max_concurrent_children
        cfg = {"max_concurrent_children": 10,
               "max_concurrent_children_by_model": {"local:m": 2}}
        parent = types.SimpleNamespace(provider="local", requested_provider=None)
        self.assertEqual(_get_max_concurrent_children("m", _route_provider({}, parent), config=cfg), 2)

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_route_provider_skips_bare_custom_parent(self, mock_cfg):
        from agent.subagents.config import _route_provider
        parent = types.SimpleNamespace(provider="custom", requested_provider=None)
        self.assertIsNone(_route_provider({}, parent))
        self.assertEqual(_route_provider({"provider": "custom"}, parent), "custom")
        parent2 = types.SimpleNamespace(provider="custom", requested_provider="custom:router")
        self.assertEqual(_route_provider({}, parent2), "custom:router")

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_ceiling_uses_largest_entry(self, mock_cfg):
        self.assertEqual(_get_max_concurrent_children_ceiling(), 10)

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_effective_provider_prefers_requested_provider(self, mock_cfg):
        from agent.subagents.config import _effective_provider
        parent = types.SimpleNamespace(provider="custom", requested_provider="custom:router")
        self.assertEqual(_effective_provider(parent), "custom:router")
        self.assertEqual(_effective_provider(types.SimpleNamespace(provider="openrouter")), "openrouter")

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_provider_model_beats_bare_model(self, mock_cfg):
        from agent.subagents.config import _per_model_concurrency
        cfg = {"max_concurrent_children_by_model": {
            "custom:Router:ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF": 10,
            "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF": 3,
        }}
        self.assertEqual(
            _per_model_concurrency(cfg, "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "custom:Router"), 10)

    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_invalid_entry_floor_and_bool(self, mock_cfg):
        from agent.subagents.config import _per_model_concurrency
        self.assertIsNone(_per_model_concurrency(
            {"max_concurrent_children_by_model": {"m": "nope"}}, "m", None))
        self.assertEqual(_per_model_concurrency(
            {"max_concurrent_children_by_model": {"m": 0}}, "m", None), 1)
        self.assertIsNone(_per_model_concurrency(
            {"max_concurrent_children_by_model": {"m": True}}, "m", None))

    @patch("agent.subagents.spawn._run_batch", return_value='{"status": "ok"}')
    @patch("agent.subagents.spawn._build_children", return_value=([], None))
    @patch("agent.subagents.spawn._routes_for")
    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_refused_routes_excluded_from_cap(self, mock_cfg, mock_routes, mock_build, mock_run):
        from agent.subagents.spawn import delegate_task
        muse = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
        refused = types.SimpleNamespace(error="backend down", creds={},
            refused_entry=lambda i: {"task_index": i})
        runnable_route = types.SimpleNamespace(
            error=None, creds={"model": muse, "provider": "custom:router"})
        mock_routes.return_value = ([runnable_route, runnable_route, refused], None)
        parent = _make_mock_parent(depth=0)
        parent.model, parent.provider, parent.requested_provider = muse, "custom", "custom:router"
        result = json.loads(delegate_task(
            tasks=[{"goal": "task alpha one"}, {"goal": "task beta two"}, {"goal": "task gamma three"}],
            parent_agent=parent,
        ))
        # Two runnable under the cap of 10: no "Too many tasks" error.
        self.assertNotIn("Too many tasks", json.dumps(result))

    @patch("agent.subagents.spawn._routes_for")
    @patch("agent.subagents.config._load_config", return_value=CFG)
    def test_mixed_routes_use_tightest_route_cap(self, mock_cfg, mock_routes):
        from agent.subagents.spawn import delegate_task
        muse = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
        def route(model):
            return types.SimpleNamespace(error=None, creds={"model": model, "provider": "custom:router"})
        mock_routes.return_value = ([route(muse), route(muse), route("other/model")], None)
        parent = _make_mock_parent(depth=0)
        parent.model, parent.provider, parent.requested_provider = muse, "custom", "custom:router"
        result = json.loads(delegate_task(
            tasks=[{"goal": "task alpha one"}, {"goal": "task beta two"}, {"goal": "task gamma three"}], parent_agent=parent,
        ))
        self.assertIn("error", result)
        self.assertIn("3 runnable", result["error"])
        self.assertIn("max_concurrent_children is 2", result["error"])
