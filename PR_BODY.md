## What does this PR do?

Adds `delegation.max_concurrent_children_by_model`, a per-route override of the parallel-child cap. A model with more backend slots can run more children than the global `delegation.max_concurrent_children`, without raising the global cap for every other model.

## Why

The global cap is one number for every route, but backends differ widely in how many children they can actually serve. Local multi-slot servers (llama.cpp / Unsloth Desktop serving several slots of the same model, or a router exposing one entry per model) can run 10+ children in parallel, while a hosted provider behind the same global cap is throttled to 2. Today the only way to use those slots is to raise the global cap, which then over-commits every other route. A per-route override lets each backend run at its real capacity without a compromise.

Resolution order: an exact `provider:model` key wins, then the same key without the `custom:` prefix, then the bare model id; matching is case-insensitive. Unmatched routes fall back to the global cap. The cap is enforced on the child's resolved route (spawn, continuation, turn truncator), not only on the parent's model.

## Related Issue

Fixes # (new feature; no existing issue)

## Type of Change

- [x] ✨ New feature (non-breaking change that adds functionality)
- [x] ✅ Tests (adding or improving test coverage)

## Changes Made

- `agent/subagents/config.py`: per-model cap resolver, `_effective_provider` (named custom provider lives in `requested_provider`, not the bare `custom` runtime class), `_route_provider` (direct-endpoint routes keep `custom`, inherited routes skip the bare sentinel), ceiling helper for advisory callers.
- `agent/subagents/spawn.py`: pre-route gate on the ceiling; post-route minimum over runnable routes; refused routes do not count.
- `agent/subagents/continuation.py`, `agent/turn_tool_round.py`: cap uses the child route with parent fallback and the delegation pin.
- `agent/subagents/batch.py`, `agent/subagents/background.py`: async pool capacity is per-route — each unit carries its model, provider and route cap, and admission counts active units per (model, provider) against that route's cap, not one global count.
- `apps/docs/content/en/user-guide/features/delegation.md`: mixed batches use the tightest runnable route's cap (documented).
- `gateway/run_auto_resume.py`, `tui_gateway/methods_session.py`: advisory capacity uses the ceiling (the TUI `max_concurrent_children` field now reports that ceiling, not the route cap). `tools/cronjob_tools.py`: routeless cron units are admitted against the global cap.
- `tools/delegate_task_tool.py`: schema `maxItems` uses the pinned route cap; the ceiling only lifts a partial pin.
- `hermes_cli/config_defaults.py`, `cli-config.yaml.example`, docs: new config key documented.
- Tests: per-model resolver, case/prefix normalization, ceiling, `_effective_provider`, `_route_provider`, mixed-route tightest cap, refused routes excluded, guardrail stubs (`tests/tools/test_delegate_per_model.py`).

## How to Test

1. `just test tests/tools/test_delegate.py tests/tools/test_delegate_per_model.py tests/agent/test_agent_guardrails.py`
2. Set `delegation.max_concurrent_children_by_model` with a `"provider:model": 10` entry and dispatch a batch on that route; 10 children run.
3. Dispatch on an unmatched route; the global cap still applies.

## Checklist

### Code

- [x] I've read the Contributing Guide
- [x] My commit messages follow Conventional Commits
- [x] I searched for existing PRs to make sure this isn't a duplicate
- [x] My PR contains only changes related to this feature
- [x] I've run the tests for the code I changed, and they pass
- [x] `just check` passes (ruff + targeted tests; full `just check` blocked by uv download in this env)
- [x] I've added tests for my changes
- [x] I've tested on my platform: Windows 11

### Documentation & Housekeeping

- [x] I've updated relevant documentation (docs + docstrings)
- [x] I've updated `cli-config.yaml.example`
- [ ] I've updated `CONTRIBUTING.md` or `AGENTS.md` — N/A
- [x] I've considered cross-platform impact — pure Python, no OS calls
- [x] I've updated tool descriptions/schemas

## Screenshots / Logs

None.