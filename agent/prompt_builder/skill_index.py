"""Project-scoped skill filters and dense skill-index formats."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_constants import display_hermes_home
from agent.skill_utils import find_project_root, is_project_root_trusted

logger = logging.getLogger(__name__)

_DENSE_INDEX_FORMATS = frozenset({"compact", "lazy", "tree", "keywords"})
_VALID_INDEX_FORMATS = _DENSE_INDEX_FORMATS | {"full"}

# Context-file directives (skills.include, skills.categories.exclude, ...).
_LIST_DIRECTIVES = {
    "include": "include",
    "exclude": "exclude",
    "categories.include": "categories_include",
    "categories.exclude": "categories_exclude",
}


def _skill_passes_project_filters(
    name: str,
    category: str,
    include_set: set[str] | None = None,
    exclude_set: set[str] | None = None,
    cats_include_set: set[str] | None = None,
    cats_exclude_set: set[str] | None = None,
    alt_name: str | None = None,
) -> bool:
    """Check whether a skill should appear given project-scoped filter sets.

    Positive filters (include_set / cats_include_set) use OR semantics:
    a skill passes if its name, alt_name, or category (including prefix
    matches) appears in include_set, OR its category matches
    cats_include_set. If neither positive set is provided, everything
    passes by default.

    Negative filters (exclude_set / cats_exclude_set) use OR semantics:
    a skill is removed if its name, alt_name, or category (including
    prefix matches) appears in exclude_set, OR its category matches
    cats_exclude_set.
    """
    name_lower = name.lower()
    alt_lower = alt_name.lower() if alt_name else None
    cat_lower = category.lower()
    if include_set or cats_include_set:
        matched = False
        if include_set:
            if name_lower in include_set or cat_lower in include_set or (alt_lower and alt_lower in include_set):
                matched = True
            else:
                cat_parts = cat_lower.split("/")
                if any("/".join(cat_parts[:i]) in include_set for i in range(1, len(cat_parts) + 1)):
                    matched = True
        if cats_include_set and not matched:
            cat_parts = cat_lower.split("/")
            if any("/".join(cat_parts[:i]) in cats_include_set for i in range(1, len(cat_parts) + 1)):
                matched = True
        if not matched:
            return False
    if exclude_set:
        if name_lower in exclude_set or cat_lower in exclude_set:
            return False
        if alt_lower and alt_lower in exclude_set:
            return False
        cat_parts = cat_lower.split("/")
        if any("/".join(cat_parts[:i]) in exclude_set for i in range(1, len(cat_parts) + 1)):
            return False
    if cats_exclude_set:
        cat_parts = cat_lower.split("/")
        if any("/".join(cat_parts[:i]) in cats_exclude_set for i in range(1, len(cat_parts) + 1)):
            return False
    return True


def _render_dense_skills_index(
    skills_by_category: dict[str, list[tuple[str, str]]], index_format: str,
    skill_tags: dict[str, list[str]], category_descriptions: dict[str, str],
    compact_categories: frozenset[str] | None,
) -> str:
    """The project's configured dense ``index_format``: the same skills the full index lists, with its
    prose (and, except in ``compact``, its descriptions) dropped. Demoted categories keep every name —
    the model rediscovers skills through this index, not through skills_list."""
    rows: dict[str, dict[str, str]] = {}
    for category, entries in skills_by_category.items():
        for name, desc in sorted(entries, key=lambda x: x[0]):  # stable: first entry per name wins
            rows.setdefault(category, {}).setdefault(name, desc)
    skills_root = f"{display_hermes_home()}/skills"
    if index_format == "keywords":
        lines_out = [
            f"[Skills]|root: {skills_root}",
            "|IMPORTANT: Load with skill_view(name) when a skill matches. "
            "Stow after use (skill_manage action=stow). Patch if outdated.",
        ]
        for category in sorted(rows):
            parts = [f"{name}:{','.join(skill_tags[name][:3])}" if skill_tags.get(name) else name  # 3 tags max
                     for name in rows[category]]
            lines_out.append(f"|{category}:{{{'|'.join(parts)}}}")
        return "\n".join(lines_out) + "\n"
    if index_format == "tree":
        return "\n".join([
            f"[Skills]|root: {skills_root}",
            "|IMPORTANT: Load with skill_view(name) when a skill matches. "
            "Stow after use (skill_manage action=stow). Patch if outdated.",
            *(f"|{category}:{{{','.join(rows[category])}}}" for category in sorted(rows)),
        ]) + "\n"
    if index_format == "lazy":
        joined = "\n".join(f"  {category}: {', '.join(rows[category])}" for category in sorted(rows))
        return (
            "## Skills (mandatory)\n"
            "Name-only index. Load with skill_view(name) to see full instructions. "
            "After using a skill, call skill_manage(action='stow', name='<skill>'). "
            "If a skill has issues, fix it with skill_manage(action='patch').\n"
            "\n"
            "<available_skills>\n"
            + joined + "\n"
            "</available_skills>\n"
            "\n"
            "Only proceed without loading a skill if genuinely none are relevant to the task."
        )
    demoted = frozenset(cat for cat in rows if cat.split("/", 1)[0] in (compact_categories or frozenset()))
    index_lines = []
    for category in sorted(rows):
        if category in demoted:
            index_lines.append(f"  {category} [names only]: {', '.join(rows[category])}")
            continue
        cat_desc = category_descriptions.get(category, "")
        index_lines.append(f"  {category}:{cat_desc}" if cat_desc else f"  {category}:")
        for name, desc in rows[category].items():
            index_lines.append(f"    {name}:{desc[:120] + '...' if len(desc) > 120 else desc}")
    return (
        "## Skills (mandatory)\n"
        "Compressed skill index. Load with skill_view(name) when a skill matches your task.\n"
        "After using a skill, call skill_manage(action='stow', name='<skill>') to mark it\n"
        "for compression. Skills contain specialized knowledge — load even for basic tasks.\n"
        "If a skill has issues, fix it with skill_manage(action='patch').\n"
        "\n"
        "<available_skills>\n"
        + "\n".join(index_lines) + "\n"
        "</available_skills>\n"
        "\n"
        "Only proceed without loading a skill if genuinely none are relevant to the task."
    )


def _append_items(result: dict[str, Any], key: str, items: list[str]) -> None:
    if items:
        result.setdefault(key, []).extend(items)


def _split_context_items(raw: str) -> list[str]:
    return [s.strip().strip("'\"") for s in raw.split(",") if s.strip()]


def _parse_inline_directive(line: str) -> tuple[str, list[str]] | None:
    for directive, key in _LIST_DIRECTIVES.items():
        match = re.match(rf"skills?\.{re.escape(directive)}:\s*\[(.+?)\]", line, re.IGNORECASE)
        if match:
            return key, _split_context_items(match.group(1))
    return None


def _parse_yaml_list(lines: list[str], start: int) -> tuple[list[str], int]:
    items: list[str] = []
    index = start
    while index < len(lines):
        stripped = lines[index].strip()
        match = re.match(r"-\s+(.+?)\s*$", stripped)
        if match:
            item = match.group(1).strip().strip("'\"")
            if item:
                items.append(item)
            index += 1
        elif not stripped:
            index += 1
        else:
            break
    return items, index


def _context_lines(cwd_path: Path, text: str | None,
                   find_hermes_md: Callable[[Path], Optional[Path]] | None) -> list[str]:
    if text is not None:
        return text.splitlines()
    context_path = find_hermes_md(cwd_path) if find_hermes_md is not None else None
    if context_path is None:
        for name in ("AGENTS.md", "agents.md", "CLAUDE.md", "claude.md"):
            candidate = cwd_path / name
            try:
                if candidate.is_file():
                    context_path = candidate
                    break
            except OSError:
                continue
    if context_path is None:
        return []
    try:
        return context_path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        logger.debug("Failed to read skill config from %s: %s", context_path, exc)
        return []


def _parse_context_lines(lines: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    in_fence = False
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not line:
            continue
        inline = _parse_inline_directive(line)
        if inline is not None:
            _append_items(result, inline[0], inline[1])
            continue
        format_match = re.match(r"skills?\.index_format:\s*(\S+)", line, re.IGNORECASE)
        if format_match:
            value = format_match.group(1).strip().strip("'\"")
            if value in _VALID_INDEX_FORMATS:
                result["index_format"] = value
            else:
                logger.warning("Unknown skills.index_format '%s' — using 'full'", value)
            continue
        for directive, key in _LIST_DIRECTIVES.items():
            if re.match(rf"skills?\.{re.escape(directive)}:\s*$", line, re.IGNORECASE):
                items, index = _parse_yaml_list(lines, index)
                _append_items(result, key, items)
                break
    return result


def _merge_config_project(result: dict[str, Any]) -> None:
    try:
        from hermes_cli.config import load_config
        cfg = load_config() or {}
    except (ImportError, OSError, ValueError, TypeError) as exc:
        logger.debug("Could not load skills.project config: %s", exc)
        return
    project_cfg = cfg.get("skills", {}).get("project", {})
    if not isinstance(project_cfg, dict):
        return
    for directive, key in _LIST_DIRECTIVES.items():
        if key in result:
            continue
        value = project_cfg.get(key)
        if isinstance(value, list) and value:
            result[key] = [str(item) for item in value]
    if "index_format" not in result:
        fmt = project_cfg.get("index_format")
        if isinstance(fmt, str):
            if fmt in _VALID_INDEX_FORMATS:
                result["index_format"] = fmt
            else:
                logger.warning("Unknown skills.project.index_format '%s' in config.yaml — using 'full'", fmt)


def parse_project_skill_config(
    cwd: str | None = None,
    text: str | None = None,
    *,
    find_hermes_md: Callable[[Path], Optional[Path]] | None = None,
) -> dict[str, Any]:
    """Extract project skill directives from a trusted checkout's context file, then config.yaml.

    Context files (.hermes.md / AGENTS.md / CLAUDE.md) require the project root to be listed in
    ``skills.trusted_project_dirs`` so an untrusted checkout cannot silently hide skills.
    ``skills.project`` in config.yaml is user-owned and always applies.
    """
    result: dict[str, Any] = {}
    cwd_path = Path(cwd).resolve() if cwd else Path.cwd()
    try:
        root = find_project_root(cwd_path) or cwd_path
        trusted = is_project_root_trusted(root)
    except OSError:
        trusted = False
    if trusted:
        lines = _context_lines(cwd_path, text, find_hermes_md)
        if lines:
            result = _parse_context_lines(lines)
    _merge_config_project(result)
    return result


# Everything str.splitlines() ends a line on. An index row is one physical line (the turn-delta
# parser reads rows by line), so a description's line breaks render as spaces; tabs/NBSP stay.
_ROW_BREAK_RE = re.compile("[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]+")


def _render_skills_index(
    skills_by_category: dict[str, list[tuple[str, str]]],
    compact_categories: frozenset[str] | None, available_tools: set[str] | None,
    unloadable: tuple[str, ...] | list[str] = (),
) -> str:
    """Render the ## Skills block; "" when there is nothing to list."""
    if not skills_by_category:
        return ""
    demoted = frozenset(cat for cat in skills_by_category if cat.split("/", 1)[0] in (compact_categories or frozenset()))
    hidden_note = (
        "\n(Categories marked [names only] are outside the current coding "
        "context, so their descriptions are omitted — the skills work "
        "normally and load with skill_view(name) as usual.)"
    ) if demoted else ""
    if unloadable:
        hidden_note += (f"\n(A copy of {', '.join(unloadable)} is not listed: it shares both its name and its path "
                        "with a different skill in the same skills directory tier (e.g. another external_dirs entry), "
                        "so skill_view cannot load it — rename one.)")
    _basic_tools = "terminal" if available_tools is not None and "web_search" not in available_tools else "web_search or terminal"
    index_lines = []
    for category in sorted(skills_by_category):
        entries = skills_by_category[category]
        if category in demoted:
            index_lines.append(f"  {category} [names only]: {', '.join(sorted({n for n, _ in entries}))}")
            continue
        rows: dict[str, str] = {}
        for name, desc in sorted(entries, key=lambda x: x[0]):  # stable: first entry per name wins
            rows.setdefault(name, _ROW_BREAK_RE.sub(" ", desc))
        indent = "  " if len(rows) == 1 else "    "
        if len(rows) > 1:
            index_lines.append(f"  {category}:")
        index_lines.extend(f"{indent}- {name}: {desc}" if desc else f"{indent}- {name}" for name, desc in rows.items())
    from agent.oneshot_footprint import ONESHOT_SKILLS_LOAD_GUIDANCE, is_single_query_session
    if is_single_query_session():
        return (
            ONESHOT_SKILLS_LOAD_GUIDANCE
            + "\n<available_skills>\n" + "\n".join(index_lines) + "\n</available_skills>"
            + hidden_note
        )
    return (
        "## Skills\n"
        "Before replying, scan the skills below. If a skill matches or is even partially relevant to your "
        "task, you MUST load it with skill_view(name) and follow its instructions. Err on the side of "
        "loading — it is always better to have context you don't need than to miss critical steps, pitfalls, "
        "or established workflows. Skills contain specialized knowledge — API endpoints, tool-specific "
        "commands, and proven workflows that outperform general-purpose approaches. Load the skill "
        f"even if you think you could handle the task with basic tools like {_basic_tools}. "
        "Skills also encode the user's preferred approach, conventions, and quality standards for tasks like "
        "code review, planning, and testing — load them even for tasks you already know how to do, because "
        "the skill defines how it should be done here.\n"
        "If a skill has issues, fix it with skill_manage(action='patch').\n"
        "After difficult/iterative tasks, offer to save as a skill. If a skill you loaded was missing steps, "
        "had wrong commands, or needed pitfalls you discovered, update it before finishing.\n"
        "\n"
        "<available_skills>\n"
        + "\n".join(index_lines) + "\n"
        "</available_skills>\n\n"
        "Only proceed without loading a skill if genuinely none are relevant to the task."
        + hidden_note
    )
