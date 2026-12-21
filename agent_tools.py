"""Tool schemas and dispatch for the VETHI AI agent loop.

The planner in brain.run_agent() sees these JSON schemas, calls one or more per
turn, and gets a short text observation back. Anything that mutates the user's
account, money, files or outbound messages is gated by needs_confirmation().
"""

from __future__ import annotations

import json
from typing import Any

import config

# Tools that only read the environment; the loop reports them as SCANNING.
OBSERVATION_TOOLS: frozenset[str] = frozenset(
    {
        "inspect_screen",
        "verify_screen",
        "find_files",
        "read_document",
        "summarize_document",
        "analyze_clipboard",
        "check_gmail",
        "recall",
        "list_windows",
    }
)

CONFIRMATION_PROMPTS: dict[str, str] = {
    "delete_file": "I am about to delete '{path}'. Say yes to confirm.",
    "send_whatsapp": "I am about to send a WhatsApp message to '{contact}'. Say yes to confirm.",
    "add_calendar_event": "I am about to add '{title}' to your Google Calendar. Say yes to confirm.",
}

# system_control actions that disrupt the session or the machine.
DESTRUCTIVE_SYSTEM_ACTIONS: frozenset[str] = frozenset(
    {"shutdown", "restart", "reboot", "sleep", "hibernate", "lock", "lock_pc", "sign_out", "logoff", "power_off"}
)


def _schema(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


_STR = {"type": "string"}
_INT = {"type": "integer"}
_BOOL = {"type": "boolean"}

TOOL_SPECS: list[dict[str, Any]] = [
    _schema("open_app", "Launch an installed Windows application by name.", {"app": _STR}, ["app"]),
    _schema("open_url", "Open a website or a known shortcut name (gmail, youtube, drive...).", {"site": _STR}, ["site"]),
    _schema("web_search", "Open a web search for a query.", {"query": _STR, "engine": _STR}, ["query"]),
    _schema("youtube_search", "Search YouTube, optionally auto-playing the first result.", {"query": _STR, "play": _BOOL}, ["query"]),
    _schema("focus_window", "Bring an already-open window whose title contains the text to the front.", {"title": _STR}, ["title"]),
    _schema("maximize_window", "Maximize the active window, or the window matching the title.", {"title": _STR}),
    _schema("list_windows", "List the titles of currently open windows.", {}),
    _schema("press_keys", "Send a key combination such as 'ctrl+s' to the active allowlisted window.", {"keys": _STR}, ["keys"]),
    _schema("type_text", "Type text into the active allowlisted window (clipboard paste).", {"text": _STR, "press_enter": _BOOL}, ["text"]),
    _schema(
        "system_control",
        "Run a system action: volume_up, volume_down, mute, unmute, brightness_up, brightness_down, "
        "play_pause, next, prev, minimize, maximize, close_window, snap_left, snap_right, show_desktop, "
        "screenshot, lock_pc, status, open_settings, open_folder, calculate, copy_timestamp, read_clipboard.",
        {"action": _STR, "value": _STR},
        ["action"],
    ),
    _schema("find_files", "Search the user's Desktop/Documents/Downloads for files by name fragment.", {"query": _STR, "max_results": _INT}, ["query"]),
    _schema("open_file", "Open a file from the safe search folders.", {"name": _STR}, ["name"]),
    _schema("delete_file", "Delete a single file inside the safe search folders. Requires confirmation.", {"path": _STR}, ["path"]),
    _schema("read_document", "Read text from a .txt/.md/.pdf/.docx file.", {"path": _STR}, ["path"]),
    _schema("summarize_document", "Summarize a local document with Gemini.", {"path": _STR, "instruction": _STR}, ["path"]),
    _schema("analyze_clipboard", "Summarize the current clipboard text.", {"instruction": _STR}),
    _schema(
        "inspect_screen",
        "Single-shot quick look at the screen: returns a short description or the answer to a question.",
        {"question": _STR},
    ),
    _schema(
        "verify_screen",
        "Multi-step visual verification: check whether the expected result is actually visible on screen "
        "after an action. Use after opening, typing, saving or submitting something.",
        {"expectation": _STR},
        ["expectation"],
    ),
    _schema("check_gmail", "Summarize unread Gmail messages.", {"max_results": _INT}),
    _schema(
        "draft_gmail",
        "Create a Gmail draft (never sends) for a recipient email address.",
        {"to": _STR, "subject": _STR, "body": _STR},
        ["to", "body"],
    ),
    _schema("add_calendar_event", "Create a Google Calendar event from natural language date text.", {"title": _STR, "when": _STR}, ["title", "when"]),
    _schema(
        "send_whatsapp",
        "Prepare a WhatsApp message. Set send_now=true to send it after the user confirms.",
        {"contact": _STR, "message": _STR, "send_now": _BOOL},
        ["contact", "message"],
    ),
    _schema("ask_ai_app", "Open another AI app (claude, chatgpt, gemini, copilot) with a prompt on the clipboard.", {"app": _STR, "prompt": _STR}, ["app"]),
    _schema("save_note", "Save a short local note.", {"text": _STR}, ["text"]),
    _schema("start_timer", "Start a spoken timer, e.g. '5 minutes'.", {"duration": _STR, "label": _STR}, ["duration"]),
    _schema("remember", "Persist a fact locally under a key.", {"key": _STR, "value": _STR}, ["key", "value"]),
    _schema("recall", "Look up a saved fact or contact by key or name.", {"query": _STR}, ["query"]),
    _schema(
        "save_learned_rule",
        "Remember a durable preference, correction, default path or nickname the user taught you.",
        {"topic": _STR, "rule": _STR, "rule_type": _STR},
        ["topic", "rule"],
    ),
    _schema(
        "save_custom_routine",
        "Teach a phrase that runs a saved instruction, e.g. trigger 'morning setup' -> 'open Chrome and Excel'.",
        {"trigger": _STR, "instruction": _STR},
        ["trigger", "instruction"],
    ),
    _schema(
        "list_learned_knowledge",
        "Read back the learned rules, custom routines and recent corrections. kind is all, rules, routines or corrections.",
        {"kind": _STR},
    ),
    _schema(
        "save_speech_correction",
        "Teach a speech-to-text correction, e.g. misheard 'replay mode' really means 'reply mode'.",
        {"misheard": _STR, "intended": _STR},
        ["misheard", "intended"],
    ),
    _schema(
        "delete_learned_rule",
        "Forget a learned rule or custom routine by its topic or trigger phrase.",
        {"name": _STR, "kind": _STR},
        ["name"],
    ),
    _schema(
        "compile_deliverable",
        "Compile verified data into a clean .xlsx workbook or .docx document and leave it open in the "
        "foreground. Provide columns + rows for tables, and sections for documents.",
        {
            "kind": _STR,
            "filename": _STR,
            "title": _STR,
            "columns": {"type": "array", "items": _STR},
            "rows": {"type": "array", "items": {"type": "array", "items": _STR}},
            "sections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"heading": _STR, "body": _STR},
                    "required": ["heading", "body"],
                    "additionalProperties": False,
                },
            },
        },
        ["kind"],
    ),
    _schema(
        "index_knowledge_folder",
        "Index a folder of the user's own documents (txt, md, csv, pdf, docx, xlsx) into the local search index.",
        {"folder": _STR},
        ["folder"],
    ),
    _schema(
        "search_knowledge",
        "Search the user's indexed files and return short snippets with source filenames.",
        {"query": _STR, "limit": _INT},
        ["query"],
    ),
    _schema("list_indexed_sources", "List the files currently in the local knowledge index.", {}),
    _schema(
        "remove_indexed_source",
        "Remove one file from the local knowledge index by name or full path.",
        {"name": _STR},
        ["name"],
    ),
    _schema("finish", "Finish the task and return ONE short spoken sentence describing the result.", {"summary": _STR}, ["summary"]),
]

TOOL_NAMES: frozenset[str] = frozenset(spec["function"]["name"] for spec in TOOL_SPECS)


def _actions():
    """Import actions lazily: actions imports brain, so a top-level import would cycle."""
    import actions

    return actions


def needs_confirmation(name: str, args: dict[str, Any]) -> str | None:
    """Return the question to ask the user, or None when the tool is safe to run."""
    if name == "system_control":
        action = str(args.get("action", "")).strip().lower()
        if action in DESTRUCTIVE_SYSTEM_ACTIONS:
            return f"I am about to run '{action}' on your PC. Say yes to confirm."
        return None
    if name not in CONFIRMATION_PROMPTS:
        return None
    if name == "send_whatsapp" and not bool(args.get("send_now")):
        return None
    template = CONFIRMATION_PROMPTS[name]
    try:
        return template.format(**args)
    except (KeyError, IndexError):
        return "This action needs your confirmation. Say yes to confirm."


def _describe_learned(memory_store: Any, kind: str) -> str:
    """Short human-readable dump of the personal training layer."""
    which = str(kind or "all").strip().lower()
    lines: list[str] = []
    if which in {"all", "rules"}:
        rules = memory_store.list_learned_rules()
        if rules:
            lines.append("Rules:")
            lines.extend(f"- {r['trigger_or_topic']}: {r['rule_text']}" for r in rules[:10])
    if which in {"all", "routines"}:
        routines = memory_store.list_custom_routines()
        if routines:
            lines.append("Routines:")
            lines.extend(f"- {r['trigger_phrase']}: {r['instruction_or_steps']}" for r in routines[:10])
    if which in {"all", "corrections"}:
        corrections = memory_store.recent_corrections(5)
        if corrections:
            lines.append("Corrections:")
            lines.extend(
                f"- '{c['wrong_action_or_text']}' -> '{c['user_correction']}'" for c in corrections
            )
    return "\n".join(lines) if lines else "Nothing learned yet."


def is_observation_tool(name: str) -> bool:
    return name in OBSERVATION_TOOLS


def _as_int(value: Any, default: int) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


def dispatch(name: str, args: dict[str, Any], memory_store: Any = None) -> str:
    """Execute one tool call and return a short observation string."""
    if name not in TOOL_NAMES:
        return f"ERROR: unknown tool '{name}'."
    args = args or {}
    activity = _actions().activity
    activity.mark_automation()

    try:
        import brain
        import google_workspace
        import tools
        actions = _actions()

        if name == "open_app":
            return actions.open_app(str(args.get("app", "")))
        if name == "open_url":
            return actions.open_url(str(args.get("site", "")))
        if name == "web_search":
            return actions.web_search(str(args.get("query", "")), engine=str(args.get("engine") or "google"))
        if name == "youtube_search":
            return actions.youtube_search(str(args.get("query", "")), play=bool(args.get("play")))
        if name == "focus_window":
            return actions.focus_window(str(args.get("title", "")))
        if name == "maximize_window":
            return actions.maximize_window(str(args.get("title") or ""))
        if name == "list_windows":
            return actions.describe_environment(include_screen=False)
        if name == "press_keys":
            return actions.press_keys_in_active_app(str(args.get("keys", "")))
        if name == "type_text":
            return actions.type_text_in_active_app(str(args.get("text", "")), press_enter=bool(args.get("press_enter")))
        if name == "system_control":
            return actions.system_control(str(args.get("action", "")), str(args.get("value") or ""))
        if name == "find_files":
            found = actions.safe_search_files(str(args.get("query", "")), max_results=_as_int(args.get("max_results"), 5))
            return "\n".join(str(path) for path in found) if found else "No matching files found."
        if name == "open_file":
            return actions.system_control("open_file", str(args.get("name", "")))
        if name == "delete_file":
            return actions.delete_file_safe(str(args.get("path", "")))
        if name == "read_document":
            text = brain.read_document_text(str(args.get("path", "")))
            return text[:4000] if text else "That document is empty."
        if name == "summarize_document":
            return brain.summarize_document(str(args.get("path", "")), str(args.get("instruction") or "Summarize the key points briefly."))
        if name == "analyze_clipboard":
            return brain.analyze_clipboard(str(args.get("instruction") or "Summarize this concisely."))
        if name == "inspect_screen":
            return brain.analyze_screen(str(args.get("question") or "Briefly describe what is on my screen."))
        if name == "verify_screen":
            return brain.verify_screen(str(args.get("expectation", "")))
        if name == "check_gmail":
            return google_workspace.check_gmail(max_results=_as_int(args.get("max_results"), 5))
        if name == "draft_gmail":
            subject = str(args.get("subject") or "").strip()
            body = str(args.get("body") or "").strip()
            payload = f"{subject}|{body}" if subject else body
            return actions.draft_gmail(str(args.get("to", "")), payload)
        if name == "add_calendar_event":
            return google_workspace.add_calendar_event(str(args.get("title", "")), str(args.get("when", "")))
        if name == "send_whatsapp":
            return actions.whatsapp_action(
                str(args.get("contact", "")),
                str(args.get("message", "")),
                memory_store=memory_store,
                send_now=bool(args.get("send_now")),
                confirmed=bool(args.get("send_now")),
            )
        if name == "ask_ai_app":
            return actions.ask_ai_app(str(args.get("app", "claude")), str(args.get("prompt") or ""))
        if name == "save_learned_rule":
            if memory_store is None:
                return "ERROR: memory store unavailable."
            rule = str(args.get("rule", "")).strip()
            topic = str(args.get("topic", "")).strip() or rule[:40]
            if not rule:
                return "ERROR: save_learned_rule needs a rule."
            memory_store.save_learned_rule(topic, rule, str(args.get("rule_type", "preference")))
            return f"Learned: {topic} -> {rule}"
        if name == "save_custom_routine":
            if memory_store is None:
                return "ERROR: memory store unavailable."
            trigger = str(args.get("trigger", "")).strip()
            instruction = str(args.get("instruction", "")).strip()
            if not trigger or not instruction:
                return "ERROR: save_custom_routine needs a trigger and an instruction."
            memory_store.save_custom_routine(trigger, instruction)
            return f"Routine saved: when the user says '{trigger}', run '{instruction}'."
        if name == "list_learned_knowledge":
            if memory_store is None:
                return "ERROR: memory store unavailable."
            return _describe_learned(memory_store, str(args.get("kind", "all")))
        if name == "index_knowledge_folder":
            folder = str(args.get("folder", "")).strip()
            if not folder:
                return "ERROR: index_knowledge_folder needs a folder."
            try:
                import knowledge_base

                stats = knowledge_base.default_kb().index_folder(folder)
            except Exception as exc:
                return f"ERROR: could not index that folder ({exc})."
            return (
                f"Indexed {stats['indexed']} files ({stats['chunks']} chunks); "
                f"{stats['skipped']} unchanged, {stats['pruned']} removed, {stats['rejected']} skipped as private."
            )
        if name == "search_knowledge":
            query = str(args.get("query", "")).strip()
            if not query:
                return "ERROR: search_knowledge needs a query."
            try:
                import knowledge_base

                hits = knowledge_base.default_kb().search(query, int(args.get("limit") or 5))
            except Exception as exc:
                return f"ERROR: knowledge search failed ({exc})."
            if not hits:
                return "Nothing in the indexed files matches that."
            return "\n".join(f"- {hit['label']}: {hit['snippet']}" for hit in hits)
        if name == "list_indexed_sources":
            try:
                import knowledge_base

                sources = knowledge_base.default_kb().list_sources()
            except Exception as exc:
                return f"ERROR: could not read the index ({exc})."
            if not sources:
                return "The knowledge index is empty."
            return "\n".join(f"- {item['source']} ({item['chunk_count']} chunks)" for item in sources)
        if name == "remove_indexed_source":
            target = str(args.get("name", "")).strip()
            if not target:
                return "ERROR: remove_indexed_source needs a name."
            try:
                import knowledge_base

                removed = knowledge_base.default_kb().remove_source(target)
            except Exception as exc:
                return f"ERROR: could not update the index ({exc})."
            return f"Removed {target} from the index." if removed else f"{target} was not indexed."
        if name == "save_speech_correction":
            heard = str(args.get("misheard", "")).strip()
            meant = str(args.get("intended", "")).strip()
            if not heard or not meant:
                return "ERROR: save_speech_correction needs the misheard and the intended text."
            try:
                config.save_speech_correction(heard, meant)
            except Exception as exc:
                return f"ERROR: could not save the correction ({exc})."
            return f"Speech correction saved: '{heard}' now means '{meant}'."
        if name == "delete_learned_rule":
            if memory_store is None:
                return "ERROR: memory store unavailable."
            target = str(args.get("name", "")).strip()
            if not target:
                return "ERROR: delete_learned_rule needs a name."
            removed_rule = memory_store.delete_learned_rule(target)
            removed_routine = memory_store.delete_custom_routine(target)
            if not (removed_rule or removed_routine):
                return f"I could not find a learned rule or routine called '{target}'."
            return f"Forgot '{target}'."
        if name == "save_note":
            return tools.save_note(str(args.get("text", "")), memory_store=memory_store)
        if name == "start_timer":
            return tools.start_timer(str(args.get("duration", "")), label=str(args.get("label") or "Timer"))
        if name == "remember":
            if memory_store is None:
                return "ERROR: memory store unavailable."
            memory_store.save_fact(str(args.get("key", "")), str(args.get("value", "")))
            return f"Saved '{args.get('key', '')}'."
        if name == "recall":
            query = str(args.get("query", ""))
            if memory_store is None:
                return "ERROR: memory store unavailable."
            fact = memory_store.get_fact(query)
            if fact is not None:
                return f"{query} is {fact}"
            contact = memory_store.find_contact(query)
            if contact:
                return f"Contact {contact['name']} (phone: {contact['phone'] or 'not set'}, app: {contact['app']})"
            return f"Nothing saved for '{query}'."
        if name == "compile_deliverable":
            return actions.compile_deliverable(
                str(args.get("kind", "")),
                filename=str(args.get("filename") or ""),
                title=str(args.get("title") or ""),
                columns=args.get("columns") or None,
                rows=args.get("rows") or None,
                sections=args.get("sections") or None,
            )
        return f"ERROR: tool '{name}' is registered but has no handler."
    except PermissionError as exc:
        return f"BLOCKED: {exc}"
    except Exception as exc:  # the planner should see the failure and adapt
        return f"ERROR: {name} failed: {exc}"


def observe_environment(include_screen: bool = True) -> str:
    """Cheap local observation used for OBSERVE and for VERIFY after each action."""
    try:
        return _actions().describe_environment(include_screen=include_screen)
    except Exception as exc:
        return f"[OBSERVE] environment unavailable ({exc})"


def format_tool_result(name: str, result: str) -> str:
    """Tool output plus a fresh local observation so the model can verify progress."""
    observation = observe_environment(include_screen=False)
    return f"{result}\n{observation}" if observation else str(result)


def tool_schema_json() -> str:
    """Compact schema dump, handy for logs and tests."""
    return json.dumps(TOOL_SPECS, separators=(",", ":"))
