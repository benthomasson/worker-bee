"""Code-editing loop: propose and apply fixes via multi-turn tool use."""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from worker_bee.dispatcher import dispatch_chat
from worker_bee.tools import (
    TOOLS,
    BELIEF_TOOLS,
    CHAT_TOOLS,
    DEFAULT_NOTES_PATH,
    NoteStore,
    ToolResult,
    execute_tool,
    get_notes_store,
    set_belief_db,
    set_notes_file,
    set_read_only_paths,
    set_sandbox_read_paths,
    set_workspace_root,
    validate_tool_input,
)
from worker_bee.llm import TextBlock, ToolUseBlock, format_cost_summary
from worker_bee.log_retention import cleanup_logs
from worker_bee.diagnostics import get_logger

logger = get_logger(__name__)

# 0 means "no turn cap": the loop runs until the model finishes, the context
# guard trips, or the operator interrupts. Callers that need a hard bound pass
# an explicit --max-turns.
MAX_TURNS = 0

EDITOR_SYSTEM_PREFIX = """\
You are a code editor working on a software project. You have tools to read,
edit, and write files, search the codebase, and run commands.

You have LIMITED CONTEXT. Earlier messages will be evicted as the conversation
grows. To preserve your work:

- At the start of a session, call list_notes to see anything a previous
  session recorded — do not redo work that has already been noted down.
- After reading each file, immediately use write_note to record what you
  learned. Give each note a descriptive kebab-case name (e.g.
  'findings-from-tools-py', 'plan-for-refactoring'). Do NOT read another
  file until you have noted your findings.
- Use list_memory and retrieve_memory to recall earlier findings that may
  have scrolled out of context within this session.
- Notes are PERSISTENT: they are saved to a shared project-level notes
  file (usually .worker-bee/notes.jsonl) and reloaded at the start of the
  next session. Each note has a stable name — use it with update_note and
  delete_note to manage notes across sessions.
- For durable conclusions, discoveries, or claims you can support, graduate
  them out of notes and into the belief database with add_belief. Notes are
  scratch; beliefs are knowledge.

Work through your task step by step:
1. Check existing notes with list_notes. Read the relevant files. Note findings after each read.
2. Plan your changes. Use write_note to record your plan.
3. Make the edits using edit_file (preferred) or write_file.
4. Run tests or build commands to verify your changes work.
5. When done, summarize what you changed and why. If there are lasting
   conclusions, graduate them into add_belief.

Be precise with edits. Always read a file before editing it. Prefer small,
targeted changes over rewriting entire files.

When searching beliefs, use format="names-only" for broad orientation.
Use show_belief for full text on specific beliefs you need to reason about.

## Task

"""

PROMPT_SYSTEM_PREFIX = """\
You are a worker bee — a focused assistant with tools to read, edit, and
write files, search the codebase, run commands, and query a belief database.

You have LIMITED CONTEXT. Earlier messages will be evicted as the conversation
grows. To preserve your work:

- At the start of a session, call list_notes to see anything a previous
  session recorded — do not redo work that has already been noted down.
- After reading each file, immediately use write_note to record what you
  learned. Give each note a descriptive kebab-case name (e.g.
  'findings-from-tools-py', 'plan-for-refactoring'). Do NOT read another
  file until you have noted your findings.
- Use add_belief to record conclusions, discoveries, or claims you can
  support. Each belief should be a single atomic claim.
- Use list_memory and retrieve_memory to recall earlier findings that may
  have scrolled out of context within this session.
- Notes are PERSISTENT: they are saved to a shared project-level notes
  file (usually .worker-bee/notes.jsonl) and reloaded at the start of the
  next session. Each note has a stable name — use it with update_note and
  delete_note to manage notes across sessions.
- For durable conclusions, graduate them out of notes and into the belief
  database with add_belief. Notes are scratch; beliefs are knowledge.

Work through your task step by step. Start by using write_note to record
your plan.

When you are done, write a summary entry using write_file. The entry path
is: {entry_path}

The entry should contain:
- A short title as a markdown heading
- What the task was
- What you did (files read, edited, commands run)
- What you found or changed
- Beliefs you added
- Any open questions or follow-up work needed

When searching beliefs, use format="names-only" for broad orientation.
Use show_belief for full text on specific beliefs you need to reason about.

## Task

"""


@dataclass
class EditStep:
    turn: int
    role: str  # "assistant" or "tool"
    tool_name: str | None = None
    tool_input: dict | None = None
    tool_result: str | None = None
    text: str | None = None


@dataclass
class EditSession:
    task: str
    model: str
    steps: list[EditStep] = field(default_factory=list)
    turns_used: int = 0
    completed: bool = False
    turn_durations: list[float] = field(default_factory=list)
    duration_seconds: float = 0.0
    log_path: str | None = None


LOG_DIR = Path(".worker-bee/logs")
# Version for the schema of each session-log record.  Keep this explicit so
# readers can handle future record-shape changes without inferring from events.
LOG_SCHEMA_VERSION = 1


class SessionMemory:
    """Stores tool call history and notes for the memory tools.

    Notes are kept both in-memory (for quick list_memory retrieval) and, if
    a NoteStore is supplied, in a persistent project-level notes file. The
    NoteStore is the source of truth for persistent notes; this object just
    mirrors them for fast in-process access.
    """

    def __init__(self, notes_store: NoteStore | None = None):
        self._tool_calls: list[dict] = []
        # Mirror the persistent notes in-memory so list_memory can show them
        # without re-reading the file each call.
        self._notes: list[dict] = (
            [{"name": e.get("name", ""), "note": e["note"]} for e in notes_store.list()]
            if notes_store is not None and notes_store.enabled
            else []
        )
        self.notes_store = notes_store

    def refresh_notes(self) -> None:
        """Refresh the in-memory note mirror from the persistent store."""
        if self.notes_store is not None and self.notes_store.enabled:
            self._notes = [
                {"name": e.get("name", ""), "note": e["note"]}
                for e in self.notes_store.list()
            ]

    def record_tool_call(self, turn: int, name: str, tool_input: dict, result: str) -> int:
        entry_id = len(self._tool_calls)
        summary = self._summarize_call(name, tool_input)
        self._tool_calls.append({
            "id": entry_id,
            "turn": turn,
            "name": name,
            "input": tool_input,
            "summary": summary,
            "result": result,
        })
        return entry_id

    def list_calls(self) -> str:
        if not self._tool_calls and not self._notes:
            return "No tool calls or notes recorded yet."
        lines = []
        for tc in self._tool_calls:
            lines.append(f"#{tc['id']} (turn {tc['turn']}): {tc['name']} — {tc['summary']}")
        if self._notes:
            lines.append("")
            lines.append(f"Notes ({len(self._notes)} total):")
            for entry in self._notes:
                name = entry.get("name", "?")
                lines.append(f"  [{name}] {entry['note']}")
            if self.notes_store is not None and self.notes_store.enabled:
                lines.append(f"  (persistent store: {self.notes_store.path})")
        return "\n".join(lines)

    def retrieve(self, call_id: int) -> str:
        if call_id < 0 or call_id >= len(self._tool_calls):
            return f"No tool call with id {call_id}. Use list_memory to see available IDs."
        tc = self._tool_calls[call_id]
        result = tc["result"]
        if len(result) > 4000:
            result = result[:4000] + f"\n\n... ({len(result) - 4000} chars truncated)"
        return f"#{tc['id']} {tc['name']}(turn {tc['turn']})\n\n{result}"

    def add_note(self, note: str, name: str | None = None) -> str:
        """Add a note. Routes through the persistent store if configured."""
        if self.notes_store is not None and self.notes_store.enabled:
            try:
                result_name = self.notes_store.add(note, name=name)
            except Exception as e:
                self._notes.append({"name": name or "?", "note": note})
                return ToolResult(
                    f"Note saved in-memory only (persistence error: {e}). "
                    f"({len(self._notes)} total)",
                    ok=False,
                )
            self.refresh_notes()
            total = len(self._notes)
            return f"Note '{result_name}' saved. ({total} total) [persisted to {self.notes_store.path}]"
        self._notes.append({"name": name or "?", "note": note})
        return f"Note saved. ({len(self._notes)} total)"

    @staticmethod
    def _summarize_call(name: str, tool_input: dict) -> str:
        if name == "read_file":
            return tool_input.get("path", "?")
        if name == "write_file":
            return tool_input.get("path", "?")
        if name == "edit_file":
            return tool_input.get("path", "?")
        if name == "grep":
            return f"pattern={tool_input.get('pattern', '?')}"
        if name == "glob":
            return f"pattern={tool_input.get('pattern', '?')}"
        if name == "run_command":
            cmd = tool_input.get("command", "?")
            return cmd[:80]
        return str(tool_input)[:80]


def _slugify(text: str) -> str:
    """Convert text to a kebab-case slug suitable for filenames."""
    import re
    slug = text.lower().strip()
    slug = re.sub(r'[^a-z0-9\s-]', '', slug)
    slug = re.sub(r'[\s_]+', '-', slug)
    slug = re.sub(r'-+', '-', slug).strip('-')
    return slug or "task"


def _estimate_tokens(text) -> int:
    """Rough token estimate: serialize to string and divide by 4."""
    if isinstance(text, str):
        return len(text) // 4
    return len(json.dumps(text, default=str)) // 4


def run_edit_loop(
    task: str,
    *,
    model: str = "ollama:qwen3.8:27b",
    max_turns: int = MAX_TURNS,
    dry_run: bool = False,
    verbose: bool = False,
    confirm: bool = False,
    log_dir: str | Path | None = None,
    num_ctx: int | None = None,
    db_path: str | None = None,
    brain_path: str | None = None,
    system_prefix: str | None = None,
    entry_dir: str | Path | None = None,
    truncate_chars: int | None = None,
    ctx_limit_pct: float = 0.80,
    chat_mode: bool = False,
    allow_questions: bool = True,
    workspace_root: str | Path | None = None,
    read_only_paths: str | Path | list[str | Path] | None = None,
    sandbox_read_paths: str | Path | list[str | Path] | None = None,
    custom_tools: list[dict] | None = None,
) -> EditSession:
    """Run a multi-turn code-editing conversation with tool use.

    The task is placed in the system message so Ollama preserves it
    when evicting old messages from the context window.

    ``max_turns`` caps the number of turns; ``0`` (the default) leaves the
    loop uncapped so long multi-file refactorings are not cut short. When
    ``num_ctx`` is supplied the context guard bounds the session as well;
    without ``num_ctx`` there is no guard, so an uncapped session runs until
    the model stops calling tools or the session is interrupted.

    ``read_only_paths`` grants read-only access to directories outside the
    workspace: read_file, grep, and glob may read beneath them, but
    write_file, edit_file, and run_command stay confined to the workspace.

    A negative ``max_turns`` is rejected: only ``0`` carries the
    "no cap" meaning, so a negative value must not silently run zero turns.
    """
    if max_turns < 0:
        raise ValueError(
            f"max_turns must be >= 0 (0 means unlimited), got {max_turns}"
        )
    session = EditSession(task=task, model=model)
    session_started = time.monotonic()
    set_workspace_root(workspace_root)
    set_read_only_paths(read_only_paths)
    set_sandbox_read_paths(sandbox_read_paths)
    set_notes_file(DEFAULT_NOTES_PATH)
    notes_store = get_notes_store()
    memory = SessionMemory(notes_store=notes_store)
    prefix = system_prefix if system_prefix is not None else EDITOR_SYSTEM_PREFIX
    if entry_dir:
        now = datetime.now(timezone.utc)
        slug = _slugify(task[:60])
        entry_path = Path(entry_dir) / now.strftime("%Y/%m/%d") / f"{slug}.md"
        entry_path.parent.mkdir(parents=True, exist_ok=True)
        prefix = prefix.format(entry_path=entry_path)
    else:
        # Strip the summary-entry paragraph (it contains a {entry_path}
        # placeholder that has no value to substitute). Use a regex so the
        # strip keeps working even if the paragraph's wording changes.
        prefix = re.sub(
            r"\nWhen you are done, write a summary entry using write_file.*?(?=\n## Task)",
            "",
            prefix,
            flags=re.S,
        )
    system = prefix + task
    messages: list[dict] = [{"role": "user", "content": "Begin."}]

    tools = custom_tools[:] if custom_tools is not None else TOOLS[:]
    if chat_mode and allow_questions:
        tools.extend(CHAT_TOOLS)
    from .mcp_beliefs import get_mcp_store
    if db_path or brain_path:
        set_belief_db(db_path, brain_path=brain_path)
        tools.extend(BELIEF_TOOLS)
    elif get_mcp_store():
        tools.extend(BELIEF_TOOLS)

    # Validate model-supplied tool input against the exact schema that was
    # advertised to the provider for this session before dispatching it, so a
    # malformed call cannot reach a tool implementation (or, in the
    # custom_tools case, skip validation entirely).  This gate covers the calls
    # dispatched through execute_tool; the session-memory helpers (list_memory,
    # retrieve_memory, write_note) and ask_user_question are handled inline in
    # the tool loop below and never reach it.
    advertised_schemas = {
        tool["name"]: tool.get("input_schema") for tool in tools
    }

    def call_tool(name: str, tool_input: object) -> ToolResult:
        schema = advertised_schemas.get(name)
        if schema is None:
            return execute_tool(name, tool_input)
        try:
            validation_error = validate_tool_input(name, tool_input, schema)
        except Exception:
            # A malformed advertised schema must not abort the session; fall
            # back to execute_tool's own registry-schema validation.
            logger.exception("schema validation failed: %s", name)
            return execute_tool(name, tool_input)
        if validation_error:
            logger.warning("tool input rejected: %s: %s", name, validation_error)
            return ToolResult(
                f"Invalid input for tool '{name}': {validation_error}", ok=False
            )
        # Pass the advertised schema on so it is the single schema applied: the
        # registry schema stays authoritative only for calls that arrive
        # without an advertised schema.
        return execute_tool(name, tool_input, schema)

    ctx_limit = num_ctx or 0
    ctx_warn_threshold = int(ctx_limit * ctx_limit_pct) if ctx_limit and ctx_limit_pct else 0

    log = _init_log(log_dir or LOG_DIR, task, model, dry_run)
    session.log_path = str(log["path"])
    logger.info(
        "edit session start: model=%s max_turns=%s log=%s",
        model, max_turns, session.log_path,
    )
    logger.debug("edit session task: %s", task)
    print(f"Log: {session.log_path}", file=sys.stderr)
    if read_only_paths:
        listed = read_only_paths if isinstance(read_only_paths, (list, tuple)) else [read_only_paths]
        for root in listed:
            print(f"Read-only: {Path(root).expanduser().resolve()}", file=sys.stderr)

    system_tokens = _estimate_tokens(system)
    messages_tokens = _estimate_tokens(messages)

    print(f"Task: {task}", file=sys.stderr)
    print(f"Model: {model}", file=sys.stderr)
    print(f"Max turns: {max_turns or 'unlimited'}", file=sys.stderr)
    if ctx_limit:
        print(f"Context window: {ctx_limit} tokens", file=sys.stderr)
    if verbose:
        print(f"System prompt: ~{system_tokens} tokens", file=sys.stderr)
        print(f"Messages: ~{messages_tokens} tokens", file=sys.stderr)
        print(f"Total: ~{system_tokens + messages_tokens} tokens", file=sys.stderr)
    print(f"{'='*60}", file=sys.stderr)

    turn = 0
    while True:
        turn += 1
        if max_turns and turn > max_turns:
            break
        session.turns_used = turn
        turn_started = time.monotonic()
        turn_label = f"{turn}/{max_turns}" if max_turns else str(turn)
        print(f"\n--- Turn {turn_label} ---", file=sys.stderr)

        messages_tokens = _estimate_tokens(messages)
        total_est = system_tokens + messages_tokens
        if verbose:
            print(f"  Tokens — system: ~{system_tokens}  messages: ~{messages_tokens}  total: ~{total_est}", file=sys.stderr)

        if ctx_limit:
            if ctx_warn_threshold and total_est > ctx_warn_threshold:
                print(f"  Context {total_est}/{ctx_limit} tokens — stopping to avoid overflow.", file=sys.stderr)
                _log_event(log, "context_limit", turn=turn, estimated_tokens=total_est, limit=ctx_limit)
                _print_turn_duration(turn_started, session)
                break
            elif not verbose:
                print(f"  Context: ~{total_est} tokens ({total_est * 100 // ctx_limit}%)", file=sys.stderr)

        try:
            response = dispatch_chat(
                messages,
                system=system,
                model=model,
                tools=tools,
                num_ctx=num_ctx,
            )
        except KeyboardInterrupt:
            print(f"\n  Interrupted.", file=sys.stderr)
            _log_event(log, "interrupted", turn=turn)
            _print_turn_duration(turn_started, session)
            break
        except RuntimeError as e:
            err = str(e)
            logger.error("edit session turn %d failed: %s", turn, err)
            print(f"\n  Error: {err}", file=sys.stderr)
            _log_event(log, "error", turn=turn, error=err)
            if "no user query" in err.lower() or "context" in err.lower():
                print("  Context window likely exhausted.", file=sys.stderr)
            _print_turn_duration(turn_started, session)
            break

        assistant_content = []
        for block in response.content:
            if isinstance(block, TextBlock) and block.text.strip():
                display = block.text[:truncate_chars] if truncate_chars else block.text
                print(f"  {display}", file=sys.stderr)
                if verbose:
                    print(f"\n## Assistant (turn {turn})\n{block.text}")
                _log_event(log, "text", turn=turn, text=block.text)
                session.steps.append(EditStep(
                    turn=turn, role="assistant", text=block.text,
                ))
                assistant_content.append({
                    "type": "text", "text": block.text,
                })
            elif isinstance(block, ToolUseBlock):
                _print_tool_call(block)
                if verbose:
                    _print_tool_call_verbose(block, turn)
                _log_event(log, "tool_call", turn=turn,
                           tool=block.name, input=block.input)
                session.steps.append(EditStep(
                    turn=turn, role="assistant",
                    tool_name=block.name, tool_input=block.input,
                ))
                assistant_content.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })

        messages.append({"role": "assistant", "content": assistant_content})

        if response.stop_reason != "tool_use":
            print(f"\n  Model finished (stop_reason: {response.stop_reason})", file=sys.stderr)
            session.completed = True
            _print_turn_duration(turn_started, session)
            break

        tool_results = []
        abort = False
        for block in response.content:
            if not isinstance(block, ToolUseBlock):
                continue

            if block.name == "ask_user_question":
                question = block.input.get("question", "")
                print(f"\n  Bee asks: {question}", file=sys.stderr)
                try:
                    from prompt_toolkit import prompt as pt_prompt
                    answer = pt_prompt("answer> ").strip()
                except (EOFError, KeyboardInterrupt):
                    answer = "(no answer)"
                result_text = answer
            elif block.name == "list_memory":
                result_text = memory.list_calls()
            elif block.name == "retrieve_memory":
                result_text = memory.retrieve(block.input.get("id", -1))
            elif block.name == "write_note":
                result_text = memory.add_note(
                    block.input.get("note", ""),
                    name=block.input.get("name"),
                )
            elif block.name in ("list_notes", "update_note", "delete_note"):
                result_text = call_tool(block.name, block.input)
                memory.refresh_notes()
            elif dry_run:
                result_text = "(dry-run: tool not executed)"
            elif confirm:
                if not verbose:
                    _print_tool_call_verbose(block, turn)
                choice = _prompt_confirm(block.name)
                if choice == "abort":
                    result_text = "(aborted by user)"
                    abort = True
                elif choice == "skip":
                    result_text = "(skipped by user)"
                else:
                    try:
                        result_text = call_tool(block.name, block.input)
                    except KeyboardInterrupt:
                        result_text = "(interrupted by user)"
                        abort = True
            else:
                try:
                    result_text = call_tool(block.name, block.input)
                except KeyboardInterrupt:
                    result_text = "(interrupted by user)"
                    abort = True

            # Tool implementations expose a string-compatible result, while
            # retaining status separately so logs and callers need not parse
            # rendered prose.
            if not isinstance(result_text, ToolResult):
                result_text = ToolResult(result_text)
            if block.name not in ("list_memory", "retrieve_memory", "write_note",
                                  "list_notes", "update_note", "delete_note",
                                  "ask_user_question"):
                memory.record_tool_call(turn, block.name, block.input, result_text)

            if verbose:
                _print_tool_result_verbose(block.name, result_text, turn)

            _log_event(log, "tool_result", turn=turn,
                       tool=block.name, result=result_text,
                       ok=result_text.ok)
            logger.debug(
                "tool_result turn=%d tool=%s ok=%s", turn, block.name, result_text.ok
            )
            session.steps.append(EditStep(
                turn=turn, role="tool",
                tool_name=block.name, tool_result=result_text,
            ))
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result_text,
            })

        messages.append({"role": "user", "content": tool_results})

        if abort:
            print(f"\n  Session aborted by user.", file=sys.stderr)
            _print_turn_duration(turn_started, session)
            break

        _print_turn_duration(turn_started, session)

    if max_turns and not session.completed and session.turns_used >= max_turns:
        logger.warning("edit session stopped at max turns (%d)", max_turns)
        print(f"\n  Reached max turns ({max_turns})", file=sys.stderr)

    session.duration_seconds = time.monotonic() - session_started
    logger.info(
        "edit session end: turns=%d completed=%s duration=%.2fs",
        session.turns_used, session.completed, session.duration_seconds,
    )
    _finish_session(log, session)
    return session


def _print_turn_duration(turn_started: float, session: EditSession) -> None:
    duration = time.monotonic() - turn_started
    session.turn_durations.append(duration)
    print(f"  Turn duration: {duration:.2f}s", file=sys.stderr)


def _finish_session(log: dict, session: EditSession) -> None:
    from .tools import save_edited_files_manifest, get_edited_files
    manifest = save_edited_files_manifest()
    edited = get_edited_files()
    _log_event(log, "session_end",
               turns=session.turns_used, completed=session.completed,
               duration_seconds=session.duration_seconds,
               edited_files=edited)
    _print_summary(session)
    if edited:
        print(f"  Files edited ({len(edited)}):", file=sys.stderr)
        for f in edited:
            print(f"    {f}", file=sys.stderr)
        if manifest:
            print(f"  Manifest: {manifest}", file=sys.stderr)


def _print_tool_call(block: ToolUseBlock) -> None:
    """Print a compact tool call summary to stderr."""
    if block.name == "edit_file":
        path = block.input.get("path", "?")
        old = block.input.get("old_string", "")
        preview = old[:80].replace("\n", "\\n")
        print(f"  -> edit_file({path}, {preview!r}...)", file=sys.stderr)
    elif block.name == "write_file":
        print(f"  -> write_file({block.input.get('path', '?')})", file=sys.stderr)
    elif block.name == "read_file":
        print(f"  -> read_file({block.input.get('path', '?')})", file=sys.stderr)
    elif block.name == "grep":
        print(f"  -> grep({block.input.get('pattern', '?')})", file=sys.stderr)
    elif block.name == "glob":
        print(f"  -> glob({block.input.get('pattern', '?')})", file=sys.stderr)
    elif block.name == "run_command":
        print(f"  -> run_command({block.input.get('command', '?')[:100]})", file=sys.stderr)
    elif block.name == "list_memory":
        print(f"  -> list_memory()", file=sys.stderr)
    elif block.name == "retrieve_memory":
        print(f"  -> retrieve_memory(#{block.input.get('id', '?')})", file=sys.stderr)
    elif block.name == "write_note":
        note_name = block.input.get("name", "")
        note = block.input.get("note", "")
        label = f"{note_name}: " if note_name else ""
        print(f"  -> write_note({label}{note[:80]!r})", file=sys.stderr)
    elif block.name == "ask_user_question":
        print(f"  -> ask_user_question()", file=sys.stderr)
    elif block.name == "show_belief":
        print(f"  -> show_belief({block.input.get('id', '?')})", file=sys.stderr)
    elif block.name == "search_beliefs":
        print(f"  -> search_beliefs({block.input.get('query', '?')})", file=sys.stderr)
    elif block.name == "list_blockers":
        print(f"  -> list_blockers()", file=sys.stderr)
    elif block.name == "add_belief":
        print(f"  -> add_belief({block.input.get('id', '?')})", file=sys.stderr)
    elif block.name == "list_notes":
        print(f"  -> list_notes()", file=sys.stderr)
    elif block.name == "update_note":
        print(f"  -> update_note({block.input.get('name', '?')})", file=sys.stderr)
    elif block.name == "delete_note":
        print(f"  -> delete_note({block.input.get('name', '?')})", file=sys.stderr)
    else:
        print(f"  -> {block.name}({block.input})", file=sys.stderr)


def _prompt_confirm(tool_name: str) -> str:
    """Prompt the user to confirm a tool call. Returns 'yes', 'skip', or 'abort'."""
    try:
        answer = input(f"  Execute {tool_name}? [Y/n/abort] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        return "abort"
    if answer in ("", "y", "yes"):
        return "yes"
    if answer in ("a", "abort", "q", "quit"):
        return "abort"
    return "skip"


def _print_tool_call_verbose(block: ToolUseBlock, turn: int) -> None:
    """Print full tool call details to stdout."""
    print(f"\n## Tool call: {block.name} (turn {turn})")
    print(f"```json")
    print(json.dumps(block.input, indent=2))
    print(f"```")


def _print_tool_result_verbose(tool_name: str, result: str, turn: int) -> None:
    """Print tool result to stdout."""
    print(f"\n## Tool result: {tool_name} (turn {turn})")
    if len(result) > 2000:
        print(f"```")
        print(result[:2000])
        print(f"... ({len(result) - 2000} chars truncated)")
        print(f"```")
    else:
        print(f"```")
        print(result)
        print(f"```")


def _print_summary(session: EditSession) -> None:
    """Print a summary of the edit session."""
    edits = [s for s in session.steps if s.role == "assistant" and s.tool_name in ("edit_file", "write_file")]
    reads = [s for s in session.steps if s.role == "assistant" and s.tool_name == "read_file"]
    commands = [s for s in session.steps if s.role == "assistant" and s.tool_name == "run_command"]

    print(f"\n{'='*60}", file=sys.stderr)
    print(f"Session summary: {session.turns_used} turns, "
          f"{len(reads)} reads, {len(edits)} edits, {len(commands)} commands",
          file=sys.stderr)
    print(f"  Session duration: {session.duration_seconds:.2f}s", file=sys.stderr)
    if edits:
        files = sorted(set(s.tool_input.get("path", "?") for s in edits))
        print(f"  Files modified: {', '.join(files)}", file=sys.stderr)
    cost = format_cost_summary()
    if cost:
        print(f"  {cost}", file=sys.stderr)
    if session.log_path:
        print(f"  Log: {session.log_path}", file=sys.stderr)


def _init_log(log_dir: str | Path, task: str, model: str, dry_run: bool) -> dict:
    """Create a session log file and return the log handle."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        cleanup_logs(log_dir)
    except OSError:
        # Retention is best-effort and must not prevent a new session from
        # starting if the directory changes during cleanup.
        pass

    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y%m%d-%H%M%S-%f")

    # Create the file exclusively so simultaneous sessions cannot select the
    # same log.  The microsecond timestamp handles the usual case; the
    # suffix fallback also covers clocks with coarse resolution or a repeated
    # timestamp across processes.
    for attempt in range(1000):
        suffix = "" if attempt == 0 else f"-{attempt}"
        log_path = log_dir / f"{timestamp}{suffix}.jsonl"
        try:
            log_file = open(log_path, "x")
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(f"Could not allocate a unique log filename in {log_dir}")

    log = {"path": log_path, "file": log_file}
    _log_event(log, "session_start",
               task=task, model=model, dry_run=dry_run)
    return log


def _log_event(log: dict, event: str, **data) -> None:
    """Append a JSON line to the session log."""
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        **data,
        # Keep the version authoritative even if event payloads contain a
        # similarly named key.
        "schema_version": LOG_SCHEMA_VERSION,
    }
    f = log.get("file")
    if f and not f.closed:
        f.write(json.dumps(entry, default=str) + "\n")
        f.flush()
