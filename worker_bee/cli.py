"""Command-line interface for worker-bee."""

import argparse
import logging
import sys

from worker_bee.diagnostics import configure_logging, get_logger

# Use an explicit name: with ``python -m worker_bee.cli`` this module runs as
# ``__main__``, and the package's silent-by-default handler would not apply to
# a ``__main__`` logger.
logger = get_logger("worker_bee.cli")

#: Subcommands whose handlers actually consume ``args.verbose``.
VERBOSE_COMMANDS = ("review", "verify", "fix", "edit", "prompt", "chat")

#: Spellings of the global verbosity flag.
_VERBOSE_FLAGS = ("--verbose", "-v")


def _hoist_verbose_flag(argv: list[str]) -> list[str]:
    """Move a trailing ``--verbose``/``-v`` in front of the subcommand.

    ``--verbose`` is registered on the top-level parser, so argparse expects it
    before the subcommand.  It used to be a per-subcommand option, which made
    ``worker-bee fix db belief --verbose`` valid; hoisting keeps that spelling
    working instead of failing with "unrecognized arguments".
    """
    if not any(flag in argv for flag in _VERBOSE_FLAGS):
        return argv
    remaining: list[str] = []
    hoisted = 0
    seen_terminator = False
    for token in argv:
        if token == "--":
            seen_terminator = True
        if not seen_terminator and token in _VERBOSE_FLAGS:
            hoisted += 1
            continue
        remaining.append(token)
    if not hoisted:
        return argv
    return ["--verbose"] + remaining


def _main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    argv = _hoist_verbose_flag(argv)
    parser = argparse.ArgumentParser(
        prog="worker-bee",
        description="Belief-driven orchestrator for small-context worker bees",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    parser.add_argument(
        "--log-level",
        default=None,
        metavar="LEVEL",
        help="Enable diagnostic logging at LEVEL (DEBUG, INFO, WARNING, ERROR)",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        metavar="FILE",
        help="Write diagnostic log records to FILE instead of stderr",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print full prompts, tool calls, and results "
             f"(applies to {', '.join(VERBOSE_COMMANDS)}; "
             "a global flag, so place it before the subcommand)",
    )

    subparsers = parser.add_subparsers(dest="command")

    sub_extract = subparsers.add_parser("extract", help="Extract issues from a belief database")
    sub_extract.add_argument("db", help="Path to reasons.db")

    sub_review = subparsers.add_parser("review", help="Review unreviewed beliefs against source documents")
    sub_review.add_argument("db", help="Path to reasons.db")
    sub_review.add_argument("--model", default="ollama:qwen3.8:27b", help="Model to use (e.g. ollama:qwen3.8:27b, openai:gpt-4o, api:claude-sonnet-4-20250514)")
    sub_review.add_argument("--batch-size", type=int, default=5, help="Beliefs per LLM call (default: 5)")
    sub_review.add_argument("--limit", type=int, default=None, help="Max beliefs to review")
    sub_review.add_argument("--dry-run", action="store_true", help="Print prompts without dispatching")
    sub_review.add_argument("--retract", action="store_true", help="Retract beliefs found to be inaccurate")

    sub_trace = subparsers.add_parser("trace", help="Trace a belief back to its source code references")
    sub_trace.add_argument("db", help="Path to reasons.db")
    sub_trace.add_argument("belief_id", help="ID of the belief to trace")
    sub_trace.add_argument("--project-dir", default=None, help="Path to the source project (guessed from db path if omitted)")

    sub_verify = subparsers.add_parser("verify", help="Verify belief(s) against source code via LLM")
    sub_verify.add_argument("db", help="Path to reasons.db")
    sub_verify.add_argument("belief_id", nargs="?", default=None, help="ID of a specific belief (omit to verify all unverified gated beliefs)")
    sub_verify.add_argument("--project-dir", default=None, help="Path to the source project (guessed from db path if omitted)")
    sub_verify.add_argument("--model", default="ollama:qwen3.8:27b", help="Model to use")
    sub_verify.add_argument("--limit", type=int, default=None, help="Max beliefs to verify")
    sub_verify.add_argument("--max-turns", type=int, default=20, help="Max tool-use turns for agentic verification (0 = unlimited, default: 20)")
    sub_verify.add_argument("--num-ctx", type=int, default=None, help="Context window size")
    sub_verify.add_argument("--dry-run", action="store_true", help="Print prompt without dispatching")
    sub_verify.add_argument("--retract", action="store_true",
                            help="Retract beliefs whose verification verdict is negative")

    sub_fix = subparsers.add_parser("fix", help="Fix a verified issue via code-editing loop")
    sub_fix.add_argument("db", help="Path to reasons.db")
    sub_fix.add_argument("belief_id", help="ID of the belief to fix")
    sub_fix.add_argument("--project-dir", default=None, help="Path to the source project (guessed from db path if omitted)")
    sub_fix.add_argument("--model", default="ollama:qwen3.8:27b", help="Model to use")
    sub_fix.add_argument("--max-turns", type=int, default=0, help="Max conversation turns (0 = unlimited, default: unlimited)")
    sub_fix.add_argument("--dry-run", action="store_true", help="Show the task prompt without running the edit loop")
    sub_fix.add_argument("--confirm", action="store_true", help="Require Y/N confirmation before each tool call")
    sub_fix.add_argument("--num-ctx", type=int, default=65536, help="Context window size in tokens (default: 65536)")
    sub_fix.add_argument("--brain", default=None, help="Path to local brain reasons.db (read/write, layered over --db as hive)")
    sub_fix.add_argument("--truncate-chars", type=int, default=None, help="Truncate assistant output to N chars on stderr (default: no truncation)")
    sub_fix.add_argument("--ctx-limit-pct", type=float, default=0.80, help="Stop at this fraction of context window (0 to disable, default: 0.80)")
    sub_fix.add_argument("--read-only", action="append", default=[], metavar="DIR",
                         help="Grant READ-ONLY access to a directory outside the project "
                              "(repeatable; read_file/grep/glob only — writes stay in the project)")
    sub_fix.add_argument("--sandbox-read", action="append", default=[], metavar="DIR",
                         help="Add extra read-only paths to the Landlock sandbox for subprocess "
                              "execution (repeatable; also reads WORKER_BEE_SANDBOX_READ env var)")
    sub_fix.add_argument("--gap", default=None,
                         help="Description of remaining gap from a PARTIAL verify-fix result "
                              "(focuses the fixer on what still needs fixing)")
    sub_fix.add_argument("--gap-files", action="append", default=[], metavar="FILE",
                         help="Files affected by the remaining gap (repeatable)")

    sub_edit = subparsers.add_parser("edit", help="Run a code-editing loop with tool use")
    sub_edit.add_argument("task", help="Description of the editing task")
    sub_edit.add_argument("--model", default="ollama:qwen3.8:27b", help="Model to use")
    sub_edit.add_argument("--max-turns", type=int, default=0, help="Max conversation turns (0 = unlimited, default: unlimited)")
    sub_edit.add_argument("--dry-run", action="store_true", help="Show tool calls without executing them")
    sub_edit.add_argument("--confirm", action="store_true", help="Require Y/N confirmation before each tool call")
    sub_edit.add_argument("--num-ctx", type=int, default=65536, help="Context window size in tokens (default: 65536)")
    sub_edit.add_argument("--db", default=None, help="Path to reasons.db (enables belief query tools)")
    sub_edit.add_argument("--brain", default=None, help="Path to local brain reasons.db (read/write, layered over --db as hive)")
    sub_edit.add_argument("--mcp", default=None, metavar="URL", help="MCP server URL for remote belief access (e.g. https://library.reasonsforge.com/mcp)")
    sub_edit.add_argument("--mcp-token", default=None, help="Auth token for MCP server")
    sub_edit.add_argument("--mcp-domain", default=None, help="Domain ID to use on the MCP server")
    sub_edit.add_argument("--truncate-chars", type=int, default=None, help="Truncate assistant output to N chars on stderr (default: no truncation)")
    sub_edit.add_argument("--ctx-limit-pct", type=float, default=0.80, help="Stop at this fraction of context window (0 to disable, default: 0.80)")
    sub_edit.add_argument("--read-only", action="append", default=[], metavar="DIR",
                          help="Grant READ-ONLY access to a directory outside the workspace "
                               "(repeatable; read_file/grep/glob only — writes stay in the workspace)")
    sub_edit.add_argument("--sandbox-read", action="append", default=[], metavar="DIR",
                          help="Add extra read-only paths to the Landlock sandbox for subprocess "
                               "execution (repeatable; also reads WORKER_BEE_SANDBOX_READ env var)")

    sub_prompt = subparsers.add_parser("prompt", help="Run a freeform prompt with tool use")
    sub_prompt.add_argument("task", help="The prompt / task description")
    sub_prompt.add_argument("--db", default=None, help="Path to reasons.db (enables belief query tools)")
    sub_prompt.add_argument("--mcp", default=None, metavar="URL", help="MCP server URL for remote belief access")
    sub_prompt.add_argument("--mcp-token", default=None, help="Auth token for MCP server")
    sub_prompt.add_argument("--mcp-domain", default=None, help="Domain ID to use on the MCP server")
    sub_prompt.add_argument("--model", default="ollama:qwen3.8:27b", help="Model to use")
    sub_prompt.add_argument("--max-turns", type=int, default=0, help="Max conversation turns (0 = unlimited, default: unlimited)")
    sub_prompt.add_argument("--dry-run", action="store_true", help="Show tool calls without executing them")
    sub_prompt.add_argument("--confirm", action="store_true", help="Require Y/N confirmation before each tool call")
    sub_prompt.add_argument("--num-ctx", type=int, default=65536, help="Context window size in tokens (default: 65536)")
    sub_prompt.add_argument("--entry-dir", default=".worker-bee/entries", help="Directory for the bee to write its summary entry (default: .worker-bee/entries/)")
    sub_prompt.add_argument("--brain", default=None, help="Path to local brain reasons.db (read/write, layered over --db as hive)")
    sub_prompt.add_argument("--truncate-chars", type=int, default=None, help="Truncate assistant output to N chars on stderr (default: no truncation)")
    sub_prompt.add_argument("--ctx-limit-pct", type=float, default=0.80, help="Stop at this fraction of context window (0 to disable, default: 0.80)")
    sub_prompt.add_argument("--read-only", action="append", default=[], metavar="DIR",
                            help="Grant READ-ONLY access to a directory outside the workspace "
                                 "(repeatable; read_file/grep/glob only — writes stay in the workspace)")

    sub_chat = subparsers.add_parser("chat", help="Interactive chat with a worker bee (fresh context each prompt)")
    sub_chat.add_argument("--db", default=None, help="Path to reasons.db (enables belief query tools)")
    sub_chat.add_argument("--brain", default=None, help="Path to local brain reasons.db (read/write, layered over --db as hive)")
    sub_chat.add_argument("--mcp", default=None, metavar="URL", help="MCP server URL for remote belief access")
    sub_chat.add_argument("--mcp-token", default=None, help="Auth token for MCP server")
    sub_chat.add_argument("--mcp-domain", default=None, help="Domain ID to use on the MCP server")
    sub_chat.add_argument("--model", default="ollama:qwen3.8:27b", help="Model to use")
    sub_chat.add_argument("--max-turns", type=int, default=0, help="Max turns per prompt (0 = unlimited, default: unlimited)")
    sub_chat.add_argument("--dry-run", action="store_true", help="Show tool calls without executing them")
    sub_chat.add_argument("--confirm", action="store_true", help="Require Y/N confirmation before each tool call")
    sub_chat.add_argument("--num-ctx", type=int, default=65536, help="Context window size in tokens (default: 65536)")
    sub_chat.add_argument("--truncate-chars", type=int, default=None, help="Truncate assistant output to N chars on stderr (default: no truncation)")
    sub_chat.add_argument("--ctx-limit-pct", type=float, default=0.80, help="Stop at this fraction of context window (0 to disable, default: 0.80)")
    sub_chat.add_argument("--no-questions", action="store_true", help="Disable the ask_user_question tool")
    sub_chat.add_argument("--read-only", action="append", default=[], metavar="DIR",
                          help="Grant READ-ONLY access to a directory outside the workspace "
                               "(repeatable; read_file/grep/glob only — writes stay in the workspace)")

    sub_summarize = subparsers.add_parser("summarize", help="Summarize a session log into an entry")
    sub_summarize.add_argument("log", help="Path to a session log (.jsonl)")
    sub_summarize.add_argument("--model", default="ollama:qwen3.8:27b", help="Model to use for summarization")
    sub_summarize.add_argument("--entry-dir", default=".worker-bee/summaries", help="Directory to write the summary entry (default: .worker-bee/summaries/)")
    sub_summarize.add_argument("--dry-run", action="store_true", help="Print the prompt without dispatching")

    sub_run = subparsers.add_parser("run", help="Run the full pipeline on a belief database")
    sub_run.add_argument("db", help="Path to reasons.db")
    sub_run.add_argument("--workspace-root", default=None, metavar="DIR",
                         help="Workspace directory used to resolve source files and run model CLIs")
    sub_run.add_argument("--model", default="ollama:qwen3.8:27b", help="Model to use (e.g. ollama:qwen3.8:27b, openai:gpt-4o, api:claude-sonnet-4-20250514)")
    sub_run.add_argument("--dry-run", action="store_true", help="Print prompts without dispatching")
    sub_run.add_argument("--requests-per-second", type=float, default=None,
                         help="Maximum request start rate for this model")
    sub_run.add_argument("--progress-file", default=None, metavar="FILE",
                         help="Checkpoint items serially after each response (default: DB.progress.json)")
    sub_run.add_argument("--resume", action="store_true",
                         help="Resume from the checkpoint, retrying incomplete items (cannot be combined with --dry-run)")
    sub_run.add_argument("--require-reviewed", action=argparse.BooleanOptionalAction, default=True,
                         help="Require a recorded review before dispatch (default: enabled)")
    sub_run.add_argument("--require-verified", action=argparse.BooleanOptionalAction, default=True,
                         help="Require a recorded verification before dispatch (default: enabled)")

    args = parser.parse_args(argv)

    _configure_diagnostics(args)
    _maybe_configure_mcp(args)

    if args.command is None:
        parser.print_help()
        return 0

    logger.debug("command=%s", args.command)

    if args.verbose and args.command not in VERBOSE_COMMANDS:
        print(
            f"Note: --verbose has no effect for '{args.command}' "
            f"(it applies to {', '.join(VERBOSE_COMMANDS)})",
            file=sys.stderr,
        )

    if args.command == "extract":
        from worker_bee.extractor import extract
        issues = extract(args.db)
        for issue in issues:
            print(f"[{issue['type']}] {issue['belief_id']}: {issue['description']}")
        return 0

    if args.command == "review":
        from worker_bee.reviewer import review_unreviewed
        results = review_unreviewed(
            args.db,
            model=args.model,
            batch_size=args.batch_size,
            limit=args.limit,
            dry_run=args.dry_run,
            verbose=args.verbose,
            retract_inaccurate=args.retract,
        )
        if results:
            accurate = sum(1 for r in results if r.accurate)
            inaccurate = sum(1 for r in results if not r.accurate)
            print(f"\nSummary: {accurate} accurate, {inaccurate} inaccurate out of {len(results)} reviewed.")
        return 0

    if args.command == "trace":
        from worker_bee.tracer import trace_belief
        trace = trace_belief(
            args.db,
            args.belief_id,
            project_dir=args.project_dir,
        )
        if trace.code_found:
            print(f"\nCode files loaded:")
            for f in trace.code_found:
                print(f"  {f}")
        if trace.code_missing:
            print(f"\nCode files missing:")
            for f in trace.code_missing:
                print(f"  {f}")
        if not trace.code_found and not trace.code_missing:
            print("\nNo code references found in source summary.")
        return 0

    if args.command == "verify":
        if args.belief_id:
            from worker_bee.verifier import verify_belief
            result = verify_belief(
                args.db,
                args.belief_id,
                project_dir=args.project_dir,
                model=args.model,
                dry_run=args.dry_run,
                verbose=args.verbose,
                max_turns=args.max_turns,
                num_ctx=args.num_ctx,
                retract_inaccurate=args.retract,
            )
            if result.verified is not None:
                status = "VERIFIED" if result.verified else "NOT VERIFIED"
                print(f"\n{result.belief_id}: {status}")
                print(f"  Evidence: {result.evidence}")
                print(f"  Comment: {result.comment}")
        else:
            from worker_bee.verifier import verify_unverified
            results = verify_unverified(
                args.db,
                project_dir=args.project_dir,
                model=args.model,
                limit=args.limit,
                dry_run=args.dry_run,
                verbose=args.verbose,
                max_turns=args.max_turns,
                num_ctx=args.num_ctx,
                retract_inaccurate=args.retract,
            )
            if results:
                verified = sum(1 for r in results if r.verified)
                not_verified = sum(1 for r in results if r.verified is False)
                print(f"\nSummary: {verified} verified, {not_verified} not verified "
                      f"out of {len(results)} checked.")
        return 0

    if args.command == "fix":
        from worker_bee.fixer import fix_belief
        try:
            session = fix_belief(
                args.db,
                args.belief_id,
                project_dir=args.project_dir,
                model=args.model,
                max_turns=args.max_turns,
                dry_run=args.dry_run,
                verbose=args.verbose,
                confirm=args.confirm,
                num_ctx=args.num_ctx,
                brain_path=args.brain,
                truncate_chars=args.truncate_chars,
                ctx_limit_pct=args.ctx_limit_pct,
                read_only_paths=args.read_only,
                gap=args.gap,
                gap_files=args.gap_files or None,
            )
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2
        return _session_exit_status(session, args.dry_run)

    if args.command == "edit":
        from worker_bee.editor import run_edit_loop
        try:
            session = run_edit_loop(
                args.task,
                model=args.model,
                max_turns=args.max_turns,
                dry_run=args.dry_run,
                verbose=args.verbose,
                confirm=args.confirm,
                num_ctx=args.num_ctx,
                db_path=args.db,
                brain_path=args.brain,
                truncate_chars=args.truncate_chars,
                ctx_limit_pct=args.ctx_limit_pct,
                read_only_paths=args.read_only,
                sandbox_read_paths=args.sandbox_read,
            )
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2
        return _session_exit_status(session, args.dry_run)

    if args.command == "prompt":
        from worker_bee.editor import run_edit_loop, PROMPT_SYSTEM_PREFIX
        try:
            session = run_edit_loop(
                args.task,
                model=args.model,
                max_turns=args.max_turns,
                dry_run=args.dry_run,
                verbose=args.verbose,
                confirm=args.confirm,
                num_ctx=args.num_ctx,
                db_path=args.db,
                brain_path=args.brain,
                system_prefix=PROMPT_SYSTEM_PREFIX,
                entry_dir=args.entry_dir,
                truncate_chars=args.truncate_chars,
                ctx_limit_pct=args.ctx_limit_pct,
                read_only_paths=args.read_only,
            )
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2
        return _session_exit_status(session, args.dry_run)

    if args.command == "chat":
        from worker_bee.chat import run_chat
        try:
            run_chat(
                model=args.model,
                max_turns=args.max_turns,
                dry_run=args.dry_run,
                verbose=args.verbose,
                confirm=args.confirm,
                num_ctx=args.num_ctx,
                db_path=args.db,
                brain_path=args.brain,
                truncate_chars=args.truncate_chars,
                ctx_limit_pct=args.ctx_limit_pct,
                allow_questions=not args.no_questions,
                read_only_paths=args.read_only,
            )
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2
        return 0

    if args.command == "summarize":
        from worker_bee.summarizer import summarize_log
        summary = summarize_log(
            args.log,
            model=args.model,
            entry_dir=args.entry_dir,
            dry_run=args.dry_run,
        )
        if summary:
            print(summary)
        return 0

    if args.command == "run":
        from worker_bee.pipeline import run_pipeline

        # Normal CLI runs are restart-safe by default.  Keep the checkpoint next
        # to the database and automatically resume it; an explicit path retains
        # the stricter requirement that --resume be supplied for an existing file.
        progress_file = args.progress_file
        resume = args.resume
        if progress_file is None and not args.dry_run:
            progress_file = f"{args.db}.progress.json"
            resume = True
        pipeline_options = {
            "model": args.model,
            "dry_run": args.dry_run,
            "requests_per_second": args.requests_per_second,
            "progress_file": progress_file,
            "resume": resume,
            "require_reviewed": args.require_reviewed,
            "require_verified": args.require_verified,
        }
        if args.workspace_root is not None:
            pipeline_options["workspace_root"] = args.workspace_root
        run_pipeline(args.db, **pipeline_options)
        return 0

    return 0


def _session_exit_status(session, dry_run: bool) -> int:
    """Map an edit session's outcome onto a process exit status.

    Exit codes:
      0 — session completed and made edits
      1 — session did not complete (max turns, context limit, error, abort)
      2 — session completed but made no edits (nothing to fix)

    ``--dry-run`` only previews the work — ``fix --dry-run`` never enters the
    loop at all, so it cannot report completion — and therefore always
    succeeds with exit 0.
    """
    if dry_run or session is None:
        return 0
    if not session.completed:
        print(
            f"Error: edit session did not complete after {session.turns_used} turn(s)",
            file=sys.stderr,
        )
        return 1
    from .tools import get_edited_files
    if not get_edited_files():
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and turn unexpected operational failures into status 1."""
    try:
        return _main(argv)
    except Exception as exc:
        # Diagnostics never replace the operator-facing error line, but when
        # logging is enabled they preserve the traceback for post-mortems.
        print(f"Error: {exc}", file=sys.stderr)
        logger.exception("worker-bee failed: %s", exc)
        return 1


def _configure_diagnostics(args) -> None:
    """Enable module logging when --log-level/--log-file asks for it."""
    level = configure_logging(
        getattr(args, "log_level", None),
        log_file=getattr(args, "log_file", None),
    )
    if level is not None:
        logger.debug(
            "diagnostic logging enabled (level=%s, destination=%s)",
            logging.getLevelName(level),
            getattr(args, "log_file", None) or "stderr",
        )


def _maybe_configure_mcp(args) -> None:
    """Configure MCP belief store if --mcp was passed."""
    mcp_url = getattr(args, "mcp", None)
    if not mcp_url:
        return
    token = getattr(args, "mcp_token", None)
    if not token:
        import os
        token = os.environ.get("REASONS_MCP_TOKEN", "")
    is_local = "localhost" in mcp_url or "127.0.0.1" in mcp_url
    if not token and not is_local:
        raise RuntimeError(
            "--mcp-token or REASONS_MCP_TOKEN env var required with --mcp "
            "(not needed for localhost)"
        )
    domain_id = getattr(args, "mcp_domain", None)
    from worker_bee.mcp_beliefs import set_mcp_beliefs
    store = set_mcp_beliefs(mcp_url, token, domain_id)
    print(f"MCP beliefs: {mcp_url} (domain={domain_id or 'all'})", file=sys.stderr)


def _version() -> str:
    from worker_bee import __version__
    return __version__


if __name__ == "__main__":
    sys.exit(main())
