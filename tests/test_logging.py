"""Diagnostic logging is available to every worker-bee module.

The CLI's operator-facing output is written directly to stdout/stderr, so the
logging layer must be silent unless an operator explicitly opts in.
"""

import logging
import subprocess
import sys

from importlib import import_module

import pytest

from worker_bee.cli import main
from worker_bee.diagnostics import (
    LOG_FILE_ENV,
    LOG_LEVEL_ENV,
    configure_logging,
    get_logger,
    reset_logging,
)


MODULES_WITH_LOGGING = [
    "cli",
    "editor",
    "dispatcher",
    "extractor",
    "pipeline",
    "reviewer",
    "verifier",
    "fixer",
    "tracer",
    "summarizer",
    "chat",
    "log_retention",
    "mcp_beliefs",
    "tools",
    "llm",
    "query_plan",
]


ISSUE = {"type": "gated", "belief_id": "b-one", "source": "docs/one.md"}


@pytest.fixture(autouse=True)
def restore_logging(monkeypatch):
    """Keep each test independent of handlers/env configured by a neighbour."""
    monkeypatch.delenv(LOG_LEVEL_ENV, raising=False)
    monkeypatch.delenv(LOG_FILE_ENV, raising=False)
    yield
    reset_logging()


@pytest.fixture(autouse=True)
def restore_workspace_root():
    """The pipeline and the tool layer configure one process-wide workspace."""
    from worker_bee.workspace import get_workspace_root, set_workspace_root

    previous = get_workspace_root()
    yield
    set_workspace_root(previous)


@pytest.mark.parametrize("module_name", MODULES_WITH_LOGGING)
def test_operational_modules_expose_a_logger(module_name):
    # ``importorskip`` keeps environments that deliberately run without the
    # optional extras from failing here; a module that must always import is
    # covered strictly by ``test_llm_module_imports_without_optional_deps``.
    module = pytest.importorskip(f"worker_bee.{module_name}")

    assert isinstance(module.logger, logging.Logger)
    assert module.logger.name.startswith("worker_bee")


def test_llm_module_imports_without_optional_deps():
    # Regular import (not ``importorskip``): the llm module resolves every
    # optional SDK through its optional-import helper, so a missing (or
    # broken) optional dependency must never make this import fail.
    llm = import_module("worker_bee.llm")

    assert isinstance(llm.logger, logging.Logger)
    assert llm.logger.name == "worker_bee.llm"


def test_package_is_silent_by_default(capsys):
    assert configure_logging() is None

    get_logger("worker_bee.silent-probe").error("must not be printed")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_configure_logging_streams_at_requested_level():
    import io

    stream = io.StringIO()
    assert configure_logging("debug", stream=stream) == logging.DEBUG

    get_logger("worker_bee.probe").debug("debug %s", "record")
    get_logger("worker_bee.probe").warning("warning record")

    written = stream.getvalue()
    assert "debug record" in written
    assert "warning record" in written
    assert "worker_bee.probe" in written


def test_configure_logging_filters_below_level():
    import io

    stream = io.StringIO()
    configure_logging("ERROR", stream=stream)

    get_logger("worker_bee.probe").warning("filtered out")

    assert stream.getvalue() == ""


def test_configure_logging_writes_to_file(tmp_path):
    log_file = tmp_path / "logs" / "worker-bee.log"
    assert configure_logging("INFO", log_file=log_file) == logging.INFO

    get_logger("worker_bee.probe").warning("file record")

    assert "file record" in log_file.read_text(encoding="utf-8")


def test_configure_logging_honours_environment(monkeypatch, tmp_path):
    log_file = tmp_path / "worker-bee.log"
    monkeypatch.setenv(LOG_LEVEL_ENV, "WARNING")
    monkeypatch.setenv(LOG_FILE_ENV, str(log_file))

    assert configure_logging() == logging.WARNING

    get_logger("worker_bee.probe").warning("env record")

    assert "env record" in log_file.read_text(encoding="utf-8")


def test_configure_logging_rejects_unknown_level():
    with pytest.raises(ValueError, match="unknown log level"):
        configure_logging("verbose")


def test_reset_logging_returns_package_to_silence(capsys):
    import io

    configure_logging("debug", stream=io.StringIO())
    reset_logging()

    get_logger("worker_bee.probe").error("must not be printed")

    captured = capsys.readouterr()
    assert captured.err == ""


def test_cli_logs_failure_to_file_without_changing_stderr(tmp_path):
    log_file = tmp_path / "worker-bee.log"
    missing_db = tmp_path / "missing.db"

    assert main(["--log-level", "INFO", "--log-file", str(log_file),
                 "extract", str(missing_db)]) == 1

    contents = log_file.read_text(encoding="utf-8")
    assert "worker-bee failed" in contents
    assert "database not found" in contents


def test_cli_default_stderr_stays_error_only(tmp_path, capsys):
    assert main(["extract", str(tmp_path / "missing.db")]) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("Error: ")
    assert "Traceback" not in captured.err


def test_cli_module_entrypoint_stays_quiet_without_log_level(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "worker_bee.cli", "extract", str(tmp_path / "missing.db")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert result.stderr.startswith("Error: ")
    assert "Traceback" not in result.stderr


def test_cli_help_documents_logging_flags(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--log-level" in output
    assert "--log-file" in output


def test_dispatch_logs_completion_and_usage(monkeypatch):
    import io

    from worker_bee import dispatcher

    monkeypatch.setattr(dispatcher, "invoke_model", lambda *a, **k: "ok")
    monkeypatch.setattr(
        dispatcher, "get_last_usage",
        lambda: {"prompt_tokens": 5, "completion_tokens": 6},
    )
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)

    result = dispatcher.dispatch("hello", model="fake:model")

    assert result.text == "ok"
    written = stream.getvalue()
    assert "fake:model" in written
    assert "prompt_tokens=5" in written
    assert "completion_tokens=6" in written


def test_dispatch_logs_failure_with_traceback(monkeypatch):
    import io

    from worker_bee import dispatcher

    def boom(*_args, **_kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(dispatcher, "invoke_model", boom)
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)

    with pytest.raises(RuntimeError, match="provider down"):
        dispatcher.dispatch("hello", model="fake:model")

    written = stream.getvalue()
    assert "dispatch failed" in written
    assert "Traceback" in written


def test_extractor_logs_missing_database(tmp_path):
    import io

    from worker_bee import extractor

    stream = io.StringIO()
    configure_logging("INFO", stream=stream)

    with pytest.raises(FileNotFoundError):
        extractor.extract(tmp_path / "missing.db")

    assert "database not found" in stream.getvalue()


def test_edit_session_records_lifecycle(tmp_path, monkeypatch):
    import io

    from worker_bee import editor
    from worker_bee.llm import ChatResponse, TextBlock

    monkeypatch.setattr(
        editor, "dispatch_chat",
        lambda *_args, **_kwargs: ChatResponse(
            content=[TextBlock("done")], stop_reason="end_turn",
        ),
    )
    stream = io.StringIO()
    configure_logging("DEBUG", stream=stream)

    session = editor.run_edit_loop(
        "a task", model="fake:model", max_turns=1, log_dir=tmp_path,
        workspace_root=tmp_path,
    )

    assert session.completed is True
    written = stream.getvalue()
    assert "edit session start" in written
    assert "edit session end" in written


def test_run_pipeline_logs_lifecycle(tmp_path, monkeypatch):
    import io

    from worker_bee import dispatcher, pipeline

    monkeypatch.setattr(pipeline, "extract", lambda *_args, **_kwargs: [dict(ISSUE)])
    monkeypatch.setattr(
        pipeline, "filter_acceptance_gates", lambda *_args, **_kwargs: [dict(ISSUE)]
    )
    monkeypatch.setattr(pipeline, "build_prompt", lambda *_args, **_kwargs: "a prompt")
    monkeypatch.setattr(
        pipeline, "dispatch_batch",
        lambda prompts, **_kwargs: [
            (issue, dispatcher.Response("answer", "fake:model", 3, 4))
            for issue, _ in prompts
        ],
    )
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)

    results = pipeline.run_pipeline(
        str(tmp_path / "brain.db"), model="fake:model",
        progress_file=tmp_path / "progress.json",
    )

    assert [result["issue"]["belief_id"] for result in results] == ["b-one"]
    written = stream.getvalue()
    assert "pipeline start" in written
    assert "fake:model" in written
    assert "pipeline: dispatching 1 of 1 issue(s)" in written
    assert "pipeline finished: 1 result(s)" in written


def test_run_pipeline_logs_dispatch_failure(tmp_path, monkeypatch):
    import io

    from worker_bee import dispatcher, pipeline

    monkeypatch.setattr(pipeline, "extract", lambda *_args, **_kwargs: [dict(ISSUE)])
    monkeypatch.setattr(
        pipeline, "filter_acceptance_gates", lambda *_args, **_kwargs: [dict(ISSUE)]
    )
    monkeypatch.setattr(pipeline, "build_prompt", lambda *_args, **_kwargs: "a prompt")
    monkeypatch.setattr(
        pipeline, "dispatch_batch",
        lambda prompts, **_kwargs: [
            (issue, dispatcher.Response("", "fake:model", 0, 0, error="RuntimeError: nope"))
            for issue, _ in prompts
        ],
    )
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)

    pipeline.run_pipeline(
        str(tmp_path / "brain.db"), model="fake:model",
        progress_file=tmp_path / "progress.json",
    )

    written = stream.getvalue()
    assert "pipeline dispatch failed" in written
    assert "b-one" in written
    assert "RuntimeError: nope" in written


def test_run_pipeline_logs_raising_dispatch_failure_once(tmp_path, monkeypatch, caplog):
    import logging

    from worker_bee import pipeline

    def boom(prompts, **_kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(pipeline, "extract", lambda *_args, **_kwargs: [dict(ISSUE)])
    monkeypatch.setattr(
        pipeline, "filter_acceptance_gates", lambda *_args, **_kwargs: [dict(ISSUE)]
    )
    monkeypatch.setattr(pipeline, "build_prompt", lambda *_args, **_kwargs: "a prompt")
    monkeypatch.setattr(pipeline, "dispatch_batch", boom)
    caplog.set_level(logging.INFO, logger="worker_bee.pipeline")

    pipeline.run_pipeline(
        str(tmp_path / "brain.db"), model="fake:model",
        progress_file=tmp_path / "progress.json",
    )

    # The per-item fallback must not log the same failure twice: the caller's
    # loop is the single operator-facing report for a failed item.  Asserting on
    # the exact message alone would miss a second, differently worded record, so
    # count every error-level record emitted by the pipeline module.
    errors = [
        record for record in caplog.records
        if record.name == "worker_bee.pipeline" and record.levelno >= logging.ERROR
    ]
    assert [record.getMessage() for record in errors] == [
        "pipeline dispatch failed: [gated] b-one: RuntimeError: provider down"
    ]
    assert "provider down" in errors[0].getMessage()
    # The batch-level recovery must still be visible to diagnostics, but at a
    # level that does not compete with the operator-facing error report.
    warnings = [
        record for record in caplog.records
        if record.name == "worker_bee.pipeline" and record.levelno == logging.WARNING
    ]
    assert any(
        "pipeline batch dispatch failed" in record.getMessage() for record in warnings
    )


def test_run_pipeline_logs_one_error_per_failed_item_without_checkpoint(
    monkeypatch, caplog
):
    import logging

    from worker_bee import pipeline

    issues = [
        {"type": "gated", "belief_id": "b-one", "source": "docs/one.md"},
        {"type": "gated", "belief_id": "b-two", "source": "docs/two.md"},
    ]

    def boom(prompts, **_kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(pipeline, "extract", lambda *_args, **_kwargs: [dict(i) for i in issues])
    monkeypatch.setattr(
        pipeline, "filter_acceptance_gates",
        lambda _db, extracted, **_kwargs: [dict(i) for i in extracted],
    )
    monkeypatch.setattr(pipeline, "build_prompt", lambda *_args, **_kwargs: "a prompt")
    monkeypatch.setattr(pipeline, "dispatch_batch", boom)
    caplog.set_level(logging.INFO, logger="worker_bee.pipeline")

    # No checkpoint: both prompts go out in one batch, which raises.
    results = pipeline._run_pipeline(
        "brain.db", model="fake:model", dry_run=False, max_workers=1,
        progress_file=None, resume=False,
        require_reviewed=False, require_verified=False,
    )

    assert [result["response"].error for result in results] == [
        "RuntimeError: provider down", "RuntimeError: provider down"
    ]
    # One error record per failed item: the batch-level report is a warning, so
    # it cannot be mistaken for a second failure report.
    errors = [
        record for record in caplog.records
        if record.name == "worker_bee.pipeline" and record.levelno >= logging.ERROR
    ]
    assert [record.getMessage() for record in errors] == [
        "pipeline dispatch failed: [gated] b-one: RuntimeError: provider down",
        "pipeline dispatch failed: [gated] b-two: RuntimeError: provider down",
    ]


def test_run_pipeline_batch_warning_names_the_affected_issue(monkeypatch, caplog):
    import logging

    from worker_bee import pipeline

    issues = [
        {"type": "gated", "belief_id": "b-one", "source": "docs/one.md"},
        {"type": "gated", "belief_id": "b-two", "source": "docs/two.md"},
    ]

    def boom(prompts, **_kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(pipeline, "extract", lambda *_args, **_kwargs: [dict(i) for i in issues])
    monkeypatch.setattr(
        pipeline, "filter_acceptance_gates",
        lambda _db, extracted, **_kwargs: [dict(i) for i in extracted],
    )
    monkeypatch.setattr(pipeline, "build_prompt", lambda *_args, **_kwargs: "a prompt")
    monkeypatch.setattr(pipeline, "dispatch_batch", boom)
    caplog.set_level(logging.DEBUG, logger="worker_bee.pipeline")

    pipeline._run_pipeline(
        "brain.db", model="fake:model", dry_run=False, max_workers=1,
        progress_file=None, resume=False,
        require_reviewed=False, require_verified=False,
    )

    # A batch-level warning without an issue identifier is unactionable when
    # several items fail, so it names the item the batch started at.
    batch_warnings = [
        record.getMessage() for record in caplog.records
        if record.name == "worker_bee.pipeline" and record.levelno == logging.WARNING
        and "pipeline batch dispatch failed" in record.getMessage()
    ]
    assert len(batch_warnings) == 1
    assert "for 2 prompt(s) starting at [gated] b-one" in batch_warnings[0]


def test_execute_tool_logs_call_and_failure(tmp_path):
    import io

    from worker_bee import tools

    tools.set_workspace_root(tmp_path)
    stream = io.StringIO()
    configure_logging("DEBUG", stream=stream)

    result = tools.execute_tool("read_file", {"path": "missing.txt"})

    assert result.ok is False
    written = stream.getvalue()
    assert "tool call: read_file" in written
    assert "tool failed: read_file" in written


def test_execute_tool_logs_rejected_input(tmp_path):
    import io

    from worker_bee import tools

    tools.set_workspace_root(tmp_path)
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)

    result = tools.execute_tool("read_file", {})

    assert result.ok is False
    written = stream.getvalue()
    assert "tool input rejected: read_file" in written
    assert "missing required field(s): path" in written


def test_execute_tool_logs_unexpected_exception(tmp_path, monkeypatch):
    import io

    from worker_bee import tools

    def boom(*_args, **_kwargs):
        raise RuntimeError("backend exploded")

    tools.set_workspace_root(tmp_path)
    monkeypatch.setattr(tools, "_execute_tool", boom)
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)

    result = tools.execute_tool("read_file", {"path": "missing.txt"})

    assert result.ok is False
    written = stream.getvalue()
    assert "tool raised: read_file" in written
    assert "Traceback" in written
