"""Process-boundary behavior for the command-line interface."""

import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

from worker_bee.cli import main
from worker_bee.editor import EditSession


def test_no_command_prints_help_and_succeeds(capsys):
    assert main([]) == 0
    captured = capsys.readouterr()
    assert "usage:" in captured.out


def test_verify_forwards_retract_option():
    with patch("worker_bee.verifier.verify_belief") as verify:
        verify.return_value.verified = None
        assert main(["verify", "brain.db", "belief", "--retract"]) == 0
    verify.assert_called_once_with(
        "brain.db", "belief", project_dir=None, model="ollama:qwen3.8:27b",
        dry_run=False, verbose=False, max_turns=20, num_ctx=None,
        retract_inaccurate=True,
    )


def test_verify_single_defaults_to_evidence_only():
    with patch("worker_bee.verifier.verify_belief") as verify:
        verify.return_value.verified = None
        assert main(["verify", "brain.db", "belief"]) == 0
    assert verify.call_args.kwargs["retract_inaccurate"] is False


@pytest.mark.parametrize("argv, expected", [
    (["verify", "brain.db"], False),
    (["verify", "brain.db", "--retract"], True),
])
def test_verify_batch_forwards_retract_option(argv, expected):
    with patch("worker_bee.verifier.verify_unverified", return_value=[]) as verify:
        assert main(argv) == 0
    assert verify.call_args.kwargs["retract_inaccurate"] is expected


def test_verify_help_describes_retract_flag(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["verify", "--help"])
    assert exc_info.value.code == 0
    assert "--retract" in capsys.readouterr().out


def test_run_forwards_progress_options(tmp_path):
    with patch("worker_bee.pipeline.run_pipeline") as run:
        assert main(["run", "brain.db", "--progress-file", str(tmp_path / "p.json"), "--resume"]) == 0
    run.assert_called_once_with(
        "brain.db", model="ollama:qwen3.8:27b", dry_run=False,
        requests_per_second=None, progress_file=str(tmp_path / "p.json"), resume=True,
        require_reviewed=True, require_verified=True,
    )


def test_run_forwards_workspace_root(tmp_path):
    workspace = str(tmp_path)
    with patch("worker_bee.pipeline.run_pipeline") as run:
        assert main(["run", "brain.db", "--workspace-root", workspace]) == 0
    assert run.call_args.kwargs["workspace_root"] == workspace


def test_run_forwards_acceptance_gates():
    with patch("worker_bee.pipeline.run_pipeline") as run:
        assert main(["run", "brain.db", "--require-reviewed", "--require-verified"]) == 0
    assert run.call_args.kwargs["require_reviewed"] is True
    assert run.call_args.kwargs["require_verified"] is True


def test_run_acceptance_gates_can_be_disabled():
    with patch("worker_bee.pipeline.run_pipeline") as run:
        assert main([
            "run", "brain.db", "--no-require-reviewed", "--no-require-verified"
        ]) == 0
    assert run.call_args.kwargs["require_reviewed"] is False
    assert run.call_args.kwargs["require_verified"] is False


def test_run_help_describes_acceptance_gate_defaults(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "--help"])
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--require-reviewed" in output
    assert "--no-require-reviewed" in output
    assert "default: enabled" in output


def test_run_uses_default_checkpoint_and_resumes(tmp_path):
    db = str(tmp_path / "brain.db")
    with patch("worker_bee.pipeline.run_pipeline") as run:
        assert main(["run", db]) == 0
    run.assert_called_once_with(
        db, model="ollama:qwen3.8:27b", dry_run=False,
        requests_per_second=None, progress_file=f"{db}.progress.json", resume=True,
        require_reviewed=True, require_verified=True,
    )


def test_dry_run_does_not_create_default_checkpoint(tmp_path):
    db = str(tmp_path / "brain.db")
    with patch("worker_bee.pipeline.run_pipeline") as run:
        assert main(["run", db, "--dry-run"]) == 0
    run.assert_called_once_with(
        db, model="ollama:qwen3.8:27b", dry_run=True,
        requests_per_second=None, progress_file=None, resume=False,
        require_reviewed=True, require_verified=True,
    )


def test_run_help_mentions_progress_options(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "--help"])
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--progress-file" in output
    assert "--resume" in output


@pytest.mark.parametrize("command", ["edit", "prompt"])
def test_edit_commands_default_to_no_turn_cap(command):
    with patch("worker_bee.editor.run_edit_loop") as run:
        assert main([command, "a task", "--dry-run"]) == 0
    assert run.call_args.kwargs["max_turns"] == 0


def test_edit_command_forwards_explicit_max_turns():
    with patch("worker_bee.editor.run_edit_loop") as run:
        assert main(["edit", "a task", "--dry-run", "--max-turns", "7"]) == 0
    assert run.call_args.kwargs["max_turns"] == 7


def test_fix_command_defaults_to_no_turn_cap():
    with patch("worker_bee.fixer.fix_belief") as fix:
        assert main(["fix", "brain.db", "belief", "--dry-run"]) == 0
    assert fix.call_args.kwargs["max_turns"] == 0


def test_fix_command_forwards_explicit_max_turns():
    with patch("worker_bee.fixer.fix_belief") as fix:
        assert main(["fix", "brain.db", "belief", "--dry-run", "--max-turns", "4"]) == 0
    assert fix.call_args.kwargs["max_turns"] == 4


def test_chat_command_defaults_to_no_turn_cap():
    with patch("worker_bee.chat.run_chat") as chat:
        assert main(["chat", "--dry-run"]) == 0
    assert chat.call_args.kwargs["max_turns"] == 0


def test_chat_command_forwards_explicit_max_turns():
    with patch("worker_bee.chat.run_chat") as chat:
        assert main(["chat", "--dry-run", "--max-turns", "3"]) == 0
    assert chat.call_args.kwargs["max_turns"] == 3


def test_verify_zero_max_turns_is_forwarded_as_unlimited():
    with patch("worker_bee.verifier.verify_belief") as verify:
        verify.return_value.verified = None
        assert main(["verify", "brain.db", "belief", "--max-turns", "0"]) == 0
    assert verify.call_args.kwargs["max_turns"] == 0


def test_verify_help_documents_zero_max_turns(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["verify", "--help"])
    assert exc_info.value.code == 0
    output = " ".join(capsys.readouterr().out.split())
    assert "--max-turns" in output
    assert "0 = unlimited" in output
    assert "default: 20" in output


def test_argparse_errors_keep_status_two():
    with pytest.raises(SystemExit) as exc_info:
        main(["extract"])
    assert exc_info.value.code == 2


def test_operational_errors_return_status_one_without_traceback(capsys, tmp_path):
    result = main(["extract", str(tmp_path / "missing.db")])

    assert result == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Error: ")
    assert "Database not found" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("argv, target", [
    (["edit", "task"], "worker_bee.editor.run_edit_loop"),
    (["prompt", "task"], "worker_bee.editor.run_edit_loop"),
    (["fix", "brain.db", "belief"], "worker_bee.fixer.fix_belief"),
])
def test_incomplete_edit_sessions_return_status_one(argv, target, capsys):
    session = EditSession(task="task", model="ollama:qwen3.8:27b", turns_used=20)

    with patch(target, return_value=session):
        result = main(argv)

    assert result == 1
    assert "did not complete" in capsys.readouterr().err


@pytest.mark.parametrize("argv, target", [
    (["edit", "task"], "worker_bee.editor.run_edit_loop"),
    (["prompt", "task"], "worker_bee.editor.run_edit_loop"),
    (["fix", "brain.db", "belief"], "worker_bee.fixer.fix_belief"),
])
def test_completed_edit_sessions_return_status_zero(argv, target):
    session = EditSession(task="task", model="ollama:qwen3.8:27b",
                          turns_used=3, completed=True)

    with patch(target, return_value=session):
        assert main(argv) == 0


@pytest.mark.parametrize("argv, target", [
    (["edit", "task", "--dry-run"], "worker_bee.editor.run_edit_loop"),
    (["prompt", "task", "--dry-run"], "worker_bee.editor.run_edit_loop"),
    (["fix", "brain.db", "belief", "--dry-run"], "worker_bee.fixer.fix_belief"),
])
def test_dry_run_edit_sessions_keep_status_zero(argv, target):
    # --dry-run only previews the work (`fix --dry-run` skips the loop
    # entirely), so a dry-run session is never expected to report completion.
    session = EditSession(task="task", model="ollama:qwen3.8:27b")

    with patch(target, return_value=session):
        assert main(argv) == 0


def test_mcp_configuration_errors_return_status_one(capsys):
    result = main(["edit", "task", "--mcp", "https://example.test/mcp"])

    assert result == 1
    captured = capsys.readouterr()
    assert "--mcp-token or REASONS_MCP_TOKEN env var required" in captured.err
    assert "Traceback" not in captured.err


def test_module_entrypoint_returns_operational_status_without_traceback(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "worker_bee.cli", "extract", str(tmp_path / "missing.db")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert result.stderr.startswith("Error: ")
    assert "Traceback" not in result.stderr


def test_module_entrypoint_preserves_version_exit():
    result = subprocess.run(
        [sys.executable, "-m", "worker_bee.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout.startswith("worker-bee ")
    assert result.stderr == ""


def test_installed_entrypoint_returns_operational_status(tmp_path):
    executable = shutil.which("worker-bee")
    if executable is None:
        pytest.skip("worker-bee console script is not installed")

    result = subprocess.run(
        [executable, "extract", str(tmp_path / "missing.db")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert result.stderr.startswith("Error: ")
    assert "Traceback" not in result.stderr
