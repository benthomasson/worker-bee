"""Tests for the fix step's delegation to the edit loop."""

from unittest.mock import patch

from worker_bee import fixer
from worker_bee.tracer import TraceResult


def _trace() -> TraceResult:
    return TraceResult(
        belief_id="some-belief",
        belief_text="claim",
        source="summary.md",
        summary_text="summary",
        code_refs=[],
        code_found=[],
        code_missing=[],
        code_sections="",
    )


def test_fix_belief_defaults_to_no_turn_cap(tmp_path):
    """fix_belief forwards the uncapped default (0 = unlimited) to the editor."""
    with (
        patch.object(fixer, "trace_belief", return_value=_trace()),
        patch.object(fixer, "_get_verify_result", return_value={}),
        patch.object(fixer, "run_edit_loop") as run,
    ):
        fixer.fix_belief(tmp_path / "reasons.db", "some-belief")

    assert run.call_args.kwargs["max_turns"] == 0


def test_fix_belief_forwards_explicit_max_turns(tmp_path):
    with (
        patch.object(fixer, "trace_belief", return_value=_trace()),
        patch.object(fixer, "_get_verify_result", return_value={}),
        patch.object(fixer, "run_edit_loop") as run,
    ):
        fixer.fix_belief(tmp_path / "reasons.db", "some-belief", max_turns=5)

    assert run.call_args.kwargs["max_turns"] == 5
