"""Tests for run_pipeline wiring.

Covers the dispatch_batch default and ordering, progress/resume checkpointing,
dry-run behaviour, rate-limit clearing, prompt-build and dispatch failure
isolation, and progress-file validation.
"""

from unittest.mock import patch

import pytest

from worker_bee.dispatcher import Response, dispatch_batch
from worker_bee.pipeline import run_pipeline


ISSUES = [
    {"type": "gated", "belief_id": "b-one", "source": "docs/one.md"},
    {"type": "gated", "belief_id": "b-two", "source": "docs/two.md"},
    {"type": "gated", "belief_id": "b-three", "source": "docs/three.md"},
]


@pytest.fixture(autouse=True)
def _provide_synthetic_database():
    """Give legacy wiring tests a real database with accepted synthetic nodes.

    Calls that do not pass a temporary progress path leave the default
    checkpoint and lock files next to ``brain.db``, so clean those up too.
    """
    import sqlite3
    from pathlib import Path

    db_path = Path("brain.db")
    artifacts = [
        db_path,
        Path(f"{db_path}.progress.json"),
        Path(f".{db_path.name}.progress.json.lock"),
    ]
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS nodes "
            "(id TEXT, truth_value TEXT, reviewed_at TEXT, verified_at TEXT)"
        )
        conn.execute("DELETE FROM nodes")
        conn.executemany(
            "INSERT INTO nodes VALUES (?, 'IN', '2026-01-01T00:00:00+00:00', "
            "'2026-01-02T00:00:00+00:00')",
            [(issue["belief_id"],) for issue in ISSUES],
        )
    yield
    for artifact in artifacts:
        artifact.unlink(missing_ok=True)


def _create_tmp_db(tmp_path):
    """Create a brain.db with synthetic nodes inside tmp_path."""
    import sqlite3

    db_path = tmp_path / "brain.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS nodes "
            "(id TEXT, truth_value TEXT, reviewed_at TEXT, verified_at TEXT)"
        )
        conn.executemany(
            "INSERT INTO nodes VALUES (?, 'IN', '2026-01-01T00:00:00+00:00', "
            "'2026-01-02T00:00:00+00:00')",
            [(issue["belief_id"],) for issue in ISSUES],
        )
    return str(db_path)


@pytest.fixture(autouse=True)
def restore_workspace_root():
    """Restore the process-wide workspace root configured by the pipeline.

    Some tests call ``_run_pipeline`` directly, which configures the global
    workspace root as a side effect; without this the root would leak into
    later tests in the same session.
    """
    from worker_bee.workspace import get_workspace_root, set_workspace_root

    previous = get_workspace_root()
    yield
    set_workspace_root(previous)


def _ok_response(belief_id: str) -> Response:
    return Response(f"answer for {belief_id}", "test-model", 10, 5)


def test_run_pipeline_uses_dispatch_batch_and_preserves_order(tmp_path):
    def fake_batch(prompts, **kwargs):
        # dispatch_batch returns (issue, response) pairs in input order
        return [(issue, _ok_response(issue["belief_id"])) for issue, _ in prompts]

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=lambda issue: f"prompt for {issue['belief_id']}"),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch) as mock_batch,
    ):
        db = _create_tmp_db(tmp_path)
        results = run_pipeline(db, model="test")

    # Checkpointed runs dispatch one item at a time so progress is durable.
    assert mock_batch.call_count == 3
    _, batch_kwargs = mock_batch.call_args
    assert batch_kwargs.get("model") == "test"
    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]
    assert [r["response"].text for r in results] == [
        "answer for b-one",
        "answer for b-two",
        "answer for b-three",
    ]


def test_run_pipeline_without_checkpoint_dispatches_one_batch():
    from worker_bee.pipeline import _run_pipeline

    def fake_batch(prompts, **kwargs):
        return [(issue, _ok_response(issue["belief_id"])) for issue, _ in prompts]

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=lambda issue: f"prompt for {issue['belief_id']}"),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch) as mock_batch,
    ):
        results = _run_pipeline(
            "brain.db",
            model="test",
            dry_run=False,
            max_workers=2,
            progress_file=None,
            resume=False,
            require_reviewed=False,
            require_verified=False,
        )

    assert mock_batch.call_count == 1
    _, batch_kwargs = mock_batch.call_args
    assert batch_kwargs.get("model") == "test"
    assert batch_kwargs.get("max_workers") == 2
    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]


def test_run_pipeline_acceptance_gates_filter_before_prompt_and_dispatch(tmp_path):
    import sqlite3

    db = tmp_path / "brain.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE nodes (id TEXT, truth_value TEXT, reviewed_at TEXT, verified_at TEXT)")
        conn.executemany("INSERT INTO nodes VALUES (?, ?, ?, ?)", [
            ("b-one", "IN", "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
            ("b-two", "IN", "", "2026-01-02T00:00:00+00:00"),
            ("b-three", "IN", "2026-01-01T00:00:00+00:00", ""),
        ])

    extracted = list(ISSUES) + [
        {"type": "contradiction", "belief_id": "b-one vs b-two"},
        {"type": "unreviewed", "belief_id": "missing-node"},
    ]
    with (
        patch("worker_bee.pipeline.extract", return_value=extracted),
        patch("worker_bee.pipeline.build_prompt", side_effect=lambda issue: f"prompt for {issue['belief_id']}"),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=lambda prompts, **kwargs: [
            (issue, _ok_response(issue["belief_id"])) for issue, _ in prompts
        ]) as dispatch,
    ):
        results = run_pipeline(str(db), require_reviewed=True, require_verified=True)

    assert [result["issue"]["belief_id"] for result in results] == ["b-one"]
    assert [issue["belief_id"] for issue, _ in dispatch.call_args.args[0]] == ["b-one"]


def test_run_pipeline_defaults_to_restart_safe_checkpoint(tmp_path):
    import sqlite3

    db = tmp_path / "brain.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS nodes "
            "(id TEXT, truth_value TEXT, reviewed_at TEXT, verified_at TEXT)"
        )
        conn.executemany(
            "INSERT INTO nodes VALUES (?, 'IN', '2026-01-01T00:00:00+00:00', "
            "'2026-01-02T00:00:00+00:00')",
            [(issue["belief_id"],) for issue in ISSUES],
        )
    progress = db.with_name(f"{db.name}.progress.json")
    calls = []

    def fake_batch(prompts, **kwargs):
        calls.extend(issue["belief_id"] for issue, _ in prompts)
        return [(issue, _ok_response(issue["belief_id"])) for issue, _ in prompts]

    with (
        patch("worker_bee.pipeline.extract", return_value=[ISSUES[0]]),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", return_value="prompt"),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch),
    ):
        run_pipeline(str(db), model="test")
        resumed = run_pipeline(str(db), model="test")

    assert calls == ["b-one"]
    assert progress.exists()
    assert resumed[0]["response"].text == "answer for b-one"


def test_run_pipeline_keeps_failed_items_with_error(tmp_path):
    bad = Response("", "test-model", 0, 0, error="RuntimeError: nope")
    responses = {
        "b-one": _ok_response("b-one"),
        "b-two": bad,
        "b-three": _ok_response("b-three"),
    }

    def fake_batch(prompts, **kwargs):
        return [(issue, responses[issue["belief_id"]]) for issue, _ in prompts]

    def fake_batch(prompts, **kwargs):
        (issue, _), = prompts
        if issue["belief_id"] == "b-two":
            return [(issue, bad)]
        return [(issue, _ok_response(issue["belief_id"]))]

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=lambda issue: f"prompt for {issue['belief_id']}"),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch),
    ):
        db = _create_tmp_db(tmp_path)
        results = run_pipeline(db, progress_file=tmp_path / "progress.json")

    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]
    assert results[0]["response"].error is None
    assert results[1]["response"].error == "RuntimeError: nope"


def test_run_pipeline_dry_run_does_not_dispatch():
    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.build_prompt", side_effect=lambda issue: f"prompt for {issue['belief_id']}"),
        patch("worker_bee.pipeline.dispatch_batch") as mock_batch,
    ):
        results = run_pipeline("brain.db", dry_run=True)

    mock_batch.assert_not_called()
    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]
    assert all(r["response"] is None for r in results)
    assert all(r["prompt"] == f"prompt for {r['issue']['belief_id']}" for r in results)


def test_pipeline_clears_invocation_rate_limit():
    with (
        patch("worker_bee.pipeline.extract", return_value=[]),
        patch("worker_bee.pipeline.configure_rate_limit") as configure,
    ):
        run_pipeline("brain.db", model="test", requests_per_second=2)

    assert [call.args for call in configure.call_args_list] == [
        ("test", 2),
        ("test", None),
    ]


def test_pipeline_clears_invocation_rate_limit_on_failure():
    with (
        patch("worker_bee.pipeline.extract", side_effect=RuntimeError("broken")),
        patch("worker_bee.pipeline.configure_rate_limit") as configure,
    ):
        try:
            run_pipeline("brain.db", model="test", requests_per_second=2)
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected extraction failure")

    assert configure.call_args_list[-1].args == ("test", None)


def test_pipeline_progress_file_skips_completed_items_on_resume(tmp_path):
    progress = tmp_path / "progress.json"
    calls = []

    def fake_batch(prompts, **kwargs):
        calls.extend(issue["belief_id"] for issue, _ in prompts)
        return [(issue, _ok_response(issue["belief_id"])) for issue, _ in prompts]

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.build_prompt", side_effect=lambda issue: f"prompt for {issue['belief_id']}"),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch),
    ):
        db = _create_tmp_db(tmp_path)
        first = run_pipeline(db, model="test", progress_file=progress)
        second = run_pipeline(db, model="test", progress_file=progress, resume=True)

    assert calls == ["b-one", "b-two", "b-three"]
    assert [r["issue"]["belief_id"] for r in first] == ["b-one", "b-two", "b-three"]
    assert [r["issue"]["belief_id"] for r in second] == ["b-one", "b-two", "b-three"]


def test_pipeline_resume_requires_progress_file_before_extract():
    with patch("worker_bee.pipeline.extract") as extract_mock:
        try:
            run_pipeline("brain.db", resume=True)
        except ValueError as exc:
            assert "progress-file" in str(exc)
        else:
            raise AssertionError("expected resume validation error")
    extract_mock.assert_not_called()


def test_pipeline_rejects_existing_progress_file_without_resume(tmp_path):
    progress = tmp_path / "progress.json"
    progress.write_text("{}", encoding="utf-8")
    with patch("worker_bee.pipeline.extract") as extract_mock:
        try:
            run_pipeline(_create_tmp_db(tmp_path), progress_file=progress)
        except ValueError as exc:
            assert "use --resume" in str(exc)
        else:
            raise AssertionError("expected existing progress validation error")
    extract_mock.assert_not_called()


def test_pipeline_resume_preserves_current_order_and_ignores_stale(tmp_path):
    progress = tmp_path / "progress.json"
    from worker_bee.pipeline import _serialize_result, _write_progress
    saved = {}
    for issue in (ISSUES[2], ISSUES[0], {"type": "gated", "belief_id": "stale"}):
        saved[f"{issue['type']}:{issue['belief_id']}"] = _serialize_result({
            "issue": issue, "prompt": "saved", "response": _ok_response(issue["belief_id"])
        })
    _write_progress(progress, saved)
    with (
        patch("worker_bee.pipeline.extract", return_value=[ISSUES[0], ISSUES[2]]),
        patch("worker_bee.pipeline.build_prompt", return_value="saved"),
    ):
        db = _create_tmp_db(tmp_path)
        results = run_pipeline(db, model="test", progress_file=progress, resume=True)
    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-three"]


def test_pipeline_rejects_progress_dry_run(tmp_path):
    with patch("worker_bee.pipeline.extract", return_value=list(ISSUES)):
        try:
            run_pipeline(_create_tmp_db(tmp_path), dry_run=True, progress_file=tmp_path / "progress.json")
        except ValueError as exc:
            assert "dry-run" in str(exc)
        else:
            raise AssertionError("expected dry-run validation error")


def test_progress_rejects_malformed_json_with_clear_error(tmp_path):
    progress = tmp_path / "progress.json"
    progress.write_text('{"version": 1,', encoding="utf-8")
    with patch("worker_bee.pipeline.extract", return_value=[]):
        try:
            run_pipeline(_create_tmp_db(tmp_path), progress_file=progress, resume=True)
        except ValueError as exc:
            assert "invalid progress file JSON" in str(exc)
        else:
            raise AssertionError("expected malformed progress error")


def test_progress_item_round_trip_and_validation():
    from worker_bee.pipeline import _result_from_saved, _serialize_result
    result = {"issue": ISSUES[0], "prompt": "p", "response": _ok_response("b-one")}
    assert _result_from_saved(_serialize_result(result)) == result
    try:
        _result_from_saved({"issue": ISSUES[0], "prompt": "p", "response": {}})
    except ValueError as exc:
        assert "progress response" in str(exc)
    else:
        raise AssertionError("expected malformed response error")


def test_progress_records_failures_and_retries_them_on_resume(tmp_path):
    progress = tmp_path / "progress.json"
    bad = Response("", "test-model", 0, 0, error="temporary")
    calls = []

    def fake_batch(prompts, **kwargs):
        issue, _ = prompts[0]
        calls.append(issue["belief_id"])
        return [(issue, bad if len(calls) == 1 else _ok_response(issue["belief_id"]))]

    with (
        patch("worker_bee.pipeline.extract", return_value=[ISSUES[0]]),
        patch("worker_bee.pipeline.build_prompt", return_value="prompt"),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch),
    ):
        db = _create_tmp_db(tmp_path)
        first = run_pipeline(db, progress_file=progress)
        second = run_pipeline(db, progress_file=progress, resume=True)

    assert calls == ["b-one", "b-one"]
    assert first[0]["response"].error == "temporary"
    assert second[0]["response"].error is None


def test_resume_rejects_changed_issue_or_prompt(tmp_path):
    progress = tmp_path / "progress.json"
    from worker_bee.pipeline import _serialize_result, _write_progress
    _write_progress(progress, {
        "gated:b-one": _serialize_result({
            "issue": ISSUES[0], "prompt": "old prompt", "response": _ok_response("b-one")
        })
    })
    with (
        patch("worker_bee.pipeline.extract", return_value=[{**ISSUES[0], "description": "changed"}]),
        patch("worker_bee.pipeline.build_prompt", return_value="new prompt"),
        patch("worker_bee.pipeline.dispatch_batch", return_value=[
            (ISSUES[0], _ok_response("b-one"))
        ]) as dispatch,
    ):
        run_pipeline(_create_tmp_db(tmp_path), progress_file=progress, resume=True)
    dispatch.assert_called_once()


def test_progress_rejects_duplicate_issue_keys():
    duplicate = [ISSUES[0], dict(ISSUES[0])]
    with patch("worker_bee.pipeline.extract", return_value=duplicate):
        try:
            run_pipeline("brain.db")
        except ValueError as exc:
            assert "duplicate issue keys" in str(exc)
        else:
            raise AssertionError("expected duplicate key error")


def test_progress_rejects_mismatched_item_key(tmp_path):
    progress = tmp_path / "progress.json"
    from worker_bee.pipeline import _serialize_result, _write_progress
    _write_progress(progress, {
        "gated:wrong": _serialize_result({
            "issue": ISSUES[0], "prompt": "p", "response": _ok_response("b-one")
        })
    })
    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.build_prompt", return_value="p"),
    ):
        try:
            run_pipeline(_create_tmp_db(tmp_path), progress_file=progress, resume=True)
        except ValueError as exc:
            assert "does not match" in str(exc)
        else:
            raise AssertionError("expected key consistency error")


def test_run_pipeline_isolates_issue_that_raises_during_dispatch(tmp_path):
    def fake_batch(prompts, **kwargs):
        (issue, _), = prompts
        if issue["belief_id"] == "b-two":
            raise RuntimeError("boom")
        return [(issue, _ok_response(issue["belief_id"]))]

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.build_prompt", side_effect=lambda issue: f"prompt for {issue['belief_id']}"),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch) as dispatch,
    ):
        results = run_pipeline(_create_tmp_db(tmp_path), model="test", progress_file=tmp_path / "progress.json")

    # The raising issue becomes an error result and later issues still dispatch
    # (the raising item is retried once through the per-item fallback).
    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]
    assert results[0]["response"].error is None
    assert "boom" in results[1]["response"].error
    assert results[2]["response"].error is None
    dispatched = [call.args[0][0][0]["belief_id"] for call in dispatch.call_args_list]
    assert dispatched == ["b-one", "b-two", "b-two", "b-three"]


def test_run_pipeline_isolates_issue_that_fails_prompt_building(tmp_path):
    def fake_prompt(issue, **kwargs):
        if issue["belief_id"] == "b-two":
            raise ValueError("unbuildable prompt")
        return f"prompt for {issue['belief_id']}"

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=fake_prompt),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=lambda prompts, **kwargs: [
            (issue, _ok_response(issue["belief_id"])) for issue, _ in prompts
        ]) as dispatch,
    ):
        results = run_pipeline(
            _create_tmp_db(tmp_path), model="test", progress_file=tmp_path / "progress.json"
        )

    # The failing issue becomes an error result in extraction order and the
    # remaining issues still dispatch.
    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]
    assert [r["prompt"] for r in results] == ["prompt for b-one", "", "prompt for b-three"]
    assert results[0]["response"].error is None
    assert results[1]["response"].error == "ValueError: unbuildable prompt"
    assert results[2]["response"].error is None
    dispatched = [call.args[0][0][0]["belief_id"] for call in dispatch.call_args_list]
    assert dispatched == ["b-one", "b-three"]


def test_run_pipeline_dry_run_skips_issue_that_fails_prompt_building(capsys):
    def fake_prompt(issue, **kwargs):
        if issue["belief_id"] == "b-two":
            raise ValueError("unbuildable prompt")
        return f"prompt for {issue['belief_id']}"

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=fake_prompt),
        patch("worker_bee.pipeline.dispatch_batch") as dispatch,
    ):
        results = run_pipeline("brain.db", model="test", dry_run=True)

    # Dry-run output stays homogeneous: every record keeps response=None,
    # including the issue whose prompt could not be built, and that issue is
    # still reported in extraction order with an empty prompt.
    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]
    assert all(r["response"] is None for r in results)
    assert [r["prompt"] for r in results] == ["prompt for b-one", "", "prompt for b-three"]
    captured = capsys.readouterr()
    assert "Prompt build failed: [gated] b-two: ValueError: unbuildable prompt" in captured.err
    dispatch.assert_not_called()


def test_run_pipeline_dry_run_reports_every_issue_when_all_prompts_fail(capsys):
    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=OSError("source exploded")),
        patch("worker_bee.pipeline.dispatch_batch") as dispatch,
    ):
        results = run_pipeline("brain.db", model="test", dry_run=True)

    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]
    assert all(r["response"] is None for r in results)
    captured = capsys.readouterr()
    assert captured.err.count("Prompt build failed") == 3
    dispatch.assert_not_called()


def test_prompt_build_failure_is_retried_on_resume(tmp_path):
    progress = tmp_path / "progress.json"
    prompts = []

    def fake_prompt(issue, **kwargs):
        prompts.append(issue["belief_id"])
        if issue["belief_id"] == "b-two" and prompts.count("b-two") == 1:
            raise ValueError("unbuildable prompt")
        return f"prompt for {issue['belief_id']}"

    def fake_batch(prompts_, **kwargs):
        return [(issue, _ok_response(issue["belief_id"])) for issue, _ in prompts_]

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=fake_prompt),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch),
    ):
        db = _create_tmp_db(tmp_path)
        first = run_pipeline(db, model="test", progress_file=progress)
        second = run_pipeline(db, model="test", progress_file=progress, resume=True)

    # The prompt-build failure is never checkpointed, so resuming retries it
    # while the issues that already succeeded are not dispatched again.
    assert prompts == ["b-one", "b-two", "b-three", "b-one", "b-two", "b-three"]
    assert first[1]["response"].error == "ValueError: unbuildable prompt"
    assert [r["response"].error for r in second] == [None, None, None]
    assert second[1]["response"].text == "answer for b-two"


def test_dispatch_isolated_falls_back_to_per_item_when_batch_raises():
    from worker_bee.pipeline import _dispatch_isolated

    calls = []

    def fake_batch(prompts, **kwargs):
        calls.append([issue["belief_id"] for issue, _ in prompts])
        if len(prompts) > 1:
            raise RuntimeError("batch boom")
        (issue, _), = prompts
        if issue["belief_id"] == "b-two":
            raise RuntimeError("item boom")
        return [(issue, _ok_response(issue["belief_id"]))]

    prompts = [(issue, f"prompt for {issue['belief_id']}") for issue in ISSUES]
    with patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch):
        results = _dispatch_isolated(prompts, model="test", max_workers=1)

    assert calls[0] == ["b-one", "b-two", "b-three"]
    assert [issue["belief_id"] for issue, _ in results] == ["b-one", "b-two", "b-three"]
    assert results[0][1].error is None
    assert "item boom" in results[1][1].error
    assert results[2][1].error is None


def test_dispatch_isolated_redispatch_when_batch_returns_short_results():
    from worker_bee.pipeline import _dispatch_isolated

    def fake_batch(prompts, **kwargs):
        if len(prompts) > 1:
            # Only the first result comes back; the rest must be recovered.
            return [(prompts[0][0], _ok_response(prompts[0][0]["belief_id"]))]
        (issue, _), = prompts
        return [(issue, _ok_response(issue["belief_id"]))]

    prompts = [(issue, f"prompt for {issue['belief_id']}") for issue in ISSUES]
    with patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch):
        results = _dispatch_isolated(prompts, model="test", max_workers=1)

    assert [issue["belief_id"] for issue, _ in results] == ["b-one", "b-two", "b-three"]
    assert [response.error for _, response in results] == [None, None, None]


def test_dispatch_isolated_recovers_when_single_item_dispatch_returns_nothing():
    from worker_bee.pipeline import _dispatch_isolated

    def fake_batch(prompts, **kwargs):
        if len(prompts) > 1:
            raise RuntimeError("batch boom")
        (issue, _), = prompts
        if issue["belief_id"] == "b-two":
            # A dispatcher that swallows the item: the wrapper must still
            # produce one result per prompt so callers can index by position.
            return []
        return [(issue, _ok_response(issue["belief_id"]))]

    prompts = [(issue, f"prompt for {issue['belief_id']}") for issue in ISSUES]
    with patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch):
        results = _dispatch_isolated(prompts, model="test", max_workers=1)

    assert [issue["belief_id"] for issue, _ in results] == ["b-one", "b-two", "b-three"]
    assert results[0][1].error is None
    assert "dispatch returned no result" in results[1][1].error
    assert results[2][1].error is None


def test_dispatch_isolated_rejects_invalid_max_workers():
    from worker_bee.pipeline import _dispatch_isolated

    prompts = [(ISSUES[0], "prompt for b-one")]
    with patch("worker_bee.pipeline.dispatch_batch") as dispatch:
        for max_workers in (0, -1, 1.5, "2", True):
            with pytest.raises(ValueError, match="max_workers must be a positive integer"):
                _dispatch_isolated(prompts, model="test", max_workers=max_workers)

    # An invalid worker count is an input error, not a dispatch failure, so the
    # per-item recovery must not swallow it.
    dispatch.assert_not_called()


def test_dispatch_isolated_propagates_memory_error():
    from worker_bee.pipeline import _dispatch_isolated

    def fake_batch(prompts, **kwargs):
        raise MemoryError("out of memory")

    prompts = [(issue, f"prompt for {issue['belief_id']}") for issue in ISSUES]
    with patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch):
        with pytest.raises(MemoryError):
            _dispatch_isolated(prompts, model="test", max_workers=1)


def test_dispatch_isolated_propagates_programming_errors():
    from worker_bee.pipeline import _dispatch_isolated

    prompts = [(issue, f"prompt for {issue['belief_id']}") for issue in ISSUES]

    # A bad call is a defect, not a per-item failure: it must not be turned into
    # one error response per prompt.
    with patch(
        "worker_bee.pipeline.dispatch_batch",
        side_effect=TypeError("unexpected keyword argument"),
    ):
        with pytest.raises(TypeError):
            _dispatch_isolated(prompts, model="test", max_workers=1)


def test_dispatch_isolated_propagates_programming_errors_from_per_item_recovery():
    from worker_bee.pipeline import _dispatch_isolated

    def fake_batch(prompts, **kwargs):
        if len(prompts) > 1:
            raise RuntimeError("batch boom")
        raise TypeError("unexpected keyword argument")

    prompts = [(issue, f"prompt for {issue['belief_id']}") for issue in ISSUES]
    with patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch):
        with pytest.raises(TypeError):
            _dispatch_isolated(prompts, model="test", max_workers=1)


def test_run_pipeline_propagates_memory_error_from_prompt_build():
    def fake_prompt(issue, **kwargs):
        raise MemoryError("out of memory")

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=fake_prompt),
        patch("worker_bee.pipeline.dispatch_batch") as dispatch,
    ):
        with pytest.raises(MemoryError):
            run_pipeline("brain.db", model="test", dry_run=True)

    dispatch.assert_not_called()


def test_run_pipeline_checkpoint_survives_dispatch_returning_no_result(tmp_path):
    def fake_batch(prompts, **kwargs):
        (issue, _), = prompts
        if issue["belief_id"] == "b-two":
            return []
        return [(issue, _ok_response(issue["belief_id"]))]

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=lambda issue: f"prompt for {issue['belief_id']}"),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch),
    ):
        results = run_pipeline(
            _create_tmp_db(tmp_path), model="test", progress_file=tmp_path / "progress.json"
        )

    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]
    assert results[0]["response"].error is None
    assert "dispatch returned no result" in results[1]["response"].error
    assert results[2]["response"].error is None


def test_run_pipeline_rejects_invalid_max_workers(tmp_path):
    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)) as extract,
        patch("worker_bee.pipeline.dispatch_batch") as dispatch,
    ):
        with pytest.raises(ValueError, match="max_workers must be a positive integer"):
            run_pipeline(
                "brain.db", model="test", max_workers=0,
                progress_file=tmp_path / "progress.json",
            )

    # The worker count is validated before any work starts, so a checkpointed
    # run (which always dispatches with max_workers=1) cannot mask it.
    extract.assert_not_called()
    dispatch.assert_not_called()


def test_run_pipeline_direct_call_rejects_invalid_max_workers_in_checkpoint_mode(tmp_path):
    from worker_bee.pipeline import _run_pipeline

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)) as extract,
        patch("worker_bee.pipeline.dispatch_batch") as dispatch,
    ):
        with pytest.raises(ValueError, match="max_workers must be a positive integer"):
            _run_pipeline(
                _create_tmp_db(tmp_path),
                model="test",
                dry_run=False,
                max_workers=0,
                # A checkpoint makes every dispatch call use max_workers=1, so
                # only the up-front validation can catch this.
                progress_file=tmp_path / "progress.json",
                resume=False,
                require_reviewed=False,
                require_verified=False,
            )

    extract.assert_not_called()
    dispatch.assert_not_called()
    dispatch.assert_not_called()


def test_run_pipeline_reports_all_issues_when_every_dispatch_fails(tmp_path):
    def fake_batch(prompts, **kwargs):
        raise RuntimeError("provider down")

    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=lambda issue: f"prompt for {issue['belief_id']}"),
        patch("worker_bee.pipeline.dispatch_batch", side_effect=fake_batch),
    ):
        results = run_pipeline(
            _create_tmp_db(tmp_path), model="test", progress_file=tmp_path / "progress.json"
        )

    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]
    assert all("provider down" in r["response"].error for r in results)


def test_run_pipeline_returns_error_results_when_every_prompt_fails(tmp_path):
    with (
        patch("worker_bee.pipeline.extract", return_value=list(ISSUES)),
        patch("worker_bee.pipeline.filter_acceptance_gates", side_effect=lambda _db, issues, **kwargs: issues),
        patch("worker_bee.pipeline.build_prompt", side_effect=OSError("source exploded")),
        patch("worker_bee.pipeline.dispatch_batch") as dispatch,
    ):
        results = run_pipeline(
            _create_tmp_db(tmp_path), model="test", progress_file=tmp_path / "progress.json"
        )

    assert [r["issue"]["belief_id"] for r in results] == ["b-one", "b-two", "b-three"]
    assert all("source exploded" in r["response"].error for r in results)
    dispatch.assert_not_called()


def test_dispatch_batch_defaults_to_single_worker():
    import inspect

    params = inspect.signature(dispatch_batch).parameters
    assert params["max_workers"].default == 1
