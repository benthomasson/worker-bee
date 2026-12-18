"""Run the full extract-prompt-dispatch pipeline."""

from __future__ import annotations

import inspect
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import fcntl

from worker_bee.extractor import extract, filter_acceptance_gates
from worker_bee.prompter import build_prompt
from worker_bee.dispatcher import configure_rate_limit, dispatch_batch, Response
from worker_bee.tools import set_workspace_root
from worker_bee.workspace import workspace_path
from worker_bee.diagnostics import get_logger

logger = get_logger(__name__)

# Errors that mean the code itself is wrong rather than the model or provider
# failing.  Isolating these as per-item dispatch results would hide a defect
# behind an ordinary error response, so they are always re-raised.
_PROGRAMMING_ERRORS = (AssertionError, AttributeError, ImportError, NameError, TypeError)


def _validate_max_workers(max_workers: int) -> None:
    """Reject an invalid worker count with the same contract as ``dispatch_batch``.

    ``type(...) is not int`` (rather than ``isinstance``) also rejects ``bool``.
    """
    if type(max_workers) is not int or max_workers <= 0:
        raise ValueError("max_workers must be a positive integer")


def run_pipeline(
    db_path: str,
    *,
    model: str = "ollama:qwen3.8:27b",
    dry_run: bool = False,
    max_workers: int = 1,
    requests_per_second: float | None = None,
    progress_file: str | Path | None = None,
    resume: bool = False,
    require_reviewed: bool = True,
    require_verified: bool = True,
    workspace_root: str | Path | None = None,
) -> list[dict]:
    """Run the first-milestone pipeline: extract → prompt → dispatch → print.

    A rate supplied for this invocation is cleared when the pipeline exits, so
    it does not unexpectedly affect later calls in the same process.  Normal
    runs use ``<db_path>.progress.json`` and resume it automatically; dry runs
    do not create a checkpoint.  Progress mode checkpoints items serially after
    each response; failed responses are recorded but retried on resume.

    Failures are contained per issue: a prompt that cannot be built, or a
    dispatch that raises, becomes an error ``Response`` for that issue only.
    Completed results are returned for every other issue, in extraction order,
    instead of the whole run aborting.  A dry run never produces responses, so
    there a failed prompt keeps ``response: None`` and is only reported on
    stderr and in the log.  Out-of-memory errors are not contained; they abort
    the run because they are a process-wide condition.  Prompt-build failures
    are not checkpointed, so a resumed run retries the affected issues.
    """
    # Validate the worker count up front: checkpointed runs dispatch one item at
    # a time, so an invalid value would otherwise never reach ``dispatch_batch``
    # and would silently pass instead of being reported to the caller.
    _validate_max_workers(max_workers)
    # Configure and validate the workspace before any database or checkpoint
    # filesystem access.  This keeps extraction and progress handling under the
    # same boundary as prompt source reads.
    root = _pipeline_workspace_root(db_path, progress_file, workspace_root)
    set_workspace_root(root)
    db_path = workspace_path(db_path)
    # Keep restart safety at the pipeline API boundary, rather than relying on
    # each caller to remember to configure a checkpoint.  An explicitly supplied
    # progress path retains its existing --resume requirement.
    if progress_file is None and not dry_run and not resume:
        progress_file = workspace_path(f"{db_path}.progress.json")
        resume = True
    elif progress_file is not None:
        progress_file = workspace_path(progress_file)
    if resume and progress_file is None:
        raise ValueError("--resume requires --progress-file")
    if dry_run and progress_file is not None:
        raise ValueError("--dry-run cannot be combined with --progress-file")
    if requests_per_second is not None:
        configure_rate_limit(model, requests_per_second)
    logger.info(
        "pipeline start: db=%s model=%s dry_run=%s resume=%s",
        db_path, model, dry_run, resume,
    )
    try:
        with _progress_lock(progress_file):
            if progress_file is not None and not resume and Path(progress_file).exists():
                raise ValueError("progress file already exists; use --resume to continue it")
            return _run_pipeline(
                db_path,
                model=model,
                dry_run=dry_run,
                max_workers=max_workers,
                progress_file=progress_file,
                resume=resume,
                require_reviewed=require_reviewed,
                require_verified=require_verified,
                workspace_root=root,
                _workspace_configured=True,
            )
    finally:
        if requests_per_second is not None:
            configure_rate_limit(model, None)


def _run_pipeline(
    db_path: str,
    *,
    model: str,
    dry_run: bool,
    max_workers: int,
    progress_file: str | Path | None,
    resume: bool,
    require_reviewed: bool,
    require_verified: bool,
    workspace_root: str | Path | None = None,
    _workspace_configured: bool = False,
) -> list[dict]:
    # Validate the worker count here too: this helper is also called directly,
    # and a checkpointed run dispatches one item at a time so an invalid value
    # would otherwise never reach ``dispatch_batch``.
    _validate_max_workers(max_workers)
    # Configure and validate before extraction or checkpoint access, including
    # when this internal helper is called directly.
    workspace_root = _pipeline_workspace_root(db_path, progress_file, workspace_root)
    if not _workspace_configured:
        set_workspace_root(workspace_root)
    db_path = workspace_path(db_path)
    progress_path = workspace_path(progress_file) if progress_file is not None else None
    extracted_issues = extract(db_path)
    extracted_issues = filter_acceptance_gates(
        db_path,
        extracted_issues,
        require_reviewed=require_reviewed,
        require_verified=require_verified,
    )
    keys = [_issue_key(issue) for issue in extracted_issues]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate issue keys in extracted issues")
    saved = _load_progress(progress_path) if resume and progress_path else {}
    # Determine builder capability once.  Besides avoiding repeated reflection,
    # this keeps errors raised by the builder itself from being mistaken for a
    # legacy-signature compatibility case.
    try:
        accepts_workspace = "workspace_root" in inspect.signature(build_prompt).parameters
    except (TypeError, ValueError):
        accepts_workspace = False
    all_prompts = []
    failures: dict[str, dict] = {}
    for issue in extracted_issues:
        try:
            # Preserve compatibility with injected legacy prompt builders that
            # do not accept the workspace keyword.
            if accepts_workspace:
                prompt = build_prompt(issue, workspace_root=workspace_root)
            else:
                prompt = build_prompt(issue)
        except MemoryError:
            # Out-of-memory is a process-wide condition, not a property of this
            # issue: isolating it would only produce more failures.
            raise
        except Exception as exc:
            # Prompt assembly is per-issue work, so a failure on one issue must
            # not discard the prompts (or responses) built for the others.
            logger.error(
                "pipeline prompt build failed: [%s] %s: %s: %s",
                issue.get("type"), issue.get("belief_id"), type(exc).__name__, exc,
            )
            print(
                f"\nPrompt build failed: [{issue.get('type')}] "
                f"{issue.get('belief_id')}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            if dry_run:
                # A dry run stores ``response: None`` for every issue it reports,
                # so the failing issue keeps that shape and its place in the
                # result set instead of becoming a heterogeneous error response.
                failures[_issue_key(issue)] = {
                    "issue": issue, "prompt": "", "response": None,
                }
            else:
                failures[_issue_key(issue)] = _failure_result(issue, model, exc)
            continue
        all_prompts.append((issue, prompt))

    # A checkpoint is reusable only when it describes the exact current issue
    # and prompt, and contains a successful response.  This prevents a changed
    # belief from silently receiving an answer generated for an older version.
    prompts = []
    for issue, prompt in all_prompts:
        item = saved.get(_issue_key(issue))
        if (item is None or item["issue"] != issue or item["prompt"] != prompt
                or item["response"]["error"] is not None):
            prompts.append((issue, prompt))

    if not all_prompts:
        if failures:
            # Every issue failed during prompt assembly.  Report them as
            # per-item results rather than claiming nothing was found.
            logger.info(
                "pipeline: all %d issue(s) failed during prompt assembly", len(failures)
            )
            return _ordered_results(extracted_issues, list(failures.values()), saved)
        print("No issues found.", file=sys.stderr)
        logger.info("pipeline: no actionable issues found in %s", db_path)
        return []
    if not prompts and progress_path:
        logger.info("pipeline: all %d issue(s) already completed in checkpoint", len(extracted_issues))
        return _ordered_results(extracted_issues, list(failures.values()), saved)

    print(f"Found {len(prompts)} issue(s).", file=sys.stderr)
    logger.info("pipeline: dispatching %d of %d issue(s)", len(prompts), len(all_prompts))

    if dry_run:
        from worker_bee.tokens import count_tokens

        results = []
        for issue, prompt in prompts:
            token_count = count_tokens(prompt)
            print(f"\n{'='*60}")
            print(f"Issue: [{issue['type']}] {issue['belief_id']} (~{token_count:,} tokens)")
            print(f"{'='*60}")
            print(prompt)
            results.append({"issue": issue, "prompt": prompt, "response": None})
        if failures:
            # Failures keep their extraction position with ``response: None``, so
            # dry-run output stays uniformly response-less (see prompt assembly).
            results.extend(failures.values())
            results = _ordered_results(extracted_issues, results, {})
        return results

    print(f"\nDispatching {len(prompts)} prompt(s) (max_workers={max_workers})...", file=sys.stderr)
    results = []
    if progress_path is None:
        responses = _dispatch_isolated(prompts, model=model, max_workers=max_workers)
    else:
        # Process one item at a time so a durable checkpoint is written after
        # every response. Failed items remain retryable on the next invocation.
        responses = []
        for issue, prompt in prompts:
            response = _dispatch_isolated(
                [(issue, prompt)], model=model, max_workers=1
            )[0][1]
            result = {"issue": issue, "prompt": prompt, "response": response}
            # Record both successes and failures.  A failure remains retryable
            # because resume excludes error responses from the completed set.
            saved[_issue_key(issue)] = _serialize_result(result)
            _write_progress(progress_path, saved)
            responses.append((issue, response))
    for (issue, prompt), (_, resp) in zip(prompts, responses):
        if resp.error:
            logger.error(
                "pipeline dispatch failed: [%s] %s: %s",
                issue.get("type"), issue.get("belief_id"), resp.error,
            )
            print(f"\nDispatch failed: [{issue['type']}] {issue['belief_id']}: {resp.error}", file=sys.stderr)
        print(f"\n{'='*60}")
        print(f"Issue: [{issue['type']}] {issue['belief_id']}")
        if resp.error is None:
            print(f"Tokens: {resp.prompt_tokens} prompt, {resp.completion_tokens} completion")
        print(f"{'='*60}")
        print(resp.text)
        results.append({"issue": issue, "prompt": prompt, "response": resp})

    if failures:
        # Prompt failures are per-item results too, so completed work from the
        # remaining issues is preserved instead of being discarded.
        results.extend(failures.values())
    if progress_path is not None and saved:
        # Include completed earlier items in current extraction order, ignoring
        # stale checkpoint entries for issues no longer present.
        results = _ordered_results(extracted_issues, results, saved)
    elif failures:
        results = _ordered_results(extracted_issues, results, {})
    logger.info("pipeline finished: %d result(s)", len(results))
    return results


def _ordered_results(
    extracted_issues: list[dict],
    results: list[dict],
    saved: dict,
) -> list[dict]:
    """Return per-issue results in extraction order.

    Fresh results win over checkpointed ones; issues with neither are omitted
    rather than aborting the run.
    """
    current = {_issue_key(result["issue"]): result for result in results}
    ordered = []
    for issue in extracted_issues:
        key = _issue_key(issue)
        if key in current:
            ordered.append(current[key])
        elif key in saved:
            ordered.append(_result_from_saved(saved[key]))
    return ordered


def _failure_result(issue: dict, model: str, exc: Exception) -> dict:
    """Represent a per-item processing failure as an ordinary error result."""
    response = Response(
        text="",
        model=model,
        prompt_tokens=0,
        completion_tokens=0,
        error=f"{type(exc).__name__}: {exc}",
    )
    return {"issue": issue, "prompt": "", "response": response}


def _dispatch_isolated(
    prompts: list[tuple[dict, str]],
    *,
    model: str,
    max_workers: int,
) -> list[tuple[dict, Response]]:
    """Dispatch prompts while containing failures to the failing item.

    ``dispatch_batch`` already turns per-item errors into error responses. This
    wrapper additionally survives a batch layer that raises (for example a
    custom dispatcher or an unexpected thread-pool failure) and one that
    returns fewer results than it was given, so one bad item cannot terminate
    the whole run or silently drop the others.  ``MemoryError`` and
    programming errors such as ``TypeError`` are re-raised rather than
    isolated, and an invalid ``max_workers`` is rejected up front instead of
    being mistaken for a dispatch failure.

    The returned list always has one entry per prompt, in input order.  Recovery
    dispatches one item at a time (``max_workers=1``), so a batch-level failure
    costs one extra model interaction per prompt; failures that
    ``dispatch_batch`` already reports as error responses are cheaper because
    they do not trigger recovery.  Batch-level problems are logged as warnings
    here and unrecovered per-item failures at debug level, because the caller
    reports the resulting error responses once each at error level.
    """
    # Reject invalid worker counts the same way ``dispatch_batch`` does.  Left to
    # the batch call, the resulting error would be indistinguishable from a
    # dispatch failure and the per-item recovery would silently "succeed".
    _validate_max_workers(max_workers)
    try:
        responses = dispatch_batch(prompts, model=model, max_workers=max_workers)
    except MemoryError:
        # Out-of-memory is process-wide; retrying per item would not help.
        raise
    except _PROGRAMMING_ERRORS:
        # A bad call is a defect in this code, not a per-item failure: report it
        # instead of converting it into one error response per prompt.
        raise
    except Exception as exc:
        logger.warning(
            "pipeline batch dispatch failed for %d prompt(s) starting at [%s] %s: "
            "%s: %s; continuing with per-item recovery",
            len(prompts),
            prompts[0][0].get("type") if prompts else None,
            prompts[0][0].get("belief_id") if prompts else None,
            type(exc).__name__, exc,
        )
        responses = []
    else:
        # A short batch response would otherwise truncate ``zip`` and lose the
        # results of the remaining issues.
        if len(responses) == len(prompts):
            return responses
        logger.warning(
            "pipeline batch dispatch returned %d result(s) for %d prompt(s); "
            "continuing with per-item recovery for the remainder",
            len(responses), len(prompts),
        )
        responses = list(responses)
    results = list(responses)
    # ``dispatch_batch`` returns input-ordered results, so anything past the
    # returned prefix still needs a (possibly isolated) dispatch attempt.
    for item in prompts[len(results):]:
        try:
            recovered = dispatch_batch([item], model=model, max_workers=1)
        except MemoryError:
            raise
        except _PROGRAMMING_ERRORS:
            raise
        except Exception as exc:
            logger.debug(
                "pipeline per-item dispatch failed: [%s] %s: %s: %s",
                item[0].get("type"), item[0].get("belief_id"), type(exc).__name__, exc,
            )
            results.append(_error_dispatch_result(item, model, exc))
            continue
        # A dispatcher that returns nothing for a single prompt must not shrink
        # the result list: the caller indexes by position and would fail.
        if not recovered:
            logger.debug(
                "pipeline per-item dispatch returned no result: [%s] %s",
                item[0].get("type"), item[0].get("belief_id"),
            )
            results.append(_error_dispatch_result(
                item, model, RuntimeError("dispatch returned no result"),
            ))
            continue
        results.append(recovered[0])
    return results


def _error_dispatch_result(
    item: tuple[dict, str], model: str, exc: Exception
) -> tuple[dict, Response]:
    issue, _prompt = item
    return issue, Response(
        text="",
        model=model,
        prompt_tokens=0,
        completion_tokens=0,
        error=f"{type(exc).__name__}: {exc}",
    )


def _pipeline_workspace_root(
    db_path: str | Path,
    progress_file: str | Path | None,
    workspace_root: str | Path | None,
) -> Path:
    if workspace_root is not None:
        return Path(workspace_root).expanduser().resolve()
    db = Path(db_path).expanduser().resolve()
    if progress_file is None or not Path(progress_file).expanduser().is_absolute():
        return db.parent
    progress = Path(progress_file).expanduser().resolve()
    try:
        progress.relative_to(db.parent)
    except ValueError as exc:
        raise ValueError(
            "progress file is outside the database workspace; specify workspace_root"
        ) from exc
    return db.parent


def _issue_key(issue: dict) -> str:
    return f"{issue.get('type', '')}:{issue.get('belief_id', '')}"


def _serialize_result(result: dict) -> dict:
    response = result["response"]
    return {
        "issue": result["issue"],
        "prompt": result["prompt"],
        "response": {
            "text": response.text,
            "model": response.model,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "error": response.error,
        },
    }


def _result_from_saved(value: dict) -> dict:
    if not isinstance(value, dict) or set(value) != {"issue", "prompt", "response"}:
        raise ValueError("invalid progress item")
    issue, prompt, response = value["issue"], value["prompt"], value["response"]
    if not isinstance(issue, dict) or not isinstance(prompt, str) or not isinstance(response, dict):
        raise ValueError("invalid progress item")
    fields = {"text", "model", "prompt_tokens", "completion_tokens", "error"}
    if set(response) != fields:
        raise ValueError("invalid progress response")
    if (not isinstance(response["text"], str) or not isinstance(response["model"], str)
            or type(response["prompt_tokens"]) is not int
            or type(response["completion_tokens"]) is not int
            or (response["error"] is not None and not isinstance(response["error"], str))):
        raise ValueError("invalid progress response")
    return {"issue": issue, "prompt": prompt, "response": Response(**response)}


@contextmanager
def _progress_lock(path: str | Path | None):
    """Serialize pipeline owners that share a checkpoint file."""
    if path is None:
        yield
        return
    checkpoint = Path(path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    lock_path = checkpoint.with_name(f".{checkpoint.name}.lock")
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _load_progress(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid progress file JSON: {exc.msg}") from exc
    except OSError as exc:
        raise ValueError(f"cannot read progress file: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("items"), dict):
        raise ValueError("invalid progress file (expected version 1)")
    items = data["items"]
    for key, value in items.items():
        if not isinstance(key, str):
            raise ValueError("invalid progress item key")
        try:
            item = _result_from_saved(value)
        except ValueError as exc:
            raise ValueError(f"invalid progress item {key!r}: {exc}") from exc
        if _issue_key(item["issue"]) != key:
            raise ValueError(f"progress item key does not match issue: {key!r}")
    return items


def _write_progress(path: Path, items: dict) -> None:
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "items": items}, indent=2, sort_keys=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent), text=True)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise ValueError(f"cannot write progress file: {exc}") from exc
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
