"""Shared LLM invocation via CLI subprocesses, HTTP, and SDK providers.

Supports named models (claude, gemini), Claude submodels via
'claude:<model>' syntax, Gemini submodels via 'gemini:<model>' syntax,
ollama models via 'ollama:<model>', OpenAI models via 'openai:<model>'
(the OpenAI Responses API), and API-based providers via 'api:<model>'
and 'vertex:<model>'.

CLI-based models pipe prompts to stdin and read responses from stdout.
API-based models ('api:'/'vertex:') use LangChain adapters with optional
Langfuse tracing through a LangChain callback handler.  The CLI,
'ollama:', and 'openai:' routes never pass through a LangChain Runnable
and cannot consume that callback handler, so one-shot invoke_model() calls
on those routes are reported to Langfuse through the Langfuse SDK instead.
The tool-use chat paths (create_provider(...).send()) are not traced.

Multi-turn tool-use conversations use create_provider(), which returns a
provider with a send() method returning a ChatResponse: _AnthropicProvider
wraps the raw Anthropic SDK (direct API or Vertex AI), _OpenAIProvider
wraps the OpenAI Responses API, and _OllamaProvider talks to the Ollama
HTTP API. Each provider is optional and is only imported when selected.

Cost tracking: CLI models request JSON output (--output-format json for
Claude, -o json for Gemini) to capture token counts and costs; the API,
Ollama, and OpenAI routes record token usage from their provider
responses. Use get_cost_summary() to retrieve accumulated stats.

Usage accounting is provider-agnostic: input/output counts are read from
whatever shape the provider exposes (dict or SDK object, ``input_tokens`` or
``prompt_tokens``), and Anthropic's disjoint prompt-cache counters
(``cache_creation_input_tokens``/``cache_read_input_tokens``) are added to the
input count on every path -- CLI JSON, LangChain metadata, and the Anthropic
SDK. A call whose usage is missing or malformed still counts, but is flagged in
``usage_unknown_calls`` instead of being presented as a measured zero.
"""

import importlib
import json
import math
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from contextvars import ContextVar

from dataclasses import dataclass, field

from worker_bee.workspace import get_workspace_root
from worker_bee.diagnostics import get_logger

logger = get_logger(__name__)


def _package_is_installed(module_name: str) -> bool:
    """Return whether ``module_name``'s own top-level package is installed.

    A package that is installed but fails to import counts as installed: only
    a failure naming the package itself means it is absent.
    """
    top_level = module_name.split(".", 1)[0]
    try:
        importlib.import_module(top_level)
    except ImportError as exc:
        return getattr(exc, "name", None) != top_level
    except Exception:
        return True
    return True


def _is_absent_package(missing: str, module_name: str) -> bool:
    """Decide whether the failed import means the optional package is absent.

    ``missing`` is the ``ImportError.name``.  A missing *submodule* of an
    importable package (``langfuse.langchain`` on langfuse 2.x,
    ``langchain_google_vertexai.model_garden`` on an older release) is a
    version mismatch, not an absent package, so it is reported as an error.
    """
    if missing != module_name and not module_name.startswith(missing + "."):
        # The failure names something unrelated (e.g. a transitive dependency).
        return False
    if "." not in missing and missing == module_name:
        # The optional top-level package itself does not exist.
        return True
    # A dotted name may be an optional submodule rather than the package:
    # probe the top-level package before calling the dependency "absent".
    top_level = module_name.split(".", 1)[0]
    return not _package_is_installed(top_level)


def _optional_import(module_name: str, attribute: str | None = None):
    """Import an optional dependency, returning None only if it is absent.

    A missing *optional* package is expected and mapped to ``None``.  Any other
    import failure (a missing transitive dependency, a missing submodule of an
    installed package, a broken installation that raises while importing, an
    unnamed import error) is a real configuration error, so it is re-raised as
    an ``ImportError`` with context instead of being silently reported as
    "package not installed".
    """
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        missing = getattr(exc, "name", None)
        if isinstance(missing, str) and _is_absent_package(missing, module_name):
            # The optional package itself is not installed.
            return None
        detail = f"{module_name} is installed but failed to import"
        if isinstance(missing, str) and missing != module_name:
            detail += f" (unavailable: {missing})"
        if attribute is not None:
            detail += f" (needed: {attribute})"
        raise ImportError(f"{detail}: {exc}") from exc
    except Exception as exc:
        # A broken installation can raise anything at import time (RuntimeError,
        # SyntaxError, OSError from a missing shared library, ...).  Importing
        # the module must not blow up with that raw error; normalize it so the
        # caller can treat every broken optional dependency the same way.
        detail = f"{module_name} is installed but failed to import: {exc}"
        if attribute is not None:
            detail += f" (needed: {attribute})"
        raise ImportError(detail) from exc

    if attribute is None:
        return module
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise ImportError(
            f"{module_name} does not provide {attribute!r}: {exc}"
        ) from exc


_optional_import_failures: dict[str, ImportError] = {}


def _optional_import_or_warn(module_name: str, attribute: str | None = None):
    """Import an optional dependency without breaking the module import.

    These packages are only needed by one backend each (or, for ``langfuse``,
    only for telemetry), so a broken installation must not make
    ``worker_bee.llm`` -- and therefore every entry point -- unimportable.
    The failure is recorded and logged (the record may be dropped if logging is
    not configured yet at import time, which is why the cause is kept for the
    use-time error), the capability flag for the affected backend is set to
    "unavailable", and the underlying error is re-raised at use time by the
    backend that needs the package (see :func:`_optional_dependency_error`).

    Every exception is caught, not just ``ImportError``: a broken installation
    may raise anything at import time (``RuntimeError``, ``SyntaxError``,
    ``OSError`` for a missing shared library, ...).  Non-``ImportError``
    failures are normalized into an ``ImportError`` so the recorded cause and
    the use-time error look the same regardless of how the package broke.
    """
    try:
        return _optional_import(module_name, attribute)
    except Exception as exc:
        if isinstance(exc, ImportError):
            error = exc
        else:
            error = ImportError(
                f"{module_name} is installed but failed to import: {exc}"
            )
        _optional_import_failures[module_name] = error
        logger.warning("optional dependency unavailable: %s", error)
        return None


def _optional_dependency_error(module_name: str, message: str) -> ImportError:
    """Build the use-time error for a backend whose dependency is unavailable.

    A genuinely absent package reports the install hint.  A package that is
    installed but broken keeps that detail, so the operator does not chase a
    ``pip install`` that is already satisfied.
    """
    failure = _optional_import_failures.get(module_name)
    if failure is None:
        return ImportError(message)
    return ImportError(
        f"{message} (the installed package failed to import: {failure})"
    )


ChatAnthropic = _optional_import_or_warn("langchain_anthropic", "ChatAnthropic")
_HAS_LANGCHAIN_ANTHROPIC = ChatAnthropic is not None

ChatAnthropicVertex = _optional_import_or_warn(
    "langchain_google_vertexai.model_garden", "ChatAnthropicVertex"
)
_HAS_LANGCHAIN_VERTEX = ChatAnthropicVertex is not None

LangfuseCallbackHandler = _optional_import_or_warn(
    "langfuse.langchain", "CallbackHandler"
)
_HAS_LANGFUSE = LangfuseCallbackHandler is not None

_openai_mod = _optional_import_or_warn("openai")
_HAS_OPENAI = _openai_mod is not None


MODEL_COMMANDS = {
    "claude": ["claude", "-p", "--output-format", "json"],
    "gemini": ["gemini", "--skip-trust", "-o", "json", "-p", ""],
}

_langfuse_handler = None
_langfuse_checked = False
_langfuse_lock = threading.Lock()

_langfuse_client = None
_langfuse_client_checked = False
_langfuse_client_warned = False
_langfuse_client_lock = threading.Lock()
# Monotonic deadline before which a previously failed client construction is
# not retried, so a persistent outage cannot add construction latency to every
# model call.
_langfuse_client_retry_after = 0.0
_LANGFUSE_CLIENT_RETRY_SECONDS = 60.0

_cost_lock = threading.Lock()
_last_usage: ContextVar[dict[str, int]] = ContextVar(
    "worker_bee_last_usage", default={"prompt_tokens": 0, "completion_tokens": 0}
)
# Whether the most recent call actually reported token counts.  Kept out of
# _last_usage so its documented dict shape stays unchanged.
_last_usage_known: ContextVar[bool] = ContextVar(
    "worker_bee_last_usage_known", default=False
)

_cost_tracker = {
    "calls": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "usage_unknown_calls": 0,
    "total_cost_usd": 0.0,
    "by_model": {},
}


def reset_cost_tracker():
    """Reset accumulated cost/token stats."""
    with _cost_lock:
        _cost_tracker["calls"] = 0
        _cost_tracker["input_tokens"] = 0
        _cost_tracker["output_tokens"] = 0
        _cost_tracker["usage_unknown_calls"] = 0
        _cost_tracker["total_cost_usd"] = 0.0
        _cost_tracker["by_model"] = {}


def get_cost_summary() -> dict:
    """Return accumulated cost/token stats across all LLM calls."""
    import copy
    with _cost_lock:
        return copy.deepcopy(_cost_tracker)


def format_cost_summary() -> str:
    """Format cost summary as a human-readable string."""
    with _cost_lock:
        s = _cost_tracker
        if s["calls"] == 0:
            return ""
        parts = []
        if s["total_cost_usd"] > 0:
            parts.append(f"${s['total_cost_usd']:.4f}")
        parts.append(f"{s['input_tokens']:,} input + {s['output_tokens']:,} output tokens")
        if s["usage_unknown_calls"]:
            parts.append(f"{s['usage_unknown_calls']} call(s) with unknown usage")
        parts.append(f"{s['calls']} call(s)")
        return "Cost: " + " | ".join(parts)


def _valid_token_count(value) -> bool:
    """Return whether a provider token field is a usable count."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _valid_cost(value) -> bool:
    """Return whether a provider cost field is a usable non-negative amount."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _usage_value(usage, key):
    """Return ``(present, value)`` for a usage field on a dict or object.

    Providers expose usage through different shapes: plain dicts (CLI JSON
    envelopes, LangChain metadata) and SDK objects. Supporting both here keeps
    accounting from silently reading zero for one of the shapes.

    A field holding ``None`` is reported as absent: optional SDK attributes
    (e.g. Anthropic's ``cache_*_input_tokens``) exist on the model but are
    ``None`` when unused, and that must not mark a fully measured call unknown.
    """
    if isinstance(usage, dict):
        value = usage.get(key)
    elif usage is None:
        return False, None
    else:
        try:
            value = getattr(usage, key)
        except Exception:
            return False, None
    if value is None:
        return False, None
    return True, value


def _first_token_count(usage, *keys):
    """Return the first usable token count among ``keys``, or ``None``.

    Integrations disagree on field names (``input_tokens`` vs
    ``prompt_tokens``). Trying every supported spelling avoids recording an
    unknown count as a measured zero.
    """
    for key in keys:
        present, value = _usage_value(usage, key)
        if present and _valid_token_count(value):
            return value
    return None


def _usage_fields(usage):
    """Return ``(input_tokens, output_tokens)`` from a provider usage payload.

    Counts are returned as ``None`` when the provider exposed no usable value,
    so callers can distinguish "absent" from "measured zero".
    """
    return (
        _first_token_count(usage, "input_tokens", "prompt_tokens"),
        _first_token_count(usage, "output_tokens", "completion_tokens"),
    )


def _cache_input_tokens(usage):
    """Return cache token counts an Anthropic-style usage payload exposes.

    Anthropic reports ``cache_creation_input_tokens`` and
    ``cache_read_input_tokens`` separately from ``input_tokens`` (they are
    disjoint counters), so they must be added back or consumption is
    underreported.

    LangChain's ``input_token_details`` is deliberately ignored: its contract
    documents those values as a *breakdown* of ``input_tokens``, so adding them
    would double count the cached prompt tokens.
    """
    values = []
    for key in ("cache_creation_input_tokens", "cache_read_input_tokens"):
        present, value = _usage_value(usage, key)
        if present:
            values.append(value)
    return values


def _anthropic_usage(usage):
    """Return ``(input, output, usage_known)`` including Anthropic cache tokens.

    Anthropic reports cache reads/writes separately from ``input_tokens``;
    ignoring them underreports consumption. Absent (``None``) cache fields are
    treated as unused rather than malformed, but a present-and-invalid cache
    value marks the call unknown while preserving the base input count.
    """
    input_tokens, output_tokens = _usage_fields(usage)
    usage_known = _valid_token_count(input_tokens) and _valid_token_count(output_tokens)
    if _valid_token_count(input_tokens):
        for value in _cache_input_tokens(usage):
            if _valid_token_count(value):
                input_tokens += value
            else:
                usage_known = False
    return input_tokens, output_tokens, usage_known


def _langchain_usage(response):
    """Return ``(input, output)`` usage reported by a LangChain adapter.

    Adapters are inconsistent: modern ones populate ``usage_metadata``, others
    only ``response_metadata["usage"]``, and some expose usage solely under the
    legacy ``response_metadata["token_usage"]`` key. Reading every supported
    location (and merging them) prevents a supported-but-unread field from
    underreporting consumption.
    """
    response_metadata = getattr(response, "response_metadata", None)
    if not isinstance(response_metadata, dict):
        response_metadata = {}
    sources = [
        getattr(response, "usage_metadata", None),
        response_metadata.get("usage"),
        response_metadata.get("token_usage"),
    ]
    input_tokens = output_tokens = None
    for source in sources:
        # Anthropic's raw ``usage`` payload (what langchain-anthropic puts under
        # ``response_metadata``) reports cache counters disjointly from
        # ``input_tokens``, so they are folded in per source. LangChain's
        # ``usage_metadata.input_token_details`` is a breakdown of
        # ``input_tokens`` and is intentionally not added again.
        source_input, source_output, _ = _anthropic_usage(source)
        if input_tokens is None and _valid_token_count(source_input):
            input_tokens = source_input
        if output_tokens is None and _valid_token_count(source_output):
            output_tokens = source_output
    return input_tokens, output_tokens


def _record_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    *,
    usage_known: bool = True,
):
    """Record token/cost stats from one LLM call and expose its usage.

    Missing provider metadata remains zero in the legacy token totals, but is
    tracked separately so summaries cannot present an unknown call as a
    measured zero-token call.
    """
    # Provider metadata is external input.  Normalize it here so a malformed
    # value cannot make accounting itself fail, regardless of the caller.
    input_valid = _valid_token_count(input_tokens)
    output_valid = _valid_token_count(output_tokens)
    input_tokens = input_tokens if input_valid else 0
    output_tokens = output_tokens if output_valid else 0
    cost_usd = cost_usd if _valid_cost(cost_usd) else 0.0
    usage_known = usage_known and input_valid and output_valid
    _last_usage.set({
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
    })
    _last_usage_known.set(usage_known)
    with _cost_lock:
        _cost_tracker["calls"] += 1
        if not usage_known:
            _cost_tracker["usage_unknown_calls"] += 1
        _cost_tracker["input_tokens"] += input_tokens
        _cost_tracker["output_tokens"] += output_tokens
        _cost_tracker["total_cost_usd"] += cost_usd

        if model not in _cost_tracker["by_model"]:
            _cost_tracker["by_model"][model] = {
                "calls": 0, "input_tokens": 0, "output_tokens": 0,
                "usage_unknown_calls": 0, "total_cost_usd": 0.0,
            }
        m = _cost_tracker["by_model"][model]
        m["calls"] += 1
        if not usage_known:
            m["usage_unknown_calls"] += 1
        m["input_tokens"] += input_tokens
        m["output_tokens"] += output_tokens
        m["total_cost_usd"] += cost_usd


def _record_failed_call(model: str) -> None:
    """Account for an attempted call whose provider supplied no usage."""
    _record_cost(model, 0, 0, 0.0, usage_known=False)


def _parse_cli_json(output: str, model: str) -> str:
    """Parse JSON output from CLI, extract response text and record costs.

    Falls back to returning raw output if JSON parsing fails.
    """
    try:
        data = json.loads(output)
    except (json.JSONDecodeError, ValueError):
        # The response is still a completed model call even when its JSON
        # envelope is malformed.  Record the call with unknown usage rather
        # than silently dropping it from accounting.
        _record_cost(model, 0, 0, 0.0, usage_known=False)
        return output

    if not isinstance(data, dict):
        # Valid JSON scalars/arrays cannot contain provider usage metadata.
        _record_cost(model, 0, 0, 0.0, usage_known=False)
        return output

    if model.startswith("gemini") or model.startswith("gemini:"):
        text = data.get("response", output)
        stats = data.get("stats")
        models = stats.get("models") if isinstance(stats, dict) else None
        input_tokens = 0
        output_tokens = 0
        usage_known = isinstance(models, dict) and bool(models)
        if usage_known:
            for model_stats in models.values():
                tokens = model_stats.get("tokens") if isinstance(model_stats, dict) else None
                if not isinstance(tokens, dict):
                    usage_known = False
                    continue
                input = tokens.get("input")
                candidates = tokens.get("candidates")
                # Record whichever counts the integration did expose.  Marking
                # the call unknown is enough to flag incomplete usage; zeroing
                # the readable counts would underreport consumption.
                if _valid_token_count(input):
                    input_tokens += input
                else:
                    usage_known = False
                if _valid_token_count(candidates):
                    output_tokens += candidates
                else:
                    usage_known = False
        _record_cost(
            model, input_tokens, output_tokens, 0.0,
            usage_known=usage_known,
        )
        return text

    text = data.get("result", output)
    input_tokens, output_tokens, usage_known = _anthropic_usage(data.get("usage"))
    cost_usd = data.get("total_cost_usd", 0.0)
    _record_cost(model, input_tokens, output_tokens, cost_usd, usage_known=usage_known)
    return text


def _get_langfuse_handler():
    global _langfuse_handler, _langfuse_checked
    with _langfuse_lock:
        if _langfuse_checked:
            return _langfuse_handler
        if _HAS_LANGFUSE and os.environ.get("LANGFUSE_PUBLIC_KEY"):
            try:
                _langfuse_handler = LangfuseCallbackHandler()
                logger.info("Langfuse tracing enabled")
            except Exception:
                _langfuse_handler = None
                logger.warning(
                    "Langfuse tracing disabled (handler initialization failed)",
                    exc_info=True,
                )
        else:
            logger.debug("Langfuse tracing disabled (no public key or package)")
        _langfuse_checked = True
        return _langfuse_handler


def _get_langfuse_client():
    """Return a cached Langfuse SDK client for tracing non-LangChain calls.

    CLI models run as subprocesses (or raw HTTP for Ollama, or the OpenAI
    Responses API) and never pass through a LangChain Runnable, so the
    callback handler used by _invoke_api cannot observe them.  They are
    recorded through the Langfuse SDK instead.  Enablement is deliberately
    independent of the callback handler: ``langfuse.langchain`` requires
    LangChain, but a CLI-only install can still provide the ``langfuse`` SDK
    and therefore SDK tracing.

    A missing ``langfuse`` package (or a broken install raising at import time)
    is cached as disabled so the import is attempted once.  A transient
    *construction* failure is not cached: only a successfully obtained client
    (or a definitively disabled gate) sets ``_langfuse_client_checked``, so a
    transient startup failure can recover on a later call instead of disabling
    tracing for the process lifetime.  Construction retries are spaced by
    ``_LANGFUSE_CLIENT_RETRY_SECONDS`` so a persistently broken SDK cannot add
    construction latency to every invocation.
    """
    global _langfuse_client, _langfuse_client_checked, _langfuse_client_warned
    global _langfuse_client_retry_after
    if _langfuse_client_checked:
        return _langfuse_client
    with _langfuse_client_lock:
        if _langfuse_client_checked:
            return _langfuse_client
        if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
            logger.debug("Langfuse SDK tracing disabled (no public key)")
            _langfuse_client = None
            _langfuse_client_checked = True
            return None
        if time.monotonic() < _langfuse_client_retry_after:
            # A recent attempt failed; skip rebuilding until the cooldown
            # expires instead of paying construction cost on every call.
            return None
        try:
            import langfuse as _langfuse_mod
        except Exception:
            # Covers ImportError (SDK not installed) as well as a broken
            # install raising something else at import time: both are
            # definitive "no usable SDK" outcomes, so cache them.
            logger.warning(
                "langfuse SDK unavailable; CLI/Ollama/OpenAI tracing disabled",
                exc_info=True,
            )
            _langfuse_client = None
            _langfuse_client_checked = True
            return None
        try:
            # Prefer the SDK's shared client (v3+) so SDK tracing does not
            # create a second client/flush handle alongside the callback
            # handler; fall back to constructing one (v2, or a v3 SDK whose
            # global client has not been initialized yet).
            client = None
            get_client = getattr(_langfuse_mod, "get_client", None)
            if get_client is not None:
                try:
                    client = get_client()
                except Exception:
                    client = None
            if client is None:
                client = _langfuse_mod.Langfuse()
        except Exception:
            # Transient (e.g. credential/network) failures must stay
            # retryable, so leave _langfuse_client_checked False here.  Warn
            # once rather than on every retry so a persistent outage cannot
            # flood the logs, and back off so it cannot slow every call.
            _langfuse_client_retry_after = (
                time.monotonic() + _LANGFUSE_CLIENT_RETRY_SECONDS
            )
            if not _langfuse_client_warned:
                logger.warning(
                    "Langfuse client unavailable for CLI tracing", exc_info=True
                )
                _langfuse_client_warned = True
            else:
                logger.debug(
                    "Langfuse client still unavailable for CLI tracing",
                    exc_info=True,
                )
            _langfuse_client = None
            return None
        _langfuse_client = client
        _langfuse_client_checked = True
        return _langfuse_client


def _trace_cli_call(
    model: str,
    prompt: str,
    output=None,
    error=None,
    provider: str = "cli",
    usage_known: bool | None = None,
) -> None:
    """Record a non-LangChain model call as a Langfuse generation.

    Used for CLI subprocess calls, one-shot Ollama HTTP calls, and OpenAI
    Responses API calls.  Best effort: tracing failures must never break a
    model invocation.  Supports both the Langfuse v3
    (start_as_current_generation) and v2 (client.trace()) SDK shapes.

    Token usage is only reported when the provider actually supplied it;
    unknown usage is left as ``None`` rather than presented as measured zero.
    Callers pass ``usage_known`` explicitly so a trace cannot pick up stale
    usage left in the context by an earlier call; when omitted (``None``) the
    most recent recorded outcome is used.
    """
    try:
        client = _get_langfuse_client()
        if not client:
            return
        if usage_known is None:
            usage_known = _last_usage_known.get()
        usage_details = None
        if usage_known:
            usage = get_last_usage()
            usage_details = {
                "input": usage.get("prompt_tokens", 0),
                "output": usage.get("completion_tokens", 0),
            }
        metadata = {"provider": provider, "model": model}
        end_fields = {"output": output}
        if error is not None:
            end_fields["level"] = "ERROR"
            end_fields["status_message"] = str(error)

        if hasattr(client, "start_as_current_generation"):
            with client.start_as_current_generation(
                name=model, model=model, input=prompt, metadata=metadata,
            ) as generation:
                generation.update(usage_details=usage_details, **end_fields)
            return

        trace = client.trace(name=model, metadata=metadata)
        generation = trace.generation(
            name=model, model=model, input=prompt, metadata=metadata,
        )
        generation.end(usage=usage_details, **end_fields)
    except Exception:
        logger.debug("Langfuse CLI tracing failed for %s", model, exc_info=True)


def resolve_model_cmd(model: str) -> list[str]:
    """Resolve a model name to a CLI command list.

    Supports named models ('claude', 'gemini'), Claude submodels
    via 'claude:<model>' (e.g. 'claude:sonnet'), Gemini submodels
    via 'gemini:<model>' (e.g. 'gemini:gemini-2.5-flash'), and
    ollama models via 'ollama:<model>' syntax (e.g. 'ollama:gemma3:4b').

    Models handled outside this function are rejected here: 'openai:<model>'
    is handled by _invoke_openai() (OpenAI Responses API, not a CLI), and
    'api:<model>'/'vertex:<model>' are handled by _invoke_api().
    """
    if model in MODEL_COMMANDS:
        return MODEL_COMMANDS[model]
    if model.startswith("claude:"):
        submodel = model.split(":", 1)[1]
        return ["claude", "-p", "--model", submodel, "--output-format", "json"]
    if model.startswith("gemini:"):
        submodel = model.split(":", 1)[1]
        return ["gemini", "--skip-trust", "-m", submodel, "-o", "json", "-p", ""]
    if model.startswith("ollama:"):
        ollama_model = model.split(":", 1)[1]
        return ["ollama", "run", ollama_model]
    available = (
        list(MODEL_COMMANDS)
        + ["claude:<model>", "gemini:<model>", "ollama:<model>",
           "openai:<model>", "api:<model>", "vertex:<model>"]
    )
    raise ValueError(f"Unknown model: {model}. Available: {available}")


def _normalize_provider_exception(exc: Exception, model: str, timeout: int) -> None:
    """Raise the public provider error corresponding to an SDK exception."""
    exc_name = type(exc).__name__
    if "timeout" in exc_name.lower() or "timeout" in str(exc).lower():
        raise subprocess.TimeoutExpired(model, timeout) from exc
    raise RuntimeError(f"{model} failed: {exc}") from exc


def _invoke_api(prompt: str, model: str, timeout: int = 300) -> str:
    """Invoke an LLM via LangChain API adapter. Returns response text."""
    prefix, name = model.split(":", 1)

    accounted = False
    try:
        if prefix == "api":
            if not _HAS_LANGCHAIN_ANTHROPIC:
                raise _optional_dependency_error(
                    "langchain_anthropic",
                    "langchain-anthropic is required for api: models. "
                    'Install with: pip install "ftl-worker-bee[api]"'
                )
            llm = ChatAnthropic(model=name, timeout=float(timeout))
        elif prefix == "vertex":
            if not _HAS_LANGCHAIN_VERTEX:
                raise _optional_dependency_error(
                    "langchain_google_vertexai.model_garden",
                    "langchain-google-vertexai is required for vertex: models. "
                    'Install with: pip install "ftl-worker-bee[vertex]"'
                )
            project = os.environ.get("GOOGLE_CLOUD_PROJECT")
            if not project:
                raise RuntimeError(
                    "GOOGLE_CLOUD_PROJECT environment variable is required "
                    "for vertex: models"
                )
            location = os.environ.get("GOOGLE_CLOUD_REGION", "us-east5")
            llm = ChatAnthropicVertex(
                model_name=name, project=project, location=location,
                request_timeout=float(timeout),
            )
        else:
            raise ValueError(f"Unknown API prefix: {prefix}")

        config = {}
        handler = _get_langfuse_handler()
        if handler:
            config["callbacks"] = [handler]
        response = llm.invoke(prompt, config=config)

        input_tokens, output_tokens = _langchain_usage(response)
        content = response.content
        _record_cost(model, input_tokens, output_tokens, 0.0)
        accounted = True
        return content
    except Exception as exc:
        if not accounted:
            _record_failed_call(model)
        # Keep dependency failures actionable, but normalize every provider
        # failure (including SDK ValueError/RuntimeError) to the public API.
        if not isinstance(exc, ImportError):
            logger.exception("API model invocation failed: %s", model)
        if isinstance(exc, ImportError):
            raise
        _normalize_provider_exception(exc, model, timeout)


def reset_last_usage() -> None:
    """Clear usage before an invocation (useful when an adapter has no usage)."""
    _last_usage.set({"prompt_tokens": 0, "completion_tokens": 0})
    _last_usage_known.set(False)


def get_last_usage() -> dict[str, int]:
    """Return token usage from the most recent invocation in this context."""
    return dict(_last_usage.get())


def invoke_model(prompt: str, model: str = "claude", timeout: int = 300) -> str:
    """Invoke an LLM via CLI subprocess or API. Returns response text.

    For CLI models, requests JSON output to capture token/cost data
    ('claude'/'claude:<model>' use --output-format json, 'gemini' and
    'gemini:<model>' use -o json).  Accumulated stats available via
    get_cost_summary().

    Raises FileNotFoundError if the model binary is not in PATH (CLI models).
    Raises ImportError if API dependencies are not installed (API models).
    Raises RuntimeError if the model exits non-zero or API call fails.
    Raises subprocess.TimeoutExpired on timeout.
    """
    if model.startswith("api:") or model.startswith("vertex:"):
        return _invoke_api(prompt, model, timeout)

    if model.startswith("openai:"):
        return _invoke_openai(prompt, model, timeout)

    if model.startswith("ollama:"):
        return _invoke_ollama(prompt, model, timeout)

    cmd = resolve_model_cmd(model)
    binary = cmd[0]
    if not shutil.which(binary):
        _record_failed_call(model)
        logger.error("model CLI not found in PATH: %s", binary)
        error = FileNotFoundError(f"'{binary}' CLI not found in PATH")
        _trace_cli_call(model, prompt, error=error, usage_known=False)
        raise error

    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}

    try:
        result = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=get_workspace_root(),
        )
    except Exception as exc:
        _record_failed_call(model)
        _trace_cli_call(model, prompt, error=exc, usage_known=False)
        raise
    if result.returncode != 0:
        _record_failed_call(model)
        logger.error(
            "model CLI failed: %s exit=%s: %s", model, result.returncode, result.stderr
        )
        error = RuntimeError(f"{model} failed: {result.stderr}")
        _trace_cli_call(model, prompt, error=error, usage_known=False)
        raise error
    output = result.stdout
    text = _parse_cli_json(output, model)
    # _parse_cli_json just recorded this call, so its usage flag describes
    # exactly this invocation.
    _trace_cli_call(model, prompt, output=text, usage_known=_last_usage_known.get())
    return text


def _invoke_openai(prompt: str, model: str, timeout: int = 300) -> str:
    """Invoke an OpenAI model via the Responses API.

    Traced through the Langfuse SDK because the Responses API call never
    passes through a LangChain Runnable that could consume the callback
    handler.
    """
    if not _HAS_OPENAI:
        _record_failed_call(model)
        error = _optional_dependency_error(
            "openai",
            "openai is required for openai: models. "
            "Install with: pip install openai",
        )
        _trace_cli_call(
            model, prompt, error=error, provider="openai", usage_known=False
        )
        raise error
    openai_model = model.split(":", 1)[1]
    try:
        client = _openai_mod.OpenAI()
        response = client.responses.create(
            model=openai_model,
            input=prompt,
            timeout=timeout,
        )
    except Exception as exc:
        _record_failed_call(model)
        _trace_cli_call(
            model, prompt, error=exc, provider="openai", usage_known=False
        )
        _normalize_provider_exception(exc, model, timeout)
    try:
        text = ""
        for item in response.output:
            if item.type == "message":
                for part in item.content:
                    if hasattr(part, "text"):
                        text += part.text
        usage = getattr(response, "usage", None)
        input_tokens, output_tokens = _usage_fields(usage)
        usage_known = _valid_token_count(input_tokens) and _valid_token_count(output_tokens)
        _record_cost(
            model,
            input_tokens if usage_known else 0,
            output_tokens if usage_known else 0,
            0.0,
            usage_known=usage_known,
        )
        _trace_cli_call(
            model, prompt, output=text, provider="openai", usage_known=usage_known
        )
        return text
    except Exception as exc:
        _record_failed_call(model)
        _trace_cli_call(
            model, prompt, error=exc, provider="openai", usage_known=False
        )
        raise


def _invoke_ollama(prompt: str, model: str, timeout: int = 300) -> str:
    """Invoke an Ollama model via HTTP API. Respects OLLAMA_HOST.

    Traced through the Langfuse SDK because the raw HTTP call never passes
    through a LangChain Runnable that could consume the callback handler.
    """
    try:
        text = _invoke_ollama_request(prompt, model, timeout)
    except Exception as exc:
        _trace_cli_call(
            model, prompt, error=exc, provider="ollama", usage_known=False
        )
        raise
    # _invoke_ollama_request recorded this call, so its usage flag describes
    # exactly this invocation.
    _trace_cli_call(
        model, prompt, output=text, provider="ollama",
        usage_known=_last_usage_known.get(),
    )
    return text


def _invoke_ollama_request(prompt: str, model: str, timeout: int = 300) -> str:
    """Perform the Ollama HTTP request and return the response text."""
    ollama_model = model.split(":", 1)[1]
    base_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    try:
        payload = {
            "model": ollama_model,
            "prompt": prompt,
            "stream": False,
        }
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
        )
    except Exception:
        _record_failed_call(model)
        raise

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        _record_failed_call(model)
        body = e.read().decode(errors="replace")
        raise RuntimeError(f"Ollama error: {body}") from e
    except urllib.error.URLError as e:
        _record_failed_call(model)
        if isinstance(e.reason, (socket.timeout, TimeoutError)):
            _normalize_provider_exception(e.reason, model, timeout)
        raise RuntimeError(
            f"Cannot connect to Ollama at {base_url} — is it running? ({e})"
        ) from e
    except Exception:
        _record_failed_call(model)
        raise

    try:
        output = result.get("response", "")
        prompt_tokens = result.get("prompt_eval_count")
        completion_tokens = result.get("eval_count")
    except Exception:
        _record_failed_call(model)
        raise

    try:
        if "Thinking...\n" in output:
            parts = output.split("...done thinking.\n", 1)
            if len(parts) == 2:
                output = parts[1]
        usage_known = (
            _valid_token_count(prompt_tokens)
            and _valid_token_count(completion_tokens)
        )
        _record_cost(
            model,
            prompt_tokens,
            completion_tokens,
            0.0,
            usage_known=usage_known,
        )
        return output
    except Exception:
        _record_failed_call(model)
        raise


# --- Tool-use chat providers ---
# These wrap different LLM backends to support the agentic tool-use loop.
# Each provider converts between its native message/tool format and a
# common interface so the main loop doesn't care which backend is in use.
#
# The Anthropic provider passes messages straight through to the SDK.
# The Ollama provider converts between Anthropic format (used by the main
# loop) and the OpenAI-compatible format that Ollama speaks.


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict
    type: str = "tool_use"


@dataclass
class ChatResponse:
    content: list
    stop_reason: str


def create_provider(model_string):
    """Create a chat provider based on the model string.

    Model string formats:
      ollama:<model>  — Local Ollama (e.g. ollama:llama3.1)
      openai:<model>  — OpenAI Responses API (e.g. openai:gpt-4o)
      api:<model>     — Direct Anthropic API (e.g. api:claude-sonnet-4-20250514)
      <model>         — Vertex AI (default, e.g. claude-sonnet-4-20250514)
    """
    if model_string.startswith("ollama:"):
        ollama_model = model_string.split(":", 1)[1]
        return _OllamaProvider(ollama_model)
    if model_string.startswith("openai:"):
        openai_model = model_string.split(":", 1)[1]
        return _OpenAIProvider(openai_model)
    if model_string.startswith("api:"):
        anthropic_model = model_string.split(":", 1)[1]
        return _AnthropicProvider(anthropic_model, use_vertex=False)
    return _AnthropicProvider(model_string, use_vertex=True)


class _AnthropicProvider:
    """Wraps the Anthropic SDK (Vertex AI or direct API) for tool-use conversations."""

    def __init__(self, model, use_vertex=True):
        self.model = model
        extra = "vertex" if use_vertex else "api"
        try:
            if use_vertex:
                from anthropic import AnthropicVertex
            else:
                from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic is required for Anthropic SDK providers. "
                f'Install with: pip install "ftl-worker-bee[{extra}]"'
            ) from exc
        if use_vertex:
            project = os.environ.get("GOOGLE_CLOUD_PROJECT")
            region = os.environ.get("GOOGLE_CLOUD_REGION", "us-east5")
            if not project:
                raise RuntimeError("Set GOOGLE_CLOUD_PROJECT for Vertex AI models")
            self.client = AnthropicVertex(project_id=project, region=region)
        else:
            self.client = Anthropic()

    def send(self, messages, system, tools, max_tokens=8096, num_ctx=None, timeout=300):
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                tools=tools,
                timeout=timeout,
            )
        except Exception as exc:
            _record_failed_call(self.model)
            _normalize_provider_exception(exc, self.model, timeout)

        try:
            input_tokens, output_tokens, usage_known = _anthropic_usage(
                getattr(response, "usage", None)
            )
            _record_cost(
                self.model,
                input_tokens,
                output_tokens,
                0.0,
                usage_known=usage_known,
            )
            return response
        except Exception:
            _record_failed_call(self.model)
            raise


class _OllamaProvider:
    """Wraps the Ollama HTTP API for tool-use conversations.

    Converts between Anthropic message format (used by the main loop)
    and the OpenAI-compatible format that Ollama expects.
    """

    # Ollama requires at least one user message inside the context window
    # and evicts from the OLDEST end first. Tool-result loops produce
    # histories with no plain user text, so we sprinkle empty "keeper"
    # user messages throughout the list (not just at the front — a single
    # front keeper is the first message eviction removes). A keeper is
    # only ever inserted immediately before an assistant message, which
    # keeps it out of the assistant(tool_calls) -> tool pairing and never
    # changes which message is last.
    KEEPER_MAX_GAP = 10
    KEEPER_TEXT = " "

    def __init__(self, model, base_url=None):
        self.model = model
        self.base_url = base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self._tool_id_counter = 0

    def send(self, messages, system, tools, max_tokens=8096, num_ctx=None, timeout=300):
        try:
            ollama_messages = self._convert_messages(messages, system)
            ollama_tools = self._convert_tools(tools)
        except Exception:
            _record_failed_call(f"ollama:{self.model}")
            raise

        options = {"num_predict": max_tokens}
        if num_ctx:
            options["num_ctx"] = num_ctx

        payload = {
            "model": self.model,
            "messages": ollama_messages,
            "stream": False,
            "options": options,
        }
        if ollama_tools:
            payload["tools"] = ollama_tools

        try:
            data = json.dumps(payload).encode()
            req = urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=data,
                headers={"Content-Type": "application/json"},
            )
        except Exception:
            _record_failed_call(f"ollama:{self.model}")
            raise

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read())
        except TimeoutError as exc:
            _record_failed_call(f"ollama:{self.model}")
            _normalize_provider_exception(exc, f"ollama:{self.model}", timeout)
        except urllib.error.HTTPError as e:
            _record_failed_call(f"ollama:{self.model}")
            body = e.read().decode(errors="replace")
            try:
                detail = json.loads(body).get("error", body)
            except (json.JSONDecodeError, ValueError):
                detail = body
            raise RuntimeError(f"Ollama error: {detail}") from e
        except urllib.error.URLError as e:
            _record_failed_call(f"ollama:{self.model}")
            if isinstance(e.reason, (socket.timeout, TimeoutError)):
                _normalize_provider_exception(e.reason, f"ollama:{self.model}", timeout)
            raise RuntimeError(
                f"Cannot connect to Ollama at {self.base_url} — is it running? ({e})"
            ) from e
        except Exception:
            _record_failed_call(f"ollama:{self.model}")
            raise

        try:
            parsed = self._parse_response(result)
            prompt_tokens = result.get("prompt_eval_count")
            completion_tokens = result.get("eval_count")
            usage_known = (
                _valid_token_count(prompt_tokens)
                and _valid_token_count(completion_tokens)
            )
            _record_cost(
                f"ollama:{self.model}",
                prompt_tokens,
                completion_tokens,
                0.0,
                usage_known=usage_known,
            )
            return parsed
        except Exception:
            _record_failed_call(f"ollama:{self.model}")
            raise

    def _convert_messages(self, messages, system):
        """Convert Anthropic-format message history to Ollama/OpenAI format."""
        converted = [{"role": "system", "content": system}]

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            # Plain user text
            if role == "user" and isinstance(content, str):
                converted.append({"role": "user", "content": content})

            # Tool results (Anthropic wraps these in a "user" message)
            elif role == "user" and isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "tool_result":
                        converted.append({
                            "role": "tool",
                            "content": item["content"],
                        })

            # Assistant response (may contain text + tool_use blocks)
            elif role == "assistant":
                if isinstance(content, str):
                    converted.append({"role": "assistant", "content": content})
                elif isinstance(content, list):
                    text_parts = []
                    tool_calls = []
                    for block in content:
                        # Handle both SDK objects (attrs) and dataclasses/dicts
                        btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
                        if btype == "text":
                            text_parts.append(getattr(block, "text", "") if not isinstance(block, dict) else block.get("text", ""))
                        elif btype == "tool_use":
                            name = getattr(block, "name", None) if not isinstance(block, dict) else block.get("name")
                            inp = getattr(block, "input", {}) if not isinstance(block, dict) else block.get("input", {})
                            tool_calls.append({
                                "function": {"name": name, "arguments": inp},
                            })

                    assistant_msg = {"role": "assistant", "content": "\n".join(text_parts)}
                    if tool_calls:
                        assistant_msg["tool_calls"] = tool_calls
                    converted.append(assistant_msg)

        return self._sprinkle_keepers(converted)

    def _sprinkle_keepers(self, converted):
        """Guarantee plain user messages survive Ollama's oldest-first eviction.

        Walks the converted list (system message excluded) and inserts a
        blank user "keeper" message whenever a run of non-user messages
        reaches KEEPER_MAX_GAP, placing it immediately before the next
        assistant message so assistant/tool pairing is preserved.
        """
        result = [converted[0]]  # system message, always first
        non_user_run = 0
        for msg in converted[1:]:
            if msg["role"] == "user":
                # A real user message: keep it and reset the gap counter.
                result.append(msg)
                non_user_run = 0
            elif msg["role"] == "assistant" and non_user_run >= self.KEEPER_MAX_GAP:
                result.append({"role": "user", "content": self.KEEPER_TEXT})
                non_user_run = 0
                result.append(msg)
            else:
                result.append(msg)
                non_user_run += 1
        return result

    def _convert_tools(self, tools):
        """Convert Anthropic tool schemas to OpenAI/Ollama format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in tools
        ]

    def _parse_response(self, result):
        """Convert Ollama JSON response to a ChatResponse."""
        msg = result.get("message", {})
        content = []

        if msg.get("content"):
            content.append(TextBlock(text=msg["content"]))

        tool_calls = msg.get("tool_calls", [])
        for tc in tool_calls:
            self._tool_id_counter += 1
            func = tc.get("function", {})
            args = func.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            content.append(ToolUseBlock(
                id=f"ollama_tool_{self._tool_id_counter}",
                name=func["name"],
                input=args,
            ))

        stop_reason = "tool_use" if tool_calls else "end_turn"
        return ChatResponse(content=content, stop_reason=stop_reason)


class _OpenAIProvider:
    """Wraps the OpenAI Responses API for tool-use conversations."""

    def __init__(self, model):
        self.model = model
        if not _HAS_OPENAI:
            raise _optional_dependency_error(
                "openai",
                "openai is required for openai: models. "
                "Install with: pip install openai",
            )
        self.client = _openai_mod.OpenAI()

    def send(self, messages, system, tools, max_tokens=8096, num_ctx=None, timeout=300):
        try:
            input_items = self._convert_messages(messages)
            openai_tools = self._convert_tools(tools) if tools else None
        except Exception:
            _record_failed_call(f"openai:{self.model}")
            raise

        kwargs = {
            "model": self.model,
            "instructions": system,
            "input": input_items,
            "max_output_tokens": max_tokens,
        }
        if openai_tools:
            kwargs["tools"] = openai_tools

        kwargs["timeout"] = timeout
        try:
            response = self.client.responses.create(**kwargs)
        except Exception as exc:
            _record_failed_call(f"openai:{self.model}")
            _normalize_provider_exception(exc, f"openai:{self.model}", timeout)

        try:
            parsed = self._parse_response(response)
            usage = getattr(response, "usage", None)
            input_tokens, output_tokens = _usage_fields(usage)
            _record_cost(
                f"openai:{self.model}",
                input_tokens,
                output_tokens,
                0.0,
            )
            return parsed
        except Exception:
            _record_failed_call(f"openai:{self.model}")
            raise

    def _convert_messages(self, messages):
        """Convert Anthropic-format message history to Responses API input items."""
        items = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "user" and isinstance(content, str):
                items.append({"role": "user", "content": content})

            elif role == "user" and isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "tool_result":
                        items.append({
                            "type": "function_call_output",
                            "call_id": item.get("tool_use_id", ""),
                            "output": item.get("content", ""),
                        })

            elif role == "assistant":
                if isinstance(content, str):
                    items.append({
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": content}],
                    })
                elif isinstance(content, list):
                    text_parts = []
                    for block in content:
                        btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
                        if btype == "text":
                            text = getattr(block, "text", "") if not isinstance(block, dict) else block.get("text", "")
                            text_parts.append(text)
                        elif btype == "tool_use":
                            name = getattr(block, "name", None) if not isinstance(block, dict) else block.get("name")
                            inp = getattr(block, "input", {}) if not isinstance(block, dict) else block.get("input", {})
                            block_id = getattr(block, "id", None) if not isinstance(block, dict) else block.get("id")
                            items.append({
                                "type": "function_call",
                                "call_id": block_id or f"call_{len(items)}",
                                "name": name,
                                "arguments": json.dumps(inp) if isinstance(inp, dict) else inp,
                            })
                    if text_parts:
                        combined = "\n".join(text_parts)
                        if combined.strip():
                            items.append({
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": combined}],
                            })

        return items

    def _convert_tools(self, tools):
        """Convert Anthropic tool schemas to Responses API format."""
        return [
            {
                "type": "function",
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            }
            for t in tools
        ]

    def _parse_response(self, response):
        """Convert Responses API response to a ChatResponse."""
        content = []

        for item in response.output:
            if item.type == "message":
                for part in item.content:
                    if hasattr(part, "text") and part.text:
                        content.append(TextBlock(text=part.text))
            elif item.type == "function_call":
                args = item.arguments
                if isinstance(args, str):
                    args = json.loads(args)
                content.append(ToolUseBlock(
                    id=item.call_id,
                    name=item.name,
                    input=args,
                ))

        has_tool_calls = any(item.type == "function_call" for item in response.output)
        stop_reason = "tool_use" if has_tool_calls else "end_turn"
        return ChatResponse(content=content, stop_reason=stop_reason)
