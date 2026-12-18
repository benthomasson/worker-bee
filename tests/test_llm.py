from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from types import SimpleNamespace
import socket
import subprocess
import urllib.error

import pytest

import worker_bee.llm as llm


def test_cli_invocation_uses_configured_workspace_as_cwd(monkeypatch, tmp_path):
    seen = {}

    class Result:
        returncode = 0
        stdout = '{"result": "ok"}'
        stderr = ""

    monkeypatch.setattr(llm, "resolve_model_cmd", lambda model: ["claude"])
    monkeypatch.setattr(llm.shutil, "which", lambda binary: "/usr/bin/claude")
    monkeypatch.setattr(llm, "get_workspace_root", lambda: tmp_path)

    def fake_run(*args, **kwargs):
        seen["cwd"] = kwargs["cwd"]
        return Result()

    monkeypatch.setattr(llm.subprocess, "run", fake_run)
    monkeypatch.setattr(llm, "_parse_cli_json", lambda output, model: "ok")
    assert llm.invoke_model("hello", "claude") == "ok"
    assert seen["cwd"] == tmp_path


def test_openai_simple_invocation_normalizes_timeout(monkeypatch):
    class SDKTimeout(Exception):
        pass

    class FakeResponses:
        def create(self, **kwargs):
            assert kwargs["timeout"] == 17
            raise SDKTimeout("request timeout")

    class FakeClient:
        responses = FakeResponses()

    monkeypatch.setattr(llm, "_HAS_OPENAI", True)
    monkeypatch.setattr(llm._openai_mod, "OpenAI", lambda: FakeClient())

    with pytest.raises(subprocess.TimeoutExpired) as error:
        llm._invoke_openai("hello", "openai:test", timeout=17)
    assert error.value.timeout == 17


def test_openai_tool_invocation_normalizes_timeout(monkeypatch):
    class SDKTimeout(Exception):
        pass

    class FakeResponses:
        def create(self, **kwargs):
            assert kwargs["timeout"] == 23
            raise SDKTimeout("request timed out")

    provider = object.__new__(llm._OpenAIProvider)
    provider.model = "test"
    provider.client = SimpleNamespace(responses=FakeResponses())

    with pytest.raises(subprocess.TimeoutExpired) as error:
        provider.send([], "", [], timeout=23)
    assert error.value.timeout == 23


def test_openai_tool_invocation_normalizes_errors_and_passes_timeout(monkeypatch):
    class FakeResponses:
        def create(self, **kwargs):
            assert kwargs["timeout"] == 23
            raise ValueError("bad request")

    provider = object.__new__(llm._OpenAIProvider)
    provider.model = "test"
    provider.client = SimpleNamespace(responses=FakeResponses())

    with pytest.raises(RuntimeError, match="openai:test failed: bad request"):
        provider.send([], "", [], timeout=23)


def test_openai_malformed_response_records_failed_call(monkeypatch):
    class FakeResponses:
        def create(self, **kwargs):
            return SimpleNamespace(output=None)

    monkeypatch.setattr(llm, "_HAS_OPENAI", True)
    monkeypatch.setattr(llm._openai_mod, "OpenAI", lambda: SimpleNamespace(responses=FakeResponses()))
    llm.reset_cost_tracker()

    with pytest.raises(TypeError):
        llm._invoke_openai("hello", "openai:test")
    assert llm.get_cost_summary()["usage_unknown_calls"] == 1


def test_api_value_error_is_normalized(monkeypatch):
    class FakeLLM:
        def invoke(self, prompt, config=None):
            raise ValueError("bad provider response")

    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_ANTHROPIC", True)
    monkeypatch.setattr(llm, "ChatAnthropic", lambda **kwargs: FakeLLM())
    llm.reset_cost_tracker()

    with pytest.raises(RuntimeError, match="api:test failed: bad provider response"):
        llm._invoke_api("hello", "api:test")
    assert llm.get_cost_summary()["calls"] == 1


def test_api_constructor_failure_records_failed_call(monkeypatch):
    def fail_constructor(**kwargs):
        raise RuntimeError("bad configuration")

    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_ANTHROPIC", True)
    monkeypatch.setattr(llm, "ChatAnthropic", fail_constructor)
    llm.reset_cost_tracker()

    with pytest.raises(RuntimeError, match="bad configuration"):
        llm._invoke_api("hello", "api:test")
    assert llm.get_cost_summary()["usage_unknown_calls"] == 1


def test_anthropic_provider_records_unknown_usage():
    llm.reset_cost_tracker()

    class FakeMessages:
        def create(self, **kwargs):
            return SimpleNamespace(usage=None)

    provider = object.__new__(llm._AnthropicProvider)
    provider.model = "claude-test"
    provider.client = SimpleNamespace(messages=FakeMessages())

    provider.send([], "system", [], timeout=19)
    assert llm.get_cost_summary()["usage_unknown_calls"] == 1


def test_anthropic_provider_passes_timeout():
    class FakeMessages:
        def create(self, **kwargs):
            assert kwargs["timeout"] == 19
            return "response"

    provider = object.__new__(llm._AnthropicProvider)
    provider.model = "claude-test"
    provider.client = SimpleNamespace(messages=FakeMessages())

    assert provider.send([], "system", [], timeout=19) == "response"


def test_anthropic_provider_normalizes_timeout():
    class SDKTimeout(Exception):
        pass

    class FakeMessages:
        def create(self, **kwargs):
            raise SDKTimeout("timed out")

    provider = object.__new__(llm._AnthropicProvider)
    provider.model = "claude-test"
    provider.client = SimpleNamespace(messages=FakeMessages())

    with pytest.raises(subprocess.TimeoutExpired) as error:
        provider.send([], "system", [], timeout=19)
    assert error.value.timeout == 19


def test_ollama_provider_passes_timeout(monkeypatch):
    calls = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"message": {"content": "ok"}}'

    def fake_urlopen(request, timeout):
        calls.append(timeout)
        return FakeResponse()

    provider = llm._OllamaProvider("test", base_url="http://ollama")
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    provider.send([], "system", [], timeout=29)
    assert calls == [29]


def test_ollama_provider_normalizes_wrapped_socket_timeout(monkeypatch):
    provider = llm._OllamaProvider("test", base_url="http://ollama")

    def fake_urlopen(request, timeout):
        raise urllib.error.URLError(socket.timeout("timed out"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(subprocess.TimeoutExpired) as error:
        provider.send([], "system", [], timeout=29)
    assert error.value.timeout == 29


def test_cli_nonzero_exit_records_failed_call(monkeypatch):
    llm.reset_cost_tracker()
    monkeypatch.setattr(llm.shutil, "which", lambda binary: "/usr/bin/" + binary)
    monkeypatch.setattr(
        llm.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stderr="provider failed"),
    )

    with pytest.raises(RuntimeError, match="claude failed"):
        llm.invoke_model("hello", "claude")
    summary = llm.get_cost_summary()
    assert summary["calls"] == 1
    assert summary["usage_unknown_calls"] == 1
    assert summary["by_model"]["claude"]["usage_unknown_calls"] == 1


def test_cli_parse_failure_records_call_without_known_usage():
    llm.reset_cost_tracker()

    output = "not valid json"
    assert llm._parse_cli_json(output, "claude") == output
    assert llm.get_cost_summary() == {
        "calls": 1,
        "input_tokens": 0,
        "output_tokens": 0,
        "usage_unknown_calls": 1,
        "total_cost_usd": 0.0,
        "by_model": {
            "claude": {
                "calls": 1,
                "input_tokens": 0,
                "output_tokens": 0,
                "usage_unknown_calls": 1,
                "total_cost_usd": 0.0,
            }
        },
    }
    assert llm.get_last_usage() == {"prompt_tokens": 0, "completion_tokens": 0}


def test_cli_non_object_json_records_call_without_known_usage():
    llm.reset_cost_tracker()

    output = "[1, 2, 3]"
    assert llm._parse_cli_json(output, "gemini") == output
    summary = llm.get_cost_summary()
    assert summary["calls"] == 1
    assert summary["usage_unknown_calls"] == 1
    assert summary["by_model"]["gemini"]["calls"] == 1
    assert summary["by_model"]["gemini"]["usage_unknown_calls"] == 1
    assert llm.get_last_usage() == {"prompt_tokens": 0, "completion_tokens": 0}


def test_cli_null_and_partial_usage_are_unknown():
    llm.reset_cost_tracker()

    llm._parse_cli_json('{"result":"ok","usage":null}', "claude")
    llm._parse_cli_json('{"response":"ok","stats":{"models":{"main":{"tokens":{"input":3}}}}}', "gemini")

    summary = llm.get_cost_summary()
    assert summary["calls"] == 2
    assert summary["usage_unknown_calls"] == 2


def test_invalid_token_values_are_normalized_and_marked_unknown():
    llm.reset_cost_tracker()

    llm._record_cost("bad", None, "10", 0.0)

    summary = llm.get_cost_summary()
    assert summary["calls"] == 1
    assert summary["usage_unknown_calls"] == 1
    assert summary["input_tokens"] == 0
    assert summary["output_tokens"] == 0


def test_cli_invalid_cache_usage_is_unknown():
    llm.reset_cost_tracker()

    llm._parse_cli_json(
        '{"result":"ok","usage":{"input_tokens":2,"output_tokens":3,'
        '"cache_read_input_tokens":"bad"}}',
        "claude",
    )

    summary = llm.get_cost_summary()
    assert summary["calls"] == 1
    assert summary["usage_unknown_calls"] == 1
    assert summary["input_tokens"] == 2
    assert summary["output_tokens"] == 3


def test_cli_null_cache_usage_keeps_usage_known():
    llm.reset_cost_tracker()

    llm._parse_cli_json(
        '{"result":"ok","usage":{"input_tokens":2,"output_tokens":3,'
        '"cache_read_input_tokens":null,"cache_creation_input_tokens":null}}',
        "claude",
    )

    summary = llm.get_cost_summary()
    assert summary["calls"] == 1
    assert summary["usage_unknown_calls"] == 0
    assert summary["input_tokens"] == 2
    assert summary["output_tokens"] == 3


def test_api_invalid_usage_is_unknown(monkeypatch):
    class FakeLLM:
        def invoke(self, prompt, config):
            return SimpleNamespace(content="ok", usage_metadata={"input_tokens": None, "output_tokens": 3})

    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_ANTHROPIC", True)
    monkeypatch.setattr(llm, "ChatAnthropic", lambda **kwargs: FakeLLM())
    llm.reset_cost_tracker()

    assert llm._invoke_api("hello", "api:test") == "ok"
    assert llm.get_cost_summary()["usage_unknown_calls"] == 1


def test_ollama_invalid_usage_is_unknown(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"response":"ok","prompt_eval_count":null,"eval_count":"3"}'

    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda request, timeout: FakeResponse())
    llm.reset_cost_tracker()

    assert llm._invoke_ollama("hello", "ollama:test") == "ok"
    assert llm.get_cost_summary()["usage_unknown_calls"] == 1


def test_openai_tool_invalid_usage_is_unknown():
    provider = object.__new__(llm._OpenAIProvider)
    provider.model = "test"
    provider.client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
        output=[], usage=SimpleNamespace(input_tokens=None, output_tokens=3))))
    llm.reset_cost_tracker()

    provider.send([], "", [])
    assert llm.get_cost_summary()["usage_unknown_calls"] == 1


def test_cost_summary_formats_unknown_usage_and_reset_clears_it():
    llm.reset_cost_tracker()
    llm._record_cost("test", 0, 0, 0.0, usage_known=False)

    assert "1 call(s) with unknown usage" in llm.format_cost_summary()
    llm.reset_cost_tracker()
    assert llm.get_cost_summary() == {
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "usage_unknown_calls": 0,
        "total_cost_usd": 0.0,
        "by_model": {},
    }


def test_api_reads_legacy_token_usage_metadata(monkeypatch):
    class FakeLLM:
        def invoke(self, prompt, config):
            return SimpleNamespace(
                content="ok",
                response_metadata={
                    "token_usage": {"prompt_tokens": 11, "completion_tokens": 5},
                },
            )

    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_ANTHROPIC", True)
    monkeypatch.setattr(llm, "ChatAnthropic", lambda **kwargs: FakeLLM())
    llm.reset_cost_tracker()

    assert llm._invoke_api("hello", "api:test") == "ok"
    summary = llm.get_cost_summary()
    assert summary["input_tokens"] == 11
    assert summary["output_tokens"] == 5
    assert summary["usage_unknown_calls"] == 0
    assert llm.get_last_usage() == {"prompt_tokens": 11, "completion_tokens": 5}


def test_api_merges_partial_usage_metadata_sources(monkeypatch):
    class FakeLLM:
        def invoke(self, prompt, config):
            return SimpleNamespace(
                content="ok",
                usage_metadata={"input_tokens": 7},
                response_metadata={"token_usage": {"completion_tokens": 3}},
            )

    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_ANTHROPIC", True)
    monkeypatch.setattr(llm, "ChatAnthropic", lambda **kwargs: FakeLLM())
    llm.reset_cost_tracker()

    assert llm._invoke_api("hello", "api:test") == "ok"
    summary = llm.get_cost_summary()
    assert summary["input_tokens"] == 7
    assert summary["output_tokens"] == 3
    assert summary["usage_unknown_calls"] == 0


def test_api_partial_usage_is_recorded_but_flagged_unknown(monkeypatch):
    class FakeLLM:
        def invoke(self, prompt, config):
            return SimpleNamespace(
                content="ok",
                usage_metadata={"input_tokens": 9, "output_tokens": None},
            )

    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_ANTHROPIC", True)
    monkeypatch.setattr(llm, "ChatAnthropic", lambda **kwargs: FakeLLM())
    llm.reset_cost_tracker()

    assert llm._invoke_api("hello", "api:test") == "ok"
    summary = llm.get_cost_summary()
    assert summary["input_tokens"] == 9
    assert summary["output_tokens"] == 0
    assert summary["usage_unknown_calls"] == 1


def test_api_absent_usage_is_unknown(monkeypatch):
    class FakeLLM:
        def invoke(self, prompt, config):
            return SimpleNamespace(content="ok", response_metadata={})

    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_ANTHROPIC", True)
    monkeypatch.setattr(llm, "ChatAnthropic", lambda **kwargs: FakeLLM())
    llm.reset_cost_tracker()

    assert llm._invoke_api("hello", "api:test") == "ok"
    summary = llm.get_cost_summary()
    assert summary["calls"] == 1
    assert summary["input_tokens"] == 0
    assert summary["output_tokens"] == 0
    assert summary["usage_unknown_calls"] == 1


def test_anthropic_usage_includes_cache_tokens():
    input_tokens, output_tokens, usage_known = llm._anthropic_usage({
        "input_tokens": 10,
        "output_tokens": 4,
        "cache_creation_input_tokens": 100,
        "cache_read_input_tokens": 200,
    })
    assert (input_tokens, output_tokens, usage_known) == (310, 4, True)


def test_anthropic_usage_ignores_langchain_cache_breakdown():
    # ``input_token_details`` is a breakdown of ``input_tokens`` in LangChain's
    # UsageMetadata contract, so adding it would double count cached tokens.
    input_tokens, output_tokens, usage_known = llm._anthropic_usage({
        "input_tokens": 10,
        "output_tokens": 4,
        "input_token_details": {"cache_read": 7, "cache_creation": 3},
    })
    assert (input_tokens, output_tokens, usage_known) == (10, 4, True)


def test_anthropic_usage_sdk_object_with_none_cache_fields_is_known():
    # Raw Anthropic SDK ``Usage`` objects expose cache counters as ``None`` when
    # prompt caching is inactive; that must not mark the call unknown.
    usage = SimpleNamespace(
        input_tokens=12,
        output_tokens=5,
        cache_creation_input_tokens=None,
        cache_read_input_tokens=None,
    )
    assert llm._anthropic_usage(usage) == (12, 5, True)

    usage = SimpleNamespace(
        input_tokens=12,
        output_tokens=5,
        cache_creation_input_tokens=8,
        cache_read_input_tokens=None,
    )
    assert llm._anthropic_usage(usage) == (20, 5, True)


def test_anthropic_provider_sdk_usage_without_cache_is_known():
    provider = object.__new__(llm._AnthropicProvider)
    provider.model = "claude-test"
    provider.client = SimpleNamespace(
        messages=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=9,
                    output_tokens=2,
                    cache_creation_input_tokens=None,
                    cache_read_input_tokens=None,
                )
            )
        )
    )
    llm.reset_cost_tracker()

    provider.send([], "", [])
    summary = llm.get_cost_summary()
    assert summary["calls"] == 1
    assert summary["usage_unknown_calls"] == 0
    assert summary["input_tokens"] == 9
    assert summary["output_tokens"] == 2


_SDK_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _sdk_usage_model(**kwargs):
    """Build an SDK ``Usage`` instance, or skip when the version cannot.

    ``anthropic`` is not a declared dependency (it only arrives transitively via
    the optional ``api`` extra), so the installed SDK version — and therefore
    the shape of its ``Usage`` model — varies across environments.  These
    real-SDK tests must skip rather than fail when the installed version has no
    prompt-cache usage fields or rejects the keyword arguments.  The SDK-object
    *shape* the accounting code depends on is pinned by the ``SimpleNamespace``
    tests above, so skipping here loses no coverage.
    """
    try:
        import anthropic
    except ImportError as exc:
        # Any ImportError counts, not just ModuleNotFoundError: an installed but
        # broken SDK (missing transitive dependency) must also skip instead of
        # failing the suite.  ``pytest.importorskip`` re-raises non-module
        # ImportErrors on newer pytest versions, so it cannot be used here.
        pytest.skip(f"anthropic SDK is not importable: {exc}")
    usage_model = getattr(getattr(anthropic, "types", None), "Usage", None)
    if usage_model is None:
        pytest.skip("installed anthropic SDK exposes no anthropic.types.Usage")
    fields = getattr(usage_model, "model_fields", None)
    if fields is None:
        fields = getattr(usage_model, "__fields__", None)
    if fields is not None and not set(_SDK_USAGE_FIELDS) <= set(fields):
        pytest.skip("installed anthropic SDK Usage lacks prompt-cache fields")
    try:
        return usage_model(**kwargs)
    except (TypeError, ValueError) as exc:  # pydantic validation / signature change
        pytest.skip(f"installed anthropic SDK Usage rejected {kwargs}: {exc}")


def test_real_anthropic_sdk_usage_without_cache_is_known():
    """Use the installed SDK's Usage model, whose cache fields default to None."""
    usage = _sdk_usage_model(input_tokens=12, output_tokens=5)

    # The motivating bug: the cache counters always exist on the model but are
    # unset when caching is off, and an unset counter must not mark a fully
    # measured call unknown.
    cache_fields = (
        getattr(usage, "cache_creation_input_tokens", None),
        getattr(usage, "cache_read_input_tokens", None),
    )
    assert all(value in (None, 0) for value in cache_fields)
    assert llm._anthropic_usage(usage) == (12, 5, True)


def test_real_anthropic_sdk_usage_with_cache_is_known_and_added():
    usage = _sdk_usage_model(
        input_tokens=12,
        output_tokens=5,
        cache_creation_input_tokens=4,
        cache_read_input_tokens=6,
    )
    if (
        getattr(usage, "cache_creation_input_tokens", None),
        getattr(usage, "cache_read_input_tokens", None),
    ) != (4, 6):
        pytest.skip("installed anthropic SDK Usage dropped prompt-cache kwargs")
    assert llm._anthropic_usage(usage) == (22, 5, True)


def test_langchain_usage_adds_disjoint_cache_counters():
    # langchain-anthropic surfaces the raw Anthropic usage payload, where the
    # cache counters are disjoint from ``input_tokens``.
    response = SimpleNamespace(
        response_metadata={
            "usage": {
                "input_tokens": 10,
                "output_tokens": 4,
                "cache_read_input_tokens": 7,
            }
        }
    )
    assert llm._langchain_usage(response) == (17, 4)


def test_langchain_usage_does_not_double_count_breakdown_details():
    response = SimpleNamespace(
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 4,
            "input_token_details": {"cache_read": 7},
        }
    )
    assert llm._langchain_usage(response) == (10, 4)


def test_api_usage_metadata_cache_details_are_not_double_counted(monkeypatch):
    class FakeLLM:
        def invoke(self, prompt, config):
            return SimpleNamespace(
                content="ok",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "input_token_details": {"cache_read": 7},
                },
            )

    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_ANTHROPIC", True)
    monkeypatch.setattr(llm, "ChatAnthropic", lambda **kwargs: FakeLLM())
    llm.reset_cost_tracker()

    assert llm._invoke_api("hello", "api:test") == "ok"
    summary = llm.get_cost_summary()
    assert summary["input_tokens"] == 10
    assert summary["output_tokens"] == 4
    assert summary["usage_unknown_calls"] == 0


def test_claude_cli_partial_usage_is_recorded_but_unknown():
    llm.reset_cost_tracker()

    llm._parse_cli_json('{"result":"ok","usage":{"input_tokens":8}}', "claude")

    summary = llm.get_cost_summary()
    assert summary["input_tokens"] == 8
    assert summary["output_tokens"] == 0
    assert summary["usage_unknown_calls"] == 1


def test_gemini_cli_partial_usage_is_recorded_but_unknown():
    llm.reset_cost_tracker()

    llm._parse_cli_json(
        '{"response":"ok","stats":{"models":{"main":{"tokens":{"input":6}}}}}',
        "gemini",
    )

    summary = llm.get_cost_summary()
    assert summary["input_tokens"] == 6
    assert summary["output_tokens"] == 0
    assert summary["usage_unknown_calls"] == 1


def test_openai_usage_accepts_prompt_completion_field_names(monkeypatch):
    class FakeResponses:
        def create(self, **kwargs):
            return SimpleNamespace(
                output=[],
                usage=SimpleNamespace(prompt_tokens=13, completion_tokens=2),
            )

    monkeypatch.setattr(llm, "_HAS_OPENAI", True)
    monkeypatch.setattr(
        llm._openai_mod, "OpenAI", lambda: SimpleNamespace(responses=FakeResponses())
    )
    llm.reset_cost_tracker()

    assert llm._invoke_openai("hello", "openai:test") == ""
    summary = llm.get_cost_summary()
    assert summary["input_tokens"] == 13
    assert summary["output_tokens"] == 2
    assert summary["usage_unknown_calls"] == 0


def test_openai_missing_usage_is_unknown_not_measured_zero():
    provider = object.__new__(llm._OpenAIProvider)
    provider.model = "test"
    provider.client = SimpleNamespace(
        responses=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(output=[]))
    )
    llm.reset_cost_tracker()

    provider.send([], "", [])
    summary = llm.get_cost_summary()
    assert summary["calls"] == 1
    assert summary["usage_unknown_calls"] == 1


def test_record_cost_ignores_malformed_cost():
    llm.reset_cost_tracker()

    llm._record_cost("bad", 1, 2, "not-a-cost")

    summary = llm.get_cost_summary()
    assert summary["total_cost_usd"] == 0.0
    assert summary["input_tokens"] == 1
    assert summary["output_tokens"] == 2


@pytest.mark.parametrize("value", [0.0, 0, 1.5])
def test_valid_cost_accepts_non_negative_numbers(value):
    assert llm._valid_cost(value) is True


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), -1, -0.5, True, False, None, "1.0", [1]],
)
def test_valid_cost_rejects_non_finite_negative_and_non_numeric(value):
    assert llm._valid_cost(value) is False


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -2.5])
def test_record_cost_normalizes_non_finite_and_negative_cost(value):
    llm.reset_cost_tracker()

    llm._record_cost("bad", 1, 2, value)

    summary = llm.get_cost_summary()
    assert summary["total_cost_usd"] == 0.0
    assert summary["calls"] == 1
    assert summary["input_tokens"] == 1
    assert summary["output_tokens"] == 2


def test_langfuse_handler_initialization_is_thread_safe(monkeypatch):
    instances = []
    instances_lock = Lock()
    started = Barrier(8)

    class FakeHandler:
        pass

    def make_handler():
        handler = FakeHandler()
        with instances_lock:
            instances.append(handler)
        return handler

    monkeypatch.setattr(llm, "_HAS_LANGFUSE", True)
    monkeypatch.setattr(llm, "LangfuseCallbackHandler", make_handler)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_handler", None)
    monkeypatch.setattr(llm, "_langfuse_checked", False)

    def get_handler(_):
        started.wait()
        return llm._get_langfuse_handler()

    with ThreadPoolExecutor(max_workers=8) as executor:
        handlers = list(executor.map(get_handler, range(8)))

    assert len(instances) == 1
    assert all(handler is instances[0] for handler in handlers)


def test_langfuse_handler_is_cached_when_disabled(monkeypatch):
    monkeypatch.setattr(llm, "_HAS_LANGFUSE", False)
    monkeypatch.setattr(llm, "_langfuse_handler", None)
    monkeypatch.setattr(llm, "_langfuse_checked", False)

    assert llm._get_langfuse_handler() is None
    assert llm._langfuse_checked is True
