from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock
from types import ModuleType, SimpleNamespace
import os
import logging
import socket
import subprocess
import sys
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

    if llm._openai_mod is None:
        from types import ModuleType
        fake = ModuleType("openai")
        fake.OpenAI = None
        monkeypatch.setattr(llm, "_openai_mod", fake)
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

    if llm._openai_mod is None:
        from types import ModuleType
        fake = ModuleType("openai")
        fake.OpenAI = None
        monkeypatch.setattr(llm, "_openai_mod", fake)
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
    fake_mod = SimpleNamespace(OpenAI=lambda: SimpleNamespace(responses=FakeResponses()))
    monkeypatch.setattr(llm, "_openai_mod", fake_mod)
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


def test_langfuse_handler_constructor_failure_is_caught(monkeypatch):
    calls = []

    def make_handler():
        calls.append(True)
        raise RuntimeError("langfuse init failed")

    monkeypatch.setattr(llm, "_HAS_LANGFUSE", True)
    monkeypatch.setattr(llm, "LangfuseCallbackHandler", make_handler)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_handler", None)
    monkeypatch.setattr(llm, "_langfuse_checked", False)

    assert llm._get_langfuse_handler() is None
    assert llm._langfuse_checked is True
    assert llm._get_langfuse_handler() is None
    assert len(calls) == 1


def test_invoke_api_succeeds_when_langfuse_handler_construction_fails(monkeypatch):
    def make_handler():
        raise RuntimeError("langfuse init failed")

    class FakeLLM:
        def __init__(self, **kwargs):
            pass

        def invoke(self, prompt, config=None):
            assert "callbacks" not in (config or {})
            return SimpleNamespace(
                content="ok",
                response_metadata={},
                usage_metadata={"input_tokens": 1, "output_tokens": 1},
            )

    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_ANTHROPIC", True)
    monkeypatch.setattr(llm, "ChatAnthropic", FakeLLM)
    monkeypatch.setattr(llm, "_HAS_LANGFUSE", True)
    monkeypatch.setattr(llm, "LangfuseCallbackHandler", make_handler)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_handler", None)
    monkeypatch.setattr(llm, "_langfuse_checked", False)
    monkeypatch.setattr(llm, "_record_cost", lambda *args, **kwargs: None)

    assert llm._invoke_api("hello", "api:claude-sonnet", timeout=10) == "ok"


def _fake_importlib(import_module):
    """Patch a *copy* of the importlib interface rather than the stdlib module."""
    return SimpleNamespace(import_module=import_module)


def test_optional_import_returns_none_for_absent_package(monkeypatch):
    def missing(name, package=None):
        raise ImportError(f"No module named '{name}'", name=name)

    monkeypatch.setattr(llm, "importlib", _fake_importlib(missing))

    assert llm._optional_import("langchain_anthropic", "ChatAnthropic") is None
    assert llm._optional_import(
        "langchain_google_vertexai.model_garden", "ChatAnthropicVertex"
    ) is None


def test_optional_import_surfaces_missing_submodule_as_version_mismatch(monkeypatch):
    # `langfuse.langchain` only exists on langfuse 3.x; on 2.x the parent
    # package imports fine but the submodule does not.  That is a version
    # mismatch, so it must be reported instead of being read as "absent".
    def import_module(name, package=None):
        if name == "langfuse":
            return SimpleNamespace()
        raise ImportError(
            "No module named 'langfuse.langchain'", name="langfuse.langchain"
        )

    monkeypatch.setattr(llm, "importlib", _fake_importlib(import_module))

    with pytest.raises(ImportError, match="langfuse.langchain is installed but failed"):
        llm._optional_import("langfuse.langchain", "CallbackHandler")


def test_optional_import_treats_missing_parent_package_as_absent(monkeypatch):
    # When the parent package is absent too, the whole optional package is
    # simply not installed and must degrade to None.
    def import_module(name, package=None):
        raise ImportError(
            f"No module named '{name.split('.')[0]}'", name=name.split(".")[0]
        )

    monkeypatch.setattr(llm, "importlib", _fake_importlib(import_module))

    assert (
        llm._optional_import(
            "langchain_google_vertexai.model_garden", "ChatAnthropicVertex"
        )
        is None
    )


def test_optional_import_surfaces_missing_transitive_dependency(monkeypatch):
    def broken(name, package=None):
        raise ImportError(
            "cannot import name 'Client' from 'anthropic'", name="anthropic"
        )

    monkeypatch.setattr(llm, "importlib", _fake_importlib(broken))

    with pytest.raises(ImportError, match="langchain_anthropic is installed but failed"):
        llm._optional_import("langchain_anthropic", "ChatAnthropic")


def test_optional_import_surfaces_import_error_without_name(monkeypatch):
    def broken(name, package=None):
        raise ImportError("something went wrong")

    monkeypatch.setattr(llm, "importlib", _fake_importlib(broken))

    with pytest.raises(ImportError, match="is installed but failed to import"):
        llm._optional_import("openai")


def test_optional_import_surfaces_missing_attribute(monkeypatch):
    monkeypatch.setattr(
        llm,
        "importlib",
        _fake_importlib(lambda name, package=None: SimpleNamespace()),
    )

    with pytest.raises(ImportError, match="does not provide 'ChatAnthropic'"):
        llm._optional_import("langchain_anthropic", "ChatAnthropic")


def test_optional_import_normalizes_non_import_error_failure(monkeypatch):
    # A broken install does not have to raise ImportError: a missing shared
    # library raises OSError, a broken __init__ can raise anything at all.
    def broken(name, package=None):
        raise OSError("libfoo.so: cannot open shared object file")

    monkeypatch.setattr(llm, "importlib", _fake_importlib(broken))

    with pytest.raises(ImportError, match="is installed but failed to import") as error:
        llm._optional_import("langchain_anthropic", "ChatAnthropic")
    assert "libfoo.so" in str(error.value)
    assert isinstance(error.value.__cause__, OSError)


def test_optional_import_does_not_misread_internal_attribute_error(monkeypatch):
    # An AttributeError raised *inside* the imported module must not be
    # reported as "does not provide <attribute>".
    def broken(name, package=None):
        raise AttributeError("'NoneType' object has no attribute 'foo'")

    monkeypatch.setattr(llm, "importlib", _fake_importlib(broken))

    with pytest.raises(ImportError, match="is installed but failed to import"):
        llm._optional_import("langchain_anthropic", "ChatAnthropic")


def test_optional_import_or_warn_degrades_instead_of_breaking_import(monkeypatch, caplog):
    def broken(name, package=None):
        raise ImportError(
            "cannot import name 'Client' from 'anthropic'", name="anthropic"
        )

    monkeypatch.setattr(llm, "importlib", _fake_importlib(broken))
    monkeypatch.setattr(llm, "_optional_import_failures", {})

    with caplog.at_level("WARNING", logger="worker_bee.llm"):
        assert llm._optional_import_or_warn("langchain_anthropic", "ChatAnthropic") is None
    assert "optional dependency unavailable" in caplog.text
    # The cause is remembered so the use-time error can explain itself.
    assert "langchain_anthropic" in llm._optional_import_failures


def test_optional_import_or_warn_degrades_on_non_import_error(monkeypatch, caplog):
    # A broken install that raises something other than ImportError must also
    # degrade instead of breaking `import worker_bee.llm`.
    def broken(name, package=None):
        raise RuntimeError("plugin initialisation failed")

    monkeypatch.setattr(llm, "importlib", _fake_importlib(broken))
    monkeypatch.setattr(llm, "_optional_import_failures", {})

    with caplog.at_level("WARNING", logger="worker_bee.llm"):
        assert (
            llm._optional_import_or_warn("langchain_anthropic", "ChatAnthropic")
            is None
        )
    assert "optional dependency unavailable" in caplog.text
    recorded = llm._optional_import_failures["langchain_anthropic"]
    assert isinstance(recorded, ImportError)
    assert "plugin initialisation failed" in str(recorded)


def test_absent_optional_dependency_fails_at_use_time_with_install_hint(monkeypatch):
    # A missing `openai` package makes the capability flag false; the error
    # surfaces when the backend is used, not when the module is imported.
    monkeypatch.setattr(llm, "_HAS_OPENAI", False)
    monkeypatch.setattr(llm, "_optional_import_failures", {})

    with pytest.raises(ImportError, match="pip install openai") as error:
        llm._invoke_openai("hello", "openai:test")
    assert "failed to import" not in str(error.value)


def test_broken_optional_dependency_fails_at_use_time_with_cause(monkeypatch):
    # An installed-but-broken package also fails at use time, but the message
    # keeps the underlying cause instead of telling the operator to reinstall.
    monkeypatch.setattr(llm, "_HAS_OPENAI", False)
    monkeypatch.setattr(
        llm,
        "_optional_import_failures",
        {
            "openai": ImportError(
                "openai is installed but failed to import: cannot import name 'Client'"
            )
        },
    )

    with pytest.raises(ImportError, match="pip install openai") as error:
        llm._invoke_openai("hello", "openai:test")
    assert "failed to import" in str(error.value)


def _run_import_worker_llm(
    tmp_path, stubs: dict[str, str], code: str | None = None
) -> subprocess.CompletedProcess:
    """Import worker_bee.llm in a subprocess with stubbed optional packages."""
    stub_root = tmp_path / "stubs"
    for module, source in stubs.items():
        module_path = stub_root.joinpath(*module.split("."))
        module_path.mkdir(parents=True, exist_ok=True)
        (module_path / "__init__.py").write_text(source)

    env = dict(os.environ)
    # Prepend the stubs but keep whatever the test runner needs on PYTHONPATH.
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{stub_root}{os.pathsep}{existing}" if existing else str(stub_root)
    )
    return subprocess.run(
        [
            sys.executable,
            "-c",
            code
            or "import worker_bee.llm as m; print(m._HAS_LANGCHAIN_ANTHROPIC)",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).resolve().parents[1]),
        # A misbehaving optional package must not hang the suite.
        timeout=60,
    )


def test_import_succeeds_when_optional_packages_are_absent(tmp_path):
    stubs = {
        "langchain_anthropic": (
            "raise ImportError(\"No module named 'langchain_anthropic'\","
            " name='langchain_anthropic')\n"
        ),
        "langchain_google_vertexai": (
            "raise ImportError(\"No module named 'langchain_google_vertexai'\","
            " name='langchain_google_vertexai')\n"
        ),
        "langfuse": (
            "raise ImportError(\"No module named 'langfuse'\", name='langfuse')\n"
        ),
        "openai": (
            "raise ImportError(\"No module named 'openai'\", name='openai')\n"
        ),
    }

    result = _run_import_worker_llm(tmp_path, stubs)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_import_succeeds_when_optional_package_is_installed_but_broken(tmp_path):
    # A broken optional install only disables that backend; it must not make
    # worker_bee.llm (and every CLI-only entry point) unimportable.
    stubs = {
        "langchain_anthropic": (
            "raise ImportError(\"cannot import name 'Client' from 'anthropic'\","
            " name='anthropic')\n"
        ),
    }

    result = _run_import_worker_llm(tmp_path, stubs)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_import_succeeds_when_optional_package_raises_non_import_error(tmp_path):
    # A broken install may raise anything at import time (a missing shared
    # library gives OSError, a misbehaving plugin gives RuntimeError).  That
    # must disable the backend, not make worker_bee.llm unimportable.
    stubs = {
        "langchain_anthropic": (
            "raise RuntimeError('plugin initialisation failed')\n"
        ),
    }

    result = _run_import_worker_llm(tmp_path, stubs)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_broken_optional_dependency_still_fails_loudly_at_use_time(tmp_path):
    # The failure is deferred, not swallowed: using the backend reports both
    # the install hint and the underlying reason.
    stubs = {
        "langchain_anthropic": (
            "raise ImportError(\"cannot import name 'Client' from 'anthropic'\","
            " name='anthropic')\n"
        ),
    }

    result = _run_import_worker_llm(
        tmp_path,
        stubs,
        code=(
            "import worker_bee.llm as m\n"
            "try:\n"
            "    m.invoke_model('hi', 'api:test')\n"
            "except ImportError as exc:\n"
            "    print(exc)\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit(1)\n"
        ),
    )

    assert result.returncode == 0, result.stderr
    assert "pip install" in result.stdout
    assert "failed to import" in result.stdout


class FakeGeneration:
    def __init__(self):
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)


class FakeLangfuseClient:
    """Minimal Langfuse v3-style client recording generations."""

    def __init__(self):
        self.generations = []

    def start_as_current_generation(self, **kwargs):
        generation = FakeGeneration()
        generation.kwargs = kwargs
        self.generations.append(generation)

        class Scope:
            def __enter__(self_inner):
                return generation

            def __exit__(self_inner, *args):
                return False

        return Scope()


def _enable_fake_langfuse(monkeypatch, client):
    """Point the Langfuse SDK import and enablement gate at a fake client."""
    module = ModuleType("langfuse")
    module.Langfuse = lambda: client
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setattr(llm, "_HAS_LANGFUSE", True)
    monkeypatch.setattr(llm, "LangfuseCallbackHandler", lambda: object())
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_handler", None)
    monkeypatch.setattr(llm, "_langfuse_checked", False)
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)
    monkeypatch.setattr(llm, "_langfuse_client_warned", False)
    monkeypatch.setattr(llm, "_langfuse_client_retry_after", 0.0)


def test_cli_invocation_is_traced_to_langfuse(monkeypatch):
    client = FakeLangfuseClient()
    _enable_fake_langfuse(monkeypatch, client)

    class Result:
        returncode = 0
        stdout = '{"result": "ok", "usage": {"input_tokens": 2, "output_tokens": 3}}'
        stderr = ""

    monkeypatch.setattr(llm, "resolve_model_cmd", lambda model: ["claude"])
    monkeypatch.setattr(llm.shutil, "which", lambda binary: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **k: Result())

    assert llm.invoke_model("hello", "claude") == "ok"

    assert len(client.generations) == 1
    generation = client.generations[0]
    assert generation.kwargs["input"] == "hello"
    assert generation.kwargs["model"] == "claude"
    assert generation.updates[-1]["output"] == "ok"
    assert generation.updates[-1]["usage_details"] == {"input": 2, "output": 3}


def test_cli_failure_is_traced_to_langfuse(monkeypatch):
    client = FakeLangfuseClient()
    _enable_fake_langfuse(monkeypatch, client)

    class Result:
        returncode = 1
        stdout = ""
        stderr = "boom"

    monkeypatch.setattr(llm, "resolve_model_cmd", lambda model: ["claude"])
    monkeypatch.setattr(llm.shutil, "which", lambda binary: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **k: Result())

    with pytest.raises(RuntimeError, match="boom"):
        llm.invoke_model("hello", "claude")

    assert len(client.generations) == 1
    assert client.generations[0].updates[-1]["level"] == "ERROR"


def test_ollama_invocation_is_traced_to_langfuse(monkeypatch):
    client = FakeLangfuseClient()
    _enable_fake_langfuse(monkeypatch, client)

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"response":"ok","prompt_eval_count":4,"eval_count":5}'

    monkeypatch.setattr(
        llm.urllib.request, "urlopen", lambda request, timeout: FakeResponse()
    )

    assert llm.invoke_model("hello", "ollama:test") == "ok"

    assert len(client.generations) == 1
    generation = client.generations[0]
    assert generation.updates[-1]["output"] == "ok"
    assert generation.updates[-1]["usage_details"] == {"input": 4, "output": 5}


def test_cli_tracing_failure_does_not_break_invocation(monkeypatch):
    class ExplodingClient:
        def start_as_current_generation(self, **kwargs):
            raise RuntimeError("langfuse down")

    _enable_fake_langfuse(monkeypatch, ExplodingClient())

    class Result:
        returncode = 0
        stdout = '{"result": "ok"}'
        stderr = ""

    monkeypatch.setattr(llm, "resolve_model_cmd", lambda model: ["claude"])
    monkeypatch.setattr(llm.shutil, "which", lambda binary: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **k: Result())

    assert llm.invoke_model("hello", "claude") == "ok"


def test_cli_tracing_supports_langfuse_v2_client(monkeypatch):
    ended = []

    class FakeV2Generation:
        def end(self, **kwargs):
            ended.append(kwargs)

    class FakeV2Client:
        def trace(self, **kwargs):
            return SimpleNamespace(generation=lambda **kwargs: FakeV2Generation())

    _enable_fake_langfuse(monkeypatch, FakeV2Client())

    class Result:
        returncode = 0
        stdout = '{"result": "ok", "usage": {"input_tokens": 1, "output_tokens": 2}}'
        stderr = ""

    monkeypatch.setattr(llm, "resolve_model_cmd", lambda model: ["claude"])
    monkeypatch.setattr(llm.shutil, "which", lambda binary: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **k: Result())

    assert llm.invoke_model("hello", "claude") == "ok"
    assert ended[-1]["output"] == "ok"


def test_cli_invocation_skips_tracing_without_langfuse(monkeypatch):
    monkeypatch.setattr(llm, "_HAS_LANGFUSE", False)
    monkeypatch.setattr(llm, "_langfuse_handler", None)
    monkeypatch.setattr(llm, "_langfuse_checked", False)
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)

    class Result:
        returncode = 0
        stdout = '{"result": "ok"}'
        stderr = ""

    monkeypatch.setattr(llm, "resolve_model_cmd", lambda model: ["claude"])
    monkeypatch.setattr(llm.shutil, "which", lambda binary: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **k: Result())

    assert llm.invoke_model("hello", "claude") == "ok"
    assert llm._get_langfuse_client() is None


def test_cli_tracing_works_without_langchain_callback_handler(monkeypatch):
    """A CLI-only install (langfuse SDK but no langfuse.langchain) still traces."""
    client = FakeLangfuseClient()
    _enable_fake_langfuse(monkeypatch, client)
    # Simulate `from langfuse.langchain import CallbackHandler` failing.
    monkeypatch.setattr(llm, "_HAS_LANGFUSE", False)
    monkeypatch.setattr(llm, "LangfuseCallbackHandler", None)

    class Result:
        returncode = 0
        stdout = '{"result": "ok", "usage": {"input_tokens": 6, "output_tokens": 7}}'
        stderr = ""

    monkeypatch.setattr(llm, "resolve_model_cmd", lambda model: ["claude"])
    monkeypatch.setattr(llm.shutil, "which", lambda binary: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **k: Result())

    assert llm.invoke_model("hello", "claude") == "ok"
    # The callback handler stays disabled, but the SDK client does not.
    assert llm._get_langfuse_handler() is None
    assert len(client.generations) == 1
    assert client.generations[0].updates[-1]["usage_details"] == {
        "input": 6,
        "output": 7,
    }


def test_langfuse_client_prefers_shared_sdk_client(monkeypatch):
    """Tracing reuses the SDK's shared client instead of a second Langfuse()."""
    module = ModuleType("langfuse")
    shared = FakeLangfuseClient()
    constructed = []

    module.get_client = lambda: shared
    module.Langfuse = lambda: constructed.append(object())
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)

    assert llm._get_langfuse_client() is shared
    assert constructed == []


def test_langfuse_client_falls_back_to_langfuse_constructor(monkeypatch):
    """Langfuse v2 has no get_client(); the constructor is the fallback."""
    module = ModuleType("langfuse")
    client = FakeLangfuseClient()
    module.Langfuse = lambda: client
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)

    assert llm._get_langfuse_client() is client


def test_langfuse_client_falls_back_when_shared_client_uninitialized(monkeypatch):
    """get_client() raising (uninitialized v3 singleton) still traces."""

    def uninitialized():
        raise RuntimeError("client not initialized")

    client = FakeLangfuseClient()
    module = ModuleType("langfuse")
    module.get_client = uninitialized
    module.Langfuse = lambda: client
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)

    assert llm._get_langfuse_client() is client


def test_langfuse_client_construction_failure_is_not_cached(monkeypatch):
    """A transient SDK failure must not disable tracing for the process."""
    client = FakeLangfuseClient()
    attempts = []

    def build():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("transient network failure")
        return client

    module = ModuleType("langfuse")
    module.Langfuse = build
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)
    monkeypatch.setattr(llm, "_langfuse_client_warned", False)
    monkeypatch.setattr(llm, "_langfuse_client_retry_after", 0.0)

    assert llm._get_langfuse_client() is None
    assert llm._langfuse_client_checked is False

    # Once the retry cooldown elapses the next call retries and succeeds
    # rather than staying disabled for the process lifetime.
    monkeypatch.setattr(llm, "_langfuse_client_retry_after", 0.0)
    assert llm._get_langfuse_client() is client
    assert llm._langfuse_client_checked is True
    assert len(attempts) == 2


def test_langfuse_client_failure_backs_off_before_retrying(monkeypatch):
    """A persistent construction failure must not be retried on every call."""
    attempts = []

    def build():
        attempts.append(1)
        raise RuntimeError("still down")

    module = ModuleType("langfuse")
    module.Langfuse = build
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)
    monkeypatch.setattr(llm, "_langfuse_client_warned", False)
    monkeypatch.setattr(llm, "_langfuse_client_retry_after", 0.0)

    assert llm._get_langfuse_client() is None
    assert len(attempts) == 1
    assert llm._langfuse_client_retry_after > 0

    # Within the cooldown no construction is attempted.
    for _ in range(3):
        assert llm._get_langfuse_client() is None
    assert len(attempts) == 1
    assert llm._langfuse_client_checked is False


def test_langfuse_client_broken_sdk_import_is_cached_as_disabled(
    monkeypatch, caplog
):
    """A non-ImportError from `import langfuse` must not escape or repeat."""
    import builtins

    original_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "langfuse":
            raise RuntimeError("broken install")
        return original_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "langfuse", raising=False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)
    monkeypatch.setattr(llm, "_langfuse_client_warned", False)
    monkeypatch.setattr(llm, "_langfuse_client_retry_after", 0.0)
    monkeypatch.setattr(builtins, "__import__", broken_import)

    with caplog.at_level(logging.WARNING, logger="worker_bee.llm"):
        assert llm._get_langfuse_client() is None

    assert llm._langfuse_client_checked is True
    assert llm._langfuse_client is None
    assert any(
        "langfuse SDK unavailable" in record.getMessage()
        for record in caplog.records
    )


def test_langfuse_client_failure_warns_only_once(monkeypatch, caplog):
    """Repeated transient failures must not flood the logs."""

    def build():
        raise RuntimeError("still down")

    module = ModuleType("langfuse")
    module.Langfuse = build
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)
    monkeypatch.setattr(llm, "_langfuse_client_warned", False)

    with caplog.at_level(logging.WARNING, logger="worker_bee.llm"):
        for _ in range(3):
            # Clear the retry cooldown so each call really re-attempts
            # construction and the warn-once logic is what suppresses output.
            monkeypatch.setattr(llm, "_langfuse_client_retry_after", 0.0)
            assert llm._get_langfuse_client() is None

    warnings = [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING
        and "Langfuse client unavailable" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_langfuse_client_missing_public_key_is_cached_as_disabled(monkeypatch):
    """Without a public key the gate is definitive, so the miss is cached."""
    module = ModuleType("langfuse")
    module.Langfuse = lambda: FakeLangfuseClient()
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)

    assert llm._get_langfuse_client() is None
    assert llm._langfuse_client_checked is True


def test_langfuse_client_missing_sdk_is_cached_as_disabled(monkeypatch):
    """A missing langfuse package disables tracing once, not per call."""
    monkeypatch.setitem(sys.modules, "langfuse", None)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)

    assert llm._get_langfuse_client() is None
    assert llm._langfuse_client_checked is True


def test_unknown_usage_is_not_reported_as_measured_zero(monkeypatch):
    """Failed CLI calls must not be traced as 0/0 measured tokens."""
    client = FakeLangfuseClient()
    _enable_fake_langfuse(monkeypatch, client)

    class Result:
        returncode = 1
        stdout = ""
        stderr = "boom"

    monkeypatch.setattr(llm, "resolve_model_cmd", lambda model: ["claude"])
    monkeypatch.setattr(llm.shutil, "which", lambda binary: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **k: Result())

    with pytest.raises(RuntimeError, match="boom"):
        llm.invoke_model("hello", "claude")

    assert client.generations[0].updates[-1]["usage_details"] is None


def test_error_trace_does_not_reuse_stale_usage(monkeypatch):
    """A failed call must not report usage recorded by an earlier call."""
    client = FakeLangfuseClient()
    _enable_fake_langfuse(monkeypatch, client)

    # Simulate a prior successful call having left known usage in context.
    llm._record_cost("claude", 5, 6, 0.0)

    llm._trace_cli_call(
        "claude", "hello", error=RuntimeError("boom"), usage_known=False
    )

    assert client.generations[-1].updates[-1]["usage_details"] is None
    assert client.generations[-1].updates[-1]["level"] == "ERROR"


def test_cli_tracing_reports_provider_metadata(monkeypatch):
    """Ollama traces are labelled as ollama, CLI subprocesses as cli."""
    client = FakeLangfuseClient()
    _enable_fake_langfuse(monkeypatch, client)

    class Result:
        returncode = 0
        stdout = '{"result": "ok"}'
        stderr = ""

    monkeypatch.setattr(llm, "resolve_model_cmd", lambda model: ["claude"])
    monkeypatch.setattr(llm.shutil, "which", lambda binary: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **k: Result())
    assert llm.invoke_model("hello", "claude") == "ok"

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"response":"ok","prompt_eval_count":1,"eval_count":2}'

    monkeypatch.setattr(
        llm.urllib.request, "urlopen", lambda request, timeout: FakeResponse()
    )
    assert llm.invoke_model("hello", "ollama:test") == "ok"

    assert client.generations[0].kwargs["metadata"]["provider"] == "cli"
    assert client.generations[1].kwargs["metadata"]["provider"] == "ollama"


def test_openai_invocation_is_traced_to_langfuse(monkeypatch):
    client = FakeLangfuseClient()
    _enable_fake_langfuse(monkeypatch, client)

    response = SimpleNamespace(
        output=[SimpleNamespace(
            type="message",
            content=[SimpleNamespace(text="ok")],
        )],
        usage=SimpleNamespace(input_tokens=8, output_tokens=9),
    )
    monkeypatch.setattr(llm, "_HAS_OPENAI", True)
    monkeypatch.setattr(
        llm,
        "_openai_mod",
        SimpleNamespace(
            OpenAI=lambda: SimpleNamespace(
                responses=SimpleNamespace(create=lambda **kw: response)
            )
        ),
    )

    assert llm.invoke_model("hello", "openai:gpt-test") == "ok"

    assert len(client.generations) == 1
    generation = client.generations[0]
    assert generation.kwargs["metadata"]["provider"] == "openai"
    assert generation.updates[-1]["output"] == "ok"
    assert generation.updates[-1]["usage_details"] == {"input": 8, "output": 9}


def test_openai_failure_is_traced_to_langfuse(monkeypatch):
    client = FakeLangfuseClient()
    _enable_fake_langfuse(monkeypatch, client)

    def create(**kwargs):
        raise ValueError("bad request")

    monkeypatch.setattr(llm, "_HAS_OPENAI", True)
    monkeypatch.setattr(
        llm,
        "_openai_mod",
        SimpleNamespace(
            OpenAI=lambda: SimpleNamespace(
                responses=SimpleNamespace(create=create)
            )
        ),
    )

    with pytest.raises(RuntimeError, match="bad request"):
        llm.invoke_model("hello", "openai:gpt-test")

    assert len(client.generations) == 1
    assert client.generations[0].updates[-1]["level"] == "ERROR"
    assert client.generations[0].updates[-1]["usage_details"] is None


def test_langfuse_env_and_caches_are_isolated_between_tests(monkeypatch):
    """Ambient Langfuse configuration must not leak into model-invoking tests.

    The autouse fixture in tests/conftest.py neutralizes ``LANGFUSE_PUBLIC_KEY``
    and resets the module-level caches, so a developer or CI machine with
    Langfuse installed and configured cannot emit real network traces.
    """
    assert "LANGFUSE_PUBLIC_KEY" not in os.environ
    assert llm._langfuse_handler is None
    assert llm._langfuse_checked is False
    assert llm._langfuse_client is None
    assert llm._langfuse_client_checked is False
    assert llm._langfuse_client_warned is False

    # The SDK client is gated only on the public key, not on the handler.
    monkeypatch.setattr(llm, "_HAS_LANGFUSE", True)
    monkeypatch.setattr(llm, "LangfuseCallbackHandler", lambda: object())
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)
    assert llm._get_langfuse_client() is None

