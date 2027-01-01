"""
Tests for langstate.adapters — validates the adapter protocol, registry,
and that compress() honours a user-supplied summarizer without touching
the network.

These tests do NOT hit any real backend. They inject a fake summarizer
callable to prove the wiring works deterministically. The live network
benches live in bench_adapters.py.
"""

import io
import json
import os

import pytest

from langstate.adapters import REGISTRY, AdapterUnavailable, anthropic, build, openai, probe
from langstate.compress import _count_messages_tokens, compress


def _corpus(n_turns: int = 10) -> list[dict]:
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    for i in range(n_turns):
        msgs.append({"role": "user",      "content": f"user turn {i}: fact-{i} matters."})
        msgs.append({"role": "assistant", "content": f"assistant turn {i}: got it."})
    return msgs


def test_registry_has_three_production_adapters():
    assert set(REGISTRY) == {"local", "openai", "anthropic"}
    labels = {name: REGISTRY[name][0] for name in REGISTRY}
    assert "qwen3:4b" in labels["local"]
    assert labels["openai"] == "gpt-6-luna"
    assert "claude-haiku-4-5" in labels["anthropic"]


@pytest.fixture
def openai_requests(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return io.BytesIO(b'{"choices":[{"message":{"content":"  summary  "}}]}')

    monkeypatch.setattr("langstate.adapters.urllib.request.urlopen", fake_urlopen)
    return requests


def test_build_openai_sends_luna_chat_completions_request(monkeypatch, openai_requests):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    assert build("openai")("Summarize this") == "summary"

    (request, timeout), = openai_requests
    assert request.full_url == "https://api.openai.com/v1/chat/completions"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer test-key"
    assert request.get_header("Content-type") == "application/json"
    assert timeout == 120
    assert json.loads(request.data) == {
        "model": "gpt-6-luna",
        "messages": [
            {
                "role": "developer",
                "content": "Respond directly. Do not think or reason. Just output the summary.",
            },
            {"role": "user", "content": "Summarize this"},
        ],
        "temperature": 0.2,
        "reasoning_effort": "none",
        "max_completion_tokens": 4000,
    }


def test_openai_preserves_explicit_custom_model_and_endpoint(openai_requests):
    url = "https://gateway.example/v1/chat/completions"
    summarize = openai(
        model="custom-chat",
        api_key="gateway-key",
        url=url,
        max_tokens=250,
        temperature=0.7,
        timeout=8,
    )

    assert summarize("Summarize this") == "summary"

    (request, timeout), = openai_requests
    assert request.full_url == url
    assert request.get_header("Authorization") == "Bearer gateway-key"
    assert timeout == 8
    assert json.loads(request.data) == {
        "model": "custom-chat",
        "messages": [
            {
                "role": "system",
                "content": "Respond directly. Do not think or reason. Just output the summary.",
            },
            {"role": "user", "content": "Summarize this"},
        ],
        "temperature": 0.7,
        "max_tokens": 250,
    }


def test_build_openai_without_key_raises_adapter_unavailable():
    saved = os.environ.pop("OPENAI_API_KEY", None)
    try:
        try:
            build("openai")
        except AdapterUnavailable as e:
            assert "OPENAI_API_KEY" in str(e)
        else:
            raise AssertionError("expected AdapterUnavailable when key absent")
    finally:
        if saved is not None:
            os.environ["OPENAI_API_KEY"] = saved


def test_build_anthropic_without_key_raises_adapter_unavailable():
    saved = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        try:
            build("anthropic")
        except AdapterUnavailable as e:
            assert "ANTHROPIC_API_KEY" in str(e)
        else:
            raise AssertionError("expected AdapterUnavailable when key absent")
    finally:
        if saved is not None:
            os.environ["ANTHROPIC_API_KEY"] = saved


def test_build_anthropic_sends_messages_request_and_joins_text_blocks(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return io.BytesIO(
            json.dumps(
                {
                    "content": [
                        {"type": "thinking", "thinking": "ignored"},
                        {"type": "text", "text": "  first part "},
                        {"type": "tool_use", "name": "noop"},
                        {"type": "text", "text": "second part  "},
                    ]
                }
            ).encode()
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setattr("langstate.adapters.urllib.request.urlopen", fake_urlopen)

    assert build("anthropic")("Summarize this") == "first part second part"

    (request, timeout), = requests
    assert request.full_url == "https://api.anthropic.com/v1/messages"
    assert request.get_method() == "POST"
    assert request.get_header("X-api-key") == "test-anthropic-key"
    assert request.get_header("Anthropic-version") == "2023-06-01"
    assert request.get_header("Content-type") == "application/json"
    assert timeout == 120
    assert json.loads(request.data) == {
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 4000,
        "temperature": 0.2,
        "system": "Respond directly. Do not think or reason. Just output the summary.",
        "messages": [{"role": "user", "content": "Summarize this"}],
    }


def test_anthropic_preserves_explicit_overrides(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return io.BytesIO(b'{"content":[{"type":"text","text":"  custom summary  "}]}')

    monkeypatch.setattr("langstate.adapters.urllib.request.urlopen", fake_urlopen)

    summarize = anthropic(
        model="custom-claude",
        api_key="override-key",
        url="https://gateway.example/v1/messages",
        max_tokens=300,
        temperature=0.6,
        timeout=9,
    )
    assert summarize("Summarize this") == "custom summary"

    (request, timeout), = requests
    assert request.full_url == "https://gateway.example/v1/messages"
    assert request.get_header("X-api-key") == "override-key"
    assert timeout == 9
    assert json.loads(request.data) == {
        "model": "custom-claude",
        "max_tokens": 300,
        "temperature": 0.6,
        "system": "Respond directly. Do not think or reason. Just output the summary.",
        "messages": [{"role": "user", "content": "Summarize this"}],
    }


def test_anthropic_no_text_blocks_raises_runtime_error(monkeypatch):
    def fake_urlopen(request, timeout):
        return io.BytesIO(b'{"content":[{"type":"thinking","thinking":"only thinking"}]}')

    monkeypatch.setattr("langstate.adapters.urllib.request.urlopen", fake_urlopen)

    summarize = anthropic(api_key="test-anthropic-key")
    with pytest.raises(RuntimeError, match="no text blocks"):
        summarize("Summarize this")


def test_compress_accepts_custom_summarizer_without_network():
    calls = []

    def fake(prompt: str) -> str:
        calls.append(prompt)
        return "- fact-0 matters\n- fact-1 matters\n- remaining facts preserved"

    msgs = _corpus(10)
    compressed = compress(msgs, summarizer=fake)
    assert len(calls) == 1
    scaffold = next(
        (m for m in compressed if m["role"] == "system" and "SCAFFOLD STATE" in m.get("content", "")),
        None,
    )
    assert scaffold is not None
    assert "fact-0" in scaffold["content"]


def test_compress_below_threshold_skips_summarizer():
    calls = []

    def fake(prompt: str) -> str:
        calls.append(prompt)
        return "should-not-run"

    msgs = _corpus(3)
    out = compress(msgs, summarizer=fake)
    assert calls == []
    assert out == msgs


def test_compress_reduces_tokens_with_custom_summarizer():
    def fake(prompt: str) -> str:
        return "scaffold: all facts preserved in this terse state summary."

    msgs = _corpus(15)
    before = _count_messages_tokens(msgs)
    out = compress(msgs, summarizer=fake)
    after = _count_messages_tokens(out)
    assert after < before


def test_probe_of_unavailable_returns_structured_failure():
    saved = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        r = probe("anthropic")
        assert r["name"] == "anthropic"
        assert r["available"] is False
        assert "ANTHROPIC_API_KEY" in r["reason"]
        assert r["latency_ms"] is None
    finally:
        if saved is not None:
            os.environ["ANTHROPIC_API_KEY"] = saved
