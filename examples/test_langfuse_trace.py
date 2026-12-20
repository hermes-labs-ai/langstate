"""Offline check with the real Langfuse SDK and scripted Ollama responses."""

import json
from types import SimpleNamespace

import pytest


def test_trace(monkeypatch):
    pytest.importorskip("langfuse")
    pytest.importorskip("ollama")
    import langfuse_trace as demo
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    calls = []

    def chat(self, *, model, messages, options):
        calls.append(messages)
        return SimpleNamespace(
            message=SimpleNamespace(
                content=["baseline", "Kestrel on May 5", "answer"][len(calls) - 1]
            ),
            done_reason="stop",
            prompt_eval_count=10 * len(calls),
            eval_count=len(calls),
        )

    monkeypatch.setattr(demo.Client, "chat", chat)
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key="test-demo",
        secret_key="test-demo",
        base_url="http://127.0.0.1:1",
        span_exporter=exporter,
    )
    try:
        report = demo.compare(client)
        client.flush()
        spans = {span.name: span for span in exporter.get_finished_spans()}
    finally:
        client.shutdown()

    root = spans.pop("langstate-synthetic")
    assert json.loads(root.attributes["langfuse.observation.output"]) == report
    assert report["survived"] == ["Kestrel", "May 5"]
    assert report["dropped"] == ["$4,000"]
    assert "$4,000" in calls[1][0]["content"]
    assert calls[2][1]["content"] == report["scaffold"]
    assert calls[2][0] == calls[0][0]
    assert calls[2][2:] == calls[0][-7:]
    assert set(spans) == {"original", "summarize", "compressed"}
    for i, name in enumerate(("original", "summarize", "compressed"), 1):
        span = spans[name]
        assert span.parent == root.context
        assert span.attributes["langfuse.observation.type"] == "generation"
        usage = json.loads(span.attributes["langfuse.observation.usage_details"])
        assert usage == report["ollama_tokens"][name] == {"input": 10 * i, "output": i}
