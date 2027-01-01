"""Offline regression tests for empty OpenAI summary responses."""

import io
import json

import pytest

from langstate import adapters


class _FakeResponse(io.BytesIO):
    def __init__(self, content):
        payload = {"choices": [{"message": {"content": content}}]}
        super().__init__(json.dumps(payload).encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _install_fake_openai(monkeypatch, content):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(
        adapters.urllib.request,
        "urlopen",
        lambda request, timeout=None: _FakeResponse(content),
    )


@pytest.mark.parametrize("content", ["", "  \n\t  "])
def test_openai_rejects_empty_summary(monkeypatch, content):
    _install_fake_openai(monkeypatch, content)

    summarize = adapters.openai("gpt-4o-mini", api_key="test-key")

    with pytest.raises(RuntimeError, match="openai returned empty content"):
        summarize("synthetic prompt")


@pytest.mark.parametrize("content", ["", "  \n\t  "])
def test_probe_reports_openai_unavailable_for_empty_summary(monkeypatch, content):
    _install_fake_openai(monkeypatch, content)

    result = adapters.probe("openai")

    assert result["available"] is False
    assert "openai returned empty content" in result["reason"]
    assert result["latency_ms"] is None
    assert "sample" not in result


def test_openai_returns_trimmed_non_empty_summary(monkeypatch):
    _install_fake_openai(monkeypatch, "  synthetic summary  \n")

    summarize = adapters.openai("gpt-4o-mini", api_key="test-key")

    assert summarize("synthetic prompt") == "synthetic summary"
