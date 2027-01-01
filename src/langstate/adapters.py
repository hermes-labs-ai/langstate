"""
langstate.adapters — production backends for the scaffold summarizer.

Each adapter is a callable ``summarize(prompt: str) -> str`` that takes the
composed compression prompt and returns a natural-language scaffold summary.

Adapters are stdlib-only (urllib) to preserve the "zero heavy deps" promise
of langstate. API keys are read from the environment, not arguments —
adapters raise ``AdapterUnavailable`` when their key or backend is missing
so callers can gracefully degrade to the local adapter.

Production targets (one cheap default per provider, per the Hermes spec):
    - Anthropic: claude-haiku-4-5          (env ANTHROPIC_API_KEY)
    - OpenAI:    gpt-6-luna                (env OPENAI_API_KEY)
    - Local:     qwen3:4b via Ollama       (no key, localhost:11434) — the default
"""

from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable

Summarizer = Callable[[str], str]


class AdapterUnavailable(RuntimeError):
    """Raised when an adapter cannot run (missing key, unreachable, etc.)."""


# ---------------------------------------------------------------------------
# Ollama (local, default)
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_LOCAL_MODEL = "qwen3:4b"  # small, fast, zero-cost; the library-wide default
# Most context requested unasked. For qwen3:4b it took 5.1 GB of memory, against
# 3.2 GB at 4,096 tokens and 7.5 GB at 32,768.
_LARGEST_CONTEXT = 16384
_CHAT_START = "CONVERSATION TO COMPRESS:\n"  # the instruction before it is never cut
_TEMPLATE_TOKENS = 256  # room for the system message and the chat template
# Notes that LangState writes itself. validate does not look for facts in them in a scaffold.
_CUT_OFF_NOTE = "[This summary was cut off after %d tokens and is incomplete]"
_UNCONFIRMED_NOTE = (
    "[LangState cannot confirm that Ollama read the whole chat, because its version is "
    "unknown or older than 0.12.6. The oldest messages may be missing.]"
)
_LEFT_OUT_NOTE = (
    "[The chat was too long for the model: %d of %d characters, all from its middle, were left "
    "out before this summary. Rules and facts found only in the omitted text may be missing.]"
)
_GAP_NOTE = "[... %d characters left out here ...]"  # in the prompt, but a model can repeat it
_NOTES = re.compile("|".join(
    re.escape(note).replace("%d", "[0-9]+")
    for note in (_CUT_OFF_NOTE, _UNCONFIRMED_NOTE, _LEFT_OUT_NOTE, _GAP_NOTE)
))


def ollama(
    model: str = DEFAULT_LOCAL_MODEL,
    url: str = OLLAMA_URL,
    num_predict: int = 8000,
    temperature: float = 0.2,
    timeout: int = 600,
    num_ctx: int | None = None,
) -> Summarizer:
    """Build a summarizer that calls a local Ollama model.

    By default the context is as large as the prompt and the answer can need, up to
    16,384 tokens or twice ``num_predict`` if that is more. Then the server's own
    default is tried. ``num_ctx`` sets a fixed size instead: larger for longer
    chats, smaller to save memory. The answer then gets at most half of it. Without
    a positive ``num_predict`` the answer limit is half the context, 8,192 tokens by
    default. A summary cut off there says so. What still does not fit is left out of
    the middle of the prompt, and the summary starts with a note. ``timeout`` counts
    for each request, and there can be several.
    """
    if num_ctx is not None and (type(num_ctx) is not int or num_ctx < 1024):
        raise ValueError(f"num_ctx must be an integer of at least 1024, got {num_ctx!r}")
    largest = num_ctx or max(_LARGEST_CONTEXT, 2 * num_predict)
    answer = num_predict if 0 < num_predict < largest // 2 else largest // 2

    refuses: list[bool] = []

    def _ask(prompt: str, context: int | None) -> str | None:
        """The summary, or None if prompt and answer do not fit in the context."""
        options = {"num_predict": answer, "temperature": temperature}
        if context:
            options["num_ctx"] = context
        payload = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": "Respond directly. Do not think or reason. Just output the summary."},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            # Without these, Ollama silently drops the start of what does not fit.
            "truncate": False,
            "shift": False,
            "options": options,
        }).encode()
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if "context length" in body:
                return None
            hint = " If memory ran out, pass a smaller num_ctx." if e.code >= 500 else ""
            raise AdapterUnavailable(f"ollama HTTP {e.code} at {url}: {body[:300]}{hint}") from e
        except (urllib.error.URLError, OSError) as e:
            if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
                raise AdapterUnavailable(
                    f"ollama at {url} did not finish within {timeout} seconds. If the model does "
                    "not fit in graphics memory, a smaller num_ctx is faster. Or pass "
                    "summarizer=adapters.ollama(timeout=...)."
                ) from e
            raise AdapterUnavailable(f"ollama unreachable at {url}: {e}") from e
        if result.get("done_reason") == "length" and result.get("eval_count", answer) < answer:
            return None  # the context was full before the answer was complete
        content = (result.get("message") or {}).get("content", "").strip()
        if not content:
            # Half of a given num_ctx is the most an answer gets, whatever num_predict says.
            half = num_predict <= 0 or (num_ctx and num_predict >= num_ctx // 2)
            limit = "num_ctx" if half else "num_predict"
            raise RuntimeError(f"Ollama returned empty content. Increase {limit}.")
        if result.get("done_reason") == "length":
            content = f"{_CUT_OFF_NOTE % answer}\n{content}"
        # An older server can also use less context than requested, so size proves nothing.
        if not _refuses():
            content = f"{_UNCONFIRMED_NOTE}\n{content}"
        return content

    def _most_tokens(prompt: str) -> int:
        # A token is never shorter than one UTF-8 byte, so this is always enough.
        return len(prompt.encode("utf-8", "replace")) + _TEMPLATE_TOKENS + answer

    def _refuses() -> bool:
        """Whether this Ollama knows "truncate" and "shift" for chats. Asked only once."""
        if refuses:
            return refuses[0]
        try:
            address = url.rpartition("/api/")[0] + "/api/version"
            with urllib.request.urlopen(address, timeout=10) as resp:
                version = json.loads(resp.read())["version"]
            # Releases look like 0.12.6 or 0.12.6-rc1. Anything else is unknown.
            version = re.fullmatch(r"([0-9]+)\.([0-9]+)\.([0-9]+)(?:-rc[0-9]+)?", version)
            refuses.append(tuple(map(int, version.groups())) >= (0, 12, 6))
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError):
            refuses.append(False)  # unknown, so do not promise anything
        return refuses[0]

    def _shorter(chat: str) -> list[tuple[int | None, int]]:
        """Contexts and chat lengths to try, at most 12, if the whole chat does not fit."""
        # Real text has about 4 bytes per token. Halving covers denser text.
        size = len(chat.encode("utf-8", "replace")) or 1
        first = min(len(chat) * 3 // 4, 4 * (largest - answer) * len(chat) // size)
        known = [(largest, first >> step) for step in range(8)]
        if num_ctx:
            return known
        # The server's default may be larger. If so, more of the chat fits there.
        default = [(None, len(chat) * part // 8) for part in (6, 4, 2, 1)]
        return [(context, keep) for context, keep in default if keep >= first] + known

    def _call(prompt: str) -> str:
        # Steps of 4,096 save Ollama from loading the model again for each chat.
        content = _ask(prompt, num_ctx or min(-(-_most_tokens(prompt) // 4096) * 4096, largest))
        if content is None and not num_ctx:
            content = _ask(prompt, None)
        if content is not None:
            return content
        before, start, chat = prompt.partition(_CHAT_START)
        if not start:  # some other prompt
            before, chat = "", prompt
        for context, keep in _shorter(chat):
            if keep < 200:
                break
            left = len(chat) - keep
            head = keep // 2
            content = _ask(
                f"{before}{start}{chat[:head]}\n{_GAP_NOTE % left}\n{chat[head + left:]}",
                context,
            )
            if content is not None:
                return f"{_LEFT_OUT_NOTE % (left, len(chat))}\n{content}"
        raise RuntimeError(
            f"The prompt and the answer together do not fit in Ollama's context at {url}. Increase num_ctx."
        )

    return _call


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"


def openai(
    model: str = DEFAULT_OPENAI_MODEL,
    api_key: str | None = None,
    url: str = OPENAI_URL,
    max_tokens: int = 4000,
    temperature: float = 0.2,
    timeout: int = 120,
) -> Summarizer:
    """Build a summarizer that calls the OpenAI chat completions API."""
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise AdapterUnavailable("OPENAI_API_KEY not set")

    def _call(prompt: str) -> str:
        # Luna supports sampling controls with reasoning disabled.
        is_luna = model == DEFAULT_OPENAI_MODEL
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "developer" if is_luna else "system",
                    "content": "Respond directly. Do not think or reason. Just output the summary.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
        }
        if is_luna:
            payload["reasoning_effort"] = "none"
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            raise AdapterUnavailable(f"openai HTTP {e.code}: {body[:200]}") from e
        except (urllib.error.URLError, OSError) as e:
            raise AdapterUnavailable(f"openai unreachable: {e}") from e
        try:
            return result["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"openai unexpected response: {result}") from e

    return _call


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
ANTHROPIC_VERSION = "2023-06-01"


def anthropic(
    model: str = DEFAULT_ANTHROPIC_MODEL,
    api_key: str | None = None,
    url: str = ANTHROPIC_URL,
    max_tokens: int = 4000,
    temperature: float = 0.2,
    timeout: int = 120,
) -> Summarizer:
    """Build a summarizer that calls the Anthropic messages API."""
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise AdapterUnavailable("ANTHROPIC_API_KEY not set")

    def _call(prompt: str) -> str:
        payload = json.dumps({
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": "Respond directly. Do not think or reason. Just output the summary.",
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": key,
                "anthropic-version": ANTHROPIC_VERSION,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            raise AdapterUnavailable(f"anthropic HTTP {e.code}: {body[:200]}") from e
        except (urllib.error.URLError, OSError) as e:
            raise AdapterUnavailable(f"anthropic unreachable: {e}") from e
        blocks = result.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        if not text:
            raise RuntimeError(f"anthropic returned no text blocks: {result}")
        return text

    return _call


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

REGISTRY = {
    "local":     ("qwen3:4b (Ollama)",           ollama),
    "openai":    (DEFAULT_OPENAI_MODEL,          openai),
    "anthropic": ("claude-haiku-4-5",            anthropic),
}


def build(name: str) -> Summarizer:
    """Build a summarizer by name. Raises AdapterUnavailable if not usable."""
    if name not in REGISTRY:
        raise ValueError(f"unknown adapter {name!r}. choices: {list(REGISTRY)}")
    _, factory = REGISTRY[name]
    return factory()


def probe(name: str) -> dict:
    """Check whether an adapter is usable; return {available, reason, latency_ms}."""
    t0 = time.time()
    try:
        fn = build(name)
        out = fn("Say OK.")
    except AdapterUnavailable as e:
        return {"name": name, "available": False, "reason": str(e), "latency_ms": None}
    except (
        AttributeError,
        http.client.HTTPException,
        IndexError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as e:
        return {"name": name, "available": False, "reason": f"{type(e).__name__}: {e}", "latency_ms": None}
    return {
        "name": name,
        "available": True,
        "reason": "ok",
        "latency_ms": int((time.time() - t0) * 1000),
        "sample": out[:80],
    }
