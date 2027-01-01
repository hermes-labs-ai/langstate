"""
langstate.compress — Scaffold-aware context compression for OpenAI-format messages.

Summarizes older conversation history into a scaffold message while keeping
system and developer messages and recent turns verbatim. Uses a local Ollama model
(qwen3:4b) by default.

Usage:
    from langstate.compress import compress
    compressed = compress(messages)
    response = client.chat.completions.create(messages=compressed, model=target_model)
"""

import json
import urllib.request
from collections.abc import Callable

from langstate import adapters as _adapters

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen3:4b"
PRESERVE_RECENT = 4  # keep last N user-initiated turns verbatim
# Roles that carry standing instructions. Never summarized.
_INSTRUCTION_ROLES = ("system", "developer")
# Content part types whose "text" is message text (Chat Completions and Responses).
_TEXT_PART_TYPES = ("text", "input_text", "output_text")
# Characters of tool call arguments sent to the summarizer. The calls of one
# message share the second limit evenly. Longer arguments are cut in the middle.
_CALL_LIMIT, _MESSAGE_LIMIT = 2000, 8000

Summarizer = Callable[[str], str]


def _count_tokens_approx(text: str) -> int:
    """Rough token count: ~4 chars per token for English."""
    return len(text) // 4


def _message_text(message: dict) -> str:
    """Text of one message. In a list of content parts, only text parts count."""
    content = message.get("content") or ""
    if isinstance(content, list):
        return "\n".join(
            part["text"] for part in content
            if isinstance(part, dict)
            and part.get("type") in _TEXT_PART_TYPES
            and isinstance(part.get("text"), str)
        )
    return content


def _field(obj: object, name: str) -> object:
    """Read a field from a dict or from an SDK object."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _tool_calls(message: dict) -> list[tuple[str, str, str]]:
    """ID, name and arguments of each tool call; "" for a part that is missing."""
    calls = message.get("tool_calls")
    bodies = [
        (_field(call, "id"), _field(call, "function") or _field(call, "custom"))
        for call in (calls if isinstance(calls, (list, tuple)) else ())
    ]
    if message.get("function_call"):  # the older, single-call format
        bodies.append((None, message["function_call"]))
    found = []
    for call_id, body in bodies:
        arguments = _field(body, "arguments")
        if arguments is None:
            arguments = _field(body, "input")  # custom tools
        if arguments is None:
            arguments = ""
        elif not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False, default=str)
        found.append((str(call_id or ""), str(_field(body, "name") or ""), arguments))
    return found


def _stays_local(model: str, ollama_url: str) -> bool:
    """Whether the built-in Ollama request stays on this machine, as far as visible here.

    Ollama runs models tagged "cloud" remotely, and urllib can send even a
    localhost request through a configured proxy.
    """
    return (
        ollama_url == OLLAMA_URL
        and not model.strip().lower().endswith((":cloud", "-cloud"))
        and (
            "http" not in urllib.request.getproxies()
            or bool(urllib.request.proxy_bypass("localhost:11434"))
        )
    )


def _history_text(messages: list[dict], include_tool_arguments: bool) -> tuple[str, str]:
    """Messages as text for the summarizer, and notes on arguments it did not get."""
    lines = []
    left_out = cut = False
    for message in messages:
        role = message["role"].upper()
        content = message.get("content", "")
        calls = _tool_calls(message)
        if content or not calls:
            answers = message.get("tool_call_id")
            label = f"{role} {answers}" if answers else role
            lines.append(f"[{label}]: {'' if content is None else content}")
        limit = min(_CALL_LIMIT, _MESSAGE_LIMIT // max(len(calls), 1))
        for call_id, name, arguments in calls:
            extra = len(arguments) - limit
            if not arguments:
                arguments = "(no arguments)"
            elif not include_tool_arguments:
                left_out = True
                arguments = "(arguments left out)"
            elif extra > 0:
                cut = True
                head = limit * 3 // 4
                arguments = (
                    f"{arguments[:head]} [... {extra} characters left out here ...] "
                    f"{arguments[head + extra:]}"
                )
            label = f"{role} TOOL CALL {call_id}".rstrip()
            lines.append(f"[{label}]: {name or 'unnamed tool'} {arguments}")
    notes = ""
    if left_out:
        notes += "[Tool call arguments were left out before this summary]\n"
    if cut:
        notes += "[Long tool call arguments were shortened before this summary]\n"
    return "\n".join(lines), notes


def _count_messages_tokens(messages: list[dict]) -> int:
    """Approximate total tokens across the text and tool calls of all messages."""
    return sum(
        _count_tokens_approx(_message_text(m))
        + sum(_count_tokens_approx(name + arguments) for _, name, arguments in _tool_calls(m))
        for m in messages
    )


def _build_compression_prompt(text: str) -> str:
    """The scaffold compression instruction shared by every adapter."""
    return (
        "You are a scaffold state compressor. Turn a conversation history into a "
        "concise working-state summary. Prioritize these details when they appear:\n"
        "- Facts established (names, numbers, decisions, entities)\n"
        "- Decisions and their reasoning\n"
        "- Current task state (what's done, pending, or blocked)\n"
        "- User preferences, constraints, commitments, and agreements\n\n"
        "Do NOT preserve:\n"
        "- Greetings, pleasantries, filler\n"
        "- Redundant re-statements of the same fact\n"
        "- Verbose explanations when a short statement captures the same info\n\n"
        "Output a compressed state summary in natural language. Use bullet points for "
        "distinct facts. Be terse. Do not claim that the summary is complete or lossless.\n\n"
        "CONVERSATION TO COMPRESS:\n"
        f"{text}"
    )


def compress(
    messages: list[dict],
    preserve_recent: int = PRESERVE_RECENT,
    model: str = DEFAULT_MODEL,
    ollama_url: str = OLLAMA_URL,
    min_turns_to_compress: int = 6,
    summarizer: Summarizer | None = None,
    include_tool_arguments: bool | None = None,
) -> list[dict]:
    """Summarize older messages, keeping instructions and recent turns verbatim.

    Messages with the role "system" or "developer" are never summarized.

    Args:
        messages: List of dicts with "role" and "content" keys.
        preserve_recent: Number of recent user-initiated turns to keep verbatim,
            including their assistant messages and tool exchanges.
        model: Ollama model to use when no summarizer is given (back-compat).
        ollama_url: Ollama API endpoint (back-compat).
        min_turns_to_compress: Don't compress if fewer than this many
            user-initiated turns are present.
        summarizer: Optional ``summarize(prompt) -> str`` callable. If None, falls back
            to a local Ollama adapter (qwen3:4b) for back-compat with the MVP.
        include_tool_arguments: True sends the arguments of older tool calls to the
            summarizer, False sends only the names of the tools. By default, they are
            sent only to the built-in Ollama summarizer at its default local address,
            not to a ``summarizer`` you pass, another ``ollama_url``, a model tagged
            "cloud", or through an HTTP proxy. Above 2,000 characters for one call,
            or an even share of 8,000 for the calls of one message, the middle is
            left out. The scaffold says when arguments were left out or cut.

    Returns:
        Compressed messages list in the same OpenAI format.

    Raises:
        ValueError: If ``preserve_recent`` is not a non-negative integer.
        TypeError: If the summarizer returns a non-string.
        RuntimeError: If the summarizer returns empty or whitespace-only text.
    """
    if (
        isinstance(preserve_recent, bool)
        or not isinstance(preserve_recent, int)
        or preserve_recent < 0
    ):
        raise ValueError(
            f"preserve_recent must be a non-negative integer, got {preserve_recent!r}"
        )

    if not messages:
        return []

    # Tool-call assistant messages do not start additional user turns.
    n_turns = sum(m.get("role") == "user" for m in messages)
    if n_turns < min_turns_to_compress:
        return list(messages)

    if all(m.get("role") in _INSTRUCTION_ROLES for m in messages):
        return list(messages)

    # Keep entire user-initiated turns, including assistant tool calls and
    # their results. Counting raw messages can split a tool exchange.
    if preserve_recent:
        user_indexes = [
            index for index, message in enumerate(messages)
            if message.get("role") == "user"
        ]
        if len(user_indexes) <= preserve_recent:
            return list(messages)
        recent_start = user_indexes[-preserve_recent]
    else:
        recent_start = len(messages)

    # System and developer messages before the cut are kept verbatim, in order,
    # ahead of the scaffold; those inside the recent tail stay in place so the
    # retained suffix is returned verbatim and in its original order.
    older = messages[:recent_start]
    instruction_msgs = [m for m in older if m.get("role") in _INSTRUCTION_ROLES]
    history_msgs = [m for m in older if m.get("role") not in _INSTRUCTION_ROLES]
    recent_msgs = messages[recent_start:]

    # Arguments can hold secrets or whole files. Unless asked, they stay on this machine.
    if include_tool_arguments is None:
        include_tool_arguments = summarizer is None and _stays_local(model, ollama_url)

    # Format history for summarization
    history_text, argument_notes = _history_text(history_msgs, include_tool_arguments)

    # Compress via the chosen summarizer (default: local Ollama, MVP back-compat)
    if summarizer is None:
        summarizer = _adapters.ollama(model=model, url=ollama_url)
    summary = summarizer(_build_compression_prompt(history_text))

    # Refuse to replace history with nothing: an empty scaffold would silently
    # drop the compressed messages instead of summarizing them.
    if not isinstance(summary, str):
        raise TypeError(
            f"summarizer must return str, got {type(summary).__name__}"
        )
    if not summary.strip():
        raise RuntimeError(
            f"summarizer returned empty output; refusing to drop "
            f"{len(history_msgs)} messages without a summary"
        )

    # Build compressed messages
    compressed = []

    # Keep system and developer messages
    compressed.extend(instruction_msgs)

    # Insert scaffold summary as a system message
    compressed.append({
        "role": "system",
        "content": (
            f"[SCAFFOLD STATE — compressed from {len(history_msgs)} earlier messages]\n"
            f"{argument_notes}{summary}"
        ),
    })

    # Keep recent turns verbatim
    compressed.extend(recent_msgs)

    return compressed
