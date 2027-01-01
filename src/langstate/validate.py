"""
langstate.validate — the facts-survived receipt.

``compress`` shrinks a conversation; ``validate`` reports what remains. It has
zero dependencies, makes no model call, and is fully deterministic — so it runs
in CI and gives you a hard receipt you can log next to every compression.

    from langstate import compress, validate

    compressed = compress(messages)
    receipt = validate(messages, compressed)     # auto-extract salient facts
    print(receipt.summary())                     # "18/20 facts survived (90%) ..."
    assert receipt.ok                            # or gate on receipt.survival_rate

    # Or check the specific facts you actually care about:
    receipt = validate(messages, compressed,
                       facts=["$4,000 budget", "launch May 5", "Acme Corp"])
    for fact in receipt.dropped:
        print("LOST:", fact)

What "survived" means here is deliberately conservative: a fact survives if its
normalized text is still present *verbatim* in the compressed messages (the
scaffold summary plus the preserved recent turns). This is a LEXICAL check, not
a semantic one — it cannot credit a fact that survived only in paraphrase, so it
under-counts rather than over-claims. That direction is the honest one for a
receipt: a green receipt means the literal facts are demonstrably there.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from langstate.compress import _count_messages_tokens, _message_text

_WS = re.compile(r"\s+")

# Salient-fact patterns. Deliberately conservative: money, ratios, percentages,
# multi-digit numbers, acronyms, and proper nouns — the token classes that carry
# decisions, quantities, and named entities.
_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?[kKmMbB]?")
_RATIO = re.compile(r"\b\d+(?:\.\d+)?x\b")
_PERCENT = re.compile(r"\b\d+(?:\.\d+)?\s?%")
_NUMBER = re.compile(r"\b\d[\d,]*\.\d+\b|\b\d{2,}\b")
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)*\b")
_PROPER = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")

# Capitalized sentence-openers / filler we don't want to treat as facts.
_PROPER_STOP = {
    "the", "we", "our", "it", "that", "this", "how", "what", "a", "i", "let",
    "one", "and", "so", "yes", "no", "actually", "makes", "wait", "perfect",
    "good", "thanks", "go", "ok", "okay", "submit", "focus", "open", "position",
    "correct", "true", "smart", "nice", "your", "you", "they", "who", "when",
    "here", "there", "now", "then", "same", "different", "budget",
}


def _norm(s: str) -> str:
    # NUL separates fields in validate, so it must not occur inside one.
    return _WS.sub(" ", s.replace("\0", "\ufffd")).strip().lower()


def _contains_fact(haystack: str, key: str) -> bool:
    """True iff normalized ``key`` occurs in ``haystack`` at lexical boundaries.

    Plain substring membership would credit ``42`` against ``142`` or ``API``
    against ``rapid``. Requiring a non-word (or string-edge) character on both
    sides of the match blocks those, while leaving punctuation-led facts like
    ``$4,000`` / ``90.1%`` and multiword facts untouched.
    """
    return re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", haystack) is not None


def _get(obj: object, name: str) -> object:
    """Read a field from a dict or from an SDK object."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _values(node: object) -> list[str]:
    """Every key and value of decoded JSON, in order."""
    found = []
    stack = [node]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            node = [part for item in node.items() for part in item]
        if isinstance(node, (list, tuple)):
            stack += reversed(node)
        elif node is None or isinstance(node, bool):
            found.append(json.dumps(node))
        else:
            found.append(str(node))
    return found


def _tool_call_fields(message: dict) -> list[str]:
    """The name and each argument key and value of a message's tool calls."""
    calls = message.get("tool_calls")
    bodies = [
        _get(call, "function") or _get(call, "custom")
        for call in (calls if isinstance(calls, (list, tuple)) else ())
    ]
    bodies.append(message.get("function_call"))  # the older, single-call format
    fields = []
    for body in bodies:
        name, arguments = _get(body, "name"), _get(body, "arguments")
        if isinstance(arguments, str):
            try:
                # Keep repeated keys, and numbers as they were written.
                arguments = json.loads(
                    arguments, object_pairs_hook=list, parse_int=str, parse_float=str
                )
            except (ValueError, RecursionError):
                pass  # not JSON: one field of text
        elif arguments is None:
            arguments = _get(body, "input")  # custom tools: free text, never decoded
        if name:
            fields.append(str(name))
        if arguments is not None:
            fields += _values(arguments)
    return fields


def _fields(messages: list[dict]) -> list[str]:
    """The text of all messages, then each tool call field on its own."""
    text = "\n".join(_message_text(m) for m in messages)
    return [text, *(field for m in messages for field in _tool_call_fields(m))]


def extract_facts(text: str) -> list[str]:
    """Heuristically pull salient facts (money, ratios, %, multi-digit numbers,
    acronyms, proper nouns) from text. Order-preserving, de-duplicated on the
    normalized form.

    This powers the auto path of :func:`validate`. It is a heuristic — for a
    precise receipt, pass an explicit ``facts=[...]`` list instead.
    """
    facts: list[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        tok = tok.strip().strip(".,;:")
        if not tok:
            return
        key = _norm(tok)
        if not key or key in seen:
            return
        seen.add(key)
        facts.append(tok)

    for pat in (_MONEY, _RATIO, _PERCENT, _NUMBER, _ACRONYM):
        for m in pat.finditer(text):
            add(m.group(0))
    for m in _PROPER.finditer(text):
        tok = m.group(0)
        if " " not in tok and _norm(tok) in _PROPER_STOP:
            continue
        add(tok)
    return facts


@dataclass
class Receipt:
    """Result of a facts-survived check. Truthy iff nothing was dropped.

    With no facts to look for, nothing can be dropped: ``ok`` is True and
    ``survival_rate`` is 1.0. Check ``total`` as well before you rely on them.
    """

    facts_checked: list[str]
    survived: list[str]
    dropped: list[str]
    tokens_before: int = 0
    tokens_after: int = 0

    @property
    def total(self) -> int:
        return len(self.facts_checked)

    @property
    def survival_rate(self) -> float:
        return len(self.survived) / self.total if self.total else 1.0

    @property
    def token_reduction(self) -> float:
        if not self.tokens_before:
            return 0.0
        return 1.0 - (self.tokens_after / self.tokens_before)

    @property
    def ok(self) -> bool:
        return not self.dropped

    def __bool__(self) -> bool:
        return self.ok

    def summary(self) -> str:
        red = round(self.token_reduction * 100)
        size_change = f"{red}% smaller" if red >= 0 else f"{abs(red)}% larger"
        if not self.total:
            return f"Nothing was checked: no facts to look for · {size_change}"
        pct = round(self.survival_rate * 100)
        head = f"{len(self.survived)}/{self.total} facts survived ({pct}%) · {size_change}"
        if self.dropped:
            head += f" · DROPPED: {', '.join(self.dropped)}"
        return head

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "survived": list(self.survived),
            "dropped": list(self.dropped),
            "survival_rate": round(self.survival_rate, 4),
            "token_reduction": round(self.token_reduction, 4),
            "ok": self.ok,
        }


def validate(
    before: list[dict],
    after: list[dict],
    facts: list[str] | None = None,
) -> Receipt:
    """Check which facts from ``before`` survived compression into ``after``.

    Args:
        before: original messages (pre-compression). Content may be a string or
            a list of parts; only the text parts of a list are read and counted.
            Names, argument keys and argument values of tool calls are read too, but
            not counted. A fact must lie within one of them.
        after: compressed messages returned by :func:`langstate.compress`.
        facts: optional explicit list of fact strings to check. If ``None``,
            facts are auto-extracted from ``before`` via :func:`extract_facts`
            (heuristic — pass an explicit list for a precise receipt).

    Returns:
        A :class:`Receipt`. A fact "survived" if its normalized text occurs
        at word boundaries in the concatenated, normalized ``after`` content —
        a lexical, conservative check that under-counts rather than over-claims
        (``42`` does not survive inside ``142``, nor ``API`` inside ``rapid``).
    """
    if facts is None:
        facts = extract_facts("\0".join(_fields(before)))

    after_text = "\0".join(map(_norm, _fields(after)))
    survived: list[str] = []
    dropped: list[str] = []
    for fact in facts:
        key = _norm(fact)
        if key and _contains_fact(after_text, key):
            survived.append(fact)
        else:
            dropped.append(fact)

    return Receipt(
        facts_checked=list(facts),
        survived=survived,
        dropped=dropped,
        tokens_before=_count_messages_tokens(before),
        tokens_after=_count_messages_tokens(after),
    )
