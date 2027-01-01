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

from langstate.adapters import _NOTES
from langstate.compress import _SCAFFOLD_HEADER, _count_messages_tokens, _message_text

_WS = re.compile(r"\s+")
_WORD = re.compile(r"\w")
_WORDS = re.compile(r"\w+")
_SCAFFOLD = re.compile(re.escape(_SCAFFOLD_HEADER).replace("%d", "[0-9]+"))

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
    return _WS.sub(" ", s).strip().lower()


def _contains_fact(haystack: str, key: str) -> bool:
    """True iff normalized ``key`` occurs in ``haystack`` at lexical boundaries.

    Plain substring membership would credit ``42`` against ``142`` or ``API``
    against ``rapid``. Requiring a non-word (or string-edge) character on both
    sides of the match blocks those, while leaving punctuation-led facts like
    ``$4,000`` / ``90.1%`` and multiword facts untouched.
    """
    at = haystack.find(key)
    while at >= 0:
        end = at + len(key)
        if not _WORD.match(haystack[max(at - 1, 0):at]) and not _WORD.match(haystack[end:end + 1]):
            return True
        at = haystack.find(key, at + 1)
    return False


def _get(obj: object, name: str) -> object:
    """Read a field from a dict or from an SDK object."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _values(node: object) -> list[str]:
    """Every key and value of decoded JSON, in order."""
    found = []
    seen = set()  # a Python container can hold itself
    stack = [node]
    while stack:
        node = stack.pop()
        if isinstance(node, (dict, list, tuple)):
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, dict):
                stack += [part for item in reversed(node.items()) for part in reversed(item)]
            else:
                stack += reversed(node)
        elif node is None or isinstance(node, (bool, int, float)):
            found.append(json.dumps(node))  # "true" and "Infinity", not "True" and "inf"
        elif isinstance(node, str):
            found.append(str.__str__(node))  # the value, also of a string enum
        else:
            found.append(str(node))
    return found


def _argument_fields(body: object) -> list[str] | None:
    """Each key and value of one call's arguments. None if too deep or too large to read."""
    arguments = _get(body, "arguments")
    is_json = isinstance(arguments, str)
    if arguments is None:
        arguments = _get(body, "input")  # custom tools: free text, never decoded
        if arguments is None:
            return []
    try:
        if not is_json:
            return _values(arguments)
        # Keep repeated keys, and numbers and constants as they were written.
        written = dict.fromkeys(("parse_int", "parse_float", "parse_constant"), str)
        return _values(json.loads(arguments, object_pairs_hook=list, **written))
    except ValueError:  # not JSON: one field of text. Or an int too long for str()
        return [arguments] if is_json else None
    except RecursionError:
        return None


def _without_notes(message: dict) -> list[str]:
    """Text of one message, split at the notes LangState wrote if it is a scaffold."""
    content = message.get("content")
    if message.get("role") == "system" and isinstance(content, str) and _SCAFFOLD.match(content):
        return _NOTES.split(content)
    return [_message_text(message)]


def _fields(messages: list[dict]) -> tuple[list[str], int]:
    """Texts to search one by one, and the number of calls with unread arguments.

    The text of all messages comes first, in one piece unless a scaffold holds notes.
    Each tool name, key and value follows.
    """
    pieces: list[list[str]] = [[]]
    for message in messages:
        first, *rest = _without_notes(message)
        pieces[-1].append(first)
        pieces += [[part] for part in rest]
    fields = ["\n".join(piece) for piece in pieces]
    unread = 0
    for message in messages:
        calls = message.get("tool_calls")
        bodies = [
            _get(call, "function") or _get(call, "custom")
            for call in (calls if isinstance(calls, (list, tuple)) else ())
        ]
        bodies.append(message.get("function_call"))  # the older, single-call format
        for body in bodies:
            arguments = _argument_fields(body)
            unread += arguments is None
            fields += [str(_get(body, "name") or ""), *(arguments or [])]
    return fields, unread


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
    """Result of a facts-survived check. Truthy iff facts were checked and none dropped.

    With no facts to look for, ``ok`` is False, and ``survival_rate`` is 1.0 because
    nothing was dropped.
    At least ``unread`` tool calls could not be read, because their arguments are too
    deep or too large: the larger count of the two sides. A fact that stands only in
    such a call is listed as dropped, even if the call was kept. ``ok`` can be True
    while ``unread`` is above 0. ``as_dict`` has this key only then.
    """

    facts_checked: list[str]
    survived: list[str]
    dropped: list[str]
    tokens_before: int = 0
    tokens_after: int = 0
    unread: int = 0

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
        return bool(self.total) and not self.dropped

    def __bool__(self) -> bool:
        return self.ok

    def summary(self) -> str:
        red = round(self.token_reduction * 100)
        size_change = f"{red}% smaller" if red >= 0 else f"{abs(red)}% larger"
        if self.unread:
            size_change += f" · NOT CHECKED: at least {self.unread} tool call(s) could not be read"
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
            **({"unread": self.unread} if self.unread else {}),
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
            not counted. A fact must lie within one of them. Arguments that are not
            valid JSON are one piece of text.
        after: compressed messages returned by :func:`langstate.compress`.
        facts: optional explicit list of fact strings to check. If ``None``,
            facts are auto-extracted from ``before`` via :func:`extract_facts`
            (heuristic — pass an explicit list for a precise receipt).

    Returns:
        A :class:`Receipt`. A fact "survived" if its normalized text occurs
        at word boundaries in the normalized ``after`` text or one tool call field —
        a lexical, conservative check that under-counts rather than over-claims
        (``42`` does not survive inside ``142``, nor ``API`` inside ``rapid``).
        Notes that LangState itself writes into a scaffold, such as how much of the
        chat was left out, are not read on either side. A scaffold is a system message
        that starts with LangState's header. Everything else is read word for word,
        also a summary you pass without that header.
    """
    before_fields, unread_before = _fields(before)
    after_fields, unread_after = _fields(after)
    if facts is None:
        found: dict[str, str] = {}
        for field in before_fields:
            for fact in extract_facts(field):
                found.setdefault(_norm(fact), fact)
        facts = list(found.values())

    texts = dict.fromkeys(map(_norm, after_fields))
    # NUL is not part of a word. So a fact without NUL is in this text, at word
    # boundaries, exactly if it is in one of the fields.
    joined = "\0".join(texts)
    words: set[str] | None = None  # every whole word of it, for facts that are one word
    survived: list[str] = []
    dropped: list[str] = []
    for fact in facts:
        key = _norm(fact)
        if _WORDS.fullmatch(key):
            if words is None:
                words = set(_WORDS.findall(joined))
            kept = key in words
        else:
            kept = key != "" and (
                key in texts
                or any(_contains_fact(text, key) for text in (texts if "\0" in key else [joined]))
            )
        (survived if kept else dropped).append(fact)

    return Receipt(
        facts_checked=list(facts),
        survived=survived,
        dropped=dropped,
        tokens_before=_count_messages_tokens(before),
        tokens_after=_count_messages_tokens(after),
        unread=max(unread_before, unread_after),
    )
