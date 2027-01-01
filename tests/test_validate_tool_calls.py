"""validate reads tool calls field by field, and an empty check says so."""

import enum
import json
import random
import sys
import time
from types import SimpleNamespace

import pytest

from langstate import compress, validate

PATH = "/srv/prod/customers.db"


def _call(arguments, content=None, name="delete_file"):
    function = {"name": name, "arguments": arguments}
    call = {"id": "c1", "type": "function", "function": function}
    return {"role": "assistant", "content": content, "tool_calls": [call]}


def _custom(text, name="write"):
    call = {"id": "c1", "type": "custom", "custom": {"name": name, "input": text}}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


@pytest.mark.parametrize(
    ("message", "fact"),
    [
        (_call(json.dumps({"path": PATH})), PATH),
        (_call(json.dumps({"path": PATH})), "delete_file"),
        (_call(json.dumps({"dry_run": True})), "dry_run"),
        (_call(json.dumps({"edits": [{"path": "C:\\Users\\dana"}]})), "C:\\Users\\dana"),
        (_call(json.dumps({"text": "first\nkeep the bucket"})), "keep the bucket"),
        (_call(json.dumps({"city": "Bogotá"})), "Bogotá"),
        (_call('{"limit":4000.50,"force":true,"x":null}'), "4000.50"),
        (_call('{"limit":4000.50,"force":true,"x":null}'), "true"),
        (_call('{"limit":4000.50,"force":true,"x":null}'), "null"),
        (_call('{"path":"/a","path":"/b"}'), "/a"),
        (_call('{"path": "/srv/a'), "/srv/a"),
        (_call("[" * 200_000), "delete_file"),
        (_call({"path": PATH, "depth": 2}), PATH),
        (_call(None, content="Deleting it."), "Deleting it."),
        (_custom("rm /srv/a"), "rm /srv/a"),
        (_custom('"alpha\\nbeta"'), '"alpha\\nbeta"'),
        (_custom("a\0b"), "a\0b"),
        (_call("null"), "null"),
        ({"role": "assistant", "function_call": {"name": "old", "arguments": '{"p":"/o"}'}}, "/o"),
        (
            {"role": "assistant", "tool_calls": [
                SimpleNamespace(function=SimpleNamespace(name="sdk", arguments='{"p":"/s"}')),
            ]},
            "/s",
        ),
    ],
)
def test_fact_in_a_tool_call_is_found_or_reported_missing(message, fact):
    assert validate([message], [message], facts=[fact]).survived == [fact]
    after = [{"role": "system", "content": "- state"}]
    assert validate([message], after, facts=[fact]).dropped == [fact]


@pytest.mark.parametrize(
    "after",
    [
        [_call('{"never":"delete"}')],
        [_call('{"note":"never","delete":true}')],
        [_call('{"a":"never","b":"delete"}')],
        [_call('{"a":["never","delete"]}')],
        [_call('{"a":[["never"],{"b":{"delete":1}}]}')],
        [_call({"a": "never", "b": "delete"})],
        [_call('{"a":"never "}'), _call('{"b":" delete"}')],
        [_custom("never"), _custom("delete")],
        [_custom('"never\\ndelete"')],
        [_call('"delete"', content="never")],
        [_call("", content="never", name="delete")],
        [_call("delete", name="never")],
        [_call('"never"'), {"role": "tool", "content": "delete"}],
    ],
)
def test_separate_fields_are_not_joined(after):
    for fact in ("never delete", "never\0delete"):
        assert validate([], after, facts=[fact]).dropped == [fact]


@pytest.mark.parametrize("wrap", [
    lambda text: {"role": "user", "content": text},
    lambda text: _call(json.dumps({"path": text})),
    lambda text: _call({"path": text}),
    _custom,
])
def test_different_characters_stay_different(wrap):
    for original, other in (("a\0b", "a\ufffdb"), ("a\ufffdb", "a\0b")):
        assert validate([wrap(original)], [wrap(original)], facts=[original]).ok
        assert validate([wrap(original)], [wrap(other)], facts=[original]).dropped == [original]


def test_arguments_nested_too_deeply_are_reported_as_not_checked():
    def nested(depth):
        return _call("[" * depth + '{"zone":["North","South"]}' + "]" * depth)

    fragment = 'North","South'
    readable = validate([nested(5)], [nested(5)], facts=["North", fragment])
    assert (readable.survived, readable.dropped, readable.unread) == (["North"], [fragment], 0)
    chat = [nested(200_000), _call(json.dumps({"path": PATH}))]
    receipt = validate(chat, chat, facts=["delete_file", PATH, "North", fragment])
    assert receipt.survived == ["delete_file", PATH]
    assert receipt.dropped == ["North", fragment]
    assert receipt.as_dict()["unread"] == 1
    assert "NOT CHECKED: at least 1 tool call(s) could not be read" in receipt.summary()
    empty = validate(chat[:1], [])
    assert empty.total == 0
    assert "NOT CHECKED" in empty.summary()


def test_unread_is_the_larger_count_of_the_two_sides():
    first, second = (_call("[" * 200_000 + json.dumps(name)) for name in ("a", "b"))
    assert validate([first], [first]).unread == 1  # the same call on both sides
    assert validate([first], [second]).unread == 1  # a different one on each side
    assert validate([first, second], [second]).unread == 2
    assert validate([], [first]).unread == 1
    assert "unread" not in validate([], []).as_dict()


@pytest.fixture
def digit_limit():
    if not hasattr(sys, "set_int_max_str_digits"):
        pytest.skip("this Python converts integers of any length")
    before = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    yield
    sys.set_int_max_str_digits(before)


@pytest.mark.parametrize("wrap", [_call, lambda value: _custom(value, name="delete_file")])
def test_integer_too_long_for_python_is_reported_as_not_read(digit_limit, wrap):
    chat = [wrap({"path": PATH, "n": 10**5000})]
    receipt = validate(chat, chat, facts=["delete_file", PATH])
    assert (receipt.survived, receipt.dropped, receipt.unread) == (["delete_file"], [PATH], 1)


def test_long_number_in_json_text_is_found(digit_limit):
    number = "1" + "0" * 5000
    chat = [_call('{"n":' + number + "}")]
    receipt = validate(chat, chat, facts=[number])
    assert (receipt.ok, receipt.unread) == (True, 0)


def test_scalars_keep_their_own_spelling():
    rng = random.Random(7)
    tokens = ["Infinity", "-Infinity", "NaN", "true", "false", "null", "1.0", "1E400", "-0", "1e5"]
    for _ in range(500):
        number = rng.choice(["", "-"]) + str(rng.randrange(10 ** rng.randint(1, 30)))
        number += rng.choice(["", f".{rng.randrange(1000):04}"])
        tokens.append(number + rng.choice(["", "e5", "E+07", "e-400", "E400"]))
    for token in tokens:
        for arguments in (f'{{"v":{token}}}', f"[{token}]", token):
            after = [_call(arguments, name="f")]
            respelled = str(json.loads(token))
            # A number is also found inside a longer one, so skip those.
            others = [] if respelled.lower() in token.lower() else [respelled]
            receipt = validate([], after, facts=[token, *others])
            assert (receipt.survived, receipt.dropped) == ([token], others)


def test_decoded_values_are_read_as_json_writes_them():
    class Mode(str, enum.Enum):
        FAST = "quick"

    chat = [_call({"a": float("inf"), "b": float("-inf"), "c": float("nan"), "d": Mode.FAST, "e": True})]
    receipt = validate([], chat, facts=["Infinity", "NaN", "quick", "true", "INF", "Mode", "FAST"])
    assert receipt.dropped == ["INF", "Mode", "FAST"]


@pytest.mark.parametrize("field", ["{}", "order {} paid"])
def test_many_ids_in_one_argument_are_checked_quickly(field):
    ids = [str(n) for n in range(10000, 20000)]
    missing = [f"x{n}" for n in ids]
    chat = [_call(json.dumps([field.format(n) for n in ids]))]
    start = time.process_time()
    receipt = validate(chat, chat, facts=ids + missing)
    assert (receipt.survived, receipt.dropped) == (ids, missing)
    assert time.process_time() - start < 15  # 58 s when each fact searched every field


def test_many_missing_ids_are_reported_quickly():
    ids = [str(n) for n in range(10_000, 60_000)]
    before = [_call(json.dumps(ids))]
    after = [_call(json.dumps(list(range(700_000, 750_000))))]
    start = time.process_time()
    receipt = validate(before, after, facts=ids)
    assert time.process_time() - start < 1  # 15 s when each fact searched the whole text
    assert receipt.dropped == ids


@pytest.mark.parametrize("fact", ["42", "a_1", "e\u0301", "漢字", "٤٢", "हिन्दी", "straße", "ID7"])
def test_one_word_fact_needs_the_whole_word(fact):
    for text in (fact, f"({fact})", f"- {fact.upper()}." if fact.isascii() else f"- {fact}."):
        assert validate([], [_call(json.dumps({"v": text}))], facts=[fact]).ok
    for text in (f"x{fact}", f"{fact}_", f"7{fact}8"):
        assert validate([], [_call(json.dumps({"v": text}))], facts=[fact]).dropped == [fact]


def test_container_that_holds_itself_is_read_once():
    arguments = {"path": PATH}
    arguments["again"] = [arguments]
    assert validate([_call(arguments)], [_call(arguments)], facts=[PATH, "again"]).ok


@pytest.mark.parametrize("calls", [None, [], 3, "text", [None], [{}], [{"function": None}], [5]])
def test_unusable_tool_calls_are_skipped(calls):
    message = {"role": "assistant", "content": "May 5", "tool_calls": calls}
    assert validate([message], [message], facts=["May 5"]).ok


def test_automatic_facts_read_tool_calls_field_by_field():
    chat = [_call(json.dumps({"a": "Hermes", "b": "Labs", "city": "Bogotá"}), name="Read")]
    receipt = validate(chat, chat)
    assert sorted(receipt.survived) == ["Hermes", "Labs", "Read"]
    assert receipt.ok
    assert receipt.tokens_before == 0  # the size figure counts message text only


def test_receipt_reports_a_detail_that_only_an_older_call_had():
    messages = [{"role": "user", "content": "deploy"}, _call('{"cluster":"EKS"}')]
    messages += [{"role": "user", "content": "next"}]
    prompts = []
    result = compress(
        messages,
        preserve_recent=1,
        min_turns_to_compress=1,
        summarizer=lambda prompt: prompts.append(prompt) or "- state",
    )
    # compress does not send tool calls yet, so the receipt is right to report it.
    assert prompts[0].endswith("[USER]: deploy\n[ASSISTANT]: None")
    assert validate(messages, result).dropped == ["EKS"]


def test_check_without_facts_says_nothing_was_checked():
    before = [{"role": "user", "content": "never delete the staging bucket"}]
    after = [{"role": "system", "content": "delete the staging bucket"}]
    receipt = validate(before, after)
    assert receipt.summary() == "Nothing was checked: no facts to look for · 14% smaller"
    assert (receipt.total, receipt.ok, receipt.survival_rate) == (0, False, 1.0)
