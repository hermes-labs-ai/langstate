"""Tool calls reach the summarizer and the check; an empty check says so."""

import json
from types import SimpleNamespace

import pytest

from langstate import compress, validate

PATH = "/srv/prod/customers.db"
TAIL = [
    message
    for i in range(6)
    for message in (
        {"role": "user", "content": f"question {i}"},
        {"role": "assistant", "content": f"answer {i}"},
    )
]


def _call(arguments, content=None, name="delete_file"):
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}
        ],
    }


def _history(call, **options):
    """Return the conversation the summarizer got and the scaffold message."""
    prompts = []

    def summarizer(prompt):
        prompts.append(prompt)
        return "- state"

    messages = [
        {"role": "user", "content": "clean up"},
        call,
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        *TAIL,
    ]
    result = compress(messages, preserve_recent=6, summarizer=summarizer, **options)
    assert result[1:] == TAIL
    return prompts[0].split("CONVERSATION TO COMPRESS:\n")[1], result[0]["content"]


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (_call('{"path":"/a"}'), '[ASSISTANT TOOL CALL]: delete_file {"path":"/a"}'),
        (
            _call('{"path":"/a"}', content="Deleting it."),
            '[ASSISTANT]: Deleting it.\n[ASSISTANT TOOL CALL]: delete_file {"path":"/a"}',
        ),
        (
            _call("{}", content=[{"type": "text", "text": "Hi"}]),
            "[ASSISTANT]: [{'type': 'text', 'text': 'Hi'}]\n[ASSISTANT TOOL CALL]: delete_file {}",
        ),
        (_call('{"path": "/a'), '[ASSISTANT TOOL CALL]: delete_file {"path": "/a'),
        (_call(""), "[ASSISTANT TOOL CALL]: delete_file (no arguments)"),
        (_call(None), "[ASSISTANT TOOL CALL]: delete_file (no arguments)"),
        (_call({"path": "/é"}), '[ASSISTANT TOOL CALL]: delete_file {"path": "/é"}'),
        (
            {"role": "assistant", "function_call": {"name": "old", "arguments": "{}"}},
            "[ASSISTANT TOOL CALL]: old {}",
        ),
        (
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "custom", "custom": {"name": "sh", "input": "rm a"}},
                SimpleNamespace(function=SimpleNamespace(name="sdk", arguments='{"b":1}')),
            ]},
            '[ASSISTANT TOOL CALL]: sh rm a\n[ASSISTANT TOOL CALL]: sdk {"b":1}',
        ),
        ({"role": "assistant", "content": None}, "[ASSISTANT]: "),
        ({"role": "assistant", "content": None, "tool_calls": None}, "[ASSISTANT]: "),
    ],
)
def test_summarizer_gets_name_and_arguments(call, expected):
    history, scaffold = _history(call)
    assert history == f"[USER]: clean up\n{expected}\n[TOOL]: ok"
    assert scaffold == "[SCAFFOLD STATE — compressed from 3 earlier messages]\n- state"


def test_arguments_can_be_left_out():
    history, _ = _history(_call(json.dumps({"path": PATH})), include_tool_arguments=False)
    assert "[ASSISTANT TOOL CALL]: delete_file (arguments left out)\n" in history
    assert PATH not in history


def test_long_arguments_are_cut_visibly():
    at_limit, scaffold = _history(_call("x" * 2000))
    assert "x" * 2000 in at_limit
    assert "shortened" not in scaffold

    history, scaffold = _history(_call("a" * 1500 + "b" * 3000 + "c" * 500))
    assert f"{'a' * 1500} [... 3000 characters left out here ...] {'c' * 500}\n" in history
    assert "b" not in history.split("delete_file ")[1].split(" [...")[0]
    assert scaffold.splitlines()[1:] == [
        "[Long tool call arguments were shortened before this summary]",
        "- state",
    ]


@pytest.mark.parametrize(
    ("arguments", "fact"),
    [
        (json.dumps({"path": PATH}), PATH),
        (json.dumps({"path": PATH}), "delete_file"),
        (json.dumps({"edits": [{"path": "C:\\Users\\dana"}]}), "C:\\Users\\dana"),
        (json.dumps({"text": "first\nkeep the bucket"}), "keep the bucket"),
        (json.dumps({"city": "Bogotá"}), "Bogotá"),
        ('{"limit":4000.50,"force":true}', "4000.50"),
        ('{"limit":4000.50,"force":true}', "true"),
        ('{"path":"/a","mode":"w"}', '"path":"/a"'),
        ('{"path": "/srv/a', "/srv/a"),
        ("[" * 200_000, "delete_file"),
        ({"path": PATH}, PATH),
    ],
)
def test_check_finds_tool_calls_in_an_unchanged_chat(arguments, fact):
    chat = [_call(arguments)]
    assert validate(chat, chat, facts=[fact]).survived == [fact]
    assert validate(chat, [{"role": "system", "content": "- state"}], facts=[fact]).dropped == [
        fact
    ]


def test_automatic_facts_and_size_include_arguments():
    chat = [_call(json.dumps({"note": "Bogot\u00e1, move to EKS"}))]
    receipt = validate(chat, [{"role": "system", "content": "- state"}])
    assert receipt.dropped == ["EKS"]
    assert receipt.tokens_before > receipt.tokens_after > 0
    assert validate(chat, chat).ok


def test_check_without_facts_says_nothing_was_checked():
    before = [{"role": "user", "content": "never delete the staging bucket"}]
    after = [{"role": "system", "content": "delete the staging bucket"}]
    receipt = validate(before, after)
    assert receipt.summary() == "Nothing was checked: no facts to look for · 14% smaller"
    assert (receipt.total, receipt.ok, receipt.survival_rate) == (0, True, 1.0)
