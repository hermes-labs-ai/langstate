"""Developer messages are kept like system messages, and list content can be validated."""

import pytest

from langstate import compress, validate
from langstate.compress import _count_messages_tokens

RULE = {"role": "developer", "content": "Never deploy to production without asking me."}
STYLE = {"role": "developer", "content": "Answer in French."}
SYSTEM = {"role": "system", "content": "You are a release assistant."}
IMAGE = {"type": "image_url", "image_url": {"url": "https://example.com/budget-9000.png"}}


def _turns(first, last):
    return [
        {"role": role, "content": f"{role} message {i}."}
        for i in range(first, last + 1)
        for role in ("user", "assistant")
    ]


def _compress(messages, **options):
    """Compress with a fixed summary. Returns the result and the prompts sent."""
    prompts = []
    result = compress(
        messages, summarizer=lambda prompt: prompts.append(prompt) or "Fixed summary.", **options
    )
    return result, prompts


def _scaffold(count):
    return {
        "role": "system",
        "content": f"[SCAFFOLD STATE — compressed from {count} earlier messages]\nFixed summary.",
    }


@pytest.mark.parametrize(
    "leading",
    [[RULE], [SYSTEM, RULE], [RULE, SYSTEM], [RULE, STYLE], [RULE, SYSTEM, STYLE]],
    ids=["developer", "system-developer", "developer-system", "two-developer", "mixed"],
)
def test_leading_instructions_are_kept_in_order_and_not_summarized(leading):
    result, prompts = _compress(leading + _turns(1, 8))

    assert result == leading + [_scaffold(8)] + _turns(5, 8)
    assert len(prompts) == 1
    for message in leading:
        assert message["content"] not in prompts[0]
    assert validate(leading, result, facts=[m["content"] for m in leading]).ok


def test_developer_rule_in_the_middle_of_older_history_moves_ahead_of_the_scaffold():
    messages = [SYSTEM] + _turns(1, 2) + [RULE] + _turns(3, 8)
    result, prompts = _compress(messages)

    assert result == [SYSTEM, RULE, _scaffold(8)] + _turns(5, 8)
    assert RULE["content"] not in prompts[0]


def test_developer_rule_inside_recent_turns_stays_in_place():
    recent = _turns(5, 6) + [RULE] + _turns(7, 8)
    result, _ = _compress([STYLE] + _turns(1, 4) + recent)

    assert result == [STYLE, _scaffold(8)] + recent


def test_every_developer_message_is_kept_without_recent_turns():
    messages = [RULE] + _turns(1, 4) + [STYLE] + _turns(5, 8)
    result, _ = _compress(messages, preserve_recent=0)

    assert result == [RULE, STYLE, _scaffold(16)]


def test_only_instructions_are_returned_without_a_summary():
    result, prompts = _compress([SYSTEM, RULE], min_turns_to_compress=0, preserve_recent=0)

    assert result == [SYSTEM, RULE]
    assert prompts == []


def test_developer_message_with_text_parts_is_kept_and_validated():
    rule = {"role": "developer", "content": [{"type": "text", "text": RULE["content"]}]}
    result, prompts = _compress([rule] + _turns(1, 8))

    assert result[0] == rule
    assert "Never deploy" not in prompts[0]
    assert validate([rule], result, facts=["Never deploy to production"]).ok


def test_validate_reads_text_parts_and_skips_other_parts():
    before = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Budget is $4,000"},
                IMAGE,
                {"type": "text", "text": "Launch is May 5"},
            ],
        }
    ]
    after = [{"role": "system", "content": "Budget is $4,000"}]

    receipt = validate(before, after, facts=["$4,000", "May 5"])
    assert receipt.survived == ["$4,000"]
    assert receipt.dropped == ["May 5"]
    assert receipt.tokens_before == len("Budget is $4,000\nLaunch is May 5") // 4

    # The image address is neither a fact to look for nor a place to find one.
    assert "9000" not in validate(before, before).facts_checked
    assert validate(before, before, facts=["$4,000", "9000"]).dropped == ["9000"]


@pytest.mark.parametrize("kind", ["text", "input_text", "output_text"])
def test_validate_reads_each_text_part_type(kind):
    messages = [{"role": "user", "content": [{"type": kind, "text": "Budget is $4,000"}]}]

    assert validate(messages, messages, facts=["$4,000"]).ok


def test_text_attached_to_an_image_part_is_not_message_text():
    image = {**IMAGE, "text": "Budget is $4,000"}
    messages = [{"role": "user", "content": [image]}]

    assert validate(messages, messages, facts=["$4,000"]).dropped == ["$4,000"]


@pytest.mark.parametrize(
    "content",
    [[], [IMAGE], [{"type": "text", "text": None}], [{"type": "text"}], [None]],
    ids=["empty", "image-only", "null-text", "missing-text", "null-part"],
)
def test_list_content_without_text_counts_as_empty(content):
    messages = [{"role": "user", "content": content}]

    receipt = validate(messages, messages, facts=["$4,000"])
    assert receipt.dropped == ["$4,000"]
    assert receipt.tokens_before == receipt.tokens_after == 0
    assert _count_messages_tokens(messages) == 0


def test_string_only_chat_without_developer_messages_is_unchanged():
    tool_call = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]}
    tool_result = {"role": "tool", "tool_call_id": "call_1", "content": "Budget is $4,000"}
    messages = [SYSTEM] + _turns(1, 2) + [tool_call, tool_result] + _turns(3, 7)
    result, prompts = _compress(messages)

    assert result == [SYSTEM, _scaffold(8)] + _turns(4, 7)
    assert prompts[0].endswith(
        "CONVERSATION TO COMPRESS:\n"
        "[USER]: user message 1.\n[ASSISTANT]: assistant message 1.\n"
        "[USER]: user message 2.\n[ASSISTANT]: assistant message 2.\n"
        "[ASSISTANT TOOL CALL call_1]: unnamed tool (no arguments)\n[TOOL call_1]: Budget is $4,000\n"
        "[USER]: user message 3.\n[ASSISTANT]: assistant message 3."
    )
    receipt = validate(messages, result, facts=["$4,000", "user message 7"])
    assert receipt.dropped == ["$4,000"]
    assert receipt.tokens_before == sum(len(m["content"] or "") // 4 for m in messages)
