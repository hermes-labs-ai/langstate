<div align="center">

<h1>langstate</h1>

**Compress long LLM conversations into visible working state and check
which literal facts survived.**

langstate is developed by [Hermes Labs](https://hermes-labs.ai).

Hermes Labs is an independent AI research and agentic infrastructure company building the reliability layer for autonomous systems.

[![Tests](https://github.com/hermes-labs-ai/langstate/actions/workflows/test.yml/badge.svg)](https://github.com/hermes-labs-ai/langstate/actions/workflows/test.yml)

</div>

> **Before** · “$4,000 for the whole migration, **contractor hours included**”
>
> **After** · “Budget: $4,000 cap, no overrun”

The amount survived the summary. [Check the missing phrase](https://github.com/hermes-labs-ai/langstate#check-the-missing-phrase)
before counting contractor hours twice.

## Try it in two minutes

Use a Python 3.10+ virtual environment. This experimental library's offline
demo uses a [fixed summary](https://github.com/hermes-labs-ai/langstate/blob/v0.3.0/src/langstate/cli.py#L12-L59)
and needs no model or API key.

```bash
pip install langstate==0.3.0
langstate --version
langstate demo
```

Look for `"ok": true` in the JSON. The two strings the demo checked,
`Project: Atlas` and `Budget: $4,000`, both survived. This literal check
cannot verify the meaning of the summary.

For the CLI alone, you can also use the [Hermes Labs Homebrew tap](https://github.com/hermes-labs-ai/homebrew-tap).

```bash
brew install hermes-labs-ai/tap/langstate
langstate demo
```

### Check the missing phrase

With the Python package installed, check the two excerpts above.

```python
from langstate import validate

original = (
    "$4,000 for the whole migration, "
    "contractor hours included"
)
summary = "Budget: $4,000 cap, no overrun"
before = [{"role": "user", "content": original}]
after = [{"role": "system", "content": summary}]

facts = ["$4,000", "contractor hours included"]
receipt = validate(before, after, facts=facts)
print("Kept", receipt.survived)
print("Lost", receipt.dropped)
```

```text
Kept ['$4,000']
Lost ['contractor hours included']
```

Now change `summary` to `"$4,000. Contractor hours included? No."` and run
the snippet again.

```text
Kept ['$4,000', 'contractor hours included']
Lost []
```

Both strings survive even though the answer is wrong. LangState cannot catch
that. Show someone both texts without the score and ask:

> Are contractor hours inside the $4,000, or extra?

The original says inside. This summary says extra, so the contractor-hours
condition reversed while the amount held. That verdict is the reader's
judgment, not part of the score.

For your own handoff, the
[handoff skill on `main`](https://github.com/hermes-labs-ai/langstate/blob/main/.agents/skills/langstate-handoff/SKILL.md)
starts from this example and asks for each constraint to be marked kept,
missing, contradicted or unsupported.

In your own OpenAI-format chat, LangState summarizes older turns in an
editable `[SCAFFOLD STATE]` system message. It keeps recent turns and
system and developer messages verbatim. Review, edit or reject the summary
before reuse.

Use your original and compressed message lists for `before` and `after`.
Choose phrases from the original that matter to the next task. `validate`
looks for those strings anywhere in the result at word boundaries, ignoring
case and differences in whitespace. When a message's content is a list of
parts, it reads the text parts and skips images, audio and files. It checks
literal text and can miss a paraphrase. Compression is lossy. Keep the
original when exact history matters.

`validate` also reads the names and arguments of tool calls. There, a phrase
must lie within one name, key or value, so a command stored as a list of words
is reported as missing. Arguments that are not valid JSON are searched as one
piece of text.

Arguments that are nested too deeply, or that hold a Python integer too long to
convert to text, are not read. (A long number in JSON text is.) The receipt
then says that at least N calls could not be read, in `unread`: the larger
count of the two sides. A fact you ask for that stands only in such a call is
listed as dropped, even if that call was kept unchanged. `ok` can be true while
`unread` is above 0. `as_dict()` has the key `unread` only then, which matters
if you write receipts to fixed columns.

Tool calls do not reach the summary in version 0.3.0 either: a path that appears
only in an older call is lost, and `validate` reports it if you ask for it.

LangState has no runtime dependencies beyond the standard library. To try
the default summarizer, prepare a local [Ollama](https://ollama.com/) model once:

```bash
ollama pull qwen3:4b
```

### Inspect a Langfuse trace

[What did a shorter prompt cost?](https://github.com/hermes-labs-ai/langstate/blob/main/examples/LANGFUSE.md) follows three local
Ollama calls through a synthetic chat. Compare the token counts and find the
unsupported detail that passed a three-fact lexical check.

## Reproduce the API flow

This launch example uses a fixed summarizer to produce a real scaffold and
receipt without a model call. Remove `summarizer=demo_summary` afterward
to use local Ollama instead.

```python
from langstate import compress, validate

messages = [{"role": "system", "content": "Be concise."}]
for user, assistant in [
    (
        "We are launching the developer preview on May 5. Keep the rollout "
        "private until the invitation list is approved, and cap the launch "
        "budget at $4,000.",
        "Understood. I will treat May 5, a private preview, and the $4,000 "
        "cap as launch constraints.",
    ),
    (
        "Dana owns the release checklist. Morgan owns the API migration. "
        "The only blocker is the billing webhook retry bug in staging.",
        "I recorded Dana as release owner, Morgan as migration owner, and "
        "the staging billing webhook as the blocker.",
    ),
    (
        "The first cohort is 25 developers using Python clients. We will not "
        "invite JavaScript users until the second week.",
        "The first cohort is 25 Python developers; JavaScript waits until week two.",
    ),
    (
        "If the blocker is still open on May 3, move the preview to May 12 "
        "rather than cutting the verification pass.",
        "Unresolved on May 3 means move to May 12, never skip verification.",
    ),
    ("What should the launch note emphasize?", "The private, Python-first preview."),
    ("Who gives final approval?", "Dana, after webhook verification passes."),
]:
    messages.extend(({"role": "user", "content": user},
                     {"role": "assistant", "content": assistant}))

def demo_summary(_prompt):
    return (
        "- Preview: May 5; budget cap: $4,000.\n"
        "- Dana owns release; Morgan owns API migration.\n"
        "- Blocker: staging billing webhook retries.\n"
        "- If still blocked May 3, move to May 12."
    )

compressed = compress(messages, preserve_recent=2, summarizer=demo_summary)

receipt = validate(
    messages,
    compressed,
    facts=["May 5", "$4,000", "Dana", "Morgan", "May 12"],
)
assert receipt.ok
print(compressed[1]["content"])
print(receipt.summary())
```

The result makes the compressed state visible before you send it anywhere:

```text
[SCAFFOLD STATE — compressed from 8 earlier messages]
- Preview: May 5; budget cap: $4,000.
- Dana owns release; Morgan owns API migration.
- Blocker: staging billing webhook retries.
- If still blocked May 3, move to May 12.
5/5 facts survived (100%) · 62% smaller
```

Now omit `summarizer=demo_summary` after preparing Ollama to judge a real local
model against the facts your application actually needs.
`Receipt.ok` is true only when every requested string occurs in the compressed
messages after case-and-whitespace normalization. It cannot credit a paraphrase,
so it is intentionally conservative. Use explicit `facts=[...]` for a focused
contract; automatic fact extraction is a convenience heuristic. It does not
look for file paths, so name those yourself. A number is also found inside a
longer one, such as `42` in `-42.75`.

With no facts to look for, `ok` is false and the summary says that nothing was
checked. Up to version 0.2.7, `ok` was true then. If that is fine for your code,
test `not receipt.dropped` instead.

For persisted coding sessions, the [Cake handoff example](https://github.com/hermes-labs-ai/langstate/blob/main/examples/CAKE-LANGSTATE.md)
keeps each task outcome and its paired tool evidence available for the next review.

## How it works

By default, `compress` starts compressing at six user-initiated turns. A turn
begins with a user message and includes the following assistant messages and
tool exchanges up to the next user message. The function:

1. retains all `system` and `developer` messages and the requested recent suffix verbatim;
2. sends the other older messages to the selected summarizer;
3. inserts that result as `[SCAFFOLD STATE — compressed from N earlier messages]`;
4. returns the resulting OpenAI-format list.

### What is kept word for word

- Every message with the role `system` or `developer`, wherever it appears.
  Those older than the recent turns move ahead of the scaffold in their
  original order. Those inside the recent turns stay in place.
- Every message in the last `preserve_recent` user-initiated turns, whatever
  its role.
- The whole list, when it has fewer than `min_turns_to_compress` user-initiated
  turns or no turns older than the recent ones.

Everything else is replaced by the summary, including a rule written in an
older `user`, `assistant` or `tool` message. Version 0.2.5 and earlier also
summarized older `developer` messages.

The scaffold is always a `system` message, so a chat with `developer` messages
can come back with both roles. Microsoft advises against sending both in one
request to Azure OpenAI reasoning models. There, or if your API rejects the
mix, send every `system` message, including the scaffold, as `developer`.
Keeping a rule in the list does not mean a model will follow it.

You can use the result with an OpenAI-compatible chat client, or keep the
scaffold as an auditable intermediate artifact. The library does not make a
semantic preservation claim about the model-generated summary.

## Choose a summarizer

Ollama runs locally by default. If you choose OpenAI or Anthropic,
LangState sends the content of older messages other than `system` and
`developer`, including tool results, to that provider for summarization.
Only use data you can share.

| Option | Default/model | What you provide |
|---|---|---|
| Local | Ollama `qwen3:4b` | Ollama at `localhost:11434` |
| OpenAI | `gpt-6-luna` (0.2.4 and earlier used `gpt-4o-mini`) | `OPENAI_API_KEY` |
| Anthropic | `claude-haiku-4-5-20251001` | `ANTHROPIC_API_KEY` |
| Custom | `(prompt: str) -> str` | Your callable |

```python
from langstate import compress
from langstate.adapters import build

compressed = compress(messages)
# To switch summarizers, replace the line above with one of these.
# compressed = compress(messages, summarizer=build("openai"))
# compressed = compress(messages, summarizer=build("anthropic"))
# compressed = compress(messages, summarizer=my_summarizer)
```

`langstate.adapters.probe(name)` checks a configured adapter by sending
a short test prompt.

### Long chats with Ollama

Ollama's default context can be 4,096 tokens. Up to version 0.2.7, a longer chat
lost its oldest messages, and only the server log said so. Now LangState asks for
a context that holds the chat and the answer, up to 16,384 tokens, and then tries
your server's own default. If the chat still does not fit, its middle is left out
and the scaffold says how much. Rules and facts found only in the omitted text may
be missing. Check the ones that matter with `validate`.

**This takes longer and needs more memory.** We ran three made-up chats with a rule
in the first message, twice per version, with `qwen3:4b` on a busy Mac (M4 Max,
48 GB) and a server default of 4,096 tokens:

| Chat | 0.2.7 read | Time | 0.3.0 read | Time |
|---|---|---|---|---|
| Customer support | 2,050 tokens | 40 and 73 s | all 5,068 | 110 and 114 s |
| Coding with lint output | 2,050 tokens | 18 and 134 s | all 6,057 | 126 and 107 s |
| Chinese project chat | 2,050 tokens | 26 and 41 s | all 4,846 | 49 and 162 s |

The rule was missing from the summary in all six runs of 0.2.7 and present in all
six runs of 0.3.0. That is no promise for your chats: a model can still leave out
a rule it has read.

It can take several times as long. In one run per version, the same
16,815-character chat took 36 s with 0.2.7 and 177 s with 0.3.0.

| `num_ctx` | Memory for `qwen3:4b` |
|---|---|
| 4,096 | 3.2 GB |
| 8,192 | 3.9 GB |
| 16,384 | 5.1 GB |
| 32,768 | 7.5 GB |

- **Short chats too:** they now ask for at least 12,288 tokens, because the
  answer may need 8,000. With `qwen3:4b` that takes between 3.9 and 5.1 GB, where a
  server default of 4,096 took 3.2 GB.
- **Several requests:** if a chat does not fit, or the context fills up during the
  answer, LangState asks again. One `compress` call sends at most 14 requests for a
  summary, or 9 with `num_ctx`. The default socket timeout is 10 minutes per
  request. Retries can make compression take longer.
- **More memory:** `compress(messages, num_ctx=32768)` reads longer chats.
- **Little memory:** if the context does not fit in graphics memory, Ollama moves
  part of the model to the processor. We simulated a Mac with about 3.6 GB for
  graphics. The support chat ran at 6 to 8 tokens per second and was not finished
  after 9 minutes. A smaller size such as `num_ctx=8192` needs less memory, but
  3.9 GB is still more than that Mac had, and we did not test it there. It also
  leaves out more of a long chat. 4,096 was too small for `qwen3:4b`, which thinks
  before it answers.
- **Your own setting:** this request overrides a context size set in your Ollama
  server or Modelfile. Pass the same number as `num_ctx` to keep it.
- **The old behavior** is only in version 0.2.7. It drops messages silently.

The answer gets at most 8,000 tokens by default. With an explicit `num_ctx`, it
gets at most half of that size. The adapter replaces `num_predict=-1` and `-2`
with a positive cap: 8,192 tokens with automatic context. A summary cut off at the
limit says so.

Ollama before 0.12.6 cannot refuse a prompt that is too long. LangState
normally asks for the version once per adapter, after its first successful
summary. If it is older or unknown, the scaffold says that the oldest messages
may be missing. We tested this only with a stub server.

## Boundaries and current evidence

- This experimental library is a prototype. Avoid using it as production
  infrastructure, a structured state store or an archive.
- The library’s deterministic tests cover message shaping, injected
  summarizers, adapter-unavailable errors, lexical receipts, and version
  consistency. They do not establish the quality of any live model.
- Repository benchmark JSON files record single, synthetic-corpus runs for the
  named adapter and model. They are leads for model selection, not general
  performance claims. Their exact historical provenance and current-release
  exclusion are recorded in
  [BENCHMARK-PROVENANCE.md](https://github.com/hermes-labs-ai/langstate/blob/main/BENCHMARK-PROVENANCE.md).
- `validate` checks literal text only. It neither establishes semantic
  equivalence nor detects an invented claim that happens to reuse a checked
  phrase.
- Use original messages for exact replay, regulated records, tool-call
  semantics, or any workflow where a lossy summary is unacceptable.

## API

```python
compress(
    messages,
    preserve_recent=4,
    min_turns_to_compress=6,
    model="qwen3:4b",
    summarizer=None,
    num_ctx=None,  # built-in Ollama only
)

validate(before, after, facts=None)
```

`preserve_recent` counts recent user-initiated turns. Each retained turn includes
its assistant messages, tool calls, and tool results verbatim, so the retained
tail does not begin in the middle of a tool exchange. Older history remains
a lossy summary; retain the original messages when exact replay is required.

See `Receipt.as_dict()` for a JSON-friendly receipt. The package is
Apache-2.0 licensed.
