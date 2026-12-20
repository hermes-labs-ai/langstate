# What did a shorter prompt cost?

[Run the example](langfuse_trace.py) to compare two answers to the same question
about a fictional project. LangState turns the first three exchanges into a
visible system message and keeps the last four user turns intact. A Langfuse
trace records all three Ollama calls under `langstate-synthetic`.

## One local run

| Generation | Input tokens | Output tokens | Result |
| --- | ---: | ---: | --- |
| `original` | 229 | 18 | “Kestrel Launch: May 5, $4,000” |
| `summarize` | 303 | 82 | Scaffold from six earlier messages |
| `compressed` | 190 | 15 | Kestrel, May 5, $4,000 |

The second answer needed 39 fewer input tokens. Creating its scaffold took
385 tokens. For one question the compressed path used **590 tokens** versus
**247** for the original. The example runs both paths for comparison.
These counts come from Ollama's `prompt_eval_count` and `eval_count`, recorded
as Langfuse `usage_details`. Model versions and outputs can change the numbers.

The receipt found all three literal strings in the compressed messages
(`Kestrel`, `May 5`, `$4,000`). Now inspect this excerpt from the scaffold.

```text
[SCAFFOLD STATE — compressed from 6 earlier messages]
- Project name: Kestrel
- Internal checklist: Project name used
- Public invitations: Hold private
- Launch date: May 5, fixed
- Artwork: Approval required
```

Who required artwork approval? The [source conversation](langfuse_trace.py)
requires approval for the private preview. The model added a condition on
artwork. A passing lexical check can coexist with an invented constraint.
Compare the scaffold with the original before relying on it.

## Reproduce it

With [Ollama](https://ollama.com/) running locally, use a fresh Python 3.12
environment from the repository root.

```sh
ollama pull qwen2.5:1.5b
python -m pip install langstate==0.2.4 langfuse==5.3.0 ollama==0.6.5
python examples/langfuse_trace.py
```

The default run prints the scaffold, receipt, answers and token counts.
It uses an in-memory Langfuse exporter. No project or keys are required.
To check the trace structure without a model, install pytest and run
`python -m pytest examples/test_langfuse_trace.py`. The test deliberately
drops the budget and checks the receipt and all three generations.

To view the trace in your own [Langfuse project](https://langfuse.com/docs/observability/sdk/instrumentation),
set `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`
privately for that project. Run `python examples/langfuse_trace.py --send`.
This exports the synthetic conversation, summarization prompt, model outputs,
receipt and usage. Open `langstate-synthetic` in Tracing and compare each
generation's input and output token counts with the printed JSON.
Check delivery in the project before assuming the export succeeded.
