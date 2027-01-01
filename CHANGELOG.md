# Changelog

## [0.3.0] - 2027-01-01

Three behaviors change:

- **More context from Ollama by default.** A chat that did not fit in Ollama's context silently lost
  its oldest messages. That context can be 4,096 tokens. The built-in Ollama summarizer now asks for
  enough for the chat and the answer, up to 16,384 tokens, then tries the server's default.
  **Compressing can take several times as long:** in one run per version, the same chat took 177 s
  instead of 36 s on our Mac. It also needs more memory: up to 5.1 GB instead of 3.2 GB with
  `qwen3:4b`. Short chats are affected too: they now ask for at least 12,288 tokens, because the
  answer may need 8,000. That takes between 3.9 and 5.1 GB.
  On a Mac with little memory, a request can run into the timeout and raise an error. The default
  socket timeout is 10 minutes per request. Retries can make compression take longer: one call sends
  at most 14 requests for a summary, or 9 with `num_ctx`.
  **What to change:** nothing, if you have the memory. Otherwise pass a smaller size, such as
  `compress(messages, num_ctx=8192)`. This request also overrides a context size set in your Ollama
  server or Modelfile, so pass the same number as `num_ctx` to keep it. The old behavior, which
  drops messages silently, remains only in 0.2.7.
  **Changed answer limits:** the adapter replaces `num_predict=-1` and `-2` with a positive cap
  (8,192 tokens with automatic context). With explicit `num_ctx`, the cap is at most half that size.
- **`Receipt.ok` is `False` when there were no facts to check**, and so is the receipt itself in an
  `if` or `assert`. It was `True` before, although nothing had been checked. This affects `validate`
  without `facts=[...]` on chats without names or numbers, and with an empty list.
  **What to change:** to accept an empty check, test `not receipt.dropped`. `survival_rate` is still
  `1.0` then.
- **`validate` does not read LangState's own notes.** Facts found only in LangState's own summary
  notes now count as dropped when explicitly checked. Automatic extraction skips those notes in the
  original chat.
  **What to change:** nothing.

Also:

- If a chat still does not fit, its middle is left out and the scaffold says how much. A summary cut
  off at the answer limit says so too.
- Add `num_ctx` to `compress` and `adapters.ollama`.
- Ollama before 0.12.6 cannot refuse a prompt that is too long. If the version is older or unknown,
  the scaffold says that the oldest messages may be missing. This was tested only with a stub server.
- OpenAI, Anthropic and your own summarizers get the same request as before. Tool calls still do not
  reach the summary.

## [0.2.7] - 2027-01-01

- **Receipts can change:** `validate` without `facts=[...]` now also finds names and numbers in
  tool calls. If your code requires `receipt.ok`, it can newly fail although the summary is the
  same, because these details were already missing. Values from arguments can also appear in a
  receipt you log. To check only what matters to you, pass `facts=[...]`.
- `validate` reads the names and arguments of tool calls, so you can check a path or command that
  appears nowhere else. A phrase must lie within one name, key or value. A command stored as a
  list of words is therefore reported as missing. Arguments that are not valid JSON are searched
  as one piece of text. The size figure still counts message text only.
- Arguments that are nested too deeply, or that hold a Python integer too long to convert to text,
  are not read. The receipt says that at least N calls could not be read. A fact you ask for that
  stands only in such a call is listed as dropped, even if that call was kept unchanged. Such a
  receipt has one more key, `unread`, in `as_dict()`, which matters for fixed columns, and `ok`
  can be `True` while `unread` is above 0.
- With no facts to look for, `Receipt.summary()` says that nothing was checked instead of
  `0/0 facts survived (100%)`. `ok` is still `True` and `survival_rate` still `1.0`, so check
  `total` as well.
- `compress` is unchanged. Tool calls still do not reach the summary; this is planned for a later
  version.

## [0.2.6] - 2027-01-01

- Add a portable plugin manifest and a [Codex handoff example](examples/CODEX-HANDOFF.md)
  that separates missing phrases from changes in meaning.
- Package the `langstate-handoff` skill as a Claude Code plugin. The skill now says when to use it
  and reads the texts from files.
- Fix: `compress` keeps `developer` messages word for word, as it already did for `system`
  messages. Earlier versions sent older ones to the summarizer and removed them from the result.
  If you relied on developer messages being summarized, expect longer results.
- Fix: `validate` reads the text parts of messages whose content is a list instead of raising
  `TypeError`. Images and other parts are skipped and not counted.
- Maintainers now use the internal reviewer for local Gate checks.

## [0.2.5] - 2026-12-31

### Added
- Add the `langstate-handoff` skill for checking shortened handoffs against the source
  for missing or reversed constraints.
- Add an opt-in Cake v4 session handoff example with paired tool evidence and explicit current-source checks.

### Changed
- Show how to check a missing phrase in the README using the offline budget demo.
- Link the README's reversed budget example to the `langstate-handoff` skill and show the
  question a reader answers when both phrases match.
- Clarify model defaults and which messages remote summarizers receive.
- Default the OpenAI adapter to `gpt-6-luna` with reasoning disabled for direct summaries.
  Version 0.2.4 and earlier default to `gpt-4o-mini`, which OpenAI lists for shutdown on
  January 14, 2027. Code that passes `model="gpt-4o-mini"` explicitly must change it.

### Fixed
- `compress` now returns a system message inside the preserved recent turns in
  its original position instead of moving it ahead of the scaffold state.

## [0.2.4] - 2026-09-19

- Count minimum compression turns by user messages so tool exchanges cannot trigger compression early.
### Fixed
- Preserve whole recent user-initiated turns, including assistant tool calls and
  their results, instead of cutting the history at an arbitrary message count.
- `compress` now rejects a negative or non-integer `preserve_recent` with
  `ValueError` instead of silently splitting history at the wrong offset.
- `compress` now raises `RuntimeError` when a summarizer returns empty or
  whitespace-only text (and `TypeError` for a non-string), instead of
  replacing the compressed history with an empty scaffold.
- CI installs the package with `pip install -e ".[dev]"` and no longer falls
  back to a bare `pytest` install that skipped the project's own dependencies.

### Changed
- Live Ollama integration tests are opt-in via `LANGSTATE_LIVE_OLLAMA=1`
  rather than auto-detected by probing `localhost:11434` at collection time.
- Removed the stale repository-root copies of `compress.py`, `adapters.py`,
  `__init__.py`, `te_check.py`, and the root test modules; `src/langstate` is
  the only source of truth and `bench_adapters.py` imports from it.
- Documentation consistently describes `preserve_recent` and
  `min_turns_to_compress` in user/assistant turn pairs, and `AGENTS.md` names
  the shipping adapter defaults (qwen3:4b, claude-haiku-4-5).

## [0.2.3] - 2026-09-05

### Fixed
- Require lexical word boundaries when validating fact survival, so `42` is
  not credited inside `142` and `API` is not credited inside `rapid`.

### Fixed
- `langstate demo` now emits a scaffold with real line breaks instead of a
  literal `\n` sequence, and its earlier turns are realistic enough that the
  receipt reports a positive `token_reduction` (about 0.68) rather than `0.0`.

## [0.2.2] - 2026-08-24

### Added
- Add the deterministic, network-free `langstate demo` command so a new user
  can exercise compression and inspect a lexical fact-survival receipt without
  configuring a model or API key.
- Add LintLang SARIF dogfooding for repository agent configuration.

### Changed
- Put the pinned deterministic proof first across the README, show-me-first
  guide, and LLM-facing package summary.
- Point the package homepage directly to the canonical Langstate product page.
- Classify the repository-root benchmark JSON files as historical leads that
  are unevaluated for the current release, document their exact provenance and
  reproducibility gaps, and include that provenance note (but not the benchmark
  artifacts) in the source distribution.

## [0.2.1] - 2026-08-04

### Changed
- Present LangState as an experimental, inspectable context-compression library:
  older history becomes visible scaffold state rather than opaque “memory.”
- Add a reproducible first-use walkthrough with the emitted scaffold and lexical
  fact-survival receipt.
- Describe conversation expansion as “larger” instead of reporting a negative
  “smaller” percentage.
- Remove unsupported completeness, semantic-preservation, benchmark, and
  production-readiness claims from public-facing package materials.
- Add tag-checked PyPI Trusted Publishing for the `0.2.1` release.

## [0.2.0] - 2026-07-17

Supersedes 0.1.0 on PyPI. Internal iterations happened between public
releases; this release adopts the highest coherent number rather than
re-issuing intermediate ones (an internal 0.1.1 was prepared but never
published — its notes are folded in here).

### Added
- `validate(before, after)` — deterministic, zero-dependency receipt reporting
  which selected facts remain lexically present (`Receipt.ok`, `.survival_rate`,
  `.summary()`). Runs in CI, no model call.
- Pluggable summarizer adapters: `local` (qwen3:4b via Ollama, default,
  zero-cost), `openai` (gpt-4o-mini), `anthropic` (claude-haiku-4-5), or any
  callable.
- src/ layout and CI test workflow (pytest, Python 3.10-3.12).

### Changed
- Default compression model unified to `qwen3:4b` across compress and
  adapters.
- Documentation describes the LPCI approach in plain terms; earlier
  benchmark framing that did not meet our evidence bar was removed.

### Removed
- The internal `te_check.py` benchmark helper is no longer part of the
  shipped package (it was never public API and carried project-specific test
  fixtures). Packaging now prunes `tests/`, `bench/`, and internal
  workspaces from the sdist.

## [0.1.0] - 2026-04-26

First public release. `compress(messages)`.

- Scaffold-aware context compression for OpenAI-format messages
- Preserves system prompts and recent turns verbatim; compresses older history
  into a `[SCAFFOLD STATE]` summary
- Shortens older history while keeping system prompts and recent turns verbatim
- Apache-2.0, zero runtime dependencies (stdlib only)
