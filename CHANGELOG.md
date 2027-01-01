# Changelog

## [0.2.7] - 2027-01-01

- **Privacy:** `compress` now sends the names of older tool calls to the summarizer you
  chose. Their arguments, such as file paths and commands, go by default only to the built-in
  Ollama summarizer at its default local address. They are left out for OpenAI, Anthropic, any
  other summarizer you pass, another `ollama_url` and a model tagged `cloud`. Add
  `include_tool_arguments=True` to send them. `False` never does.
- **Changed route:** requests to Ollama at the default address no longer go through an HTTP proxy.
  If you need the proxy, pass `ollama_url="http://127.0.0.1:11434/api/chat"`. Arguments are then
  left out by default.
- Fix: a tool call without text reached the summarizer as `[ASSISTANT]: None`. While there is
  room in the prompt, it now gets the tool name, a number that matches the result, and the
  arguments or a note that they were left out.
- One call sends at most 2,000 characters of arguments, and the calls of one message share 8,000
  evenly. Beyond that the middle is left out and marked.
- Tool calls never make the whole prompt longer than about 6,000 characters, or than it would be
  without them, because Ollama can drop the start of a long prompt. The newest calls come first.
  The scaffold says how many calls have details left out. If messages and tool results alone are
  longer than that, no call is described. `include_tool_arguments=True` has no such limit.
- Fix: `validate` reads the names and arguments of tool calls. An unchanged chat no longer loses
  a path that only a tool call names. A phrase must lie within one name, key or value, so a
  command stored as a list of words is reported as missing. Without `facts=[...]`, more facts can
  be found and reported as dropped, and values from arguments can appear in a receipt you log.
  The size change now counts tool calls too.
- Fix: with no facts to look for, `Receipt.summary()` says that nothing was checked instead of
  `0/0 facts survived (100%)`. `ok` is still `True` and `survival_rate` still `1.0`, so check
  `total` as well.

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
