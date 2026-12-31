# Contributing

## Getting started

1. Fork the repository.
2. Create a feature branch from `main`.
3. Install dependencies: `pip install -e ".[dev]"`
4. Make your changes.

## Running tests

```bash
python -m pytest tests/ -v
```

The default run is network-free. To also run the live Ollama integration
tests, set `LANGSTATE_LIVE_OLLAMA=1` with Ollama running locally and
`qwen3:4b` pulled.

Bugs and feature requests: https://github.com/hermes-labs-ai/langstate/issues

## Code style

- Line length: 100
- Target: Python 3.10+

## Pull requests

1. Keep changes focused — one feature or fix per PR.
2. Add tests for new functionality.
3. Update `CHANGELOG.md` under an `Unreleased` section.
4. Open a PR against `main` with a clear description of what and why.

## Maintainer review

For a Codex change, a separate Claude session owns review. For a Claude
change, use a separate Codex session. For other authors, assign an
independent maintainer. The reviewer runs `hermes-gate fast`, then
`hermes-gate review` on the same comparison. The installed
`hermes-gate-review` adapter uses the invoking session's tool family.
Verify the reviewer, commit pair and covered paths before accepting the
result. A run by the author cannot count as independent review.

If the adapter is unavailable, keep the review open and hand the same
comparison to another eligible reviewer. Resolve findings and rerun
affected checks after changes. Keep required human reviews and CI intact.
Use Sourcery only by request for substantive changes. Skip optional
hosted review for routine documentation.
