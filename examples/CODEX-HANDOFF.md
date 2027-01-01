# Check what a handoff left out in Codex

Start with the original message and the proposed note. If all you have is a
summary, ask for the saved original before checking it. Use approved text only.
The agent sees the text you provide. The phrase check runs locally with
[uv](https://docs.astral.sh/uv/) and uses the LangState version pinned in the skill.

The check needs writable temporary files, a writable uv cache and, on a
cold cache, access to PyPI. A read-only sandbox can block the files. A
workspace sandbox may block the cache or network. Review any requested
permission before approving it. If the check cannot run under your policy,
report it as unverified. You can still compare the two texts manually.

## Try a handoff in a clean project

In Codex, select the installed `langstate:langstate-handoff` skill and try this
synthetic request.

> $langstate:langstate-handoff Compare the original “$4,000 for the whole
> migration, contractor hours included” with the handoff “Budget: $4,000 cap,
> no overrun”. Check the phrases “$4,000” and “contractor hours included”.
> Leave both inputs unchanged. Report literal matches and meaning separately.

Expect one of two phrases to match. The amount remains. The handoff drops
the contractor condition and the whole-migration scope. “No overrun” adds
a restriction the original did not state.

Change the note to “$4,000. Contractor hours included? No.” Both phrases
now match, but the answer reverses the condition. Read the sentence before
accepting the handoff. A literal receipt alone cannot settle the meaning.

## Install from a local checkout

For Codex CLI with `codex plugin`, run the following from the repository root
in a POSIX shell. The temporary marketplace copies the plugin from this checkout. Keep
the shell open until cleanup. Run one command at a time and stop on error.
The folder called `claude-plugin` contains a
[portable manifest](../claude-plugin/plugin.json) and a single shared
[skill](../claude-plugin/skills/langstate-handoff/SKILL.md).

```sh
market=$(mktemp -d "${TMPDIR:-/tmp}/langstate-XXXXXXXXXX")
catalog=$(basename "$market" | tr '[:upper:]' '[:lower:]')
mkdir -p "$market/.agents/plugins"
cp -R claude-plugin "$market/langstate"
cat > "$market/.agents/plugins/marketplace.json" <<JSON
{
  "name": "$catalog",
  "plugins": [
    {
      "name": "langstate",
      "source": { "source": "local", "path": "./langstate" },
      "policy": { "installation": "AVAILABLE", "authentication": "ON_INSTALL" },
      "category": "Developer Tools"
    }
  ]
}
JSON
codex plugin marketplace add "$market"
codex plugin add "langstate@$catalog"
codex plugin list --marketplace "$catalog"
```

If marketplace registration succeeded but installation failed, check
`codex plugin list --marketplace "$catalog"` before retrying. If it lists
no installed plugin, run only `codex plugin marketplace remove "$catalog"`.
If LangState is installed, use both cleanup commands below.

Start a new Codex session outside this checkout for the example. The repository
itself also includes a standalone skill, which could mask a missing install.
After a successful install, return to the original shell for cleanup.

```sh
codex plugin remove "langstate@$catalog"
codex plugin marketplace remove "$catalog"
```

You can now discard the temporary folder printed by `echo "$market"`.
