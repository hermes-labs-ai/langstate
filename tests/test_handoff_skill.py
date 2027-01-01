"""The installable plugin carries the repository's handoff skill and the released package."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import langstate

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "claude-plugin"
MANIFEST = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
SKILL = PLUGIN / "skills" / "langstate-handoff" / "SKILL.md"
# The published README links here, and Codex loads it inside this repository.
REPOSITORY_COPY = ROOT / ".agents" / "skills" / "langstate-handoff" / "SKILL.md"
TEXT = SKILL.read_text(encoding="utf-8")
ORIGINAL = "$4,000 for the whole migration, contractor hours included"
PHRASES = "$4,000\ncontractor hours included\n"


def _run_skill_check(folder, original, handoff, phrases):
    script = re.search(r"<<'PY'\n(.*?)\nPY\n", TEXT, re.DOTALL)
    assert script, "the skill lost its check script"
    names = ("original.txt", "handoff.txt", "phrases.txt")
    for name, content in zip(names, (original, handoff, phrases), strict=True):
        (folder / name).write_text(content, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-", *names],
        input=script.group(1),
        cwd=folder,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_both_copies_of_the_skill_are_identical():
    assert REPOSITORY_COPY.read_bytes() == SKILL.read_bytes(), (
        "copy the changed SKILL.md over the other one"
    )
    assert f"\nname: {SKILL.parent.name}\n" in TEXT


def test_plugin_and_skill_follow_the_package_version():
    assert MANIFEST["version"] == langstate.__version__
    pins = re.findall(r"langstate==([\w.]+\w)", TEXT)
    assert pins and set(pins) == {langstate.__version__}


@pytest.mark.parametrize(
    ("handoff", "survived"),
    [
        ("Budget: $4,000 cap, no overrun", ["$4,000"]),
        ("$4,000. Contractor hours included? No.", ["$4,000", "contractor hours included"]),
    ],
)
def test_skill_check_gives_the_scores_the_skill_states(tmp_path, handoff, survived):
    assert handoff in " ".join(TEXT.split())
    result = _run_skill_check(tmp_path, ORIGINAL, handoff, PHRASES)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["total"] == 2
    assert receipt["survived"] == survived


@pytest.mark.parametrize(
    ("original", "phrases", "message"),
    [
        (ORIGINAL, "$5,000\n", "Not found in the original"),
        (ORIGINAL, "\n", "All three files need text"),
        ("", PHRASES, "All three files need text"),
    ],
)
def test_skill_check_stops_on_unusable_input(tmp_path, original, phrases, message):
    result = _run_skill_check(tmp_path, original, "Budget: $4,000", phrases)
    assert result.returncode == 1
    assert message in result.stderr
    assert result.stdout == ""


def test_portable_plugin_for_codex_uses_the_same_skill_and_release():
    portable = json.loads((PLUGIN / "plugin.json").read_text(encoding="utf-8"))
    assert portable.pop("$schema") == "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
    shared = ("name", "version", "description", "homepage", "repository", "license")
    assert portable == {key: MANIFEST[key] for key in shared}
    assert list((PLUGIN / "skills").glob("*/SKILL.md")) == [SKILL]


def test_handoff_check_preserves_both_inputs(tmp_path):
    handoff = "Budget: $4,000 cap, no overrun"
    result = _run_skill_check(tmp_path, ORIGINAL, handoff, PHRASES)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["dropped"] == ["contractor hours included"]
    assert (tmp_path / "original.txt").read_text(encoding="utf-8") == ORIGINAL
    assert (tmp_path / "handoff.txt").read_text(encoding="utf-8") == handoff
