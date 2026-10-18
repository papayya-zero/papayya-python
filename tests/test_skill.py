"""The agent skill: it installs, and it never teaches a command this CLI lacks.

The second half is the reason the skill ships in the wheel. An agent follows a
skill literally, so a renamed verb or a dropped flag becomes a confident wrong
instruction the moment it drifts. This test reads every ``papayya ...`` line the
skill contains and resolves it against the real click tree — command path, then
each ``--flag`` — so the drift fails here instead of in a customer's terminal.
"""

from __future__ import annotations

import re
import shlex
from importlib import resources

import click
import pytest
from click.testing import CliRunner

from papayya import _skill
from papayya.cli import main

# Commands the skill names only to say they do NOT exist.
_NEGATIVE = {("dev",)}


def _skill_texts() -> dict[str, str]:
    return _skill._bundled_files()


def _papayya_invocations(text: str) -> list[str]:
    """Every `papayya ...` invocation in code blocks and inline code."""
    found: list[str] = []
    lang = None  # None outside a fence, else the fence's language tag
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            lang = None if lang is not None else stripped[3:].strip()
            continue
        if lang in ("", "bash"):
            line = stripped.split(" #", 1)[0].strip()
            if line.startswith("papayya "):
                found.append(line)
    for inline in re.findall(r"`(papayya [^`]+)`", text):
        found.append(inline)
    return found


def _resolve(tokens: list[str]) -> tuple[click.Command, list[str], list[str]]:
    """Walk the click tree; return (leaf command, path, remaining tokens)."""
    cmd: click.Command = main
    path: list[str] = []
    rest = list(tokens)
    # Global options come before the subcommand.
    while rest and rest[0] in ("--env", "--api-key", "--base-url"):
        rest.pop(0)
        if rest:
            rest.pop(0)
    while rest and isinstance(cmd, click.Group) and not rest[0].startswith("-"):
        sub = cmd.get_command(click.Context(cmd), rest[0])
        if sub is None:
            break
        path.append(rest.pop(0))
        cmd = sub
    return cmd, path, rest


def _all_invocations() -> list[tuple[str, str]]:
    out = []
    for name, text in _skill_texts().items():
        for inv in _papayya_invocations(text):
            out.append((name, inv))
    return out


def test_skill_is_packaged():
    files = _skill_texts()
    assert "SKILL.md" in files
    assert {"references/adopt.md", "references/run.md", "references/recover.md"} <= set(files)
    # Every reference SKILL.md links to is a file that ships.
    for link in re.findall(r"\]\((references/[^)]+)\)", files["SKILL.md"]):
        assert link in files, link


def test_frontmatter_is_agent_skills_shaped():
    head = _skill_texts()["SKILL.md"].split("---", 2)[1]
    assert re.search(r"^name: papayya$", head, flags=re.M)
    desc = re.search(r"^description: (.+)$", head, flags=re.M)
    assert desc and len(desc.group(1)) <= 1024


def test_no_budget_is_taught_as_a_control():
    """Plan 72: budgets are not part of the product's mechanics. `runs submit`
    and `schedules` still DECLARE --budget (hidden, to refuse it with the
    reason), so the command check above would pass a taught `--budget`; this
    catches it."""
    for source, text in _skill_texts().items():
        for inv in _papayya_invocations(text):
            assert "--budget" not in inv and "--no-budget" not in inv, (
                f"{source}: `{inv}` teaches a budget flag")
        assert not re.search(r"budget_usd=\d", text), (
            f"{source}: teaches @agent(budget_usd=) as a cap")


@pytest.mark.parametrize("source,invocation", _all_invocations())
def test_every_taught_command_exists(source: str, invocation: str):
    if "<cmd>" in invocation:
        return  # prose about the CLI in general, not a command
    tokens = shlex.split(invocation.replace("<", "X").replace(">", "X").replace("…", ""))[1:]
    cmd, path, rest = _resolve(tokens)
    if tuple(path) in _NEGATIVE or (not path and rest and (rest[0],) in _NEGATIVE):
        return
    if not path and all(t.startswith("-") for t in rest):
        path = []  # top-level flags only, e.g. `papayya --version`
    else:
        assert path, f"{source}: `{invocation}` names no papayya command"
    assert not isinstance(cmd, click.Group) or not rest or rest[0].startswith("-"), (
        f"{source}: `{invocation}` — `{rest[0]}` is not a subcommand of papayya {' '.join(path)}"
    )
    known = {o for p in cmd.params for o in (*p.opts, *p.secondary_opts)}
    known |= {"--env", "--help"}
    for tok in rest:
        if tok.startswith("-"):
            flag = tok.split("=", 1)[0]
            assert flag in known, (
                f"{source}: `{invocation}` — papayya {' '.join(path)} has no {flag}"
            )


def test_install_writes_versioned_skill(tmp_path):
    result = _skill.install(tmp_path)
    skill_md = (tmp_path / "papayya" / "SKILL.md").read_text()
    assert "{{PAPAYYA_VERSION}}" not in skill_md
    assert f'papayya-version: "{result.version}"' in skill_md
    assert (tmp_path / "papayya" / "references" / "recover.md").exists()


def test_reinstall_replaces_and_drops_stale_files(tmp_path):
    _skill.install(tmp_path)
    stale = tmp_path / "papayya" / "references" / "gone.md"
    stale.write_text("old verb")
    result = _skill.install(tmp_path)
    assert not stale.exists()
    assert stale in result.removed


def test_refuses_to_overwrite_a_foreign_skill(tmp_path):
    foreign = tmp_path / "papayya"
    foreign.mkdir()
    (foreign / "SKILL.md").write_text("---\nname: something-else\n---\n")
    with pytest.raises(_skill.SkillInstallError):
        _skill.install(tmp_path)
    assert "something-else" in (foreign / "SKILL.md").read_text()


def test_cli_install_defaults_to_the_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["skill", "install"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / ".claude" / "skills" / "papayya" / "SKILL.md").exists()
    assert "Commit .claude/skills/papayya" in result.output


def test_cli_install_dir(tmp_path):
    result = CliRunner().invoke(main, ["skill", "install", "--dir", str(tmp_path / "s")])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "s" / "papayya" / "SKILL.md").exists()
