"""`uvx papayya-wizard` — the six steps of plan 73, in order."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from . import PAPAYYA_REQUIREMENT, __version__
from . import connect, detect, handoff, install, verify

DEMO_URL = "https://www.getpapayya.com/demo"


def _ok(msg: str) -> None:
    click.echo(f"  {click.style('✓', fg='green')} {msg}")


def _fail(msg: str, code: int = 1) -> None:
    click.echo(f"  {click.style('✗', fg='red')} {msg}", err=True)
    sys.exit(code)


@click.command()
@click.version_option(__version__, prog_name="papayya-wizard")
@click.option("--url", "url_opt", envvar="PAPAYYA_BASE_URL", default=None,
              help="Your Papayya install's URL. Asked for when not given.")
@click.option("--papayya-spec", default=PAPAYYA_REQUIREMENT, show_default=True,
              help="What to install: a requirement or a path to a wheel.")
@click.option("--agent", "agent_bin", default=None,
              help="Coding agent to hand off to (claude, cursor-agent, codex, gemini).")
@click.option("--no-agent", is_flag=True, default=False,
              help="Don't start a coding agent; print the prompt to paste instead.")
@click.option("--yes", "-y", is_flag=True, default=False,
              help="Don't ask before continuing on a dirty git tree.")
def main(url_opt: str | None, papayya_spec: str, agent_bin: str | None,
         no_agent: bool, yes: bool) -> None:
    """Put this Python project on Papayya: install, connect, teach your coding
    agent, and prove one item ran.

    The wizard has no AI of its own: your coding agent does the editing, in
    your terminal, asking you before every change. Nothing is sent to Papayya
    — the only server involved is your own install.
    """
    root = Path.cwd()
    click.echo(click.style("\n  Papayya wizard\n", bold=True))

    # W1 — detect
    if not detect.is_python_project(root):
        _fail("No Python project here. Papayya runs Python; run this from your "
              "project's root.")
    project = detect.detect(root)
    _ok(f"Python project: {root} ({project.manager})")
    dirty = detect.git_dirty(root)
    if dirty is None:
        click.echo("  ! Not a git repository — you won't be able to diff what "
                   "your agent changes.")
    elif dirty and not yes:
        if not click.confirm("  ! You have uncommitted changes. Your agent is about "
                             "to edit files; commit first so you can see exactly "
                             "what it did. Continue anyway?", default=False):
            sys.exit(1)

    # W2 — install
    try:
        inst = install.install(project, papayya_spec)
    except install.InstallError as e:
        _fail(str(e))
    _ok(f"Installed papayya {inst.version} into {inst.venv.relative_to(root) if inst.venv.is_relative_to(root) else inst.venv}")

    # W3 — connect
    raw = url_opt or click.prompt(
        "\n  Where is your Papayya install? (its URL; no install yet? press Enter)",
        default="", show_default=False)
    if not raw.strip():
        click.echo(f"\n  Papayya runs in your own cloud. Book a setup: {DEMO_URL}")
        sys.exit(0)
    try:
        url = connect.normalize_url(raw)
    except ValueError as e:
        _fail(str(e))
    p = connect.probe(url)
    if p.state == "unreachable":
        _fail(f"Can't reach {url}: {p.detail}")
    if p.state == "dirty":
        _fail(f"{url}: {p.detail}. Fix the install before connecting to it.")
    if p.state == "old":
        click.echo(f"  ! {p.detail}; continuing.")
    else:
        _ok(f"Reachable ({p.detail})")

    env = connect.env_name_for(url)
    click.echo(f"  Logging in to {url} as env \"{env}\" — approve this device in your browser.")
    if connect.login(inst.papayya, url, env) != 0:
        _fail("Login did not complete.")
    pid = connect.logged_in_project(env)
    name = connect.project_name(inst.papayya, env, pid) if pid else None
    _ok(f"Logged in · env \"{env}\" · project {name or pid or '?'}")

    # W4 — teach
    if handoff.install_skill(inst.papayya, root) != 0:
        _fail("`papayya skill install` failed.")
    _ok(f"Skill installed: {handoff.SKILL_PATH} — commit it so your team's agents get it")

    # W5 — hand off
    runner = verify.cli_runner(inst.papayya, env)
    try:
        before = verify.snapshot_run_ids(runner)
    except RuntimeError as e:
        _fail(str(e))

    found = handoff.installed_agents()
    agent = _pick_agent(found, agent_bin, no_agent)
    if agent is None or not agent.verified:
        if agent is not None:
            click.echo(f"\n  {agent.name} isn't wired up in this wizard yet.")
        click.echo("\n  Paste this into your coding agent, in this directory:\n")
        click.echo("  " + handoff.prompt_for(agent, root))
        click.echo(f"\n  Its terminal needs: export PATH=\"{detect.bin_dir(inst.venv)}:$PATH\" "
                   f"PAPAYYA_ENV={env}")
        click.echo(f"  When it has run one item, check it with: PAPAYYA_ENV={env} "
                   f"{inst.papayya} runs list")
        sys.exit(0)

    click.echo(f"\n  → Starting {agent.name} with the Papayya setup prompt…\n")
    handoff.launch(agent, root, handoff.agent_env(inst.venv, env))

    # W6 — prove
    click.echo("")
    try:
        res = verify.check(runner, before)
    except RuntimeError as e:
        _fail(str(e))
    if res.ok:
        _ok(res.headline)
        link = verify.item_link(url, res.items[0]) if res.items else None
        if link:
            click.echo(f"    See it: {link}")
        return
    click.echo(f"  {click.style('✗', fg='red')} {res.headline}", err=True)
    if res.next_step:
        click.echo(f"    Next: {res.next_step}   (with PAPAYYA_ENV={env})", err=True)
    sys.exit(1)


def _pick_agent(found: list[handoff.Agent], agent_bin: str | None,
                no_agent: bool) -> handoff.Agent | None:
    if no_agent:
        return None
    if agent_bin:
        for a in handoff.AGENTS:
            if a.binary == agent_bin:
                if a not in found:
                    _fail(f"{agent_bin} is not on your PATH.")
                return a
        _fail(f"Unknown agent {agent_bin!r}.")
    if not found:
        return None
    verified = [a for a in found if a.verified]
    if len(verified) == 1 or (verified and not sys.stdin.isatty()):
        return verified[0]
    if not verified:
        return found[0]
    names = [a.binary for a in verified]
    choice = click.prompt("  Which coding agent?", type=click.Choice(names), default=names[0])
    return next(a for a in verified if a.binary == choice)


if __name__ == "__main__":  # pragma: no cover
    main()
