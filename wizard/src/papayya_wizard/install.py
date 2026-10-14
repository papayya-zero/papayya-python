"""W2 — install papayya into the USER's project, with the user's own tool.

Never into the wizard's own environment: uvx throws that away, and the user's
code is what imports papayya. Every later step calls the CLI installed here,
so the wizard and the user's code always agree on the version.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .detect import Project, bin_dir


class InstallError(Exception):
    pass


@dataclass
class Installed:
    venv: Path
    papayya: Path   # the CLI every later step runs
    version: str


def install_commands(project: Project, spec: str) -> list[list[str]]:
    """The commands that put `spec` into the project, in order.

    Separate from running them so the table is testable.
    """
    root = project.root
    if project.manager == "uv":
        if (root / "pyproject.toml").exists():
            return [["uv", "add", spec]]
        # Scripts-only project: give it a venv, don't invent a pyproject.
        cmds = [] if project.venv else [["uv", "venv", ".venv"]]
        return cmds + [["uv", "pip", "install", "--python", ".venv", spec]]
    if project.manager == "poetry":
        return [["poetry", "add", spec]]
    venv = project.venv or (root / ".venv")
    cmds = [] if project.venv else [[sys.executable, "-m", "venv", ".venv"]]
    return cmds + [[str(bin_dir(venv) / "python"), "-m", "pip", "install", spec]]


def _poetry_venv(root: Path) -> Path:
    out = subprocess.run(["poetry", "env", "info", "-p"], cwd=root,
                         capture_output=True, text=True)
    if out.returncode != 0 or not out.stdout.strip():
        raise InstallError("poetry did not report its environment (`poetry env info -p`).")
    return Path(out.stdout.strip())


def install(project: Project, spec: str) -> Installed:
    for cmd in install_commands(project, spec):
        # Output streams to the user's terminal: an install that fails should
        # fail in the tool's own words, not a summary of them.
        res = subprocess.run(cmd, cwd=project.root)
        if res.returncode != 0:
            raise InstallError(f"`{' '.join(cmd)}` exited {res.returncode}.")

    if project.manager == "poetry":
        venv = _poetry_venv(project.root)
    else:
        venv = project.venv or (project.root / ".venv")

    cli = bin_dir(venv) / "papayya"
    if not cli.exists():
        raise InstallError(f"papayya installed, but {cli} is missing.")
    out = subprocess.run([str(cli), "--version"], capture_output=True, text=True)
    if out.returncode != 0:
        raise InstallError(f"`papayya --version` failed: {out.stderr.strip()}")
    return Installed(venv=venv, papayya=cli, version=_parse_version(out.stdout))


def _parse_version(text: str) -> str:
    # click's version_option prints e.g. "papayya, version 0.3.0" or "cli, version 0.3.0".
    words = text.strip().split()
    return words[-1] if words else "unknown"
