"""W1 — what kind of project is this, and what manages its environment.

Pure functions over a directory, so the table of cases is testable without a
real uv, poetry or git on the machine.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Manager = Literal["uv", "poetry", "pip"]

_PROJECT_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", "Pipfile")


@dataclass
class Project:
    root: Path
    manager: Manager
    venv: Path | None  # None for poetry until poetry tells us where its env is


def is_python_project(root: Path) -> bool:
    if any((root / m).exists() for m in _PROJECT_MARKERS):
        return True
    if any(root.glob("requirements*.txt")):
        return True
    # A bare directory of scripts is still a Python project — the shape a lot
    # of batch pipelines start in.
    return any(root.glob("*.py"))


def _pyproject_text(root: Path) -> str:
    try:
        return (root / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return ""


def detect_manager(root: Path, which=shutil.which) -> Manager:
    """The tool that owns this project's dependencies.

    A lock file is the strongest signal: it is what the user actually runs.
    Falling back to pip is always safe — it needs nothing but Python.
    """
    text = _pyproject_text(root)
    if (root / "uv.lock").exists() or "[tool.uv]" in text:
        if which("uv"):
            return "uv"
    if (root / "poetry.lock").exists() or "[tool.poetry]" in text:
        if which("poetry"):
            return "poetry"
    if (root / "pyproject.toml").exists() and which("uv") and not (root / "poetry.lock").exists():
        # A plain PEP 621 pyproject with uv available: `uv add` edits it in
        # place, which is what the user would do by hand.
        return "uv"
    return "pip"


def find_venv(root: Path, environ=os.environ) -> Path | None:
    """The project's virtualenv: `.venv`, `venv`, or the active one."""
    for name in (".venv", "venv"):
        cand = root / name
        if (cand / "pyvenv.cfg").exists():
            return cand
    active = environ.get("VIRTUAL_ENV")
    if active and (Path(active) / "pyvenv.cfg").exists():
        return Path(active)
    return None


def detect(root: Path) -> Project:
    return Project(root=root, manager=detect_manager(root), venv=find_venv(root))


def git_dirty(root: Path) -> bool | None:
    """True when there are uncommitted changes, None when it is not a git repo.

    The agent is about to edit files; the user should be able to `git diff`
    exactly what it did (plan 73 W1).
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root,
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return bool(out.stdout.strip())


def bin_dir(venv: Path) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin")
