"""W4 + W5 — teach the user's coding agent, then hand the terminal to it.

The wizard has no AI of its own (plan 73, decision 2). It installs the skill
that ships inside the papayya wheel and starts the user's agent, interactively,
with one prompt. The agent runs in its normal permission mode: the user
approves every edit and command.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .detect import bin_dir

SKILL_PATH = Path(".claude") / "skills" / "papayya"

PROMPT = (
    "Use the papayya skill. Put this project's per-item pipeline on Papayya: "
    "follow references/adopt.md — find the per-item function, add @agent with a "
    "name and model, name the item. Then follow references/run.md: deploy, and "
    "run ONE real item with `papayya run`. Ask me which item to use, and ask "
    "before setting any secret. Keep customer data out of this directory — "
    "deploy uploads all of it — and tell me before you deploy. Stop after the "
    "one item; don't use `papayya runs submit`."
)


@dataclass(frozen=True)
class Agent:
    name: str
    binary: str
    # argv after the binary; the prompt is appended.
    prompt_args: tuple[str, ...]
    # Driven end to end with the wizard (launch syntax AND skill discovery).
    # Only verified agents are launched; the rest get the prompt to paste
    # (plan 73 W5: their launch syntax and skill discovery are theirs, not ours).
    verified: bool


AGENTS: tuple[Agent, ...] = (
    Agent("Claude Code", "claude", (), verified=True),
    Agent("Cursor", "cursor-agent", (), verified=False),
    Agent("Codex", "codex", (), verified=False),
    Agent("Gemini CLI", "gemini", ("-i",), verified=False),
)


def installed_agents(which=shutil.which) -> list[Agent]:
    return [a for a in AGENTS if which(a.binary)]


def prompt_for(agent: Agent | None, root: Path) -> str:
    """Claude Code finds the skill on its own; anything else is told where it is."""
    if agent is not None and agent.binary == "claude":
        return PROMPT
    skill = root / SKILL_PATH / "SKILL.md"
    return f"Read {skill} first — it is the papayya skill, and its references are beside it. " + PROMPT


def install_skill(papayya: Path, root: Path) -> int:
    # `skill install` writes under Path.cwd(), so cwd must be the project root.
    return subprocess.run([str(papayya), "skill", "install"], cwd=root).returncode


def agent_env(venv: Path, env_name: str, base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment the agent runs in.

    - The project venv's bin first on PATH: the skill's first step is
      `papayya --version`, and if that finds nothing it tells the agent to
      `pip install papayya` — PyPI's, which may not be this version.
    - PAPAYYA_ENV (the CLI's envvar for --env) so every `papayya` the agent
      runs talks to the install the wizard logged into.
    - NO API key. The CLI reads it from its own config; a key in the agent's
      environment is a key in every subprocess the agent spawns.
    """
    env = dict(os.environ if base is None else base)
    env.pop("PAPAYYA_API_KEY", None)
    env["PATH"] = f"{bin_dir(venv)}{os.pathsep}{env.get('PATH', '')}"
    env["VIRTUAL_ENV"] = str(venv)
    env["PAPAYYA_ENV"] = env_name
    return env


def launch(agent: Agent, root: Path, env: dict[str, str]) -> int:
    argv = [agent.binary, *agent.prompt_args, prompt_for(agent, root)]
    return subprocess.run(argv, cwd=root, env=env).returncode
