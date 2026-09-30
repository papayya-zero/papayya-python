"""The Papayya agent skill, and the one function that installs it.

The skill (``papayya/skill/``) teaches a user's coding agent to adopt, run and
recover with Papayya. It ships INSIDE the wheel, next to the CLI it describes,
rather than from a website or a plugin marketplace, for one reason: every
command it teaches has to be one this CLI has. The docs already describe 0.3.0
while PyPI serves 0.2.0; a skill fetched from anywhere else would inherit that
skew and teach an agent verbs its CLI doesn't have. Installed from the package,
the skill and the CLI are the same version by construction, and the version is
stamped into SKILL.md so an agent can check it.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata, resources
from pathlib import Path

SKILL_NAME = "papayya"
_VERSION_TOKEN = "{{PAPAYYA_VERSION}}"


class SkillInstallError(Exception):
    """The target exists and is not a Papayya skill — never overwritten."""


@dataclass
class InstallResult:
    target: Path
    written: list[Path]
    removed: list[Path]
    version: str


def _version() -> str:
    try:
        return metadata.version("papayya")
    except metadata.PackageNotFoundError:
        return "unknown"


def _bundled_files() -> dict[str, str]:
    """Relative path -> text for every file in the packaged skill."""
    root = resources.files("papayya") / "skill"
    out: dict[str, str] = {}

    def walk(node, prefix: str) -> None:
        for child in node.iterdir():
            rel = f"{prefix}{child.name}"
            if child.is_dir():
                if child.name != "__pycache__":
                    walk(child, rel + "/")
            elif child.name.endswith(".md"):
                out[rel] = child.read_text(encoding="utf-8")

    walk(root, "")
    return out


def _is_ours(target: Path) -> bool:
    skill_md = target / "SKILL.md"
    if not skill_md.exists():
        return False
    head = skill_md.read_text(encoding="utf-8", errors="replace")[:500]
    return f"\nname: {SKILL_NAME}\n" in head


def install(skills_dir: Path) -> InstallResult:
    """Write the skill to ``skills_dir/papayya``, replacing an older copy.

    A directory already at the target that is not a Papayya skill is refused
    rather than merged into: it is someone else's, and a half-overwritten skill
    is worse than none.
    """
    target = skills_dir / SKILL_NAME
    if target.exists() and any(target.iterdir()) and not _is_ours(target):
        raise SkillInstallError(
            f"{target} exists and is not a Papayya skill — not overwriting it. "
            f"Move it, or pass --dir to install somewhere else."
        )

    version = _version()
    files = _bundled_files()

    # Replace wholesale: a reference file dropped in a newer release must not
    # linger and keep teaching the old CLI.
    removed = [
        p for p in sorted(target.rglob("*.md"))
        if p.relative_to(target).as_posix() not in files
    ] if target.exists() else []
    for p in removed:
        p.unlink()

    written: list[Path] = []
    for rel, text in sorted(files.items()):
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text.replace(_VERSION_TOKEN, version), encoding="utf-8")
        written.append(dest)

    return InstallResult(target=target, written=written, removed=removed, version=version)
