"""W6 — after the agent exits, ask the server what actually happened.

The agent's account of itself is not evidence. A wizard that "finished" with
no item run is the failure plan 69 closed for deploy: exit 0 only when the
thing the user came for exists on the server.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

# (argv after `papayya --env <env>`) -> stdout. Injected so tests use canned output.
Runner = Callable[[list[str]], str]


def cli_runner(papayya: Path, env: str) -> Runner:
    def run(args: list[str]) -> str:
        out = subprocess.run([str(papayya), "--env", env, *args],
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(f"`papayya {' '.join(args)}` failed: {out.stderr.strip()}")
        return out.stdout
    return run


def _ndjson(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def snapshot_run_ids(run: Runner) -> set[str]:
    """Run ids that existed before the handoff.

    Ids, not a timestamp: there is no `--since`, and the user's clock and the
    server's need not agree.
    """
    return {r["id"] for r in _ndjson(run(["runs", "list", "--json", "--limit", "100"])) if "id" in r}


def item_verdict(item: dict) -> str:
    """`status` first; only a completed item's verdict is its outcome (run.md)."""
    status = item.get("status") or "unknown"
    if status != "completed":
        return status
    return item.get("worst_outcome_status") or "ok"


@dataclass
class Result:
    ok: bool
    headline: str
    items: list[dict] = field(default_factory=list)
    next_step: str = ""
    run_id: str | None = None


def check(run: Runner, before: set[str]) -> Result:
    runs = _ndjson(run(["runs", "list", "--json", "--limit", "100"]))
    new = [r for r in runs if r.get("id") and r["id"] not in before]
    if not new:
        agents = _ndjson(run(["agents", "list"]))
        if not agents:
            return Result(False, "No agent is deployed yet.",
                          next_step="papayya deploy")
        return Result(False, "An agent is deployed, but no item ran.",
                      next_step="papayya run <agent> '<input json>' --item-id <your id>")

    newest = new[0]  # runs list is newest first
    items = _ndjson(run(["items", "list", "--run", newest["id"]]))
    agent = newest.get("agent") or "?"
    if not items:
        return Result(False, f'Run {newest["id"]} of agent "{agent}" has no items yet.',
                      run_id=newest["id"], next_step=f"papayya status {newest['id']}")
    verdicts = [item_verdict(i) for i in items]
    ok = all(v == "ok" for v in verdicts)
    first = items[0]
    label = first.get("item_id") or first.get("id")
    head = f'Agent "{agent}" deployed · item {label} ran: {verdicts[0]}'
    if len(items) > 1:
        head += f" (+{len(items) - 1} more)"
    return Result(ok, head, items=items, run_id=newest["id"],
                  next_step="" if ok else f"papayya items get {label}")


def item_link(base_url: str, item: dict) -> str | None:
    """`<base_url>/items/<item run uuid>` — self-hosted serves the dashboard on
    the same origin as the API (byoc/Caddyfile). The page is keyed by the run
    uuid, NOT the user's item id. Local compose splits the two ports, so no link.
    """
    uuid = item.get("id")
    if not uuid:
        return None
    if urlsplit(base_url).port == 8090:
        return None
    return f"{base_url.rstrip('/')}/items/{uuid}"
