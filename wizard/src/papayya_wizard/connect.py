"""W3 — connect to the user's own Papayya install.

Three rules from the plan-73 review, each because the CLI does something
surprising here:

- There is no default URL. `api.getpapayya.com` is not a service; every
  install is a hostname the customer chose.
- Always log in, into a DEDICATED env. `papayya login` has no "already logged
  in" check and overwrites whichever env it writes — without `--env` that is
  the user's current one, which may point at a different install.
- Never probe with a stored key. `--base-url` beats an env's stored URL but
  the env's stored key is still sent, so "are we already logged in?" asked
  that way hands install A's key to whatever URL was typed.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx

CONFIG_FILE = Path.home() / ".papayya" / "config.json"


def normalize_url(raw: str) -> str:
    url = raw.strip().rstrip("/")
    if not url:
        raise ValueError("empty URL")
    if "://" not in url:
        url = "https://" + url
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"not an http(s) URL: {raw!r}")
    return url


def env_name_for(url: str) -> str:
    """`https://papayya.acme.internal:8443` -> `papayya-acme-internal-8443`.

    Derived from the host so re-running the wizard against the same install
    reuses (and refreshes) the same env instead of piling up new ones.
    """
    parts = urlsplit(url)
    host = parts.hostname or "install"
    if parts.port:
        host = f"{host}-{parts.port}"
    slug = re.sub(r"[^a-z0-9]+", "-", host.lower()).strip("-")
    slug = slug.removeprefix("papayya-")
    return f"papayya-{slug}"


@dataclass
class Probe:
    state: Literal["ok", "old", "dirty", "unreachable"]
    detail: str = ""


def probe(url: str, client: httpx.Client | None = None) -> Probe:
    """`GET /v1/version` — unauthenticated, so no credential leaves the machine."""
    own = client is None
    client = client or httpx.Client(timeout=10, follow_redirects=True)
    try:
        resp = client.get(f"{url}/v1/version")
    except httpx.HTTPError as e:
        return Probe("unreachable", str(e))
    finally:
        if own:
            client.close()
    if resp.status_code == 404:
        # Older images predate the endpoint; that is not "down".
        return Probe("old", "this server has no /v1/version (an older image)")
    if resp.status_code != 200:
        return Probe("unreachable", f"/v1/version answered HTTP {resp.status_code}")
    try:
        body = resp.json()
    except ValueError:
        return Probe("unreachable", "/v1/version did not return JSON — is this a Papayya install?")
    schema = body.get("schema") or {}
    desc = f"server {body.get('version', '?')}, schema {schema.get('version', '?')}"
    if schema.get("dirty"):
        return Probe("dirty", desc + " — a migration did not finish (schema is dirty)")
    return Probe("ok", desc)


def login(papayya: Path, url: str, env: str) -> int:
    """Run the CLI's own device login, attached to the user's terminal."""
    return subprocess.run([str(papayya), "--base-url", url, "--env", env, "login"]).returncode


def logged_in_project(env: str, config_file: Path = CONFIG_FILE) -> str | None:
    """The project id login stored for `env`.

    Reads the CLI's config file (v2 shape: envs.<name>.project_id). Login
    prints the id but the wizard can't capture output it hands to the TTY.
    """
    try:
        data = json.loads(config_file.read_text())
    except (OSError, ValueError):
        return None
    env_cfg = (data.get("envs") or {}).get(env) or {}
    pid = env_cfg.get("project_id")
    return str(pid) if pid else None


def project_name(papayya: Path, env: str, project_id: str) -> str | None:
    out = subprocess.run([str(papayya), "--env", env, "projects", "get", project_id],
                         capture_output=True, text=True)
    if out.returncode != 0:
        return None
    try:
        return json.loads(out.stdout).get("name")
    except ValueError:
        return None
