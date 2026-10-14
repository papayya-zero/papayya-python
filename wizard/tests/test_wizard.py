"""Plan 73's tables, without uv, poetry, git, a server or a coding agent."""

import json
from pathlib import Path

import httpx
import pytest

from papayya_wizard import connect, detect, handoff, install, verify


# --- W1 detect ---------------------------------------------------------------

def test_python_project_markers(tmp_path: Path):
    assert not detect.is_python_project(tmp_path)
    (tmp_path / "job.py").write_text("")
    assert detect.is_python_project(tmp_path)


@pytest.mark.parametrize("files,tools,expected", [
    ({"uv.lock": "", "pyproject.toml": "[project]"}, {"uv"}, "uv"),
    ({"poetry.lock": "", "pyproject.toml": "[tool.poetry]"}, {"poetry", "uv"}, "poetry"),
    ({"pyproject.toml": "[project]"}, {"uv"}, "uv"),
    ({"pyproject.toml": "[project]"}, set(), "pip"),
    ({"uv.lock": ""}, set(), "pip"),          # lock file but no uv on PATH
    ({"requirements.txt": ""}, {"uv"}, "pip"),  # no pyproject: don't invent one
])
def test_manager_table(tmp_path, files, tools, expected):
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    assert detect.detect_manager(tmp_path, which=lambda b: b if b in tools else None) == expected


def test_find_venv_prefers_project_dir(tmp_path):
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "pyvenv.cfg").write_text("")
    assert detect.find_venv(tmp_path, environ={}) == tmp_path / ".venv"
    assert detect.find_venv(tmp_path / "nope", environ={}) is None


# --- W2 install ----------------------------------------------------------------

def test_install_commands(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]")
    uv = detect.Project(tmp_path, "uv", None)
    assert install.install_commands(uv, "papayya>=0.3.0") == [["uv", "add", "papayya>=0.3.0"]]

    scripts = tmp_path / "scripts"; scripts.mkdir()
    cmds = install.install_commands(detect.Project(scripts, "uv", None), "x.whl")
    assert cmds[0] == ["uv", "venv", ".venv"] and cmds[1][:3] == ["uv", "pip", "install"]

    pip = install.install_commands(detect.Project(scripts, "pip", None), "papayya")
    assert pip[0][1:] == ["-m", "venv", ".venv"]
    assert pip[1][0].endswith(".venv/bin/python") and pip[1][-1] == "papayya"


def test_parse_version():
    assert install._parse_version("papayya, version 0.3.0\n") == "0.3.0"


# --- W3 connect ----------------------------------------------------------------

def test_normalize_and_env_name():
    assert connect.normalize_url("papayya.acme.internal/") == "https://papayya.acme.internal"
    assert connect.env_name_for("https://papayya.acme.internal") == "papayya-acme-internal"
    assert connect.env_name_for("http://localhost:8090") == "papayya-localhost-8090"
    with pytest.raises(ValueError):
        connect.normalize_url("ftp://x")


def _client(status, body=None):
    def handler(request):
        assert request.url.path == "/v1/version"
        assert "authorization" not in request.headers and "x-api-key" not in request.headers
        return httpx.Response(status, json=body) if body is not None else httpx.Response(status)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_probe_states():
    ok = connect.probe("https://p", _client(200, {"version": "0.3.0", "schema": {"version": 116, "dirty": False}}))
    assert ok.state == "ok" and "schema 116" in ok.detail
    assert connect.probe("https://p", _client(200, {"schema": {"dirty": True}})).state == "dirty"
    assert connect.probe("https://p", _client(404)).state == "old"
    assert connect.probe("https://p", _client(502)).state == "unreachable"


def test_logged_in_project_reads_v2_config(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"version": 2, "envs": {"papayya-x": {"project_id": "p1"}}}))
    assert connect.logged_in_project("papayya-x", cfg) == "p1"
    assert connect.logged_in_project("other", cfg) is None
    assert connect.logged_in_project("x", tmp_path / "missing.json") is None


# --- W5 handoff ----------------------------------------------------------------

def test_agent_env_scrubs_key_and_points_at_venv(tmp_path):
    env = handoff.agent_env(tmp_path / ".venv", "papayya-x",
                            base={"PATH": "/usr/bin", "PAPAYYA_API_KEY": "secret"})
    assert "PAPAYYA_API_KEY" not in env
    assert env["PATH"].startswith(str(tmp_path / ".venv" / "bin"))
    assert env["PAPAYYA_ENV"] == "papayya-x"


def test_only_verified_agents_launch_and_others_get_the_skill_path(tmp_path):
    claude = next(a for a in handoff.AGENTS if a.binary == "claude")
    codex = next(a for a in handoff.AGENTS if a.binary == "codex")
    assert claude.verified and not codex.verified
    assert handoff.prompt_for(claude, tmp_path) == handoff.PROMPT
    assert str(tmp_path / ".claude/skills/papayya/SKILL.md") in handoff.prompt_for(codex, tmp_path)
    assert handoff.installed_agents(which=lambda b: b == "codex") == [codex]


def test_prompt_keeps_the_review_rules():
    p = handoff.PROMPT
    assert "ONE real item" in p and "runs submit" in p
    assert "before setting any secret" in p and "deploy uploads all of it" in p


# --- W6 verify -----------------------------------------------------------------

def _runner(responses):
    def run(args):
        return responses[" ".join(args[:2])]
    return run


def _nd(*rows):
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def test_no_agent_deployed():
    r = verify.check(_runner({"runs list": "", "agents list": ""}), before=set())
    assert not r.ok and r.next_step == "papayya deploy"


def test_deployed_but_nothing_ran():
    run = _runner({"runs list": _nd({"id": "old"}), "agents list": _nd({"id": "a"})})
    r = verify.check(run, before={"old"})
    assert not r.ok and "no item ran" in r.headline


def test_new_run_judged_by_status_then_outcome():
    run = _runner({
        "runs list": _nd({"id": "new", "agent": "triage"}, {"id": "old"}),
        "items list": _nd({"id": "u1", "item_id": "DOC-2001", "status": "completed",
                           "worst_outcome_status": "ok"}),
    })
    r = verify.check(run, before={"old"})
    assert r.ok and "DOC-2001 ran: ok" in r.headline

    bad = _runner({
        "runs list": _nd({"id": "new", "agent": "triage"}),
        "items list": _nd({"id": "u1", "item_id": "D", "status": "completed",
                           "worst_outcome_status": "degraded"}),
    })
    assert not verify.check(bad, before=set()).ok
    assert verify.item_verdict({"status": "failed", "worst_outcome_status": "ok"}) == "failed"


def test_item_link_uses_run_uuid_not_item_id():
    item = {"id": "6f1c", "item_id": "DOC-2001"}
    assert verify.item_link("https://papayya.acme.internal", item) == "https://papayya.acme.internal/items/6f1c"
    assert verify.item_link("http://localhost:8090", item) is None
