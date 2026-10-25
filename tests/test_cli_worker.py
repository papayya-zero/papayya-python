"""`papayya worker` — run your agent file on this machine (plan 77 U4).

The queue contract is `celery -A app worker`: your code, your environment, no
deploy. What these pin:

  1. the worker asks only for its own file's agents (``?agents=``),
  2. an agent with a deployment is refused — its items run the bundle, so
     serving it from the file would run old code while the user edits new,
  3. an agent the project doesn't have is registered, with no bundle,
  4. the key reaches the worker through the environment, never argv.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from papayya import _config as cfg_module
from papayya import cli as cli_module
from papayya._config import save_cli_config
from papayya.runtime.worker import Worker


AGENT_FILE = """
from papayya import agent

@agent(name="invoices", model="gpt-4o-mini")
def invoices(run, doc):
    return {"total": 1}
"""


# --- the worker half: ?agents= ---------------------------------------------- #

class _Resp:
    status = 204

    def read(self):
        return b""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def _lease_url(monkeypatch, worker: Worker) -> str:
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    worker._poll_lease()
    return seen["url"]


def test_a_file_worker_asks_only_for_its_own_agents(tmp_path, monkeypatch):
    path = tmp_path / "agent.py"
    path.write_text(AGENT_FILE)
    w = Worker(dispatcher_url="http://cp:8090/v1/runtime", store_path=":memory:",
               agent_module_path=str(path), worker_id="w-test", lease_wait_seconds=0)

    assert _lease_url(monkeypatch, w).endswith("&agents=invoices")


def test_a_bootstrap_worker_sends_no_agent_filter(monkeypatch):
    """The pool serves whatever bundle a lease names; a filter would starve it."""
    w = Worker(dispatcher_url="http://cp:8090/v1/runtime", store_path=":memory:",
               agent_module_path=None, worker_id="w-test", lease_wait_seconds=0)

    assert "agents=" not in _lease_url(monkeypatch, w)


# --- the CLI half -------------------------------------------------------------- #

@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("PAPAYYA_API_KEY", "PAPAYYA_PROJECT_ID", "PAPAYYA_BASE_URL", "PAPAYYA_ENV"):
        monkeypatch.delenv(name, raising=False)
    config_dir = tmp_path / ".papayya"
    config_file = config_dir / "config.json"
    monkeypatch.setattr(cfg_module, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(cfg_module, "CONFIG_FILE", config_file)
    monkeypatch.setattr(cli_module, "_CONFIG_FILE", config_file)
    save_cli_config({
        "version": 2,
        "current_env": "dev",
        "envs": {"dev": {"api_key": "cpk_dev", "project_id": "p-dev",
                         "base_url": "http://cp.local:8090"}},
    })
    (tmp_path / "agent.py").write_text(AGENT_FILE)
    monkeypatch.chdir(tmp_path)


class _FakeAPI:
    agents: list[dict[str, Any]] = []
    deployments: dict[str, list] = {}
    created: list[dict[str, Any]] = []

    def __init__(self, config: Any) -> None:
        self.config = config

    def list_agents(self, project_id):
        return list(self.agents)

    def create_agent(self, **kw):
        _FakeAPI.created.append(kw)
        return {"id": "new-agent-id"}

    def list_deployments(self, agent_id):
        return self.deployments.get(agent_id, [])


@pytest.fixture
def fake_api(monkeypatch):
    _FakeAPI.agents, _FakeAPI.deployments, _FakeAPI.created = [], {}, []
    monkeypatch.setattr(cli_module, "APIClient", _FakeAPI)
    return _FakeAPI


@pytest.fixture
def exec_calls(monkeypatch):
    calls: list[tuple] = []

    def fake_exec(file, argv, env):
        calls.append((file, argv, env))
        raise SystemExit(0)

    monkeypatch.setattr(cli_module.os, "execvpe", fake_exec)
    return calls


def test_a_deployed_agent_is_refused(fake_api, exec_calls):
    fake_api.agents = [{"id": "a-1", "slug": "invoices"}]
    fake_api.deployments = {"a-1": [{"version": 3}]}

    result = CliRunner().invoke(cli_module.main, ["worker"])

    assert result.exit_code == 1
    assert "deployed in this project" in result.output
    assert exec_calls == []


def test_an_unknown_agent_is_registered_without_a_bundle(fake_api, exec_calls):
    result = CliRunner().invoke(cli_module.main, ["worker"])

    assert result.exit_code == 0, result.output
    assert [c["slug"] for c in fake_api.created] == ["invoices"]
    assert len(exec_calls) == 1


def test_the_worker_gets_the_key_in_its_environment_not_argv(fake_api, exec_calls, tmp_path):
    fake_api.agents = [{"id": "a-1", "slug": "invoices"}]

    CliRunner().invoke(cli_module.main, ["worker"])

    _file, argv, env = exec_calls[0]
    assert argv[1:4] == ["-m", "papayya.runtime", "--agent-module"]
    assert Path(argv[4]) == (tmp_path / "agent.py").resolve()
    assert argv[5:] == ["--dispatcher", "http://cp.local:8090/v1/runtime"]
    assert env["PAPAYYA_API_KEY"] == "cpk_dev"
    assert not any("cpk_dev" in a for a in argv)


def test_worker_is_hidden_until_the_server_half_lands():
    result = CliRunner().invoke(cli_module.main, ["--help"])

    assert " worker " not in result.output


# --- found by driving it (2026-10-25) ----------------------------------------- #

def _file_worker(tmp_path) -> Worker:
    path = tmp_path / "agent.py"
    path.write_text(AGENT_FILE)
    return Worker(dispatcher_url="http://cp:8090/v1/runtime", store_path=":memory:",
                  agent_module_path=str(path), worker_id="w-test", api_key="cpk_project")


def test_a_file_worker_marks_its_run_with_the_run_token(tmp_path):
    """The run lane refuses a project key with 403, so the run's status never
    left `queued` and `papayya run` waited forever. The run token is accepted."""
    from papayya.agent import reset_bootstrap_run_token, set_bootstrap_run_token

    w = _file_worker(tmp_path)
    tok = set_bootstrap_run_token("rt_for_this_run")
    try:
        assert w._run_lane_headers() == {"X-Api-Key": "rt_for_this_run"}
    finally:
        reset_bootstrap_run_token(tok)


def test_a_pool_worker_keeps_the_platform_key_on_the_run_lane():
    """A long item outlives the token's hour; the pool's key does not expire."""
    from papayya.agent import reset_bootstrap_run_token, set_bootstrap_run_token

    w = Worker(dispatcher_url="http://cp:8090/v1/runtime", store_path=":memory:",
               agent_module_path=None, worker_id="w-test", api_key="platform-key")
    tok = set_bootstrap_run_token("rt_for_this_run")
    try:
        assert w._run_lane_headers() == {"X-Api-Key": "platform-key"}
    finally:
        reset_bootstrap_run_token(tok)


def test_a_pool_worker_that_cannot_run_an_item_marks_the_run_failed(monkeypatch):
    """The lease was completed `failed` but the run row was never moved, so 19
    items a pool worker refused read `19 running` forever."""
    from papayya.runtime.worker import Lease

    w = Worker(dispatcher_url="http://cp:8090/v1/runtime", store_path=":memory:",
               agent_module_path=None, worker_id="w-test", api_key="platform-key",
               executor_reuse="off")
    terminal: list[tuple] = []
    monkeypatch.setattr(w, "_report_complete", lambda *a, **k: None)
    monkeypatch.setattr(w, "_mark_run_running", lambda run_id: None)
    monkeypatch.setattr(w, "_mark_run_terminal",
                        lambda run_id, status, *a, **k: terminal.append((run_id, status, k)))

    w._handle_lease(Lease(lease_id="l-1", agent="not-in-this-pool", item_id="R-1",
                          payload={"run_id": "run-1"}, agent_version=None))

    assert terminal == [("run-1", "failed", {"error": terminal[0][2]["error"],
                                             "error_category": "no_agent_module"})]
