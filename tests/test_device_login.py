"""`papayya login` connects a terminal without anyone handling a key.

The old flow asked the user to mint a credential in a browser and paste it
into a prompt. These tests pin the flow that replaced it: the CLI prints a
short code, the browser approves it, and the key is written to the config
file having never been displayed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from papayya import _config as cfg_module
from papayya import cli as cli_module
from papayya.api import PapayyaAPIError


@pytest.fixture
def tmp_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config_dir = tmp_path / ".papayya"
    config_file = config_dir / "config.json"
    monkeypatch.setattr(cfg_module, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(cfg_module, "CONFIG_FILE", config_file)
    monkeypatch.setattr(cli_module, "_CONFIG_FILE", config_file)
    return config_file


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("PAPAYYA_API_KEY", "PAPAYYA_PROJECT_ID", "PAPAYYA_BASE_URL", "PAPAYYA_ENV"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_browser_no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing in a test suite should open a browser or wait five seconds."""
    monkeypatch.setattr(cli_module, "_open_browser", lambda url: False)
    monkeypatch.setattr(cli_module.time, "sleep", lambda _s: None)


class FakeAPI:
    """Stands in for APIClient. Records what the CLI asked for."""

    START = {
        "device_code": "d" * 64,
        "user_code": "BCDF-GHJK",
        "verification_uri": "https://app.example.com/device",
        "verification_uri_complete": "https://app.example.com/device?code=BCDF-GHJK",
        "expires_in": 900,
        "interval": 5,
    }

    def __init__(self, polls: list[Any], projects: list[dict] | None = None,
                 start: Any | None = None) -> None:
        self._polls = list(polls)
        self._projects = projects if projects is not None else [{"id": "proj_1", "name": "Alpha"}]
        self._start = start
        self.client_names: list[str] = []
        self.polled_with: list[str] = []
        self.closed = 0

    def device_start(self, client_name: str) -> dict:
        self.client_names.append(client_name)
        if isinstance(self._start, Exception):
            raise self._start
        return self._start or dict(self.START)

    def device_poll(self, device_code: str) -> dict:
        self.polled_with.append(device_code)
        nxt = self._polls.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def list_projects(self) -> list[dict]:
        return self._projects

    def close(self) -> None:
        self.closed += 1


def install(monkeypatch: pytest.MonkeyPatch, fake: FakeAPI) -> None:
    """Every APIClient the login command builds is this one fake."""
    monkeypatch.setattr(cli_module, "APIClient", lambda config: fake)


APPROVED = {
    "status": "approved",
    "api_key": "cpk_abcd1234_secret",
    "project_id": "proj_1",
    "account_id": "acct_1",
}


def test_login_polls_until_approved_and_writes_the_key(
    tmp_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeAPI([{"status": "pending"}, {"status": "pending"}, APPROVED])
    install(monkeypatch, fake)

    result = CliRunner().invoke(cli_module.main, ["login"])

    assert result.exit_code == 0, result.output
    # The short code is what the user sees...
    assert "BCDF-GHJK" in result.output
    assert "https://app.example.com/device" in result.output
    # ...and the key is not. It went to the config file, not to a terminal
    # scrollback, a clipboard, or a screen share.
    assert "cpk_abcd1234_secret" not in result.output

    saved = json.loads(tmp_config.read_text())
    env = saved["envs"]["dev"]
    assert env["api_key"] == "cpk_abcd1234_secret"
    assert env["project_id"] == "proj_1"
    # It kept polling rather than giving up on the first "not yet".
    assert len(fake.polled_with) == 3
    assert set(fake.polled_with) == {"d" * 64}


def test_the_terminal_identifies_itself_to_the_approver(
    tmp_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The approval screen's only evidence is what we send here."""
    fake = FakeAPI([APPROVED])
    install(monkeypatch, fake)

    CliRunner().invoke(cli_module.main, ["login"])

    assert fake.client_names, "the CLI never said who it was"
    name = fake.client_names[0]
    assert "papayya CLI" in name
    # The version has to be the real one. It read `papayya.__version__` once —
    # an attribute that does not exist — and every approval screen said
    # "papayya CLI unknown on <host>", blunting the only line the approver is
    # supposed to recognise.
    assert "unknown" not in name, name
    import platform
    assert platform.node() in name


def test_the_browser_choice_of_project_is_the_one_saved(
    tmp_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Approval names a project. With two reachable, that is the answer —
    the old flow would have stopped and demanded --project-id."""
    fake = FakeAPI(
        [{**APPROVED, "project_id": "proj_2"}],
        projects=[{"id": "proj_1", "name": "Alpha"}, {"id": "proj_2", "name": "Beta"}],
    )
    install(monkeypatch, fake)

    result = CliRunner().invoke(cli_module.main, ["login"])

    assert result.exit_code == 0, result.output
    assert json.loads(tmp_config.read_text())["envs"]["dev"]["project_id"] == "proj_2"


def test_a_project_flag_that_contradicts_the_approval_is_refused(
    tmp_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Silently preferring either one would connect the CLI to a project the
    user did not mean, and the flag and the browser are both deliberate acts."""
    fake = FakeAPI(
        [APPROVED],
        projects=[{"id": "proj_1", "name": "Alpha"}, {"id": "proj_2", "name": "Beta"}],
    )
    install(monkeypatch, fake)

    result = CliRunner().invoke(cli_module.main, ["login", "--project-id", "proj_2"])

    assert result.exit_code == 1
    assert "approved 'proj_1'" in result.output
    assert not tmp_config.exists()


@pytest.mark.parametrize(
    "status,expected",
    [
        ("denied", "rejected in the browser"),
        ("expired", "expired"),
        ("redeemed", "already used"),
    ],
)
def test_every_refusal_names_the_next_step(
    tmp_config: Path, monkeypatch: pytest.MonkeyPatch, status: str, expected: str
) -> None:
    install(monkeypatch, FakeAPI([{"status": status}]))

    result = CliRunner().invoke(cli_module.main, ["login"])

    assert result.exit_code == 1
    assert expected in result.output
    assert not tmp_config.exists(), "a refused login must not write a config"


def test_an_old_control_plane_falls_back_to_pasting(
    tmp_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A self-hosted deployment that predates the device routes still logs in.
    Telling that user their server is broken would be wrong — it isn't."""
    fake = FakeAPI([], start=PapayyaAPIError(404, "not found"))
    install(monkeypatch, fake)

    result = CliRunner().invoke(cli_module.main, ["login"], input="cpk_pasted_key\n")

    assert result.exit_code == 0, result.output
    assert "doesn't support browser login" in result.output
    assert json.loads(tmp_config.read_text())["envs"]["dev"]["api_key"] == "cpk_pasted_key"


def test_key_flag_skips_the_handshake_entirely(
    tmp_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CI has no browser to approve anything in."""
    fake = FakeAPI([])  # any poll would IndexError
    install(monkeypatch, fake)

    result = CliRunner().invoke(cli_module.main, ["login", "--key", "cpk_ci_key"])

    assert result.exit_code == 0, result.output
    assert fake.polled_with == []
    assert json.loads(tmp_config.read_text())["envs"]["dev"]["api_key"] == "cpk_ci_key"


def test_login_writes_the_env_named_by_the_flag(
    tmp_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(monkeypatch, FakeAPI([APPROVED]))

    result = CliRunner().invoke(cli_module.main, ["--env", "staging", "login"])

    assert result.exit_code == 0, result.output
    saved = json.loads(tmp_config.read_text())
    assert saved["current_env"] == "staging"
    assert saved["envs"]["staging"]["api_key"] == "cpk_abcd1234_secret"
