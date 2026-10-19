"""Plan 76 on the command line: four recovery verbs, one selection.

`replay` and `dismiss` route one item by its state and a selection to the set
path; the pre-76 commands they absorb are reached through them without their
rename note, and still print it when typed directly. The SDK's own dispatch is
pinned in test_recovery_verbs.py; here we pin the CLI's routing, with the
client and the commands it delegates to replaced by recorders.
"""

from __future__ import annotations

from typing import Any

import pytest
from click.testing import CliRunner

from papayya import cli as cli_module


class _Items:
    def __init__(self, status: str | None = None, result: dict | None = None) -> None:
        self.status = status
        self.result = result or {}
        self.calls: list[tuple[str, tuple, dict]] = []

    def get(self, item_id: str) -> dict:
        self.calls.append(("get", (item_id,), {}))
        return {"id": item_id, "status": self.status}

    def replay(self, *args: Any, **kwargs: Any) -> dict:
        self.calls.append(("replay", args, kwargs))
        return {"status": "running", **self.result}

    def dismiss(self, *args: Any, **kwargs: Any) -> dict:
        self.calls.append(("dismiss", args, kwargs))
        return dict(self.result)


class _Client:
    def __init__(self, items: _Items) -> None:
        self.items = items

    def close(self) -> None:
        pass


def _client(monkeypatch, items: _Items) -> _Items:
    monkeypatch.setattr(cli_module, "_make_papayya_client", lambda ctx: _Client(items))
    return items


def _record_command(monkeypatch, cmd) -> list[dict]:
    seen: list[dict] = []

    def fake(**kwargs: Any) -> None:
        seen.append(kwargs)

    monkeypatch.setattr(cmd, "callback", fake)
    return seen


def _run(*args: str):
    return CliRunner().invoke(cli_module.main, list(args))


# ── replay: one item, by state ──

def test_replay_continues_a_paused_item_through_resume(monkeypatch):
    _client(monkeypatch, _Items("paused"))
    resumed = _record_command(monkeypatch, cli_module.resume_cmd)
    result = _run("replay", "it-1")
    assert result.exit_code == 0, result.output
    assert resumed == [{"run_id": "it-1"}]
    assert "plan 76" not in result.output  # they typed the new name


def test_replay_continues_a_quarantined_item_in_place(monkeypatch):
    items = _client(monkeypatch, _Items("quarantine"))
    result = _run("replay", "it-2")
    assert result.exit_code == 0, result.output
    assert ("replay", ("it-2",), {}) in items.calls
    assert "Continued in place: it-2" in result.output


@pytest.mark.parametrize("status", ["paused", "quarantine"])
def test_replay_refuses_latest_on_work_it_continues(monkeypatch, status):
    _client(monkeypatch, _Items(status))
    result = _run("replay", "it-3", "--latest")
    assert result.exit_code == 1
    assert "continues it in place" in result.output


def test_replay_dry_run_on_one_item_says_what_and_does_nothing(monkeypatch):
    items = _client(monkeypatch, _Items("failed"))
    result = _run("replay", "it-4", "--dry-run", "--latest")
    assert result.exit_code == 0, result.output
    assert "Would re-drive it-4 (failed) as a new run" in result.output
    assert "current version" in result.output
    assert [c[0] for c in items.calls] == ["get"]


# ── replay: a selection ──

def test_replay_a_selection_runs_the_set_path_quietly(monkeypatch):
    released = _record_command(monkeypatch, cli_module.release_cmd)
    result = _run("replay", "--agent", "enrich", "--tenant", "acme", "--latest", "-y")
    assert result.exit_code == 0, result.output
    assert len(released) == 1
    assert released[0]["agent"] == "enrich"
    assert released[0]["tenant"] == "acme"
    assert released[0]["latest"] is True and released[0]["yes"] is True
    assert "plan 76" not in result.output


def test_replay_a_selection_dry_run_previews_the_set(monkeypatch):
    items = _client(monkeypatch, _Items(result={
        "dry_run": True, "total": 2, "truncated": False,
        "members": [{"id": "a", "status": "failed"}, {"id": "b", "status": "failed"}],
    }))
    result = _run("replay", "--probe", "bf88", "--dry-run")
    assert result.exit_code == 0, result.output
    assert "Would re-drive 2 item(s):" in result.output
    assert items.calls[0][2]["probe"] == "bf88"
    assert items.calls[0][2]["dry_run"] is True


def test_replay_refuses_an_item_and_a_selection(monkeypatch):
    result = _run("replay", "it-5", "--agent", "enrich")
    assert result.exit_code == 1
    assert "OR a selection" in result.output


def test_replay_refuses_fresh_on_a_selection(monkeypatch):
    result = _run("replay", "--agent", "enrich", "--fresh")
    assert result.exit_code == 1
    assert "apply to one item" in result.output


def test_replay_with_nothing_says_what_it_needs():
    result = _run("replay")
    assert result.exit_code == 1
    assert "needs an item or a selection" in result.output


# ── dismiss ──

def test_dismiss_one_item_with_a_reason(monkeypatch):
    items = _client(monkeypatch, _Items(result={"id": "it-6", "action": "acknowledge"}))
    result = _run("dismiss", "it-6", "--reason", "seen")
    assert result.exit_code == 0, result.output
    assert items.calls[0][1] == ("it-6",)
    assert items.calls[0][2]["reason"] == "seen"
    assert "Dismissed: it-6 (seen)" in result.output


def test_dismiss_a_quarantined_item_says_it_was_abandoned(monkeypatch):
    _client(monkeypatch, _Items(result={"id": "it-7", "action": "discard"}))
    result = _run("dismiss", "it-7")
    assert result.exit_code == 0, result.output
    assert "Abandoned: it-7 (was quarantined)" in result.output


def test_dismiss_a_set_reports_what_did_not_go(monkeypatch):
    _client(monkeypatch, _Items(result={
        "action": "dismiss_set", "dismissed": ["a"],
        "failed": [{"item_id": "b", "error": "409"}],
    }))
    result = _run("dismiss", "--agent", "enrich")
    assert result.exit_code == 1
    assert "Dismissed 1 item(s)." in result.output
    assert "not dismissed: b" in result.output


# ── verify: a selection fetches first ──

def test_verify_a_selection_fetches_then_checks(monkeypatch, tmp_path):
    pulled = _record_command(monkeypatch, cli_module.pull_cmd)
    result = _run("verify", "--probe", "bf88", "--save", str(tmp_path / "fx"), "--no-record")
    # Nothing was actually written by the recorder, so the check finds no
    # fixtures — what matters here is that the fetch ran first, quietly.
    assert pulled and pulled[0]["probe_id"] == "bf88"
    assert pulled[0]["out_dir"] == str(tmp_path / "fx")
    assert "plan 76" not in result.output


def test_verify_no_run_fetches_and_stops(monkeypatch, tmp_path):
    pulled = _record_command(monkeypatch, cli_module.pull_cmd)
    result = _run("verify", "--agent", "enrich", "--save", str(tmp_path), "--no-run")
    assert result.exit_code == 0, result.output
    assert pulled and pulled[0]["agent"] == "enrich"
    assert "no fixtures" not in result.output.lower()  # never got to the check


def test_verify_no_run_needs_somewhere_to_save():
    result = _run("verify", "--agent", "enrich", "--no-run")
    assert result.exit_code == 1
    assert "needs --save" in result.output


def test_verify_refuses_fixtures_and_a_selection_together():
    result = _run("verify", "--probe", "bf88", "--fixtures", "./x")
    assert result.exit_code == 1
    assert "Pick one" in result.output


# ── the old names ──

@pytest.mark.parametrize(
    "argv, says",
    [
        (["resume", "x"], "papayya replay x"),
        (["release", "--agent", "enrich"], "papayya replay <selection>"),
        (["pull", "--agent", "enrich"], "papayya verify --save"),
        (["pull", "--like", "x"], "papayya triage --like"),
    ],
)
def test_old_verbs_still_run_and_say_their_new_name(monkeypatch, argv, says):
    # Stop each one right after its note: replace the API it would call next.
    def stop(*a: Any, **k: Any):
        raise SystemExit(0)

    monkeypatch.setattr(cli_module, "_env_scope", stop)
    monkeypatch.setattr(cli_module, "_make_papayya_client", stop)
    result = _run(*argv)
    assert says in result.output
    assert "plan 76" in result.output


def test_replay_a_submission_selects_everything_it_created(monkeypatch):
    released = _record_command(monkeypatch, cli_module.release_cmd)
    result = _run("replay", "--submission", "sub-1", "--latest", "-y")
    assert result.exit_code == 0, result.output
    assert released[0]["run_id"] == "sub-1"
