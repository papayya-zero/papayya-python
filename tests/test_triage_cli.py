"""Tests for the hosted ``papayya triage`` CLI commands.

Both lanes dispatch (Plan 41 R1, migration 070). The commands pick an endpoint
from the row's lane, because the same operator intent reaches the two lanes
differently: a quarantined run is non-terminal and its verbs move it
(``retry`` → ``release``, ``dismiss`` → ``discard``), while a degraded/failed
row is already terminal and its verbs record a disposition
(``retry`` → ``replay``, ``dismiss`` → ``dismiss``, plus ``acknowledge``).
These tests pin that dispatch. We mock the Papayya client so they stay
network-free — the SDK's resource methods have their own HTTP-level coverage
in ``test_triage_resource.py``.
"""

from __future__ import annotations

import json
from typing import Any

from click.testing import CliRunner

from papayya import cli as cli_module


class _FakeRuns:
    """Records dispatch decisions made by the CLI."""

    def __init__(self, get_response: dict | None = None) -> None:
        self.get_response = get_response or {}
        self.calls: list[tuple[str, str, dict]] = []

    def _record(self, name: str, run_id: str, **kwargs: Any) -> dict:
        self.calls.append((name, run_id, kwargs))
        return {"id": run_id, "via": name}

    def get(self, run_id: str) -> dict:
        self.calls.append(("get", run_id, {}))
        return self.get_response

    def release(self, run_id: str) -> dict:
        return self._record("release", run_id)

    def discard(self, run_id: str) -> dict:
        return self._record("discard", run_id)

    def quarantine(self, run_id: str, reason: str) -> dict:
        return self._record("quarantine", run_id, reason=reason)

    # DLQ lane (Plan 41 R1).
    def replay(self, run_id: str, **kwargs: Any) -> dict:
        return self._record("replay", run_id, **kwargs)

    def dismiss(self, run_id: str, **kwargs: Any) -> dict:
        return self._record("dismiss", run_id, **kwargs)

    def acknowledge(self, run_id: str) -> dict:
        return self._record("acknowledge", run_id)


class _FakeTriage:
    def __init__(self, pages: list[list[dict]]) -> None:
        # Caller passes pre-paginated rows; iter() yields them flat.
        self.pages = pages
        self.iter_calls: list[dict] = []

    def iter(self, **kwargs: Any):
        self.iter_calls.append(kwargs)
        for page in self.pages:
            for row in page:
                yield row


class _FakeClient:
    def __init__(self, runs: _FakeRuns, triage: _FakeTriage | None = None) -> None:
        self.runs = runs
        # Plan 34: quarantine ops live on the per-item resource (client.items).
        self.items = runs
        self.triage = triage or _FakeTriage([])
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _patch_client(monkeypatch, client: _FakeClient) -> _FakeClient:
    monkeypatch.setattr(cli_module, "_make_papayya_client", lambda ctx: client)
    return client


# ── list ──

def test_triage_list_streams_ndjson(monkeypatch) -> None:
    triage = _FakeTriage([
        [{"kind": "quarantine", "run_id": "q1"}, {"kind": "dlq", "run_id": "d1"}],
    ])
    client = _patch_client(monkeypatch, _FakeClient(_FakeRuns(), triage))

    result = CliRunner().invoke(
        cli_module.main, ["triage", "list", "--kind", "dlq", "--limit", "25"]
    )

    assert result.exit_code == 0, result.output
    assert triage.iter_calls == [{
        "partition_key": None,
        "tenant": None,
        "kind": "dlq",
        "page_size": 25,
    }]
    lines = [line for line in result.output.splitlines() if line.strip()]
    assert len(lines) == 2
    assert json.loads(lines[0])["run_id"] == "q1"
    assert json.loads(lines[1])["run_id"] == "d1"
    assert client.closed


def test_triage_list_forwards_partition_key_and_tenant(monkeypatch) -> None:
    triage = _FakeTriage([[]])
    client = _patch_client(monkeypatch, _FakeClient(_FakeRuns(), triage))

    result = CliRunner().invoke(
        cli_module.main,
        ["triage", "list", "--partition-key", "shard-1", "--tenant", "acme"],
    )

    assert result.exit_code == 0, result.output
    assert triage.iter_calls == [{
        "partition_key": "shard-1",
        "tenant": "acme",
        "kind": "all",
        "page_size": 50,
    }]


# ── retry / dismiss / acknowledge: pre-76 names for replay / dismiss ──
#
# Plan 76 moved the lane dispatch into the SDK (items.replay / items.dismiss
# read the item's state; tests/test_recovery_verbs.py pins which endpoint each
# state reaches). These subcommands are now hidden aliases: they must still
# work, call the plan 76 verb, and say what it is called now.


def test_triage_retry_is_replay_and_says_so(monkeypatch) -> None:
    runs = _FakeRuns(get_response={"status": "quarantine"})
    _patch_client(monkeypatch, _FakeClient(runs))

    result = CliRunner().invoke(cli_module.main, ["triage", "retry", "r1"])

    assert result.exit_code == 0, result.output
    assert [c[0] for c in runs.calls] == ["replay"]
    assert "papayya replay r1" in result.output


def test_triage_dismiss_is_dismiss_and_says_so(monkeypatch) -> None:
    runs = _FakeRuns(get_response={"status": "failed"})
    _patch_client(monkeypatch, _FakeClient(runs))

    result = CliRunner().invoke(cli_module.main, ["triage", "dismiss", "r2"])

    assert result.exit_code == 0, result.output
    assert runs.calls == [("dismiss", "r2", {})]
    assert "papayya dismiss r2" in result.output


def test_triage_acknowledge_is_dismiss_seen_and_says_so(monkeypatch) -> None:
    runs = _FakeRuns(get_response={"status": "failed"})
    _patch_client(monkeypatch, _FakeClient(runs))

    result = CliRunner().invoke(cli_module.main, ["triage", "acknowledge", "r5"])

    assert result.exit_code == 0, result.output
    assert runs.calls == [("dismiss", "r5", {"reason": "seen"})]
    assert "--reason seen" in result.output


def test_bare_triage_lists_the_inbox(monkeypatch) -> None:
    triage = _FakeTriage([[{"id": "r9"}]])
    _patch_client(monkeypatch, _FakeClient(_FakeRuns(), triage=triage))

    result = CliRunner().invoke(cli_module.main, ["triage", "--kind", "dlq"])

    assert result.exit_code == 0, result.output
    assert triage.iter_calls[0]["kind"] == "dlq"
    assert json.loads(result.output.strip()) == {"id": "r9"}
