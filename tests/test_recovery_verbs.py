"""Plan 76: two recovery verbs that read the item's state.

`items.replay` and `items.dismiss` take one id OR a selection and pick the
endpoint from the item's status, so a caller never has to know that a paused
item wanted `/resume` and a quarantined one `/release`. The control plane is
stubbed with httpx.MockTransport; every test asserts the endpoint that was
actually called, because the whole point is which one.
"""

from __future__ import annotations

import warnings
from typing import Any

import httpx
import pytest

from papayya.api import APIClient, APIConfig
from papayya.resources.items import Items

RID = "11111111-2222-3333-4444-555555555555"


def _items(status: str | None = None, cohort: dict[str, Any] | None = None):
    calls: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        calls.append((request.method, path, dict(request.url.params)))
        if request.method == "GET" and path == f"/v1/durable/runs/{RID}":
            return httpx.Response(200, json={"id": RID, "status": status})
        if request.method == "GET" and path == "/v1/durable/cohorts":
            return httpx.Response(200, json=cohort or {})
        return httpx.Response(200, json={"run_id": "new", "status": "queued"})

    api = APIClient(APIConfig(api_key="cpk_test", base_url="http://mock"))
    api._http = httpx.Client(base_url="http://mock", transport=httpx.MockTransport(handler))
    return Items(api), calls


def _posts(calls):
    return [(p, q) for m, p, q in calls if m == "POST"]


@pytest.mark.parametrize(
    "status, endpoint, action",
    [
        ("paused", "resume", "resume"),
        ("quarantine", "release", "release"),
        ("failed", "replay", "replay"),
        ("completed", "replay", "replay"),  # degraded is completed + worst outcome
    ],
)
def test_replay_one_item_picks_the_endpoint_from_its_state(status, endpoint, action):
    items, calls = _items(status)
    out = items.replay(RID)
    assert _posts(calls) == [(f"/v1/durable/runs/{RID}/{endpoint}", {})]
    assert out["action"] == action


def test_replay_passes_reuse_and_version_flags_to_a_re_drive():
    items, calls = _items("failed")
    items.replay(RID, latest=True, fresh=True, force=True, tenant="acme")
    assert _posts(calls) == [(
        f"/v1/durable/runs/{RID}/replay",
        {"latest": "true", "fresh": "true", "force": "true", "tenant": "acme"},
    )]


@pytest.mark.parametrize("status", ["paused", "quarantine"])
def test_replay_refuses_latest_on_work_it_continues_in_place(status):
    items, calls = _items(status)
    with pytest.raises(ValueError, match="continues it in place"):
        items.replay(RID, latest=True)
    assert _posts(calls) == []


def test_replay_dry_run_says_what_it_would_do_and_does_nothing():
    items, calls = _items("paused")
    out = items.replay(RID, dry_run=True)
    assert out == {"dry_run": True, "item_id": RID, "status": "paused", "action": "resume"}
    assert _posts(calls) == []


def test_replay_a_selection_re_drives_the_set():
    items, calls = _items()
    out = items.replay(agent="enrich", tenant="acme", since="2026-10-18T00:00:00Z", latest=True)
    assert _posts(calls) == [(
        "/v1/durable/cohorts/replay",
        {"agent": "enrich", "tenant": "acme", "from": "2026-10-18T00:00:00Z", "latest": "true"},
    )]
    assert out["action"] == "replay_set"


def test_replay_a_selection_dry_run_returns_the_cohort():
    items, calls = _items(cohort={"members": [], "total": 46, "truncated": False})
    out = items.replay(probe="bf88", dry_run=True)
    assert out["dry_run"] is True and out["total"] == 46
    assert _posts(calls) == []


def test_replay_refuses_an_id_and_a_selection_together():
    items, _ = _items("failed")
    with pytest.raises(ValueError, match="OR a selection"):
        items.replay(RID, agent="enrich")


def test_replay_keeps_the_pre_76_run_id_keyword():
    items, calls = _items("failed")
    items.replay(run_id=RID)
    assert _posts(calls) == [(f"/v1/durable/runs/{RID}/replay", {})]


@pytest.mark.parametrize(
    "status, reason, endpoint",
    [
        ("failed", None, "dismiss"),
        ("failed", "wont-fix", "dismiss"),
        ("failed", "seen", "acknowledge"),
        ("quarantine", None, "discard"),
    ],
)
def test_dismiss_picks_the_endpoint_from_state_and_reason(status, reason, endpoint):
    items, calls = _items(status)
    out = items.dismiss(RID, reason=reason)
    assert _posts(calls) == [(f"/v1/durable/runs/{RID}/{endpoint}", {})]
    assert out["action"] == endpoint


def test_dismiss_refuses_seen_on_a_quarantined_item():
    items, calls = _items("quarantine")
    with pytest.raises(ValueError, match="abandoned"):
        items.dismiss(RID, reason="seen")
    assert _posts(calls) == []


def test_dismiss_a_selection_dismisses_each_member():
    cohort = {
        "members": [{"id": "a", "status": "failed"}, {"id": "b", "status": "completed"}],
        "total": 2,
        "truncated": False,
    }
    items, calls = _items(cohort=cohort)
    out = items.dismiss(agent="enrich", reason="seen")
    assert [p for p, _ in _posts(calls)] == [
        "/v1/durable/runs/a/acknowledge",
        "/v1/durable/runs/b/acknowledge",
    ]
    assert out == {"action": "dismiss_set", "dismissed": ["a", "b"], "failed": []}


def test_dismiss_refuses_a_set_bigger_than_one_page():
    items, calls = _items(cohort={"members": [], "total": 9000, "truncated": True})
    with pytest.raises(ValueError, match="narrow it"):
        items.dismiss(agent="enrich")
    assert _posts(calls) == []


@pytest.mark.parametrize(
    "method, endpoint",
    [("release", "release"), ("discard", "discard"),
     ("acknowledge", "acknowledge"), ("resume", "resume")],
)
def test_pre_76_methods_still_work_and_name_their_replacement(method, endpoint):
    items, calls = _items()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(items, method)(RID)
    assert _posts(calls) == [(f"/v1/durable/runs/{RID}/{endpoint}", {})]
    assert any(
        issubclass(w.category, DeprecationWarning) and "plan 76" in str(w.message)
        for w in caught
    )


def test_replay_a_submission_is_a_selection_on_its_run_id():
    items, calls = _items()
    items.replay(submission="sub-1")
    assert _posts(calls) == [("/v1/durable/cohorts/replay", {"run_id": "sub-1"})]
