"""Runs resource — INVOCATIONS (Plan 34 noun consolidation).

A run is one invocation of an agent: one ``map()`` call, one cron fire,
one submitted batch of items. This class is the pre-consolidation
``Batches`` submission surface renamed; ``Papayya().batches`` still
resolves here as a deprecated alias.

BREAKING (0.3.0, documented in CHANGELOG): ``Papayya().runs`` used to be
the per-item resource. Per-item access moved to ``Papayya().items``.
The old name persists with new semantics — it could not be aliased.

The HTTP wire below is FROZEN at the old paths (``POST /v1/batches``)
until Plan 34 Unit 5 gives the control-pane a distinguishable new-noun
route; only the SDK-side names changed in this release.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Iterator, TYPE_CHECKING

if TYPE_CHECKING:
    from papayya.api import APIClient


class Runs:
    """Client for submitting runs (invocations) to the hosted control plane.

    v1→v2 cutover note (unchanged mechanics): a run submission mints N
    durable per-item records that share a ``group_id`` and returns
    ``{group_id, agent_id, status, total_items, created_at}``. Poll a
    group as items filtered by ``group_id`` (``Papayya().items``).
    """

    def __init__(self, api: APIClient) -> None:
        self._api = api

    def list(
        self,
        *,
        agent: str | None = None,
        item_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """List this project's runs (invocations), newest first.

        The answer to "what have I run?", which had no client until plan 52 G1:
        ``items.list`` returns per-ITEM records as NDJSON and both ``status``
        and ``logs`` need a run id the caller had to keep, so a user who lost
        the id ``papayya run`` printed had no way back to their own work.

        ``agent`` narrows to one slug; omitted means every agent, which is the
        question as usually asked.

        ``item_id`` narrows to the runs that touched ONE of your records (plan
        57 D5) — the question "what ran my document", which had no answer at
        all. A re-driven document is spread across the submission that failed
        and the replay that fixed it; this returns both.

        The query string is urlencoded rather than concatenated: an agent slug
        or a document id containing `&` or a space used to produce a request
        the server read as different parameters entirely.
        """
        from urllib.parse import urlencode

        params: dict[str, str] = {}
        if agent:
            params["agent"] = agent
        if item_id:
            params["item_id"] = item_id
        if limit is not None:
            params["limit"] = str(limit)
        suffix = ("?" + urlencode(params)) if params else ""
        return self._api._request("GET", f"/v2/runs{suffix}")

    def create(
        self,
        agent_id: str,
        items: list[dict[str, Any]],
        *,
        name: str | None = None,
        budget_cents_cap: int | None = None,
        concurrency_cap: int | None = None,
        callback_url: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Submit a run via the JSON body path.

        Best for small item counts — the backend caps this path at 1,000
        items. For larger submissions, use :meth:`create_stream` which
        streams NDJSON and has no item ceiling (only a 1 GiB byte guard).

        Each item is ``{"input": <any>, "metadata"?: <any>}``. Items
        inherit the agent's configured max_steps; per-item
        overrides are deliberately not supported.
        """
        body: dict[str, Any] = {"agent_id": agent_id, "items": items}
        if name is not None:
            body["name"] = name
        if budget_cents_cap is not None:
            from papayya._budget import warn_ignored
            warn_ignored("runs.create(budget_cents_cap=)")
        if concurrency_cap is not None:
            body["concurrency_cap"] = concurrency_cap
        if callback_url is not None:
            body["callback_url"] = callback_url
        if idempotency_key is not None:
            body["idempotency_key"] = idempotency_key
        return self._api._request("POST", "/v1/batches", json=body)

    def create_stream(
        self,
        agent_id: str,
        items: Iterable[dict[str, Any]],
        *,
        name: str | None = None,
        budget_cents_cap: int | None = None,
        concurrency_cap: int | None = None,
        callback_url: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Submit a run via the NDJSON streaming path — no item ceiling.

        First NDJSON line is the header (run-level config). Every
        subsequent line is one item. Backend materialises per-item records
        in 1k-row chunks while the stream is open, then flips status
        queued once EOF lands. Use this path whenever the item count is
        large or unknown ahead of time.
        """
        header: dict[str, Any] = {"agent_id": agent_id}
        if name is not None:
            header["name"] = name
        if budget_cents_cap is not None:
            from papayya._budget import warn_ignored
            warn_ignored("runs.create_stream(budget_cents_cap=)")
        if concurrency_cap is not None:
            header["concurrency_cap"] = concurrency_cap
        if callback_url is not None:
            header["callback_url"] = callback_url
        if idempotency_key is not None:
            header["idempotency_key"] = idempotency_key

        def _lines() -> Iterator[bytes]:
            yield (json.dumps(header) + "\n").encode("utf-8")
            for item in items:
                yield (json.dumps(item) + "\n").encode("utf-8")

        resp = self._api._http.post(
            "/v1/batches",
            content=_lines(),
            headers={"Content-Type": "application/x-ndjson"},
        )
        if not resp.is_success:
            from papayya.api import PapayyaAPIError

            raise PapayyaAPIError(resp.status_code, resp.text)
        return resp.json()
