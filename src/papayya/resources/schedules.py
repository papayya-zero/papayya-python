from __future__ import annotations
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from papayya.api import APIClient


class Schedules:
    """Hosted cron schedules.

    A schedule owns *when* an agent runs, plus the input for
    each fire. It does not own the agent's step ceiling: ``max_steps`` lives
    on ``@agent(name=..., max_steps=N)`` in the deployed bundle, which is what
    the worker actually reads. The parameter used to be accepted here and
    stored server-side while nothing applied it; the server now rejects it.
    """

    def __init__(self, api: APIClient) -> None:
        self._api = api

    def create(
        self,
        agent_id: str,
        cron: str,
        *,
        timezone: str | None = None,
        input: str | None = None,
        budget_cents: int | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"cron_expression": cron}
        if timezone:
            body["timezone"] = timezone
        if input:
            body["input"] = input
        if budget_cents is not None:
            from papayya._budget import warn_ignored
            warn_ignored("schedules.create(budget_cents=)")
        return self._api._request("POST", f"/v1/agents/{agent_id}/schedules", json=body)

    def list(self, agent_id: str | None = None) -> list[dict[str, Any]]:
        if agent_id:
            return self._api._request("GET", f"/v1/agents/{agent_id}/schedules")
        return self._api._request("GET", "/v1/schedules")

    def get(self, schedule_id: str) -> dict[str, Any]:
        return self._api._request("GET", f"/v1/schedules/{schedule_id}")

    def update(self, schedule_id: str, **kwargs: Any) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if "cron" in kwargs:
            body["cron_expression"] = kwargs["cron"]
        if "timezone" in kwargs:
            body["timezone"] = kwargs["timezone"]
        if "input" in kwargs:
            body["input"] = kwargs["input"]
        if "budget_cents" in kwargs:
            from papayya._budget import warn_ignored
            warn_ignored("schedules.update(budget_cents=)")
        if "enabled" in kwargs:
            body["enabled"] = kwargs["enabled"]
        return self._api._request("PATCH", f"/v1/schedules/{schedule_id}", json=body)

    def delete(self, schedule_id: str) -> None:
        self._api._http.request("DELETE", f"/v1/schedules/{schedule_id}")

    def enable(self, schedule_id: str) -> dict[str, Any]:
        return self.update(schedule_id, enabled=True)

    def disable(self, schedule_id: str) -> dict[str, Any]:
        return self.update(schedule_id, enabled=False)
