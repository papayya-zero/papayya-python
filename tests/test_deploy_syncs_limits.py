"""`papayya deploy` carries the decorator's limits onto the agent.

It used to write agents.config only when it created the agent, so changing
`concurrency_per_key=` and redeploying changed nothing on the server. The
sync now runs after the bundle is ready, on every path that resolves an agent.
"""
from types import SimpleNamespace

from papayya.cli import _find_or_create_agent, _sync_decorator_limits


class FakeAPI:
    def __init__(self, config=None, agents=()):
        self.config = config
        self.agents = list(agents)
        self.patches = []
        self.created = []

    def get_agent(self, agent_id):
        return {"id": agent_id, "config": self.config}

    def list_agents(self, project_id):
        return self.agents

    def update_agent(self, agent_id, config):
        self.patches.append((agent_id, config))
        return {}

    def create_agent(self, project_id, name, slug, config):
        self.created.append(config)
        return {"id": "ag_new"}


def reg(**limits):
    base = dict(name="docproc", model="", max_steps=50, budget_usd=None,
                concurrency_per_key=None, rate_limit_per_min=None,
                max_duration_seconds=None)
    base.update(limits)
    return SimpleNamespace(**base)


def test_changed_limits_are_patched():
    api = FakeAPI({"model": "", "concurrency_per_key": 4})
    _sync_decorator_limits(api, "ag_1", reg(concurrency_per_key=1, max_duration_seconds=3600))
    assert api.patches == [("ag_1", {"concurrency_per_key": 1,
                                     "max_duration_seconds": 3600})]


def test_removing_a_limit_from_the_decorator_clears_it():
    api = FakeAPI({"rate_limit_per_min": 30})
    _sync_decorator_limits(api, "ag_1", reg())
    assert api.patches == [("ag_1", {"rate_limit_per_min": None})]


def test_unchanged_limits_send_nothing():
    api = FakeAPI({"concurrency_per_key": 2})
    _sync_decorator_limits(api, "ag_1", reg(concurrency_per_key=2))
    assert api.patches == []


def test_a_null_config_is_treated_as_empty():
    api = FakeAPI(None)
    _sync_decorator_limits(api, "ag_1", reg(max_duration_seconds=90))
    assert api.patches == [("ag_1", {"max_duration_seconds": 90})]


def test_finding_an_agent_does_not_touch_its_limits():
    # The sync belongs after the ready check, not here: a deploy that fails
    # its canary must not leave new caps live against the old bundle.
    api = FakeAPI(agents=[{"id": "ag_1", "slug": "docproc",
                           "config": {"concurrency_per_key": 4}}])
    assert _find_or_create_agent(api, "p", reg(concurrency_per_key=1)) == "ag_1"
    assert api.patches == []


def test_a_budget_added_after_the_agent_exists_reaches_it():
    """Plan 71 drive: an agent first deployed with no budget kept none through
    every later deploy — budget_usd was written only by the CREATE — so
    `@agent(budget_usd=0.10)` left the config at {model, max_steps} and its
    items took the $5 default."""
    api = FakeAPI({"model": "extract-mini", "max_steps": 50})
    _sync_decorator_limits(api, "ag_1", reg(budget_usd=0.10))
    assert api.patches == [("ag_1", {"budget_usd": 0.10})]
