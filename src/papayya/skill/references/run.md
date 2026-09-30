# Deploy, run, and see what happened

Every command takes a global `--env NAME`, written **before** the command —
`papayya --env prod deploy` (`papayya envs list` shows them). An `--env` that names nothing is refused.
Before touching a production env, confirm with the user which env they mean.

## Deploy

```bash
papayya deploy              # discovers ./agent.py
papayya deploy pipeline.py  # or name the file
papayya deploy --dry-run    # preview schedule/trigger changes only
```

`deploy` bundles the whole directory (skipping `.git`, `venv`/`.venv`,
`__pycache__`, `node_modules`, `dist`, `build`), uploads it, and **exits 0 only once the worker
pool has imported the bundle.** A non-zero exit carries the reason — most often
an import the pool doesn't have, or an import error in the user's code. Read it
and fix the cause; don't retry blindly.

It also applies the agent's caps (`concurrency_per_key`, `rate_limit`,
`max_duration_seconds`) and reconciles `@schedule` / `@trigger` decorators, and
prints what it changed.

## One item

```bash
papayya run triage '{"id": "T-1001", "text": "refund not received"}' --item-id T-1001
papayya run triage '{...}' --item-id T-1001 --partition-key acme
```

- First argument: the agent's `name=` (or its uuid). If the file declares
  several agents, pass the name.
- A JSON object or array is sent as JSON; anything else as a string.
- Always pass `--item-id` with the user's own id for the work.
- It waits and prints the run id, steps and final status.

## A pile of items

One JSON object per line; `input` is what the function receives:

```jsonl
{"input": {"id": "T-1001", "text": "..."}, "item_id": "T-1001", "partition_key": "acme"}
{"input": {"id": "T-1002", "text": "..."}, "item_id": "T-1002", "partition_key": "globex"}
```

```bash
papayya agents list                                   # NDJSON — copy the agent's "id" (a uuid)
papayya runs submit --agent <agent-uuid> --file items.jsonl
papayya runs submit --agent <agent-uuid> --file items.jsonl --budget 20   # pause the run at ~$20
```

`runs submit --agent` takes the **uuid**, not the name. It prints
`Run submitted: <run-id>` and returns immediately — the items run on the pool.

**Two kinds of run id.** The id `runs submit` prints is the *submission*; each
item also gets its own run id (the `id` field in `items list`, and what
`triage list` and `items get` print). `status`, `items list --run`, `pull --run`
and `release --run` take the submission id. `logs`, `replay` and `pull --like`
take an item's own run id.
Throughput is the number of workers, not a submit flag.

**`--budget N` caps the whole run.** When its estimated spend passes N, the run
pauses: nothing new starts, items in flight stop at their next step (their
finished steps are kept), and `papayya status <run-id>` shows `Budget: … —
PAUSED`. Expect a small overshoot — up to one step per item that was in
flight. `papayya resume <run-id> --budget <new total>` (or `--no-budget`)
continues every one of them; this spends money, so it needs the user's
go-ahead and the new number from them. Re-drives (`replay`, `release`) are
separate runs and are not counted against the original run's budget.

Generating the JSONL from the user's own data source is usually a few lines of
Python; keep `item_id` stable and meaningful (a re-submission with the same
ids is how history joins up).

## See what happened

```bash
papayya runs list                     # newest first; --agent triage, --item T-1001
papayya status <run-id>               # state, outcome (ok / degraded / failed), cost, why
papayya logs <item-run-id> --tail 20  # one item's steps (an item's run id, not the submission's)
papayya items list --run <run-id>     # NDJSON, one item per line; --status failed, --tenant acme
papayya items list --item-prefix DOC-2001#   # every page of one document
papayya items get T-1001              # one item, by the user's id
papayya items stream <item-id>        # follow a running item's steps live
papayya triage list                   # everything that needs attention
```

How to read them:
- **Read `status` first, then outcome.** `failed` means it raised through its
  retries — its `worst_outcome_status` can still say `ok`, so never judge an
  item by that field alone. Only for `completed` items does the outcome
  (`worst_outcome_status`: `ok` / `degraded` / `failed`) say whether it worked.
- `papayya status <submission-id>` prints the run's status line (which counts
  failed items) and an `Outcome:` line that counts **degraded steps only** —
  report both lines. `runs list` shows only the status column.
- `failed` means it raised through its retries; `status` and `logs` say why.
- `paused` means a fence stopped it (a budget, a streak of degraded items) —
  that's `papayya resume`, see recover.md. A budget pause needs a new budget.
- `queued` for seconds is normal; `queued` for many minutes usually means no
  worker is running or a per-tenant cap is holding it. `status` says how long
  it has waited.
- Cost `—` is unpriced (no rate card entry for the model), not free.
  `papayya rate-card set` adds prices; ask the user for the numbers.

## Schedules and triggers

Stack above `@agent` (order matters — schedule/trigger on top):

```python
import papayya
from papayya import agent

@papayya.schedule("0 9 * * 1-5", timezone="UTC")          # each fire is one run
@papayya.trigger(name="inbound-ticket", secret_env="TICKET_HMAC_SECRET")
@agent(name="triage")
def triage(run, ticket: dict) -> dict: ...
```

They take effect on the next `papayya deploy`, which prints the diff and prints
a trigger's signing secret **once** — tell the user to store it. Schedules
made in the dashboard are never touched by a deploy.
`papayya schedules list`, `papayya triggers list` show what exists.

## Environments

```bash
papayya envs list
papayya envs use prod
papayya --env prod deploy
```

Envs are created by `papayya login --env NAME` (interactive — the user runs it)
or `papayya envs create NAME` from a project and key the user already has.
