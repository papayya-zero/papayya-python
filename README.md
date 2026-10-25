# Papayya

**A task queue for AI work that knows the difference between "ran" and "worked".**

A queue retries the jobs that crash and marks everything else succeeded. With
AI, the expensive failures don't crash: the model returns `{}`, the wrong
field, or a confident wrong answer, and the worker acks it. Papayya runs your
function once per item, like any queue. It also records whether each item
**worked**, by your definition. When some come back wrong, you fix the code
and re-drive only those items.

```bash
pip install papayya
```

Papayya runs in your own infrastructure: the server, the workers and the
database live in your cloud. Point the CLI at your install with `papayya login`
(browser approval) or `PAPAYYA_BASE_URL` + `PAPAYYA_API_KEY`. Don't have an
install yet? [Book a setup call](https://www.getpapayya.com/demo).

## 1. Write the job

The job is a plain function. Its argument is the item and its return value is
the output. A raise means it failed, exactly like Celery or RQ.

The one new idea is this: when the function returns but the answer is wrong,
**say so**.

```python
# agent.py
import papayya
from papayya import agent

@agent(name="invoices", model="gpt-4o-mini")
def invoices(run, doc: dict) -> dict:
    fields = extract_fields(doc["text"])          # your code, unchanged

    if fields.get("total") is None:
        papayya.mark_degraded("no total found")   # ran, but didn't work
    return fields
```

- `name=` is required. `model=` is a display label; `papayya run` refuses an
  agent without one.
- `run` must be the first parameter, even if unused.
- Raise `papayya.NonRetriable("reason")` for a failure that retrying can't fix.
  Other raises are retried.

Papayya decides nothing about correctness on its own. It records your verdict
and acts on it. Out of the box it also flags the cases nobody wants: a
refusal, an empty completion, an answer cut off at the token limit.

## 2. Deploy and run it

```bash
papayya secrets set OPENAI_API_KEY sk-...    # injected at run time, never bundled
papayya deploy                               # exits 0 once your workers imported agent.py
papayya run invoices '{"id": "INV-1", "text": "..."}' --item-id INV-1
```

For many items, write one JSON object per line and submit the file:

```jsonl
{"input": {"id": "INV-1", "text": "..."}, "item_id": "INV-1"}
{"input": {"id": "INV-2", "text": "..."}, "item_id": "INV-2"}
```

```bash
papayya agents list                                   # copy the agent's id
papayya runs submit --agent <agent-id> --file items.jsonl
```

Give every item your own id (`item_id`): an invoice number, an order id,
`DOC-7#page-3`. Every recovery command uses it.

## 3. Find what didn't work, fix it, re-drive only that

Four commands. `verify`, `replay` and `dismiss` take one item id or a
selection (`--agent`, `--tenant`, `--outcome`, `--since`, `--until`,
`--submission`). `triage` lists everything that needs attention, narrowed by
`--tenant` or `--like <id>`.

| Command | Queue equivalent | What it does |
|---|---|---|
| `papayya triage` | dead-letter queue | items that failed **or came back wrong**; `--like <id>` finds everything like one item |
| `papayya verify` | — | runs your fixed code locally against the real inputs that went wrong |
| `papayya replay` | retry | re-drives the selection on your new code |
| `papayya dismiss` | purge | takes items off the list without running them |

```bash
papayya triage                                                # what needs attention
papayya verify --agent invoices --outcome not_ok \
    --save /tmp/fixtures --no-run                             # fetch the bad inputs, run nothing
# ...fix agent.py...
papayya verify --fixtures /tmp/fixtures --agent-module agent  # FIXED / STILL NOT OK / NEWLY BROKEN
papayya deploy
papayya replay --agent invoices --outcome not_ok --latest     # only the bad ones, on the new code
```

`verify` runs your function on your machine, side effects included. Keep
fixtures outside the project directory, because `deploy` bundles everything in it.

## When you need more

All optional. Nothing here is the price of entry.

- **Checks on a step.** Wrap a call as a step, and every result it returns
  goes through your checks:

  ```python
  from papayya import CheckVerdict

  def has_total(result):
      if isinstance(result, dict) and result.get("total") is None:
          return CheckVerdict("degraded", "no total")
      return None                                   # None = pass

  @agent(name="invoices", model="gpt-4o-mini", checks=[has_total])
  def invoices(run, doc: dict) -> dict:
      return run.step("extract", extract_fields, item_id=doc["id"])(doc["text"])
  ```

  `papayya.llm_judge(...)` scaffolds an LLM-graded check on your own model
  and key, run on a sample. A check that raises or times out counts as a pass.
- **Steps.** `run.step("label", fn, item_id=...)(args)` checkpoints a call. A
  re-drive on the same code reuses the steps that already succeeded, so a
  document that failed at page 17 of 40 re-runs 24 pages.
- **Model calls.** `@papayya.llm` on the function that calls your provider
  records model, tokens, cost and stop reason. Papayya never wraps, proxies or
  replaces your client.
- **Tenants.** Add `"partition_key": "acme"` to each item, and every verdict,
  cost and recovery command can be sliced by `--tenant acme`.
- **Per-tenant limits.** `@agent(concurrency_per_key=2, rate_limit="30/min")`.
- **Schedules and webhooks.** `@papayya.schedule("0 9 * * 1-5")` and
  `@papayya.trigger(name=..., secret_env=...)` above `@agent`, applied on deploy.
- **Human feedback.** `papayya.signal("INV-1", agent="invoices", verdict="bad")`
  from your app turns a customer complaint into a selection you can verify and replay.
- **Spend.** Tracked per item and per run, priced from your rate card
  (`papayya rate-card set`). Nothing ever pauses on spend.

## For coding agents

`papayya skill install` writes a skill that teaches Claude Code, Cursor and
similar tools to adopt and operate Papayya, at the version you have installed.

## Examples

Runnable pipelines with real incidents at
[github.com/papayya-zero/examples](https://github.com/papayya-zero/examples).

## Requirements

Python 3.10+. A Papayya install to point at.

## License

MIT
