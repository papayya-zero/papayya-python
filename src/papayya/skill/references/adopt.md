# Put existing code on Papayya

Goal: the smallest change that makes each piece of the user's work an item
Papayya can name, grade and re-drive. The user's business logic stays theirs —
you add a decorator and wrap calls; you do not restructure their code.

## 1. Find the per-item function

Look for the loop: `for doc in documents:`, `for ticket in batch:`,
`df.apply(...)`, a Celery/RQ task body, a cron script that walks a table. The
body of that loop, for ONE element, is the agent. The loop itself goes away —
Papayya's worker pool is the loop.

If one element is huge (a 150-page document, a 3-hour job), the element is
still the item, and its sub-parts become steps with their own `item_id` (see
§3). An item has a 30-minute default ceiling; see §7 before raising it.

## 2. The minimal wrap

Create `agent.py` at the project root (deploy auto-discovers it) or add to an
existing module:

```python
from papayya import agent

@agent(name="triage", model="gpt-4o-mini")   # name: the deploy slug; model: see below
def triage(run, ticket: dict) -> dict:
    return classify(ticket["text"])   # the user's existing code, unchanged
```

- `name=` is required. Also set `model=` to the model the code calls (or any
  label if it calls none): it is a display label only — Papayya never routes
  on it — but `papayya run` refuses an agent without one ("this agent
  declares no model"), while `runs submit` doesn't.
- `run` as the **first** parameter is how the durable handle is injected.
  Keep it even if unused.
- The item's input arrives as the next argument. A JSON object input arrives
  as one `dict`; a string input as a `str`.
- Declare `partition_key=None` and/or `item_id=None` as keyword parameters
  only if the function wants to read them. They are dropped for functions that
  don't declare them.
- Return value = the item's output. It must be JSON-encodable.
- **Check locally by calling the undecorated function**, not the `@agent` one:
  `python -c "from triage import classify; print(classify({...}))"`. Calling
  the decorated function on a machine that is logged in records a real run on
  the server (and may be refused); `papayya deploy` is the real check that the
  agent loads.

Multiple `@agent` functions in one file are fine; each needs a distinct name.
Code split across several local modules is fine — `deploy` bundles the
directory (use relative-to-root imports the way the project already does).

## 3. Steps: make the parts checkpointed and addressable

Wrap each expensive or failure-prone call — a model call, a tool call, an OCR
of one page — as a step:

```python
@agent(name="docproc")
def docproc(run, doc: dict) -> dict:
    kind = run.step("classify", classify, item_id=doc["id"])(doc)
    pages = [
        run.step("read-page", ocr_page, item_id=f"{doc['id']}#page-{n}")(doc["id"], n)
        for n in range(1, doc["pages"] + 1)
    ]
    return run.step("extract", extract, item_id=doc["id"])(doc, pages)
```

What a step buys:
- **Checkpoint.** On a re-drive of the same code, a step that already
  succeeded is read back instead of re-run. A failure at page 17 of 40 re-runs
  24 pages, not 40.
- **An address.** `item_id=f"{doc_id}#page-{n}"` makes "page 73 of DOC-1005"
  something `papayya items get`, `pull` and the dashboard can name. Use the
  user's real ids with a `#part` suffix for sub-parts.
- **Retries.** A raising step is retried: 5 attempts, backing off 1/2/4/8s —
  including a bug in the user's own code (a `KeyError`, an `AttributeError`),
  which costs ~15s before the item fails. Raise `papayya.NonRetriable` for
  failures you can already rule out as transient.

Rules:
- Call shape is `run.step("label", fn, ...)(args)`. Repeating a label in a
  loop is fine; each call is its own checkpoint.
- Steps must be deterministic *given their inputs* for reuse to be correct —
  pass everything the step depends on as arguments, don't read mutable globals
  or the clock inside it.
- A step whose side effect must happen at most once (charging a card, sending
  an email) with no idempotency key: `run.step("charge", charge, retries=0)(order)`.
  `run.idempotency_key("charge")` gives a stable key if the downstream API takes one.
- A failure that retrying cannot fix: `raise papayya.NonRetriable("reason")`
  inside the function — skips the retries for that raise only.

### The model call: `@papayya.llm`

On the leaf function that actually calls the provider, add `@papayya.llm`.
Papayya never wraps or replaces the user's client; it records the call as an
LLM step (model, tokens, stop reason, cost) and inspects the response.
Return the provider's response (or its `model_dump()`) from this function —
that is what the tokens and stop reason are read from.

What the built-in inspection catches, with no check written: a refusal
(OpenAI's `message.refusal`, Anthropic's `stop_reason: refusal`), an empty
completion (no text and no tool call), a cut-off answer (`length` /
`max_tokens`), and a content filter. **What it does not catch:** a refusal
written as prose ("I'm sorry, I can't…") — deliberately, since an apology is
often a correct answer. If this pipeline's model refuses in prose, declare a
check for it (§4).

```python
import papayya
from anthropic import Anthropic
client = Anthropic()

@papayya.llm
def extract_fields(text: str):
    return client.messages.create(model="claude-sonnet-5", max_tokens=1024,
                                  messages=[{"role": "user", "content": text}])
```

`@papayya.llm` is ambient: it records against the item the enclosing `@agent`
opened, and runs bare (no recording) when called outside one — tests and
scripts keep working. `@papayya.step` is the same for non-LLM leaves.
Equivalent explicit form: `run.llm_step("label", fn)(args)`.

## 4. Say when it didn't work

This is the point of Papayya. A step that returns without raising is not
necessarily a step that worked. Declare what "worked" means — ask the user if
you don't know; don't invent a business rule.

In order of preference:

```python
# (a) A contract on a step — marks it degraded, never raises
rows = run.step("extract", extract_rows, item_id=doc_id,
                expect_count=len(docs),                 # how many records must come out
                expect_coverage="record_id",            # every input record id must come back
                expect_fields=["name", "email"])(docs)  # keys that must be non-blank

# (b) An explicit verdict from inside the code, where the knowledge is
papayya.mark_degraded(f"line items sum to {computed}, document states {stated}")
papayya.mark_outcome("failed", "no policy number found")   # 'ok' | 'degraded' | 'failed'

# (c) A check on every step result, declared on the agent
from papayya import CheckVerdict, llm_judge

def has_label(result):
    if isinstance(result, dict) and not result.get("label"):
        return CheckVerdict("degraded", "no label")
    return None                                             # None = pass

@agent(name="triage", checks=[
    has_label,
    llm_judge(name="on-topic", model=call_judge,            # the USER's model callable
              rubric="PASS if the label fits the ticket, else FAIL", sample_rate=0.2),
])
```

A check or judge that raises or times out counts as a pass — an observer never
fails an item. `llm_judge` spends the user's tokens, sampled; say so.

## 5. Tenants

If the pipeline serves several customers, pass each item's customer as its
`partition_key` at submit time (see run.md). Every verdict, cost and recovery
command can then be sliced by it (`--tenant acme`). It is a label the user
declares, not isolation Papayya enforces.

## 6. Dependencies and secrets

- The worker pool imports only: the standard library, `papayya` and its
  dependencies (`httpx`, `pydantic`, `pyyaml`, `click`, `psutil`, `croniter`),
  `openai`, `anthropic`, `tiktoken`. `papayya deploy` scans the source's
  imports **and** `requirements.txt`, and refuses anything else with a named
  list. What to do, in order:
  1. If the use is small and the standard library covers it, replace it — then
     prove the behaviour is unchanged (tests, or `verify` over real fixtures).
     Watch for behaviour the library supplied silently (date formats, locale).
  2. Otherwise tell the user: adding a package means rebuilding their worker
     image.
  Don't silence the check with `PAPAYYA_SKIP_DEP_PREFLIGHT=1`, and don't wrap a
  required import in `try/except ImportError` — both move the failure to item
  1 at runtime. The except-guard is only for an import that is genuinely
  optional.
- Provider keys: `papayya secrets set ANTHROPIC_API_KEY <value>` (the user
  supplies the value). Secrets are injected into the item's environment at
  run time, so code reads `os.environ["ANTHROPIC_API_KEY"]` as usual. The
  worker's own environment is not inherited.

## 7. Limits on the agent

All optional, all on `@agent(...)`, all applied by the next `papayya deploy`:

| Kwarg | Effect |
|---|---|
| `max_duration_seconds=3*3600` | per-item wall-clock ceiling; default 1800s, max 86400. Prefer splitting a giant item into smaller items over raising this. |
| `concurrency_per_key=2` | at most 2 items of one tenant run at once; the rest queue |
| `rate_limit="30/min"` | at most 30 items of one tenant start per minute (`"N/sec"` also accepted) |
| `budget_usd=1.00` | spend cap **per item** (default $5), measured against the project's rate card; an item that goes over pauses, and `papayya resume <item-run-id>` continues it. It bounds one runaway item — it is **not** a cap on a whole run. A model with no rate-card entry is unpriced and never trips it. |
| `agent_version="..."` | version stamp; defaults to `PAPAYYA_AGENT_VERSION`, then the git short SHA |

Not built yet — say "not yet" if asked, and don't promise them:
- **A spend cap on a whole run.** `runs submit --budget` is recorded but
  nothing enforces it. The only enforced cap is `budget_usd` per item. To bound
  a run's spend today, bound the item count, and price the model first
  (`papayya rate-card set <model> --input-per-million 2.50
  --output-per-million 10`, prices from the user) so costs are visible.
- Scheduling around the provider's own rate limit — a 429 is retried like any
  other raise.

## Checklist before you deploy

- [ ] Every `@agent` has `name=` and `model=`; `run` is the first parameter.
- [ ] The undecorated function runs one item locally (see §2).
- [ ] Each item has the user's own id; sub-parts have `id#part` step item ids.
- [ ] At least one "did it work" signal exists beyond "didn't raise" — or you
      asked the user what one would be.
- [ ] Imports are within the pool's set; secrets are set, not hard-coded.
