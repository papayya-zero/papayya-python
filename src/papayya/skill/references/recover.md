# Find what didn't work, prove a fix, re-drive only that

The user's question is almost never "re-run the run". It is "which items went
wrong, and can I fix just those". Work in this order: **find → understand →
fix → prove → re-drive → report**. Re-driving production is the only step that
spends; get the user's go-ahead for it.

Four verbs do all of it, and every one takes **one item id or the same
selection** (`--agent --tenant --since --until --outcome --flagged --probe`):

| Verb | What it does |
|---|---|
| `papayya triage` | what needs a person; `--like <id>` finds everything like one item |
| `papayya verify` | fetches the items and checks a fix locally; runs nothing in production |
| `papayya replay` | runs it again, whatever state it is in |
| `papayya dismiss` | takes it off the list without running it |

## 1. Find

```bash
papayya triage                                   # every item needing attention, NDJSON
papayya runs list --agent triage                 # recent runs with status and item counts
papayya status <run-id>                          # a run's state AND outcome
papayya items list --run <run-id> --status failed
papayya items get T-1001                         # one item by the user's id (names every run it had)
papayya logs <item-run-id> --tail 30             # one item: where it stopped, per step
```

Classify each bad item so you can tell the user what happened — the verb is
the same either way, because `replay` reads the item's state:

| What you see | Meaning | `replay` will… |
|---|---|---|
| status `failed` | raised through all its retries (read `error`; the step that raised may not appear in `logs`) | re-drive it as a new run |
| status `completed`, outcome `degraded` or `failed` | ran, returned, **didn't work** | re-drive it as a new run |
| status `paused` | a fence stopped it (a degraded streak, provider credit) — it didn't end | continue it in place |
| status `quarantine` | an operator held it | continue it in place |
| status `completed`, outcome `ok`, but the user says it's wrong | a human judged it — Papayya's checks didn't | record a signal first (§6) |
| status `queued` / `running` for a long time | not a failure yet | nothing — `status` shows how long; check workers / caps before acting |

## 2. Understand the scope

One bad item is usually the tip of something. Ask Papayya what selects
everything like it:

```bash
papayya items get T-1004                # prints the item's run uuid
papayya triage --like <that-run-uuid>   # the run uuid — the user's own id is not accepted here
```

It prints candidate selections, each with how many items it selects and a
`--probe <probe-id>` to pass to `verify` / `replay` / `dismiss`. **Show the user the options and let
them pick** — the proposals mean different things, and which one is *their*
incident is a domain call. "No predicate fits this item" is a real answer,
usually a sign the agent needs a check (adopt.md §4).

Each proposal describes **one** cause. When the bad items have different
causes — some crashed, some came back empty — no single proposal covers them
all; describe the cohort directly instead (`--run <submission-id>`,
`--outcome not_ok`, a time window).

Or describe the cohort directly — every term optional:

```bash
papayya replay --agent triage --tenant acme --since 2026-09-01T00:00:00Z --dry-run
papayya replay --agent triage --outcome failed --dry-run
```

`replay --dry-run` shows what a selection holds and runs nothing. Items
someone already triaged are excluded unless `--include-triaged`.

## 3. Fetch the items and fix the code

```bash
papayya verify --probe <probe-id> --save /tmp/fixtures-triage --no-run   # or the same selection
```

`--no-run` fetches and stops: nothing runs, so read them before fixing.

Fixtures contain customer inputs and outputs. Write them **outside the
project directory** (or delete them before deploying) — `papayya deploy`
bundles everything in the directory, fixtures included.

One JSON file per item: the recorded input, the bad output, the verdict and
reason, and the whole step trace. Read a few before changing code — the
reason and the output usually say what broke. If a fixture's `input_source`
is `none`, it can't be re-run; say so.

Then fix the user's code. Keep the fix minimal and in their idiom.

## 4. Prove the fix locally

```bash
papayya verify --fixtures /tmp/fixtures-triage --agent-module agent
papayya verify --fixtures /tmp/fixtures-triage --agent-module agent --strict   # the CI setting
papayya verify --probe <probe-id> --agent-module agent   # fetch and check in one go
```

- Runs the user's function **locally**, once per fixture, with the same
  inspectors production uses. Every side effect the function has happens
  (DB writes, emails, provider calls on the user's key) — tell the user
  before running it over a large cohort.
- Per fixture: `FIXED`, `STILL NOT OK`, `NEWLY BROKEN`, `ok`, `NO VERDICT`.
  Exit 0 only if every answered fixture passed and at least one was answered.
- `NEWLY BROKEN` means the fix broke something that worked — stop and report.
- `STILL NOT OK` with an unchanged output means the fix never reached that
  item's path.
- It leaves a counts-only receipt so the dashboard's Release button knows the
  cohort was verified; `--no-record` skips even that.

## 5. Re-drive — only with the user's go-ahead

First **deploy the fix**: `papayya deploy`. Then choose:

```bash
# A selection (what you verified), on the fixed code:
papayya replay --probe <probe-id> --latest
papayya replay --agent triage --tenant acme --since 2026-09-01T00:00:00Z --latest

# One item, whatever its state:
papayya replay <run-id>             # same code: reuses every step that already worked
papayya replay <run-id> --latest    # on the newly deployed code: re-runs every step
papayya replay <run-id> --tenant acme
papayya replay <item-run-id>        # paused or quarantined: continues it in place
```

Nothing pauses on spend — there are no budgets to raise.

- **`--latest` means "on the code I just deployed".** Without it, each item
  replays on the version it originally ran — right for a transient failure
  (an outage, a rate limit), wrong after a code fix.
- **Reuse:** a same-version re-drive reads back every step that already
  succeeded and re-runs from the one that failed — a 40-page document that
  failed at page 17 runs 24 pages. `--latest` reuses nothing, on purpose (it
  would mix old and new code). `replay --fresh` forces a full re-run.
- `replay` on a selection prints its size and asks before submitting; it
  reserves quota for the whole set or runs nothing. Pass `-y` only when the
  user has approved this specific re-drive — then pass it, rather than piping
  `y`.
- Each re-driven item becomes its **own new run** (linked to its source), so
  `runs list` gains one run per item and the original run keeps its old status.
- **`replay` on a selection exits 0 when the re-drive ran, even if items are still not ok.**
  Read its summary line (`N recovered, N still not ok, N newly broken`), not
  the exit code.
- `replay` on an item that worked is refused; `--force` re-drives it anyway.
  On a paused or quarantined item, `--latest` / `--fresh` are refused — it
  continues in place, on the version it has.
- `papayya dismiss <run-id>` takes an item off the list without re-driving it:
  `--reason wont-fix` (the default) or `--reason seen`. On a quarantined item
  it abandons it. Ask the user which they intend.

## 6. When a human says an item was wrong

Papayya's own checks called it ok, so the verdict axis can't see it. Record the
judgement, then it becomes a cohort like any other:

```python
import papayya
papayya.signal("T-1001", agent="triage", partition_key="acme",
               verdict="bad", reason="wrong refund category")
```

- **The first argument is the `item_id` you submitted the work under** — not
  some other id the complaint uses (a claim number, an order number). Map it
  first: `papayya items list --agent triage` shows each item's `item_id` and
  its input. Pass `partition_key` if the work was submitted with one.
- `signal()` never raises on an id it can't match — it returns a `Future`. In
  a script, call `.result()` and check `resolved_run_id`: `None` (with
  `candidates: 0`) means it attached to nothing.
- `verdict` is `bad` (the default), `good` or `corrected`. The user's app can
  call this from its own feedback handler.

```bash
papayya verify --agent triage --flagged --agent-module agent --strict
papayya replay --agent triage --flagged --outcome any --latest
```

On a flagged selection `verify` can only show the *answer* moved (the verdict
was already ok); `--strict` fails if no answer changed. `replay --flagged`
requires an explicit `--outcome` — it will not widen its own selection.

**Reading a flagged re-drive:** these items were already `ok`, so success
prints as `still ok` with `the answer CHANGED`, and `0 recovered` — report
the changed answers, not the recovered count. The flag stays recorded after
the fix (it is evidence), so `--flagged` keeps selecting the item.

**Finding others "affected the same way":** `triage --like` often answers "no
predicate fits" for a flagged item — nothing Papayya recorded was wrong with
it. Write a check that detects the defect (adopt.md §4), deploy it, and
re-drive the plausible population (e.g. that tenant's items: `replay
--tenant <t> --outcome any --latest`, with the user's go-ahead) — the check
then marks every other affected item.

## 7. Report

Tell the user, from what `replay` printed, not from expectation:
how many items recovered, how many are still not ok, **how many are newly
broken**, and what the re-drive cost against the originals. If anything is
still not ok, say which item ids and why, and stop — don't loop re-drives.
Leave those items in `triage` for the user; `dismiss` is the user's
decision, not yours. An item the code can't fix (the
source document says `N/A`, the model rightly refuses) should end on an
accurate verdict with a clear reason — that is a finished job, not a failure
to keep re-driving.
