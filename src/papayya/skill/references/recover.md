# Find what didn't work, prove a fix, re-drive only that

The user's question is almost never "re-run the run". It is "which items went
wrong, and can I fix just those". Work in this order: **find → understand →
fix → prove → re-drive → report**. Re-driving production is the only step that
spends; get the user's go-ahead for it.

## 1. Find

```bash
papayya triage list                              # every item needing attention, NDJSON
papayya runs list --agent triage                 # recent runs with status and item counts
papayya status <run-id>                          # a run's state AND outcome
papayya items list --run <run-id> --status failed
papayya items get T-1001                         # one item by the user's id (names every run it had)
papayya logs <item-run-id> --tail 30             # one item: where it stopped, per step
```

Classify each bad item before choosing a verb — they are different verbs:

| What you see | Meaning | Verb |
|---|---|---|
| status `failed` | raised through all its retries (read `error`; the step that raised may not appear in `logs`) | `replay` (one item) / `release` (a cohort) |
| status `completed`, outcome `degraded` or `failed` | ran, returned, **didn't work** | same — `replay` / `release` |
| status `paused` | a fence stopped it (budget, degraded streak) — it didn't end | `resume` |
| status `completed`, outcome `ok`, but the user says it's wrong | a human judged it — Papayya's checks didn't | record a signal, then `pull --flagged` (§6) |
| status `queued` / `running` for a long time | not a failure yet | `status` shows how long; check workers / caps before acting |

## 2. Understand the scope

One bad item is usually the tip of something. Ask Papayya what selects
everything like it:

```bash
papayya items get T-1004              # prints the item's run uuid
papayya pull --like <that-run-uuid>   # the run uuid — the user's own id is not accepted here
```

It prints candidate predicates, each with how many items it selects and a
`papayya pull --probe <probe-id>` line. **Show the user the options and let
them pick** — the proposals mean different things, and which one is *their*
incident is a domain call. "No predicate fits this item" is a real answer,
usually a sign the agent needs a check (adopt.md §4).

Each proposal describes **one** cause. When the bad items have different
causes — some crashed, some came back empty — no single proposal covers them
all; describe the cohort directly instead (`--run <submission-id>`,
`--outcome not_ok`, a time window).

Or describe the cohort directly — every term optional:

```bash
papayya pull --agent triage --tenant acme --since 2026-09-01T00:00:00Z --dry-run
papayya pull --agent triage --outcome failed --run <run-id> --dry-run
```

`--dry-run` shows what the predicate selects without writing anything. Items
someone already triaged are excluded unless `--include-triaged`.

## 3. Pull fixtures and fix the code

```bash
papayya pull --probe <probe-id> --out /tmp/fixtures-triage   # or the same predicate, without --dry-run
```

Fixtures contain customer inputs and outputs. Write them **outside the
project directory** (or delete them before deploying) — `papayya deploy`
bundles everything in the directory, fixtures included.

One JSON file per item: the recorded input, the bad output, the verdict and
reason, and the whole step trace. Read a few before changing code — the
reason and the output usually say what broke. If a fixture's `input_source`
is `none`, it can't be re-run; say so.

Then fix the user's code. Keep the fix minimal and in their idiom.

## 4. Prove the fix offline

```bash
papayya verify --fixtures /tmp/fixtures-triage --agent-module agent
papayya verify --fixtures /tmp/fixtures-triage --agent-module agent --strict   # the CI setting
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
# A cohort (what you pulled), on the fixed code:
papayya release --probe <probe-id> --latest
papayya release --agent triage --tenant acme --since 2026-09-01T00:00:00Z --latest

# One run, one item:
papayya replay <run-id>             # same code: reuses every step that already worked
papayya replay <run-id> --latest    # on the newly deployed code: re-runs every step
papayya replay <run-id> --tenant acme

# Something a fence paused:
papayya resume <item-run-id>                       # a degraded streak
papayya resume <run-id> --budget <new total>       # a run over its budget (--no-budget lifts it)
papayya resume <item-run-id> --budget <new cap>    # an item over its own cap
```

A budget pause is always resumed with a new budget — the same cap would stop
it again on the next step, and the server refuses that. The new number is the
user's decision. An item stopped by its run's budget is resumed with the run,
not on its own; the refusal names the run id.

- **`--latest` means "on the code I just deployed".** Without it, each item
  replays on the version it originally ran — right for a transient failure
  (an outage, a rate limit), wrong after a code fix.
- **Reuse:** a same-version re-drive reads back every step that already
  succeeded and re-runs from the one that failed — a 40-page document that
  failed at page 17 runs 24 pages. `--latest` reuses nothing, on purpose (it
  would mix old and new code). `replay --fresh` forces a full re-run.
- `release` prints the cohort size and asks before submitting; it reserves
  quota for the whole cohort or releases nothing. Pass `-y` only when the user
  has approved this specific re-drive — then pass it, rather than piping `y`.
- Each re-driven item becomes its **own new run** (linked to its source), so
  `runs list` gains one run per item and the original run keeps its old status.
- **`release` exits 0 when the re-drive ran, even if items are still not ok.**
  Read its summary line (`N recovered, N still not ok, N newly broken`), not
  the exit code.
- `replay` only accepts a run that ended badly; `--force` re-drives a clean one.
  `replay` on a paused run is refused — that's `resume`.
- `papayya triage retry <run-id>` / `dismiss` / `acknowledge` act on one
  triage row (retry re-drives it; dismiss/acknowledge drain it without
  re-driving — ask the user which they intend).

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
papayya pull --agent triage --flagged
papayya verify --fixtures /tmp/fixtures-triage --agent-module agent --strict
papayya release --agent triage --flagged --outcome any --latest
```

On a flagged cohort `verify` can only show the *answer* moved (the verdict
was already ok); `--strict` fails if no answer changed. `release --flagged`
requires an explicit `--outcome` — it will not widen its own selection.

**Reading a flagged release:** these items were already `ok`, so success
prints as `still ok` with `the answer CHANGED`, and `0 recovered` — report
the changed answers, not the recovered count. The flag stays recorded after
the fix (it is evidence), so `pull --flagged` keeps selecting the item.

**Finding others "affected the same way":** `pull --like` often answers "no
predicate fits" for a flagged item — nothing Papayya recorded was wrong with
it. Write a check that detects the defect (adopt.md §4), deploy it, and
re-drive the plausible population (e.g. that tenant's items: `release
--tenant <t> --outcome any --latest`, with the user's go-ahead) — the check
then marks every other affected item.

## 7. Report

Tell the user, from what `release` / `replay` printed, not from expectation:
how many items recovered, how many are still not ok, **how many are newly
broken**, and what the re-drive cost against the originals. If anything is
still not ok, say which item ids and why, and stop — don't loop re-drives.
Leave those items in `triage list` for the user; `triage acknowledge` /
`dismiss` are the user's decision, not yours. An item the code can't fix (the
source document says `N/A`, the model rightly refuses) should end on an
accurate verdict with a clear reason — that is a finished job, not a failure
to keep re-driving.
