---
name: papayya
description: Put a Python AI pipeline on Papayya and operate it — wrap functions with @agent and run.step, deploy to the user's Papayya install, submit items, and find and re-drive the items that failed or came back wrong (papayya pull / verify / release / replay / resume). Use when the user mentions Papayya, the `papayya` CLI, `@agent`, `run.step`, or asks to make a batch or long-running LLM job recoverable per item, see which items worked, or re-run only the ones that didn't.
license: MIT
metadata:
  papayya-version: "{{PAPAYYA_VERSION}}"
---

# Papayya

Papayya runs a user's Python function over many **items** (one ticket, one
document, one row) on a worker pool, and records two separate facts about each
item: whether it **ran**, and whether it **worked**. A model that returns a
confident, well-formed, wrong answer raises nothing — Papayya's job is to make
that item visible, and to re-drive it alone.

Nouns, used exactly: an **agent** is the user's decorated function (the deploy
unit); a **run** is one submission over many items; an **item** is the unit of
verdict and recovery; a **step** is one checkpointed call inside an item; a
**tenant** is the `partition_key` an item belongs to.

## Before you do anything

1. **Check the CLI matches this skill.** Run `papayya --version`. This skill was
   written for `{{PAPAYYA_VERSION}}`. If the versions differ, run
   `papayya skill install` to refresh it before trusting any command below. If
   `papayya` is missing, it is `pip install papayya` — but the PyPI release can
   trail the user's install; ask the user which version their install uses.
2. **Check the connection.** Run `papayya runs list`. If it succeeds, you are
   connected — move on.
   - If it fails for credentials: `papayya login` is **interactive** (it prints
     a code the user approves in a browser). Ask the user to run it themselves —
     in Claude Code, by typing `! papayya login`. Never try to complete it.
   - In CI or a headless shell the user sets `PAPAYYA_API_KEY` and
     `PAPAYYA_BASE_URL`.
   - **There is no shared Papayya endpoint.** The server runs in the user's own
     infrastructure, so the base URL is a hostname they chose. Never guess a
     hostname, a key, or a project id. If the user has no install at all, say
     so and point them at https://www.getpapayya.com/demo.
3. **Read the reference for the job, then act.** Load only the one you need:

| The user wants to… | Read |
|---|---|
| put existing code on Papayya, add steps, add checks, cap cost or concurrency | [references/adopt.md](references/adopt.md) |
| deploy, run one item, submit a pile of items, see what happened, schedule it | [references/run.md](references/run.md) |
| find what failed or came back wrong, prove a fix, re-drive only those items | [references/recover.md](references/recover.md) |

## Rules that hold everywhere

- **`@agent` always takes a name, and should take a model label:**
  `@agent(name="triage", model="gpt-4o-mini")`. Without `model=`, `papayya
  run` refuses the agent. Bare `@agent`
  does not raise — it silently replaces the function with the decorator, and
  nothing runs. This is the most common adoption mistake.
- **Name the item.** Every item should carry the user's own id for it
  (`item_id`) — an order id, `DOC-2001`, `DOC-2001#page-73`. It is what every
  recovery command, the dashboard, and `papayya items get` address. Work with
  no item id can only be found by a run uuid.
- **Step call shape is `run.step("label", fn, item_id=...)(args)`** — it
  returns a wrapped callable; call it. Step return values must be
  JSON-encodable (a pydantic / provider response object is fine; it is stored
  as its `model_dump()`).
- **The worker pool can only import** the standard library, `papayya` and its
  own dependencies (`httpx`, `pydantic`, `pyyaml`, `click`, `psutil`,
  `croniter`), `openai`, `anthropic` and `tiktoken`. Anything else fails at
  deploy with a named list — tell the user rather than vendoring a workaround.
- **Provider keys go in `papayya secrets set NAME value`**, never into code
  and never into the bundle. The user supplies the value; do not read it out
  of their shell environment on your own.
- **Anything that spends or re-drives production needs the user's go-ahead**:
  `papayya release`, `papayya replay`, `papayya resume`, and `runs submit` on a
  real pile. Show them what will be re-driven first (`pull --dry-run`,
  `release` prints a count and asks). Pass `release -y` only once the user
  has approved that specific re-drive.
- **Keep customer data out of the bundle.** `papayya deploy` uploads the whole
  project directory; pull fixtures to a directory outside it.
- **`papayya verify` runs the user's function locally, once per fixture, with
  every side effect it has** — the database write, the email, the provider
  call. Say so before running it over a large cohort.
- **When a command or flag isn't in `papayya <cmd> --help`, it doesn't exist.**
  Don't invent one. In particular: there is no `papayya dev`; `papayya.iter` /
  `papayya.map` are deactivated; `runs submit --concurrency / --name /
  --callback-url` are refused on purpose.
- **Report what the CLI printed, not what you expected.** A run can be
  `completed` with outcome `degraded`; that is a run that did not work. A cost
  of `—` means *unpriced* (no rate card entry), not free.

## When Papayya is the wrong tool

Say so rather than reaching for it: a single interactive request in a web
handler; routing or cheapening model calls (Papayya is not an LLM gateway and
never proxies provider traffic); pre-ship evals on a fixed test set; reading
traces from a pipeline Papayya does not execute.
