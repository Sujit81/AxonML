# AxonML: instructions for agents

AxonML is a deep-learning framework in pure Rust, close to PyTorch in its interface:
a workspace of 24 crates, CPU by default, GPU behind cargo features. This repository
is a fork.

Keep this file and `CLAUDE.md` in step: `CLAUDE.md` includes this one. Change either,
or `.claude/agents/`, **only when the user asks**.

## Fixed rules

- **All work stays on branch `dev/01_iteration`. No pull requests.**
- The repository is public: no secrets, email addresses, personal data or names of
  private repositories.
- Ask before anything destructive: force-push, rewriting history, deleting work.
- Changing library behaviour needs the user's go-ahead.

## Start here

```bash
scripts/trk.py brief
```

It prints the state, work in progress, worst defects, open questions and next tasks.

## Match the effort to the request

| The user asks | Do this | Tests | Review |
|---|---|---|---|
| A question | Answer it; look things up only as needed | no | no |
| Push, commit, status | Just that, in the main chat | no | no |
| A training run, a big log or file | Hand it to the ops role | no | no |
| A typo, comment or document | Do it in the main chat | no | no |
| Research or design only | Research role; record the finding | no | no |
| A feature, subfeature or fix that changes behaviour | The full chain below | yes | yes |

**This is a guide, not a gate.** The user's words win: "just do it", "no review" or
"push now" skip steps. Checks report and never block what the user asked for: if
tests fail and the user says push, push and say what failed.

## The full chain, one unit at a time

1. **Intake** (main chat): a task ID in the plan and a one-line goal. Set
   `stage=research`.
2. **Research**: writes `docs/analysis/<ID>-name.md`. Commit and push the document
   straight away, so that it survives a lost session.
3. **Approval** (user): only when there is a real choice, such as a design or public
   API change. Set `stage=approval` while waiting.
4. **Code**: implements and tests. `stage=code`. If the analysis turns out wrong, go
   back to research.
5. **Review**: after the coder has tested. `stage=review`. Findings go back to the
   coder. After two rounds without agreement, ask the user.
6. **Commit** the work (main chat).
7. **Record**: the tracker writer gets a detailed brief. `stage=record`.
8. **Close** (main chat): skim the tracker diff, commit, push, report briefly.

- Push automatically once a unit has passed review and its tests.
- Tests: the touched crates while coding; the full workspace once before the push
  (`scripts/trk.py ls cmd --kind gate -f cwd,run,result`). CI does not run on this
  branch, so these are the only check.
- A fix has a test that fails before it and passes after it.
- A question during a unit is answered without stopping it. New work waits, unless
  the user says stop.
- Do not commit while a training run is in progress: runs record the code revision.

## Roles

| Role | Does | Writes |
|---|---|---|
| Main chat | talks to the user, coordinates, git, small edits | stage changes, commits |
| Research | investigates before code | `docs/analysis/` |
| Coder | implements and tests | code and tests |
| Reviewer | checks the tested change independently | nothing |
| Ops | long runs, large output | nothing |
| Tracker writer | records finished units | `docs/trackers/` |

Roles are persistent: create each once per session and resume it; start a fresh one
only if the user asks or it is gone. What a role learns about *working* here goes in
its own memory; facts and findings go in the trackers.

## Trackers (`docs/trackers/`)

Read and write them **only** through `scripts/trk.py` (Python, standard library
only). Format: `docs/trackers/FORMAT.md`.

| File | Holds | Written when |
|---|---|---|
| `STATE.json` | where things stand, and the trail | something changed for the next reader |
| `PLAN.json` | requirements, milestones, tasks (with `stage`), risks | work is planned or moves on |
| `RESEARCH.json` | summary of each analysis document | a unit is recorded |
| `REVIEWS.json` | each review round and its findings | a unit is recorded |
| `DEFECTS.json` | what is broken, where, how we know | found or fixed |
| `DECISIONS.json` | what was decided, and what waits for the user | a decision is taken or needed |
| `LEDGER.json` | commits and the files they touched | `ledger sync` |
| `CODEMAP.json` | what lives where | the layout changes |
| `RUNBOOK.json` | commands and their last result | a command is run or added |
| `EXPERIMENTS.json` | measurements | a run finishes |

**How they work together:** a task in the plan *fixes* defects and *implements*
requirements; research *studies* it, reviews *review* it, and the commit that
finishes it is its *evidence*, found in the ledger. Decisions *govern* or block
work. State says where the whole stands. Links are stored once; the tool computes
the other direction.

A question writes nothing. The ledger is always one commit behind, because a commit
cannot list itself.

```bash
scripts/trk.py show DEF-008
scripts/trk.py ls def --area autograd --severity high
scripts/trk.py file crates/axonml-nn/src/layers/linear.rs
scripts/trk.py next
scripts/trk.py find checkpoint
scripts/trk.py validate
```

## Codex models (Codex only)

Claude Code takes its models from `CLAUDE.md` and ignores this section. How Codex
spawns and keeps roles has not been checked.

| Role | Model | Reasoning effort |
|---|---|---|
| Research | `gpt-6.2-sol` | Extra High |
| Coder | `gpt-6.2-sol` | Extra High |
| Reviewer | `gpt-6.2-sol` | High |
| Tracker writer | `gpt-6.1-terra` | Medium |
| Ops | `gpt-6-luna` | Medium, or High for analysis |
