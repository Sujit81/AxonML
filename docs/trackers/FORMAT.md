# Tracker format

Eight JSON files hold the state of the project. A small Python command line,
`scripts/trk.py`, reads and writes them, so that a person or a coding agent gets
the few lines it needs instead of whole files.

The format and the tool know nothing about this project. Project facts live only
in the JSON. To use them elsewhere, copy `scripts/trk.py`, `scripts/tracker/` and
this file, then run `scripts/trk.py init`.

## Contents

1. [Start here](#1-start-here)
2. [The files](#2-the-files)
3. [Rules shared by all files](#3-rules-shared-by-all-files)
4. [IDs](#4-ids)
5. [Links between records](#5-links-between-records)
6. [Fields of every record type](#6-fields-of-every-record-type)
7. [Size rules](#7-size-rules)
8. [How to update](#8-how-to-update)
9. [What `validate` checks](#9-what-validate-checks)
10. [Files considered and left out](#10-files-considered-and-left-out)

## 1. Start here

```bash
scripts/trk.py brief
```

This prints the project, its rules, the worst defects, open questions and the next
tasks on one screen. Then ask for exactly what you need:

| You want | Command |
|---|---|
| One record, with its links in both directions | `show DEF-001` |
| The same, following links two levels deep | `show DEF-001 -d 2` |
| Two fields only | `show DEF-001 -f loc,fix` |
| A filtered list | `ls def --severity critical,high --area optim` |
| Counts | `ls def --count area` |
| Any word, in all files | `find dropout mask` |
| Everything known about a source file | `file crates/x/src/lib.rs` |
| What points at a record | `refs DEC-003` |
| Work that can start now | `next` |
| Progress | `plan` |
| Field names and allowed values | `schema def` |

Output is one line per record, without decoration. Lists stop at a limit and end
with `+N more`; one command prints at most 6,000 characters. `--all` lifts both.
`show` and `ls` accept `--json`.

IDs are forgiving on input: `def1`, `DEF-1` and `DEF-001` are the same, a commit
can be given by its hash and an area by its name.

## 2. The files

| File | Record types | Answers |
|---|---|---|
| `STATE.json` | `NOW`, `ST` | Where are we? How did we get here? |
| `PLAN.json` | `REQ`, `MS`, `T`, `RISK` | What must it do, what is left, what may go wrong? |
| `DEFECTS.json` | `DEF` | What is broken, where, and how do we know? |
| `DECISIONS.json` | `DEC` | What was decided, by whom? What waits for an answer? |
| `LEDGER.json` | `C` | Which commit touched what? |
| `CODEMAP.json` | `AREA` | Where does something live? What uses it? |
| `RUNBOOK.json` | `CMD` | Which commands work, and when were they last run? |
| `EXPERIMENTS.json` | `EXP` | What was measured, and what were the numbers? |
| `RESEARCH.json` | `RES` | What was found out before building, and where is the document? |
| `REVIEWS.json` | `REV` | What did each review find, and how was it resolved? |

The first five were asked for. The last three were added because each replaces
repeated reading: the code map replaces directory listings and crate headers, the
runbook replaces CI files and READMEs, and the experiments file replaces a report
file per run. Research and reviews were added with the agent workflow, so that the
same thing is not investigated or argued twice (see `AGENTS.md`).

## 3. Rules shared by all files

Every file has the same envelope:

```json
{
"format": "tracker/1",
"file": "DEFECTS",
"about": "Known defects, each with its location, evidence and suggested fix",
"items": {
"DEF-001": {
 "title": "...",
 "links": {"related": ["DEF-004"]}
}
}
}
```

- **`items` maps an ID to a record.** An ID therefore cannot appear twice.
- **Every fact is stored once.** Reverse links, "blocked", progress and counts are
  computed when you ask.
- **A field that does not apply is left out**, never written as `null` or `""`.
- **Dates** are ISO 8601 in UTC: `2026-01-31`, or `2026-01-31T09:30Z` for commits.
- **Paths** are relative to the project root.
- **Text** is plain, short and complete enough to be read without the record around it.
- **No secrets, email addresses or personal data.** Validation rejects email addresses.
- **Canonical form**: fixed field order, one field per line, records sorted by ID
  (commits by date). A changed field is a one-line diff. The tool writes it; `fmt`
  restores it after a merge.

If a site generator publishes `docs/`, these files are published too. Write them
accordingly, or exclude the directory.

## 4. IDs

| Type | Form | Notes |
|---|---|---|
| `REQ` `MS` `T` `RISK` `DEF` `DEC` `ST` `CMD` `EXP` | prefix and at least 3 digits: `DEF-012` | next free number, assigned by `add` |
| `C` | `C-` and the first 7 digits of the hash: `C-1a2b3c4` | 12 digits if two commits collide |
| `AREA` | `AREA-` and a short name: `AREA-optim` | chosen by hand |
| `NOW` | `NOW` | exactly one record |

IDs are never reused or renumbered. A record that no longer counts gets a final
status and stays. `rm` is for mistakes, and refuses while something refers to the
record.

IDs may also be mentioned in text. Validation checks that those exist as well.

## 5. Links between records

`links` maps a relation to a list of IDs. Each link is stored **on one side only**;
the tool computes the other side. You may type either name; the tool stores it in
the right place.

| Stored as | Read from the other side as | From | To | Meaning |
|---|---|---|---|---|
| `part_of` | `contains` | T | MS | task belongs to the milestone |
| `depends_on` | `required_by` | T, MS | T, MS | that must be finished first |
| `blocked_by` | `blocks` | T, MS, DEF | DEC, DEF, RISK | cannot go on until that is settled |
| `fixes` | `fixed_by` | T | DEF | the task removes the defect |
| `fixed_in` | `closes` | DEF | C | the commit that fixed it |
| `implements` | `implemented_by` | T | REQ | the task delivers the requirement |
| `mitigates` | `mitigated_by` | T, DEC | RISK | lowers the risk |
| `governed_by` | `governs` | T, REQ, MS, DEF, EXP | DEC | follows from the decision |
| `duplicate_of` | `duplicated_by` | DEF | DEF | the same defect, reported twice |
| `caused_by` | `causes` | DEF, RISK | DEF, C | exists because of that |
| `supersedes` | `superseded_by` | DEC | DEC | replaces the older decision |
| `checked_by` | `checks` | T, REQ, MS, DEF | CMD | the command that proves it |
| `evidence` | `evidence_for` | all but C, AREA | C, EXP, CMD, ST | what shows that it is so |
| `studies` | `studied_by` | RES | T, DEF | research for that work |
| `reviews` | `reviewed_by` | REV | T, DEF, C | review of that work |
| `about` | `logged_in` | ST, RISK, DEC, C, CMD | REQ, MS, T, DEF, DEC, EXP, AREA, RISK | concerns that record |
| `uses` | `used_by` | AREA | AREA | code dependency |
| `related` | `related` | any | any | worth reading together |

`related` works in both directions and is stored on the record that sorts first.
Any relation can name several records, so one defect can refer to many others.

`depends_on` and `blocked_by` together, `duplicate_of`, `caused_by` and `supersedes`
must not form a circle.

A record is **blocked** while something it depends on, or is blocked by, is
unfinished. A task also waits for whatever its milestone waits for, so a question
that holds up a whole milestone is linked once. `next` lists the open tasks that are
not blocked.

## 6. Fields of every record type

`*` marks a required field. "Final" statuses mean the record is finished; lists hide
those unless you ask for them (decisions and experiments are always shown). `scripts/trk.py schema TYPE` prints the same
information with the length limit of each field.

### NOW: where things stand (`STATE.json`)

| Field | Content |
|---|---|
| `project`* `purpose`* | name, and what it is |
| `version` `branch` | current version; branch being worked on |
| `phase`* `headline`* | stage of the work; the most important fact right now |
| `focus` | what is being worked on |
| `rules` | list: standing rules an agent must follow |
| `watch` | list: traps that already cost someone time |
| `updated`* | date, set by the tool |

### ST: one entry of the trail (`STATE.json`)

`date`*, `kind`* (`setup` `feature` `fix` `docs` `experiment` `release` `process`
`quality`), `text`*: what changed and the result, at most 260 characters. Use links
(`evidence`, `about`) for the details instead of repeating them.

```json
"ST-007": {
 "date": "2026-01-31",
 "kind": "fix",
 "text": "Cosine schedule now stays at its minimum after the last step.",
 "links": {"evidence": ["C-1a2b3c4"], "about": ["DEF-009"]}
}
```

### REQ: requirement (`PLAN.json`)

`title`*, `kind`* (`functional` `quality` `constraint`), `status`* (`proposed`
`accepted`; final: `met` `dropped`), `source`* (where it comes from), `accept`*
(list: how to tell that it is met), `proof`, `note`. **`met` needs `proof` or an
`evidence` link.**

### MS: milestone (`PLAN.json`)

`title`*, `status`* (as for tasks), `goal`*, `accept`* (exit criteria), `note`,
`closed`. A milestone is `done` only when all its tasks are finished.

### T: task (`PLAN.json`)

| Field | Content |
|---|---|
| `title`* | what to do, starting with a verb |
| `status`* | `proposed` `approved` `doing`; final: `done` `dropped` |
| `aspect`* | `requirements` `architecture` `implementation` `testing` `ci` `security` `performance` `docs` `release` `operations` `maintenance` `experiment` `process` |
| `priority`* | `p0` (most urgent) `p1` `p2` `p3` |
| `size` | `S` under a day, `M` days, `L` weeks |
| `area` | the `AREA` it concerns |
| `stage` | workflow stage while it is being worked on: `research` `approval` `code` `review` `record`; cleared when finished |
| `accept`* | list: checkable acceptance criteria |
| `proof` `note` `closed` | evidence as text or path; remarks; date, set by the tool |

`proposed` means that nobody with authority has agreed to it. **`done` needs `proof`
or an `evidence` link.** "Blocked" is not a status: it follows from the links.

```json
"T-012": {
 "title": "Make AdamW honour amsgrad",
 "status": "proposed",
 "aspect": "implementation",
 "priority": "p2",
 "size": "S",
 "area": "AREA-optim",
 "accept": ["amsgrad on and off give different results", "default results stay the same"],
 "links": {"part_of": ["MS-002"], "fixes": ["DEF-008"]}
}
```

### RISK (`PLAN.json`)

`title`*, `status`* (`open` `accepted`; final: `mitigated` `closed`), `likelihood`*
(`high` `medium` `low`), `severity`* (`critical` `high` `medium` `low`), `effect`*,
`response`*, `trigger` (the sign that it is happening), `closed`.

### DEF: defect (`DEFECTS.json`)

| Field | Content |
|---|---|
| `title`* | what goes wrong, not what to do |
| `status`* | `open` `doing`; final: `fixed` `wontfix` `duplicate` `invalid` |
| `severity`* | `critical`: data loss or security. `high`: wrong results or a crash in normal use. `medium`: wrong in some cases, or a large slowdown. `low`: misleading or minor |
| `kind`* | `bug`; `noop` (accepted, does nothing); `perf`; `limit` (missing ability); `docs` |
| `area`* | the `AREA` |
| `loc`* | list of `path:line#symbol`. The symbol lets validation notice when the line has moved |
| `evidence`* | `reproduced`: seen by running it. `read`: follows from the code. `inferred`: likely, not proven |
| `proof`* | what was run or read, and what was seen |
| `impact`* `fix`* | who is hurt and how; suggested change |
| `workaround` `source` `note` | what to do until then; documents that describe it; remarks |
| `found`* `closed` | dates |

`fixed` needs a `fixed_in` link; `duplicate` needs `duplicate_of`.

```json
"DEF-008": {
 "title": "AdamW ignores amsgrad",
 "status": "open",
 "severity": "medium",
 "kind": "noop",
 "area": "AREA-optim",
 "loc": ["src/adam.rs:515#step"],
 "evidence": "reproduced",
 "proof": "Same result with amsgrad on and off after 50 steps.",
 "impact": "Users who switch it on do not get it.",
 "fix": "Keep the running maximum, as Adam does.",
 "found": "2026-01-31",
 "links": {"related": ["DEF-011"]}
}
```

### DEC: decision (`DECISIONS.json`)

| Field | Content |
|---|---|
| `title`* | the decision or the question, in one line |
| `status`* | `pending`; final: `accepted` `rejected` `superseded` |
| `by`* | `user` `agent` `team`: who decided. For a pending one, who must |
| `asked`* | `before`: the agent asked first and got an answer. `directed`: the user said so unprompted. `no`: the agent decided alone. `waiting`: no answer yet |
| `date`* `context`* | when; why it came up |
| `decision` | what was decided. Required unless pending |
| `question` `options` | what must be answered, and the choices. Required while pending |
| `recommend` | what the asker suggests, and why |
| `alternatives` `consequences` | what was not chosen and why; what follows |

To change a decision, add a new one that `supersedes` it. To answer a pending one,
set `status`, `asked`, `by` and `decision` on it.

```json
"DEC-004": {
 "title": "Which database to use",
 "status": "pending",
 "by": "user",
 "asked": "waiting",
 "date": "2026-01-31",
 "context": "The service needs storage and the brief names none.",
 "question": "SQLite or PostgreSQL?",
 "options": ["SQLite: no server to run", "PostgreSQL: many writers"],
 "recommend": "SQLite, because there is one writer."
}
```

### C: commit (`LEDGER.json`)

Written by `ledger sync`; only `note` and `links` are edited, through `set` and `link`.

| Field | Content |
|---|---|
| `date`* `author`* | author date in UTC; name only |
| `subject`* `body` | message without trailers; email addresses removed |
| `coauthors` `parents` | names; parent hashes, for merges only |
| `add` `del` | total lines added and deleted |
| `files` | list of `M +12 -3 path`. First letter: `A` new, `M` changed, `D` deleted, `R` renamed (`old -> new`). `bin` replaces the counts of a binary file |
| `files_omitted` | why there is no list: the first commit of a shallow clone cannot be compared |

A commit cannot contain its own hash, so the newest commit is always missing until
the next sync. Validation reports that as a note, not an error.

### AREA: part of the code (`CODEMAP.json`)

`title`*, `paths`* (list of path prefixes; the longest match wins), `purpose`*,
`entry` (list of `path what is there`), `size`, `note`; link `uses`. Areas are also
the vocabulary of the `area` field, so define them first.

### CMD: command (`RUNBOOK.json`)

`title`*, `kind`* (`gate` `build` `test` `run` `data` `tool`), `run`*, `cwd`,
`status`* (`verified` `failing` `unverified`), `checked` (date), `result`, `took`,
`ci` (the workflow and job that runs it), `note`. A `gate` must pass before merging.
Only a command that was really run is `verified`.

### EXP: experiment (`EXPERIMENTS.json`)

`title`*, `status`* (`planned` `running`; final: `done` `abandoned`), `date`*,
`question`*, `setup`* (enough to repeat it), `code` (revision), `path` (raw output),
`result`, `caveat`, `runs` (list of objects, all with the same keys; `show` prints
them as a table).

### RES: research (`RESEARCH.json`)

`title`*, `status`* (`draft` `ready` `approved`; final: `superseded`), `date`*,
`question`*, `findings`* (list, one fact each), `recommend`*, `doc`* (path of the
analysis document, which must exist), `note`, `closed`. The record is the summary;
the reasoning stays in the document. Link it with `studies`.

```json
"RES-001": {
 "title": "Why mse_loss accepts mismatched shapes",
 "status": "ready",
 "date": "2026-01-31",
 "question": "Where do the shapes broadcast, and who relies on it?",
 "findings": ["mse_loss subtracts without comparing shapes"],
 "recommend": "Reject mismatched shapes",
 "doc": "docs/analysis/T-012-mse-shapes.md"
}
```

### REV: review round (`REVIEWS.json`)

`title`*, `status`* (`changes` `escalated`; final: `passed`), `date`*, `round`*
(1 for the first), `findings` (list with `path:line`; required for `changes`),
`checked`* (what was run or read), `resolution`, `note`, `closed`. One record per
round. Link it with `reviews`.

## 7. Size rules

- Titles stay under 110 characters and other text under 400. `schema TYPE` lists the
  limits, and validation enforces them.
- Put the detail where it belongs and link to it. A trail entry does not repeat the
  commit; a task does not repeat the defect.
- `LEDGER.json` grows with every commit. It is never read whole: `file`, `find`,
  `ls c` and `show` take what is needed.
- `scripts/trk.py cost` measures the output of common commands against the files.

## 8. How to update

Do not edit the JSON by hand. Every write is validated first, and refused if it would
add an error. Files are replaced atomically, under a lock.

```bash
scripts/trk.py add def title="..." severity=high kind=bug area=optim \
  loc="src/a.rs:10#step||src/b.rs:20" evidence=read proof="..." impact="..." fix="..." \
  --link related:DEF-003,DEF-007
scripts/trk.py set T-012 status=doing
scripts/trk.py set T-012 status=done proof="tests/adam.rs" --link evidence:1a2b3c4
scripts/trk.py set DEF-008 status=fixed --link fixed_in:1a2b3c4
scripts/trk.py set NOW watch+="new trap" watch-="old trap" focus=""
scripts/trk.py link DEF-008 related DEF-011 DEF-012
scripts/trk.py link DEF-008 related DEF-012 --remove
scripts/trk.py ledger sync
scripts/trk.py add t --stdin < tasks.json
```

- `=` sets, `+=` adds to a list, `-=` removes from it, an empty value deletes the
  field. `||` separates the elements of a list; a JSON list works too.
- `add` fills in the date, and the status of a new requirement, milestone, task, risk
  (`proposed` or `open`) or defect (`open`).
- `--stdin` takes one record or a list, with `links` and, if wanted, `id` inside.

When to write what:

| Event | Update |
|---|---|
| Starting work | `ledger sync`, then the task to `doing` |
| Found a defect | `add def`, after opening the code that proves it |
| Took a decision, or need one | `add dec` |
| Finished a task | `status=done` with proof; the defect to `fixed` after the commit |
| Something changed for the next reader | `add st`, and `set NOW` if the picture changed |
| Ran a command from the runbook | `set CMD-... status=verified checked=... result=...` |
| Before every commit | `validate` |

After a merge conflict in a tracker file, keep both sides, then run `fmt` and
`validate`.

## 9. What `validate` checks

Errors, with exit code 1:

- unreadable JSON, a repeated key, a record in the wrong file
- unknown, missing, empty or over-long fields; values that are not allowed
- links or mentioned IDs that do not exist, wrong link types, circles
- statuses that contradict the links or lack proof (sections 5 and 6)
- email addresses
- paths of open defects and areas that do not exist

Warnings, with exit code 0: a defect whose symbol is no longer near the recorded
line, a missing file in a finished defect, a file not in canonical form.

Exit code 2 means that the command itself was wrong or was refused.

## 10. Files considered and left out

| Idea | Why not |
|---|---|
| Risk file | Few records, always read with the plan: `RISK` in `PLAN.json` |
| Open questions | A question is a decision without an answer: `DEC` with status `pending` |
| Session handoff | It would go stale beside `NOW`, which `brief` prints first |
| Test and quality gate file | A gate is a command: `CMD` with kind `gate` |
| Glossary | Terms are explained in the documentation; a copy would drift |
| Changelog | Release notes are written for users; the ledger holds the raw facts |
| Metrics or progress file | Computed from the plan by `plan` and `ls --count` |
