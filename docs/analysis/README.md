# Analysis documents

One document per feature, subfeature or fix, written before its code. The workflow
is in [`AGENTS.md`](https://github.com/Sujit81/AxonML/blob/dev/01_iteration/AGENTS.md).

Name it `<ID>-short-name.md`, where `<ID>` is the task in the plan tracker.

Size it to the change. A one-line fix needs half a page, and a section that does not
apply can say so in a line.

```markdown
# <ID>: <title>

## Problem
What is wrong or missing, and who it affects.

## Evidence
`path:line` references, and what was run or only read.

## Root cause
Why it happens. (For a feature: how things work today.)

## Options
Each with its cost and risk.

## Design
The recommended approach, in enough detail to implement.

## Test plan
The tests to add, including the one that fails before the change.

## Acceptance criteria
Checkable statements.

## Risks and out of scope
What could go wrong, and what is deliberately not done.

## Needs approval
yes or no, and why.
```
