"""The record types, fields and relations of the tracker format.

This module is the single definition: the CLI, the validator and `trk.py schema`
all read it. It holds nothing about any particular project.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class F:
    """One field. kind: str | enum | list | date | int | loc | paths | area | rows"""

    kind: str
    doc: str
    req: bool = False
    max: int = 0  # longest string, or longest list element; 0 = no limit
    values: tuple[str, ...] = ()


@dataclass(frozen=True)
class T:
    """One record type."""

    prefix: str
    file: str
    doc: str
    fields: dict[str, F]
    row: tuple[str, ...]  # fields shown before the title in list output
    closed: tuple[str, ...] = ()  # statuses that mean "finished"
    aliases: tuple[str, ...] = ()
    digits: int = 3  # 0 = the ID is a slug or a hash, not a number


def _enum(doc, *values, req=True):
    return F("enum", doc, req, values=values)


def _s(doc, max=400, req=False):
    return F("str", doc, req, max)


def _l(doc, max=200, req=False):
    return F("list", doc, req, max)


def _title(max=110):
    return _s("one line that makes sense alone", max, True)


AREA = F("area", "AREA id: which part of the project")
CLOSED = F("date", "set by the CLI when the status becomes final")
NOTE = _s("anything a reader needs that fits no other field")

TYPES: dict[str, T] = {
    "NOW": T(
        "NOW", "STATE", "the single 'where things stand' record",
        {
            "project": _s("name", 60, True),
            "purpose": _s("what the project is", 200, True),
            "version": _s("current version", 40),
            "branch": _s("branch being worked on, and its base", 120),
            "phase": _s("what stage the work is in", 160, True),
            "headline": _s("the most important fact right now", 300, True),
            "focus": _s("what is being worked on", 200),
            "rules": _l("standing rules an agent must follow", 200),
            "watch": _l("traps that already cost someone time", 200),
            "updated": F("date", "set by the CLI", True),
        },
        ("phase",), digits=0,
    ),
    "ST": T(
        "ST", "STATE", "one entry of the state trail: something that changed",
        {
            "date": F("date", "when", True),
            "kind": _enum("what sort of change", "setup", "feature", "fix", "docs", "experiment",
                          "release", "process", "quality"),
            "text": _s("what changed and the result, in one or two sentences", 260, True),
        },
        ("date", "kind"), aliases=("state", "trail"),
    ),
    "REQ": T(
        "REQ", "PLAN", "something the project must do or respect",
        {
            "title": _title(),
            "kind": _enum("type", "functional", "quality", "constraint"),
            "status": _enum("met needs proof or evidence", "proposed", "accepted", "met", "dropped"),
            "source": _s("where it comes from", 160, True),
            "accept": _l("how to tell that it is met", 200, True),
            "proof": _s("path or fact that shows it is met"),
            "note": NOTE,
        },
        ("status", "kind"), ("met", "dropped"), ("requirement", "requirements"),
    ),
    "MS": T(
        "MS", "PLAN", "a milestone: a group of tasks with one goal",
        {
            "title": _title(80),
            "status": _enum("proposed until someone with authority approves it",
                            "proposed", "approved", "doing", "done", "dropped"),
            "goal": _s("what is true when it is finished", 300, True),
            "accept": _l("exit criteria", 200, True),
            "note": NOTE,
            "closed": CLOSED,
        },
        ("status",), ("done", "dropped"), ("milestone", "milestones"),
    ),
    "T": T(
        "T", "PLAN", "a task",
        {
            "title": _title(),
            "status": _enum("blocked is computed from links, never stored",
                            "proposed", "approved", "doing", "done", "dropped"),
            "aspect": _enum("part of the software life cycle", "requirements", "architecture",
                            "implementation", "testing", "ci", "security", "performance", "docs",
                            "release", "operations", "maintenance", "experiment", "process"),
            "priority": _enum("p0 is most urgent", "p0", "p1", "p2", "p3"),
            "size": _enum("S under a day, M days, L weeks", "S", "M", "L", req=False),
            "stage": _enum("workflow stage of a unit being worked on; cleared when it finishes",
                           "research", "approval", "code", "review", "record", req=False),
            "area": AREA,
            "accept": _l("acceptance criteria, each checkable", 200, True),
            "proof": _s("path or fact showing that it is done"),
            "note": NOTE,
            "closed": CLOSED,
        },
        ("status", "priority", "aspect"), ("done", "dropped"), ("task", "tasks"),
    ),
    "RISK": T(
        "RISK", "PLAN", "something that may go wrong",
        {
            "title": _title(),
            "status": _enum("state", "open", "mitigated", "accepted", "closed"),
            "likelihood": _enum("chance", "high", "medium", "low"),
            "severity": _enum("damage if it happens", "critical", "high", "medium", "low"),
            "effect": _s("what happens then", 300, True),
            "response": _s("what to do about it", 300, True),
            "trigger": _s("the sign that it is happening", 200),
            "closed": CLOSED,
        },
        ("status", "likelihood", "severity"), ("mitigated", "closed"), ("risks",),
    ),
    "DEF": T(
        "DEF", "DEFECTS", "a defect: the project does not do what it says or should",
        {
            "title": _title(),
            "status": _enum("fixed needs a fixed_in link; duplicate needs duplicate_of",
                            "open", "doing", "fixed", "wontfix", "duplicate", "invalid"),
            "severity": _enum("critical: data loss or security. high: wrong results or a crash in "
                              "normal use. medium: wrong in some cases, or a large slowdown. "
                              "low: misleading or minor", "critical", "high", "medium", "low"),
            "kind": _enum("noop: accepted but does nothing. limit: a missing ability",
                          "bug", "noop", "perf", "limit", "docs"),
            "area": F("area", AREA.doc, True),
            "loc": F("loc", "path:line#symbol, the exact place", True),
            "evidence": _enum("reproduced: seen by running it. read: follows from the code. "
                              "inferred: likely, not proven", "reproduced", "read", "inferred"),
            "proof": _s("what was run or read, and what was seen", 400, True),
            "impact": _s("who is hurt and how", 300, True),
            "fix": _s("suggested change", 300, True),
            "workaround": _s("what to do until it is fixed", 200),
            "found": F("date", "when", True),
            "source": _l("documents that describe it", 120),
            "note": NOTE,
            "closed": CLOSED,
        },
        ("status", "severity", "kind"), ("fixed", "wontfix", "duplicate", "invalid"),
        ("defect", "defects"),
    ),
    "RES": T(
        "RES", "RESEARCH", "research done before writing a feature or fix; the detail is in its document",
        {
            "title": _title(),
            "status": _enum("ready: written. approved: the user agreed, where asked",
                            "draft", "ready", "approved", "superseded"),
            "date": F("date", "when", True),
            "question": _s("what had to be found out", 200, True),
            "findings": _l("what was found, one fact each", 200, True),
            "recommend": _s("the approach proposed", 300, True),
            "doc": _s("path of the analysis document", 160, True),
            "note": NOTE,
            "closed": CLOSED,
        },
        ("status", "date"), ("superseded",), ("research",),
    ),
    "REV": T(
        "REV", "REVIEWS", "one review round of a unit of work",
        {
            "title": _title(),
            "status": _enum("escalated: coder and reviewer disagree and the user must decide",
                            "changes", "passed", "escalated"),
            "date": F("date", "when", True),
            "round": F("int", "1 for the first review of a unit", True),
            "findings": _l("what was wrong, one each with path:line; empty when nothing was", 200),
            "checked": _s("what the reviewer ran or read, and what it showed", 300, True),
            "resolution": _s("what was done about the findings", 300),
            "note": NOTE,
            "closed": CLOSED,
        },
        ("status", "date"), ("passed",), ("review", "reviews"),
    ),
    "DEC": T(
        "DEC", "DECISIONS", "a decision taken, or a question waiting for one",
        {
            "title": _title(),
            "status": _enum("pending: someone must answer", "pending", "accepted", "rejected",
                            "superseded"),
            "by": _enum("who decided; for a pending one, who must", "user", "agent", "team"),
            "asked": _enum("before: the agent asked first and got an answer. directed: the user "
                           "said so unprompted. no: the agent decided alone. waiting: asked, no "
                           "answer yet", "before", "directed", "no", "waiting"),
            "date": F("date", "when decided or raised", True),
            "context": _s("why it came up", 400, True),
            "decision": _s("what was decided (not for pending)", 400),
            "question": _s("what must be answered (pending only)", 300),
            "options": _l("the choices (pending only)", 200),
            "recommend": _s("what the asker suggests, and why", 300),
            "alternatives": _l("what was not chosen, and why", 200),
            "consequences": _s("what follows from it, good and bad", 400),
            "closed": CLOSED,
        },
        ("status", "by", "date"), ("accepted", "rejected", "superseded"),
        ("decision", "decisions"),
    ),
    "C": T(
        "C", "LEDGER", "a commit; written by `ledger sync`, except note and links",
        {
            "date": F("date", "author date, UTC", True),
            "author": _s("name only, never an email address", 80, True),
            "subject": _s("first line of the message", 0, True),
            "body": _s("rest of the message, without trailers", 0),
            "coauthors": _l("names from Co-Authored-By", 80),
            "parents": _l("more than one means a merge", 12),
            "add": F("int", "lines added"),
            "del": F("int", "lines deleted"),
            "files": F("paths", "'M +added -deleted path'; A new, D deleted, R renamed"),
            "files_omitted": _s("why the file list is missing", 120),
            "note": NOTE,
        },
        ("date",), aliases=("commit", "commits"), digits=0,
    ),
    "AREA": T(
        "AREA", "CODEMAP", "a part of the code base",
        {
            "title": _title(60),
            "paths": F("paths", "path prefixes that belong to it", True, 120),
            "purpose": _s("what it does and when you need it", 260, True),
            "entry": _l("'path what is there': where to start reading", 160),
            "size": _s("rough size, with a date if it matters", 80),
            "note": NOTE,
        },
        ("size",), aliases=("areas",), digits=0,
    ),
    "CMD": T(
        "CMD", "RUNBOOK", "a command that is known to work, or known not to",
        {
            "title": _title(90),
            "kind": _enum("gate: must pass before merging", "gate", "build", "test", "run", "data",
                          "tool"),
            "run": _s("the command", 300, True),
            "cwd": _s("directory, when not the root", 100),
            "status": _enum("unverified: copied from docs or CI, not run", "verified", "failing",
                            "unverified"),
            "checked": F("date", "last time someone ran it"),
            "result": _s("what it printed", 200),
            "took": _s("rough time, and on what", 80),
            "ci": _s("workflow and job that runs it", 80),
            "note": NOTE,
        },
        ("status", "kind"), aliases=("command", "commands"),
    ),
    "EXP": T(
        "EXP", "EXPERIMENTS", "an experiment or benchmark: a question, a setup and numbers",
        {
            "title": _title(),
            "status": _enum("state", "planned", "running", "done", "abandoned"),
            "date": F("date", "when", True),
            "question": _s("what it was meant to show", 200, True),
            "setup": _s("enough to repeat it", 400, True),
            "code": _s("code revision", 60),
            "path": _s("where the raw output is", 160),
            "result": _s("the answer", 300),
            "caveat": _s("what the numbers do not show", 300),
            "runs": F("rows", "one object per run, all with the same keys"),
        },
        ("status", "date"), ("done", "abandoned"), ("experiment", "experiments"),
    ),
}

FILES = {
    "STATE": "Where the project stands, and the trail of how it got there",
    "PLAN": "Requirements, milestones, tasks and risks across the software life cycle",
    "DEFECTS": "Known defects, each with its location, evidence and suggested fix",
    "DECISIONS": "Decisions taken, by whom, and questions waiting for an answer",
    "LEDGER": "Every commit with the files it touched; generated by `ledger sync`",
    "RESEARCH": "Research done before each feature or fix, with a pointer to its document",
    "REVIEWS": "Review rounds, what they found and how it was resolved",
    "CODEMAP": "What lives where, and which part uses which",
    "RUNBOOK": "Commands with the date and result of their last run",
    "EXPERIMENTS": "Experiments and benchmarks with their numbers",
}


@dataclass(frozen=True)
class R:
    """One relation, stored on the `src` side only."""

    inverse: str
    src: tuple[str, ...]
    dst: tuple[str, ...]
    doc: str
    acyclic: bool = False


WORK = ("T", "MS")
ANY = tuple(TYPES)
RELATIONS: dict[str, R] = {
    "part_of": R("contains", ("T",), ("MS",), "task belongs to milestone"),
    "depends_on": R("required_by", WORK, WORK, "must be finished first", True),
    "blocked_by": R("blocks", ("T", "MS", "DEF"), ("DEC", "DEF", "RISK"),
                    "cannot proceed until that is settled", True),
    "fixes": R("fixed_by", ("T",), ("DEF",), "task removes the defect"),
    "fixed_in": R("closes", ("DEF",), ("C",), "commit that fixed the defect"),
    "implements": R("implemented_by", ("T",), ("REQ",), "task delivers the requirement"),
    "mitigates": R("mitigated_by", ("T", "DEC"), ("RISK",), "lowers the risk"),
    "governed_by": R("governs", ("T", "REQ", "MS", "DEF", "EXP"), ("DEC",), "follows from the decision"),
    "duplicate_of": R("duplicated_by", ("DEF",), ("DEF",), "same defect, reported twice", True),
    "caused_by": R("causes", ("DEF", "RISK"), ("DEF", "C"), "exists because of that", True),
    "supersedes": R("superseded_by", ("DEC",), ("DEC",), "replaces the older decision", True),
    "checked_by": R("checks", ("T", "REQ", "MS", "DEF"), ("CMD",), "command that proves it"),
    "evidence": R("evidence_for", tuple(t for t in ANY if t not in ("C", "AREA")),
                  ("C", "EXP", "CMD", "ST"), "what shows that it is so"),
    "studies": R("studied_by", ("RES",), ("T", "DEF"), "research for that work"),
    "reviews": R("reviewed_by", ("REV",), ("T", "DEF", "C"), "review of that work"),
    "about": R("logged_in", ("ST", "RISK", "DEC", "C", "CMD"),
               ("REQ", "MS", "T", "DEF", "DEC", "EXP", "AREA", "RISK"), "concerns that record"),
    "uses": R("used_by", ("AREA",), ("AREA",), "code dependency"),
    "related": R("related", ANY, ANY, "worth reading together; stored on one side only"),
}
INVERSE = {r.inverse: name for name, r in RELATIONS.items()}

SEVERITY = {"critical": 0, "high": 1, "medium": 2, "low": 3}

_HASH = r"[0-9a-f]{7,12}"
ID_RE = {
    k: re.compile(
        "NOW" if k == "NOW" else
        rf"C-{_HASH}" if k == "C" else
        r"AREA-[a-z0-9][a-z0-9-]*" if k == "AREA" else
        rf"{k}-\d{{{t.digits},}}"
    )
    for k, t in TYPES.items()
}
# IDs mentioned inside prose. Slug types are left out: ordinary text would match them.
MENTION_RE = re.compile(
    r"(?<![\w-])((?:" + "|".join(k for k, t in TYPES.items() if t.digits) + rf")-\d{{3,}}|C-{_HASH})(?![\w-])"
)


def type_of(rid: str) -> str | None:
    """'DEF-001' -> 'DEF'; None when it is not a well-formed ID."""
    k = rid.split("-", 1)[0]
    return k if k in ID_RE and ID_RE[k].fullmatch(rid) else None


def type_named(name: str) -> str | None:
    """Accepts 'def', 'DEF', 'defect' or 'defects'."""
    if name.upper() in TYPES:
        return name.upper()
    return next((k for k, t in TYPES.items() if name.lower() in t.aliases), None)


def sort_key(rid: str):
    k, _, rest = rid.partition("-")
    order = list(TYPES).index(k) if k in TYPES else 99
    return (order, int(rest), "") if rest.isdigit() and k != "C" else (order, 0, rest)
