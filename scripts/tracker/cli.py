"""Command line for the trackers. Output is made for agents: plain, short, capped."""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

from . import ledger
from .check import validate
from .schema import FILES, RELATIONS, SEVERITY, TYPES, sort_key, type_named, type_of
from .store import Store, TrackerError, find_dir, locked

MAX_CHARS = 6000  # hard cap on the output of one command, lifted by --all
INLINE = ("enum", "date", "int", "area")


class Out:
    """Collects lines and enforces the size cap."""

    def __init__(self, everything: bool):
        self.lines: list[str] = []
        self.everything = everything

    def __call__(self, line: str = ""):
        self.lines.append(line)

    def capped(self, rows: list[str], limit: int, hint: str = "-n N or --all"):
        """Rows up to the limit, then how many were left out."""
        keep = rows if self.everything else rows[:limit]
        self.lines += keep
        if len(rows) > len(keep):
            self.lines.append(f"+{len(rows) - len(keep)} more ({hint})")

    def flush(self):
        text = "\n".join(self.lines)
        if len(text) > MAX_CHARS and not self.everything:
            cut = text.rfind("\n", 0, MAX_CHARS)
            cut = cut if cut > 0 else MAX_CHARS
            text = text[:cut] + f"\n... {len(text) - cut} characters cut (--all for everything)"
        if text:
            print(text)


def short(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 3].rstrip() + "..."


def headline(rec: dict) -> str:
    return rec.get("title") or rec.get("subject") or rec.get("text") or rec.get("headline") or ""


def tag(rec: dict) -> str:
    return rec["area"].removeprefix("AREA-") if rec.get("area") else ""


def row(store: Store, rid: str, width: int = 100) -> str:
    """One record on one line."""
    rec = store.items.get(rid)
    if rec is None:
        return f"{rid} (missing)"
    kind = type_of(rid)
    bits = [rec.get(f, "")[:10] if f == "date" else rec.get(f, "") for f in TYPES[kind].row]
    if kind == "T" and store.open(rid) and store.blockers(rid):
        bits.append("BLOCKED")
    return " ".join(x for x in [rid, *bits, tag(rec)] if x) + " | " + short(headline(rec), width)


def resolve(store: Store, given: str) -> str:
    """'def1', 'DEF-1', a commit hash or an area name -> the full ID."""
    if given in store.items:
        return given
    up = given.upper()
    if up in store.items:
        return up
    if m := re.fullmatch(r"([A-Z]+)-?(\d+)", up):
        for rid in (f"{m[1]}-{int(m[2]):03d}", f"{m[1]}-{int(m[2])}"):
            if rid in store.items:
                return rid
    slug = given.lower()
    for rid in (f"AREA-{slug.removeprefix('area-')}", *(i for i, _ in store.of("C"))):
        h = slug.removeprefix("c-")
        if rid in store.items and (type_of(rid) == "AREA" or (len(h) >= 5 and (
                rid[2:].startswith(h) or h.startswith(rid[2:])))):
            return rid
    raise TrackerError(f"{given}: no such record")


def value(v) -> str:
    return "; ".join(map(value, v)) if isinstance(v, list) else (
        " ".join(f"{k}={x}" for k, x in v.items()) if isinstance(v, dict) else str(v))


# ---------------------------------------------------------------- reading


def cmd_brief(store: Store, a, out: Out):
    now = store.items.get("NOW", {})
    out(f"{now.get('project', '?')}: {now.get('purpose', '')}")
    out(" | ".join(f"{k}: {now[k]}" for k in ("version", "branch", "phase") if now.get(k)))
    for k in ("headline", "focus"):
        if now.get(k):
            out(f"{k}: {now[k]}")
    for k in ("rules", "watch"):
        for x in now.get(k, []):
            out(f"{k[:-1] if k == 'rules' else k}: {x}")

    defects = sorted((i for i, _ in store.of("DEF") if store.open(i)), key=lambda i: _rank(store, i))
    by = {}
    for i in defects:
        by[store.items[i]["severity"]] = by.get(store.items[i]["severity"], 0) + 1
    tasks = [i for i, _ in store.of("T")]
    out(f"open defects {len(defects)}: " + ", ".join(f"{by[s]} {s}" for s in SEVERITY if s in by)
        + f" | tasks {sum(not store.open(i) for i in tasks)}/{len(tasks)} finished")
    top = [i for i in defects if SEVERITY[store.items[i]["severity"]] <= 1]
    if top:
        out("worst defects:")
        out.capped([f" {i} {tag(store.items[i])} | {short(headline(store.items[i]), 90)}" for i in top], 7,
                   "ls def --severity critical,high")
    active = [i for i, r in store.of("T") if r.get("stage") and store.open(i)]
    if active:
        out("in progress (resume here):")
        out.capped([f" {i} stage {store.items[i]['stage']} | {short(headline(store.items[i]), 80)}" for i in active],
                   5, "ls t --where stage=research,approval,code,review,record")
    pending = [i for i, r in store.of("DEC") if r["status"] == "pending"]
    if pending:
        out("waiting for the user:")
        out.capped([f" {i} | {short(headline(store.items[i]), 90)}" for i in pending], 6, "ls dec --status pending")
    ready = _ready(store)
    if ready:
        out("next (`next` for more):")
        out.lines += [f" {i} {store.items[i]['status']} {store.items[i]['priority']} | "
                      f"{short(headline(store.items[i]), 90)}" for i in ready[:4]]
    out("latest:")
    out.lines += [f" {r['date'][:10]} {short(r['text'], 130)}" for _, r in
                  sorted(store.of("ST"), key=lambda x: (x[1]["date"], sort_key(x[0])))[-4:]]
    out("more: show ID | ls TYPE [filters] | find TEXT | file PATH | refs ID | next | plan | schema [TYPE] | -h")


def _rank(store: Store, rid: str):
    r = store.items[rid]
    return (SEVERITY.get(r.get("severity"), 9), {"reproduced": 0, "read": 1}.get(r.get("evidence"), 2), sort_key(rid))


def _ready(store: Store) -> list[str]:
    """Open tasks nothing is blocking: started and approved first, then by priority and reach."""
    def key(i):
        r = store.items[i]
        unlocks = sum(x in ("required_by", "blocks") for x, _ in store.reverse(i))
        return (["doing", "approved", "proposed"].index(r["status"]), r["priority"], -unlocks, sort_key(i))
    return sorted((i for i, _ in store.of("T") if store.open(i) and not store.blockers(i)), key=key)


def cmd_next(store: Store, a, out: Out):
    ready = _ready(store)
    rows = []
    for i in ready:
        r = store.items[i]
        unlocks = [s for x, s in store.reverse(i) if x in ("required_by", "blocks")]
        fixes = r.get("links", {}).get("fixes", [])
        rows.append(f"{i} {r['status']} {r['priority']} {r.get('size', '')} {r['aspect']} | "
                    f"{short(headline(r), 90)}" + (f" | fixes {len(fixes)}" if fixes else "")
                    + (f" | unlocks {len(unlocks)}" if unlocks else ""))
    out("ready (proposed = not approved by the user yet):")
    out.capped(rows, a.n or 10)
    waiting = {}
    for i, _ in store.of("T"):
        for b in store.blockers(i) if store.open(i) else []:
            waiting.setdefault(b, []).append(i)
    if waiting:
        out("holding others up:")
        order = sorted(waiting, key=lambda b: (-len(waiting[b]), sort_key(b)))
        out.capped([f"{b} holds {len(waiting[b])} | {short(headline(store.items[b]), 80)}" for b in order], 8)


def _detail(store: Store, rid: str, depth: int, fields, out: Out, pad: str = "", seen=None):
    seen = seen if seen is not None else set()
    seen.add(rid)
    rec, spec = store.items[rid], TYPES[type_of(rid)].fields
    if fields:
        for k in fields:
            if k in rec:
                out(f"{pad}{rid}.{k}: {value(rec[k])}")
        return
    out(f"{pad}{rid} {headline(rec) if type_of(rid) != 'NOW' else rec['project']}")
    inline = [f"{k} {rec[k].removeprefix('AREA-') if k == 'area' else rec[k]}" for k in spec
              if k in rec and spec[k].kind in INLINE]
    if inline:
        out(pad + " | ".join(inline))
    for k, f in spec.items():
        if k not in rec or f.kind in INLINE or k in ("title", "subject", "text"):
            continue
        v = rec[k]
        if f.kind == "rows":
            out(f"{pad}{k}: " + ", ".join(v[0]))
            out.lines += [f"{pad}  " + ", ".join(map(str, r.values())) for r in v]
        elif k == "files":
            out(f"{pad}files {len(v)}:")
            keep = v if out.everything else v[:30]
            out.lines += [f"{pad}  {x}" for x in keep]
            if len(v) > len(keep):
                out(f"{pad}  +{len(v) - len(keep)} more (--all)")
        elif isinstance(v, list) and sum(map(len, v)) > 100:
            out(f"{pad}{k}:")
            out.lines += [f"{pad}  - {x}" for x in v]
        else:
            out(f"{pad}{k}: {value(v)}")
    groups: dict[str, list[str]] = {}
    for rel, other in [*store.links(rid), *store.reverse(rid)]:
        if rel != "area":
            groups.setdefault(rel, []).append(other)
    for rel, ids in groups.items():
        ids = sorted(set(ids), key=sort_key)
        if rel == "area_of":
            counts = {}
            for i in ids:
                if store.open(i):
                    counts[type_of(i)] = counts.get(type_of(i), 0) + 1
            if counts:
                out(f"{pad}open here: " + ", ".join(f"{n} {k}" for k, n in counts.items())
                    + f" (ls TYPE --area {rid[5:]})")
        elif depth == 0 or type_of(rid) == "AREA":
            out(f"{pad}{rel}: " + " ".join(ids))
        elif depth == 1 or all(i in seen for i in ids):
            out(f"{pad}{rel}:")
            keep = ids if out.everything else ids[:12]
            out.lines += [f"{pad}  {row(store, i, 80)}" for i in keep]
            if len(ids) > len(keep):
                out(f"{pad}  +{len(ids) - len(keep)} more (refs {rid} --all)")
        else:
            out(f"{pad}{rel}:")
            for i in ids:
                if i in seen or i not in store.items:
                    out(f"{pad}  {row(store, i, 80)}")
                else:
                    _detail(store, i, depth - 1, None, out, pad + "  ", seen)


def cmd_show(store: Store, a, out: Out):
    ids = [resolve(store, x) for x in a.ids]
    if a.json:
        out(json.dumps({i: store.items[i] for i in ids}, ensure_ascii=False))
        return
    for n, rid in enumerate(ids):
        if n and not a.fields:
            out()
        _detail(store, rid, a.depth, a.fields.split(",") if a.fields else None, out)


def _touches(rec: dict, path: str) -> list[str]:
    """Entries of a record that lie on this path (a file, a directory or part of a name)."""
    return [x for k in ("loc", "files", "paths", "entry") for x in rec.get(k, []) if path in x]


def _select(store: Store, a) -> tuple[list[str], int]:
    """Records that pass the filters of `ls`, and how many finished ones were hidden."""
    kind = type_named(a.type)
    if not kind:
        raise TrackerError(f"unknown type {a.type!r}; one of: {', '.join(k.lower() for k in TYPES)}")
    want = [(k, getattr(a, k)) for k in ("status", "severity", "kind", "aspect", "priority", "evidence", "by")
            if getattr(a, k, None)]
    for w in a.where or []:
        k, eq, v = w.partition("=")
        if not eq:
            raise TrackerError(f"--where wants field=value, not {w!r}")
        want.append((k, v))
    for k, v in want:
        f = TYPES[kind].fields.get(k)
        if not f:
            raise TrackerError(f"{kind} has no field {k!r}; it has: {', '.join(TYPES[kind].fields)}")
        if wrong := [x for x in v.split(",") if f.values and x not in f.values]:
            raise TrackerError(f"{k} is never {wrong[0]!r}; it is one of: {', '.join(f.values)}")
    area = resolve(store, a.area) if a.area else None
    group = resolve(store, a.milestone) if a.milestone else None
    ids, hidden = [], 0
    show_closed = a.all or kind in ("DEC", "EXP", "REV") or any(k == "status" for k, _ in want)
    for rid, rec in store.of(kind):
        if any(value(rec.get(k, "")) not in v.split(",") for k, v in want):
            continue
        if area and rec.get("area") != area:
            continue
        if group and group not in rec.get("links", {}).get("part_of", []):
            continue
        if a.file and not _touches(rec, a.file):
            continue
        if not show_closed and not store.open(rid):
            hidden += 1
            continue
        ids.append(rid)
    if kind in ("DEF",):
        ids.sort(key=lambda i: _rank(store, i))
    elif kind in ("C", "ST"):
        ids = ids[::-1]
    return ids, hidden


def cmd_ls(store: Store, a, out: Out):
    ids, hidden = _select(store, a)
    if a.json:
        keep = a.fields.split(",") if a.fields else None
        out(json.dumps([{"id": i} | {k: v for k, v in store.items[i].items() if not keep or k in keep}
                        for i in ids], ensure_ascii=False))
        return
    if a.count:
        groups = {}
        for i in ids:
            key = tag(store.items[i]) if a.count == "area" else value(store.items[i].get(a.count, "-"))
            groups[key] = groups.get(key, 0) + 1
        out(", ".join(f"{k} {n}" for k, n in sorted(groups.items(), key=lambda x: -x[1])) or "none")
        return
    if a.fields:
        names = a.fields.split(",")
        rows = [" | ".join([i, *(value(store.items[i].get(k, "-")) for k in names)]) for i in ids]
    else:
        rows = [row(store, i, 90) for i in ids]
    out.capped(rows or ["none"], a.n or 25)
    if hidden:
        out(f"({hidden} finished ones hidden; --all shows them)")


def cmd_refs(store: Store, a, out: Out):
    rid = resolve(store, a.id)
    out(row(store, rid))
    pairs = [("->", *x) for x in store.links(rid)] + [("<-", *x) for x in store.reverse(rid)]
    out.capped([f"{arrow} {rel} {row(store, i, 80)}" for arrow, rel, i in pairs], a.n or 30)
    linked = {i for _, _, i in pairs} | {rid}
    word = re.compile(rf"(?<![\w-]){re.escape(rid)}(?![\w-])")
    text = [i for i, r in store.items.items() if i not in linked and word.search(json.dumps(r, ensure_ascii=False))]
    out.capped([f"~ mentioned by {row(store, i, 80)}" for i in text], a.n or 10)


def cmd_find(store: Store, a, out: Out):
    words = " ".join(a.text).lower().split()
    if not words:
        raise TrackerError("nothing to search for")
    kinds = [type_named(k) for k in a.types.split(",")] if a.types else None
    if kinds and None in kinds:
        raise TrackerError(f"unknown type in {a.types!r}")
    hits = []
    for rid, rec in store.items.items():
        if kinds and type_of(rid) not in kinds:
            continue
        head = f"{rid} {headline(rec)}".lower()
        fields = {k: value(v) for k, v in rec.items() if k not in ("links", "files")}
        body = " ".join(fields.values()).lower()
        if not all(w in head or w in body for w in words):
            continue
        score = sum(2 if w in head else 1 for w in words) + (type_of(rid) != "C")
        where = ""
        if not all(w in head for w in words):
            w = next(w for w in words if w not in head)
            k, v = next(((k, v) for k, v in fields.items() if w in v.lower()), ("", ""))
            at = v.lower().find(w)
            where = f" | {k}: {'...' if at > 40 else ''}{short(v[max(0, at - 40):], 100)}"
        hits.append((-score, sort_key(rid), row(store, rid, 80) + where))
    out.capped([h[2] for h in sorted(hits)] or ["none"], a.n or 12)


def cmd_file(store: Store, a, out: Out):
    path = a.path.removeprefix("./")
    match = {i: max((len(p) for p in r["paths"] if f"{path}/".startswith(p) or path.startswith(p)), default=0)
             for i, r in store.of("AREA")}
    areas = [i for i in match if match[i]]
    if areas:
        best = max(areas, key=match.get)
        out(f"area {best} | {store.items[best]['purpose']}")
    defects = sorted((i for i, r in store.of("DEF") if _touches(r, path)), key=lambda i: _rank(store, i))
    if defects:
        out("defects:")
        out.capped([f" {row(store, i, 80)} @ " + ", ".join(
            x.rsplit("/", 1)[-1] for x in _touches(store.items[i], path)) for i in defects], a.n or 15)
        tasks = sorted({t for d in defects for r, t in store.reverse(d) if r == "fixed_by"}, key=sort_key)
        if tasks:
            out("tasks: " + " ".join(tasks[:12]) + (f" +{len(tasks) - 12} more" if len(tasks) > 12 else ""))
    commits = [(i, _touches({"files": r.get("files", [])}, path)) for i, r in store.of("C")][::-1]
    commits = [(i, t) for i, t in commits if t]
    if commits:
        out(f"commits ({len(commits)} in the ledger):")
        rows = []
        for i, t in commits:
            r = store.items[i]
            what = " ".join(t[0].split(" ")[:3]).removesuffix(" " + path) if len(t) == 1 else f"{len(t)} files"
            rows.append(f" {i[2:]} {r['date'][:10]} {what} | {short(r['subject'], 80)}")
        out.capped(rows, a.n or 10)
    if not (areas or defects or commits):
        out("nothing recorded for that path")


def cmd_plan(store: Store, a, out: Out):
    def tally(ids):
        live = [i for i in ids if store.items[i]["status"] != "dropped"]
        done = sum(store.items[i]["status"] == "done" for i in live)
        blocked = sum(store.open(i) and bool(store.blockers(i)) for i in live)
        doing = sum(store.items[i]["status"] == "doing" for i in live)
        return f"{done}/{len(live)} done" + (f", {doing} doing" if doing else "") + (
            f", {blocked} blocked" if blocked else "")
    for m, r in store.of("MS"):
        ids = [s for x, s in store.reverse(m) if x == "contains"]
        wait = store.blockers(m) if store.open(m) else []
        out(f"{m} {r['status']} | {tally(ids)} | {r['title']}" + (f" | waits for {' '.join(wait)}" if wait else ""))
    loose = [i for i, r in store.of("T") if not r.get("links", {}).get("part_of")]
    if loose:
        out(f"no milestone: {' '.join(loose)}")
    aspects = {}
    for i, r in store.of("T"):
        aspects.setdefault(r["aspect"], []).append(i)
    out("by aspect: " + "; ".join(f"{k} {tally(v)}" for k, v in aspects.items()))
    reqs = list(store.of("REQ"))
    out(f"requirements: {sum(r['status'] == 'met' for _, r in reqs)}/{len(reqs)} met | open risks: "
        f"{sum(store.open(i) for i, _ in store.of('RISK'))}")


def cmd_schema(store, a, out: Out):
    if not a.type:
        for k, t in TYPES.items():
            out(f"{k} ({t.file}): {t.doc}")
        out("relations (stored one way, the inverse is computed):")
        for n, r in RELATIONS.items():
            src = "any" if len(r.src) > 6 else "/".join(r.src)
            dst = "any" if len(r.dst) > 8 else "/".join(r.dst)
            out(f" {n} / {r.inverse}: {src} -> {dst}: {r.doc}")
        return
    kind = type_named(a.type)
    if not kind:
        raise TrackerError(f"unknown type {a.type!r}")
    out(f"{kind} ({TYPES[kind].file}): {TYPES[kind].doc}. * = required")
    for k, f in TYPES[kind].fields.items():
        limit = f" <={f.max}" if f.max else ""
        out(f" {k}{'*' if f.req else ''} {'|'.join(f.values) or f.kind + limit}: {f.doc}")
    out(" links: " + ", ".join([n for n, r in RELATIONS.items() if kind in r.src]
                               + [r.inverse for r in RELATIONS.values() if kind in r.dst and r.inverse != "related"]))


COST = [  # a question an agent asks, the command, and the files it would read otherwise
    ("where do things stand", "brief", ("STATE", "PLAN", "DEFECTS", "DECISIONS")),
    ("what should I do next", "next", ("PLAN", "DECISIONS")),
    ("one defect with its links", "show {DEF}", ("DEFECTS", "PLAN")),
    ("open defects by severity", "ls def", ("DEFECTS",)),
    ("what waits for the user", "ls dec --status pending", ("DECISIONS",)),
    ("history and defects of a file", "file {PATH}", ("LEDGER", "DEFECTS", "CODEMAP")),
    ("search everything", "find {WORD}", tuple(FILES)),
    ("milestone progress", "plan", ("PLAN",)),
    ("experiment numbers", "show {EXP}", ("EXPERIMENTS",)),
    ("commands that gate a merge", "ls cmd --kind gate -f cwd,run,result", ("RUNBOOK",)),
]


def cmd_cost(store: Store, a, out: Out):
    """Compare the output of common commands with reading the files they draw on."""
    first = {k: next((i for i, _ in store.of(k)), "") for k in TYPES}
    worst = min((i for i, _ in store.of("DEF")), key=lambda i: _rank(store, i), default="")
    path = store.items[worst]["loc"][0].split(":")[0] if worst else "."
    fill = {"DEF": worst, "EXP": first["EXP"], "PATH": path,
            "WORD": max(headline(store.items[worst]).split(), key=len) if worst else "x"}
    size = {n: len(t) for n, t in store.raw.items()}
    out("characters (~tokens at 4 characters each): command output against its source files")
    for what, line, files in COST:
        line = line.format(**fill)
        if line.endswith(" "):
            continue
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--dir", str(store.dir), *line.split()])
        got, raw = len(buf.getvalue()), sum(size.get(f, 0) for f in files)
        out(f"{got:6} (~{got // 4}) vs {raw:7} (~{raw // 4}) = {raw / max(got, 1):5.0f}x | {what}: {line}")
    out(f"all files: {sum(size.values())} (~{sum(size.values()) // 4})")


def cmd_validate(store: Store, a, out: Out):
    err, warn = validate(store)
    lag = []
    try:
        lag = ledger.missing(store, store.root)
    except (TrackerError, OSError):
        pass
    out.capped([f"error: {e}" for e in err], 40)
    out.capped([f"warning: {w}" for w in warn], 20)
    if lag and store.about.get("LEDGER"):
        out(f"note: {len(lag)} commit(s) not in the ledger yet; `ledger sync` adds them")
    counts = {}
    for i in store.items:
        counts[type_of(i)] = counts.get(type_of(i), 0) + 1
    out(f"{'FAILED' if err else 'ok'}: {len(store.items)} records, {len(err)} errors, {len(warn)} warnings ("
        + ", ".join(f"{k} {n}" for k, n in counts.items()) + ")")
    return 1 if err else 0


# ---------------------------------------------------------------- writing


def _parse(kind: str, pairs: list[str], rec: dict):
    """Apply key=value, key+=value (append), key-=value (remove) and key= (delete)."""
    spec = TYPES[kind].fields
    for p in pairs:
        m = re.match(r"(\w+)(\+=|-=|=)(.*)", p, re.S)
        if not m:
            raise TrackerError(f"expected field=value, not {p!r}")
        k, op, v = m[1], m[2], m[3]
        if k not in spec:
            raise TrackerError(f"{kind} has no field {k!r}; it has: {', '.join(spec)}")
        kindof = spec[k].kind
        if kindof in ("list", "loc", "paths", "rows"):
            if v[:1] == "[" or (v[:1] == "{" and kindof == "rows"):
                try:
                    items = json.loads(v)
                except ValueError as e:
                    raise TrackerError(f"{k}: bad JSON: {e}") from None
                items = items if isinstance(items, list) else [items]
            else:
                items = [v] if op != "=" else [x.strip() for x in v.split("||") if x.strip()]
            old = rec.get(k, [])
            new = items if op == "=" else old + [x for x in items if x not in old] if op == "+=" else [
                x for x in old if x not in items]
        elif op != "=":
            raise TrackerError(f"{k} is not a list; use {k}=value")
        elif kindof == "int":
            new = int(v) if re.fullmatch(r"-?\d+", v) else v
        elif kindof == "area" and v:
            new = v if v.startswith("AREA-") else f"AREA-{v}"
        else:
            new = v
        if new in ("", []):
            rec.pop(k, None)
        else:
            rec[k] = new


def _commit(store: Store, before: set[str], out: Out, message: str):
    """Save, unless the change adds a validation error."""
    fresh = [e for e in validate(store)[0] if e not in before]
    if fresh:
        raise TrackerError("not saved:\n  " + "\n  ".join(fresh[:20]))
    changed = store.save()
    out(message + (f" [{', '.join(changed)}]" if changed else " [no change]"))


def _links(store: Store, rid: str, specs: list[str] | None):
    for s in specs or []:
        rel, sep, ids = s.partition(":")
        if not sep:
            raise TrackerError(f"--link wants relation:ID[,ID], not {s!r}")
        for x in ids.split(","):
            store.link(rid, rel, resolve(store, x))


def cmd_add(store: Store, a, out: Out):
    before = set(validate(store)[0])
    kind = type_named(a.type)
    if not kind or kind == "C":
        raise TrackerError("commits come from `ledger sync`" if kind else f"unknown type {a.type!r}")
    batch = json.load(sys.stdin) if a.stdin else [{}]
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    done = []
    for given in batch if isinstance(batch, list) else [batch]:
        given = dict(given)
        links, rid = given.pop("links", {}), given.pop("id", None) or a.id
        rec = given
        _parse(kind, a.pairs, rec)
        for k in ("date", "found", "updated"):
            if k in TYPES[kind].fields and TYPES[kind].fields[k].req:
                rec.setdefault(k, today)
        if kind in ("REQ", "MS", "T", "RISK", "DEF"):  # their first status is the one of a new record
            rec.setdefault("status", TYPES[kind].fields["status"].values[0])
        if not rid:
            if kind == "NOW":
                rid = "NOW"
            elif not TYPES[kind].digits:
                raise TrackerError(f"{kind} needs --id, for example --id {kind}-name")
            else:
                rid = f"{kind}-{max((int(i.split('-')[1]) for i, _ in store.of(kind)), default=0) + 1:03d}"
        if type_of(rid) != kind:
            raise TrackerError(f"{rid!r} is not a valid {kind} id")
        if rid in store.items:
            raise TrackerError(f"{rid} exists; use `set`")
        store.items[rid] = rec
        done.append((rid, links))
    for rid, links in done:  # after all records exist, so a batch may refer to itself
        for rel, ids in links.items():
            for x in ids:
                store.link(rid, rel, resolve(store, x))
        _links(store, rid, a.link)
    store._reverse = None
    _commit(store, before, out, "added " + " ".join(r for r, _ in done))


def cmd_set(store: Store, a, out: Out):
    before = set(validate(store)[0])
    ids = [resolve(store, x) for x in a.ids.split(",")]
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    for rid in ids:
        kind, rec = type_of(rid), store.items[rid]
        if kind == "C" and any(not p.startswith("note") for p in a.pairs):
            raise TrackerError("only note and links of a commit can be edited")
        _parse(kind, a.pairs, rec)
        _links(store, rid, a.link)
        spec = TYPES[kind]
        if "closed" in spec.fields and any(p.startswith("status=") for p in a.pairs):
            if rec.get("status") in spec.closed:
                rec.setdefault("closed", today)
            else:
                rec.pop("closed", None)
        if kind == "NOW":
            rec["updated"] = today
    store._reverse = None
    _commit(store, before, out, "updated " + " ".join(ids))


def cmd_link(store: Store, a, out: Out):
    before = set(validate(store)[0])
    src = resolve(store, a.id)
    made = [store.link(src, a.relation, resolve(store, x), remove=a.remove) for x in a.targets]
    _commit(store, before, out, "; ".join(("removed " if a.remove else "") + " ".join(m) for m in made))


def cmd_rm(store: Store, a, out: Out):
    before = set(validate(store)[0])
    rid = resolve(store, a.id)
    used = store.reverse(rid)
    if used:
        raise TrackerError(f"{rid} is referred to by {', '.join(sorted({s for _, s in used}))}; "
                           "unlink first, or give it a final status instead")
    del store.items[rid]
    store._reverse = None
    _commit(store, before, out, f"removed {rid}")


def cmd_ledger(store: Store, a, out: Out):
    repo = Path(a.git) if a.git else store.root
    if a.action == "status":
        lag = ledger.missing(store, repo, a.rev)
        out(f"{sum(1 for _ in store.of('C'))} commits recorded, {len(lag)} missing from {a.rev}")
        out.capped([f" {h[:7]} {ledger.git(repo, 'show', '-s', '--format=%s', h).strip()[:80]}" for h in lag], 10)
        return
    before = set(validate(store, files=False)[0])
    done = ledger.sync(store, repo, a.rev, a.commits.split(",") if a.commits else None)
    fresh = [e for e in validate(store, files=False)[0] if e not in before]
    if fresh:
        raise TrackerError("not saved:\n  " + "\n  ".join(fresh[:20]))
    store.save()
    out(f"recorded {len(done)} commit(s)")
    out.capped([" " + row(store, i, 80) for i in done], 10)


def cmd_fmt(store: Store, a, out: Out):
    out("rewrote " + (", ".join(store.save()) or "nothing"))


def cmd_init(a, out: Out):
    target = Path(a.dir) if a.dir else Path.cwd() / "docs" / "trackers"
    target.mkdir(parents=True, exist_ok=True)
    out(f"{target}: created " + (", ".join(Store(target).save()) or "nothing, all files exist"))


# ---------------------------------------------------------------- arguments


def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--all", action="store_true", help="no limits, include finished records")
    common.add_argument("-n", type=int, metavar="N", help="how many lines")
    p = argparse.ArgumentParser(prog="trk.py", description="Read and update the project trackers in docs/trackers.")
    p.add_argument("--dir", help="tracker directory (default: docs/trackers of this project)")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def cmd(name, fn, help, writes=False):
        s = sub.add_parser(name, help=help, description=help, parents=[common])
        s.set_defaults(fn=fn, writes=writes)
        return s

    cmd("brief", cmd_brief, "project state on one screen; read this first")
    s = cmd("show", cmd_show, "records by ID, with links in both directions")
    s.add_argument("ids", nargs="+", metavar="ID", help="DEF-001, def1, a commit hash or an area name")
    s.add_argument("-d", "--depth", type=int, default=1, help="0: link IDs only, 1: one line each, 2+: expand")
    s.add_argument("-f", "--fields", help="only these fields, comma separated")
    s.add_argument("--json", action="store_true")
    s = cmd("ls", cmd_ls, "list one type, filtered; finished records are hidden")
    s.add_argument("type", help="def, dec, t, ms, req, risk, st, c, area, cmd, exp")
    for k in ("status", "severity", "kind", "aspect", "priority", "evidence", "by"):
        s.add_argument(f"--{k}", help="value, or several separated by commas" if k == "status" else argparse.SUPPRESS)
    s.add_argument("--where", action="append", metavar="FIELD=VALUE", help="any other field (repeatable)")
    s.add_argument("--area", help="area name")
    s.add_argument("--milestone", help="tasks of one milestone")
    s.add_argument("--file", help="records that name this path or part of it")
    s.add_argument("-f", "--fields", help="show these fields instead")
    s.add_argument("--count", metavar="FIELD", help="only count, grouped by a field")
    s.add_argument("--json", action="store_true")
    s = cmd("find", cmd_find, "full-text search in all trackers; all words must match")
    s.add_argument("text", nargs="+")
    s.add_argument("--in", dest="types", help="only these types, comma separated")
    s = cmd("refs", cmd_refs, "what a record points at, and what points at it")
    s.add_argument("id")
    s = cmd("file", cmd_file, "area, defects and commits of a path")
    s.add_argument("path")
    cmd("next", cmd_next, "tasks that can start, and what holds the others up")
    cmd("plan", cmd_plan, "progress by milestone and aspect")
    s = cmd("schema", cmd_schema, "types and relations, or the fields of one type")
    s.add_argument("type", nargs="?")
    cmd("validate", cmd_validate, "check all files; exit code 1 on errors")
    cmd("cost", cmd_cost, "measure what the common commands save")

    s = cmd("add", cmd_add, "new record: add def title='...' severity=high loc='a.rs:1||b.rs:2'", True)
    s.add_argument("type")
    s.add_argument("pairs", nargs="*", metavar="FIELD=VALUE")
    s.add_argument("--id", help="for types without a number, such as AREA-name")
    s.add_argument("--link", action="append", metavar="REL:ID[,ID]")
    s.add_argument("--stdin", action="store_true", help="read a JSON record, or a list of them")
    s = cmd("set", cmd_set, "change fields: = sets, += and -= edit a list, an empty value deletes", True)
    s.add_argument("ids", metavar="ID[,ID]")
    s.add_argument("pairs", nargs="*", metavar="FIELD=VALUE")
    s.add_argument("--link", action="append", metavar="REL:ID[,ID]")
    s = cmd("link", cmd_link, "link ID RELATION ID...; inverse names work too", True)
    s.add_argument("id")
    s.add_argument("relation")
    s.add_argument("targets", nargs="+", metavar="ID")
    s.add_argument("--remove", action="store_true")
    s = cmd("rm", cmd_rm, "delete a record nothing refers to (for mistakes)", True)
    s.add_argument("id")
    s = cmd("ledger", cmd_ledger, "ledger status | ledger sync: record new commits", True)
    s.add_argument("action", choices=["status", "sync"])
    s.add_argument("--rev", default="HEAD")
    s.add_argument("--git", metavar="DIR", help="read commits from another clone")
    s.add_argument("--commits", metavar="HASH[,HASH]", help="only these, even if already recorded")
    cmd("fmt", cmd_fmt, "rewrite the files in canonical form, for example after a merge", True)
    cmd("init", None, "create empty tracker files in a new project")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    out = Out(a.all)
    try:
        if a.cmd == "init":
            cmd_init(a, out)
            code = 0
        elif a.writes:
            where = find_dir(a.dir)
            with locked(where):
                code = a.fn(Store(where), a, out)
        else:
            code = a.fn(Store(find_dir(a.dir)), a, out)
    except TrackerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (KeyError, TypeError, AttributeError) as e:
        # Files changed by hand can lack anything. If they are sound, this is a bug: show it.
        where = find_dir(a.dir)
        if a.cmd == "validate" or not validate(Store(where))[0]:
            raise
        print(f"error: a record is malformed ({type(e).__name__}: {e}); run `validate`", file=sys.stderr)
        return 2
    out.flush()
    return code or 0
