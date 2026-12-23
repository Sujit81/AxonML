"""Validation. Errors make `validate` fail and stop a write; warnings do neither."""

from __future__ import annotations

import datetime as dt
import re

from .schema import MENTION_RE, RELATIONS, TYPES, sort_key, type_of
from .store import Store

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
LOC_RE = re.compile(r"(?P<path>[^\s:#]+)(?::(?P<line>\d+))?(?:#(?P<sym>\S+))?")
FILE_RE = re.compile(r"[A-Z] (?:\+\d+ -\d+|bin) .+")
FINAL_NEEDS_PROOF = {"T": "done", "REQ": "met", "MS": "done"}


def _date(v) -> bool:
    try:
        dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
        return True
    except (ValueError, AttributeError):
        return False


def _strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)


def _field(f, v) -> str | None:
    """What is wrong with one value, or None."""
    if f.kind in ("str", "date", "area", "enum"):
        if not isinstance(v, str) or not v.strip():
            return "must be a non-empty string"
        if f.kind == "enum" and v not in f.values:
            return f"{v!r} is not one of {', '.join(f.values)}"
        if f.kind == "date" and not _date(v):
            return f"{v!r} is not an ISO date"
        if f.max and len(v) > f.max:
            return f"{len(v)} characters, the limit is {f.max}"
        return None
    if f.kind == "int":
        return None if isinstance(v, int) and not isinstance(v, bool) else "must be a whole number"
    if not isinstance(v, list) or not v:
        return "must be a non-empty list"
    if f.kind == "rows":
        if not all(isinstance(x, dict) for x in v):
            return "must be a list of objects"
        return None if len({tuple(x) for x in v}) == 1 else "every row needs the same keys in the same order"
    if not all(isinstance(x, str) and x.strip() for x in v):
        return "must be a list of non-empty strings"
    if f.max and max(map(len, v)) > f.max:
        return f"an element has {max(map(len, v))} characters, the limit is {f.max}"
    return None


def _cycle(store: Store, relations: set[str]) -> list[str] | None:
    """One cycle through these relations, or None."""
    state: dict[str, int] = {}
    for start in store.items:
        if start in state:
            continue
        path, stack = [start], [iter([t for r, t in store.links(start) if r in relations])]
        state[start] = 1
        while stack:
            nxt = next(stack[-1], None)
            if nxt is None:
                state[path.pop()] = 2
                stack.pop()
            elif state.get(nxt) == 1:
                return path[path.index(nxt):] + [nxt]
            elif nxt in store.items and nxt not in state:
                state[nxt] = 1
                path.append(nxt)
                stack.append(iter([t for r, t in store.links(nxt) if r in relations]))
    return None


def validate(store: Store, files: bool = True) -> tuple[list[str], list[str]]:
    """Returns (errors, warnings). files=False skips the checks that read the working tree."""
    err: list[str] = []
    warn: list[str] = []
    cache: dict[str, list[str] | None] = {}

    def source(path: str) -> list[str] | None:
        if path not in cache:
            p = store.root / path
            if p.is_file():
                cache[path] = p.read_text(encoding="utf-8", errors="replace").splitlines()
            else:
                cache[path] = [] if p.is_dir() else None
        return cache[path]

    def location(rid: str, loc: str, strict: bool):
        m = LOC_RE.fullmatch(loc)
        lines = source(m["path"]) if m else None
        if lines is None:
            (err if strict else warn).append(f"{rid}: no such file: {loc}")
            return
        n = int(m["line"] or 0)
        if n > len(lines):
            warn.append(f"{rid}: {loc}: the file has {len(lines)} lines")
        elif m["sym"]:
            word = re.split(r"::|\.", m["sym"])[-1]
            near = lines[max(0, n - 40): n + 40] if n else lines
            if not any(word in x for x in near):
                warn.append(f"{rid}: {loc}: {word!r} is not near that line any more")

    for rid, rec in store.items.items():
        kind = type_of(rid)
        if not kind:
            err.append(f"{rid}: malformed ID")
            continue
        t = TYPES[kind]
        if store.home.get(rid, t.file) != t.file:
            err.append(f"{rid}: belongs in {t.file}, found in {store.home[rid]}")
        for k, v in rec.items():
            if k == "links":
                continue
            if k not in t.fields:
                err.append(f"{rid}: unknown field {k!r}")
            elif bad := _field(t.fields[k], v):
                err.append(f"{rid}.{k}: {bad}")
        err += [f"{rid}: {k} is required" for k, f in t.fields.items() if f.req and k not in rec]

        for text in _strings({k: v for k, v in rec.items() if k != "links"}):
            if EMAIL_RE.search(text):
                err.append(f"{rid}: contains an email address")
            if kind != "C":
                for m in MENTION_RE.findall(text):
                    if m not in store.items:
                        err.append(f"{rid}: mentions {m}, which does not exist")

        links = rec.get("links", {})
        if not isinstance(links, dict) or not all(
            isinstance(v, list) and all(isinstance(x, str) for x in v) for v in links.values()
        ):
            err.append(f"{rid}: links must map a relation to a list of IDs")
            continue
        for rel, targets in links.items():
            if rel not in RELATIONS:
                err.append(f"{rid}: unknown relation {rel!r}")
                continue
            r = RELATIONS[rel]
            if kind not in r.src:
                err.append(f"{rid}: {rel} cannot start at a {kind}")
            for x in targets:
                if x not in store.items:
                    err.append(f"{rid}: {rel} -> {x}, which does not exist")
                elif type_of(x) not in r.dst:
                    err.append(f"{rid}: {rel} cannot point to a {type_of(x)} ({x})")
                elif x == rid:
                    err.append(f"{rid}: {rel} points to itself")
                elif rel == "related" and sort_key(x) < sort_key(rid):
                    err.append(f"{rid}: related -> {x} must be stored on {x}")
        area = rec.get("area")
        if isinstance(area, str) and type_of(area) != "AREA":
            err.append(f"{rid}: area must be an AREA id")
        elif isinstance(area, str) and area not in store.items:
            err.append(f"{rid}: area {area} does not exist")

        # ---- status rules ----
        status, proof = rec.get("status"), rec.get("proof") or links.get("evidence")
        if FINAL_NEEDS_PROOF.get(kind) == status and status and not (proof or kind == "MS"):
            err.append(f"{rid}: {status} needs proof or an evidence link")
        if kind == "MS" and status == "done":
            left = [s for r, s in store.reverse(rid) if r == "contains" and store.open(s)]
            if left:
                err.append(f"{rid}: done, but {', '.join(left)} is not")
        if kind in ("T", "MS") and status in ("done", "doing"):
            left = store.blockers(rid)
            if left:
                err.append(f"{rid}: {status}, but it still waits for {', '.join(left)}")
        if kind == "DEF" and status == "fixed" and not links.get("fixed_in"):
            err.append(f"{rid}: fixed needs a fixed_in link to the commit")
        if kind == "DEF" and (status == "duplicate") != bool(links.get("duplicate_of")):
            err.append(f"{rid}: status duplicate and a duplicate_of link go together")
        if kind == "DEC":
            need = ("question", "options") if status == "pending" else ("decision",)
            err += [f"{rid}: {status} needs {k}" for k in need if not rec.get(k)]
            if (rec.get("asked") == "waiting") != (status == "pending"):
                err.append(f"{rid}: asked=waiting and status=pending go together")
            replaced = any(r == "superseded_by" for r, _ in store.reverse(rid))
            if (status == "superseded") != replaced:
                err.append(f"{rid}: superseded and a supersedes link from the newer decision go together")
        if kind == "CMD" and status in ("verified", "failing") and not rec.get("checked"):
            err.append(f"{rid}: {status} needs a checked date")
        if kind == "T" and rec.get("stage") and status in ("done", "dropped"):
            err.append(f"{rid}: {status}, so clear the stage (stage=)")
        if files and kind == "RES" and rec.get("doc") and source(str(rec["doc"])) is None:
            err.append(f"{rid}: no such document: {rec['doc']}")
        if kind == "REV" and status == "changes" and not rec.get("findings"):
            err.append(f"{rid}: changes needs findings")
        if kind == "C":
            err += [f"{rid}: bad file entry {x!r}" for x in rec.get("files", []) if not FILE_RE.fullmatch(x)]

        if files and kind == "DEF" and isinstance(rec.get("loc"), list):
            for loc in rec["loc"]:
                location(rid, str(loc), status in ("open", "doing"))
        if files and kind == "AREA" and isinstance(rec.get("paths"), list):
            err.extend(f"{rid}: no such path: {p}" for p in rec["paths"] if source(p) is None)
            for e in rec.get("entry", []):
                location(rid, str(e).split(" ", 1)[0], True)

    for name in [n for n, r in RELATIONS.items() if r.acyclic]:
        group = {"depends_on", "blocked_by"} if name in ("depends_on", "blocked_by") else {name}
        if name != "blocked_by" and (loop := _cycle(store, group)):
            err.append(f"cycle: {' -> '.join(loop)}")
    for name, text in store.raw.items():
        if not err and text != store.text(name):
            warn.append(f"{name}.json is not in canonical form; run `fmt`")
    return err, warn
