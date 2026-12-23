"""Loading, saving and linking of tracker files."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path

from . import FORMAT
from .schema import FILES, INVERSE, RELATIONS, TYPES, sort_key, type_of

LONG = 110  # a list whose one-line form is longer goes one element per line


class TrackerError(Exception):
    """A problem to show the user without a traceback."""


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise TrackerError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _dump(v) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(", ", ": "))


def render(name: str, about: str, items: dict[str, dict]) -> str:
    """The one canonical text form: a field per line, so a changed field is a one-line diff."""
    out = ["{", f'"format": {_dump(FORMAT)},', f'"file": {_dump(name)},', f'"about": {_dump(about)},']
    blocks = []
    for rid, rec in items.items():
        lines = []
        for k, v in rec.items():
            text = _dump(v)
            if isinstance(v, list) and len(text) > LONG:
                text = "[\n" + ",\n".join("  " + _dump(x) for x in v) + "\n ]"
            lines.append(f" {_dump(k)}: {text}")
        blocks.append(f"{_dump(rid)}: {{\n" + ",\n".join(lines) + "\n}")
    out.append('"items": {' + ("\n" + ",\n".join(blocks) + "\n" if blocks else "") + "}")
    return "\n".join(out) + "\n}\n"


def order_fields(rid: str, rec: dict) -> dict:
    """Schema order, then unknown fields (the validator reports them), then links."""
    fields = TYPES[type_of(rid)].fields if type_of(rid) else {}
    out = {k: rec[k] for k in fields if k in rec}
    out |= {k: v for k, v in rec.items() if k not in out and k != "links"}
    links = {r: sorted(set(v), key=sort_key) for r, v in rec.get("links", {}).items() if v}
    if links:
        known = [r for r in RELATIONS if r in links]
        out["links"] = {r: links[r] for r in known + sorted(set(links) - set(known))}
    return out


def find_dir(explicit: str | None = None) -> Path:
    """--dir, then $TRACKER_DIR, then docs/trackers in this directory or a parent,
    then next to the checkout that holds this script."""
    for given in (explicit, os.environ.get("TRACKER_DIR")):
        if given:
            return Path(given)
    here = Path.cwd().resolve()
    own = Path(__file__).resolve().parents[2]
    for base in (here, *here.parents, own):
        if (base / "docs" / "trackers").is_dir():
            return base / "docs" / "trackers"
    raise TrackerError("no docs/trackers directory found; use --dir, or `init` to create one")


class Store:
    """All records of one project, in memory."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.items: dict[str, dict] = {}
        self.about: dict[str, str] = {}
        self.home: dict[str, str] = {}  # record -> file it was found in
        self.raw: dict[str, str] = {}
        for name in FILES:
            path = self.dir / f"{name}.json"
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            try:
                doc = json.loads(text, object_pairs_hook=_no_duplicates)
            except (ValueError, TrackerError) as e:
                raise TrackerError(f"{path.name}: {e}") from None
            if not isinstance(doc, dict) or not isinstance(doc.get("items"), dict):
                raise TrackerError(f"{path.name}: expected an object with \"items\"")
            if doc.get("format") != FORMAT:
                raise TrackerError(f"{path.name}: format {doc.get('format')!r}, this tool reads {FORMAT!r}")
            self.raw[name] = text
            self.about[name] = doc.get("about", FILES[name])
            for rid, rec in doc["items"].items():
                if rid in self.items:
                    raise TrackerError(f"{rid} is in both {self.home[rid]} and {name}")
                if not isinstance(rec, dict):
                    raise TrackerError(f"{name} {rid}: expected an object")
                self.items[rid] = rec
                self.home[rid] = name
        self._reverse = None

    @property
    def root(self) -> Path:
        """The project root: the directory that holds docs/."""
        d = self.dir.resolve()
        return d.parents[1] if d.parent.name == "docs" else d.parent

    # ---- reading ----

    def of(self, kind: str):
        return ((i, r) for i, r in self.items.items() if type_of(i) == kind)

    def file_of(self, rid: str) -> str:
        """Where a record belongs; a malformed ID stays where it was found."""
        k = type_of(rid)
        return TYPES[k].file if k else self.home.get(rid, "")

    def links(self, rid: str) -> list[tuple[str, str]]:
        """Stored links as (relation, target), plus the area field as a relation."""
        rec = self.items[rid]
        links = rec.get("links")
        if not isinstance(links, dict):  # made by hand; the validator reports it
            links = {}
        out = [(r, t) for r, ts in links.items() if isinstance(ts, list) for t in ts if isinstance(t, str)]
        if isinstance(rec.get("area"), str):
            out.append(("area", rec["area"]))
        return out

    def reverse(self, rid: str) -> list[tuple[str, str]]:
        """Computed links as (inverse relation, source). Nothing of this is stored."""
        if self._reverse is None:
            self._reverse = {}
            for src in self.items:
                for rel, dst in self.links(src):
                    name = "area_of" if rel == "area" else RELATIONS[rel].inverse if rel in RELATIONS else rel
                    self._reverse.setdefault(dst, []).append((name, src))
        return self._reverse.get(rid, [])

    def open(self, rid: str) -> bool:
        t = type_of(rid)
        return bool(t) and self.items.get(rid, {}).get("status") not in TYPES[t].closed

    def blockers(self, rid: str) -> list[str]:
        """Unfinished records that stop this one. A task also waits for what its milestone waits for."""
        links = self.links(rid)
        out = [t for r, t in links if r in ("depends_on", "blocked_by") and self.open(t)]
        for r, m in links:
            if r == "part_of" and m in self.items:
                out += [t for t in self.blockers(m) if t not in out]
        return out

    # ---- writing ----

    def link(self, src: str, rel: str, dst: str, remove: bool = False) -> tuple[str, str, str]:
        """Store (or drop) a link in its one canonical place; accepts inverse names."""
        if rel in INVERSE and rel not in RELATIONS:
            src, rel, dst = dst, INVERSE[rel], src
        if rel not in RELATIONS:
            raise TrackerError(f"unknown relation {rel!r}; one of: {', '.join([*RELATIONS, *INVERSE])}")
        for rid in (src, dst):
            if rid not in self.items:
                raise TrackerError(f"{rid} does not exist")
        r = RELATIONS[rel]
        if type_of(src) not in r.src or type_of(dst) not in r.dst:
            raise TrackerError(f"{rel} goes from {'/'.join(r.src)} to {'/'.join(r.dst)}, "
                               f"not from {type_of(src)} to {type_of(dst)}")
        if rel == "related" and sort_key(dst) < sort_key(src):
            src, dst = dst, src
        targets = self.items[src].setdefault("links", {}).setdefault(rel, [])
        if remove:
            if dst not in targets:
                raise TrackerError(f"no such link: {src} {rel} {dst}")
            targets.remove(dst)
        elif dst not in targets:
            targets.append(dst)
        self._reverse = None
        return src, rel, dst

    def text(self, name: str) -> str:
        """Canonical content of one file. The ledger keeps its order (oldest first)."""
        ids = [i for i in self.items if self.file_of(i) == name]
        if name != "LEDGER":
            ids.sort(key=sort_key)
        return render(name, self.about.get(name, FILES[name]),
                      {i: order_fields(i, self.items[i]) for i in ids})

    def save(self) -> list[str]:
        """Write the files whose content changed, each one atomically."""
        changed = []
        for name in FILES:
            text = self.text(name)
            if text == self.raw.get(name):
                continue
            fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=f".{name}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)
                    f.flush()
                    os.fsync(f.fileno())
                os.chmod(tmp, 0o644)
                os.replace(tmp, self.dir / f"{name}.json")
            except BaseException:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp)
                raise
            self.raw[name] = text
            changed.append(name)
        return changed


@contextlib.contextmanager
def locked(directory: Path):
    """Hold a lock on the directory, so two agents cannot lose each other's write."""
    try:
        import fcntl
    except ImportError:  # Windows: writes stay atomic, but are not serialized
        yield
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)
