"""Building LEDGER.json from git."""

from __future__ import annotations

import datetime as dt
import re
import subprocess
from pathlib import Path

from .check import EMAIL_RE
from .store import Store, TrackerError

TRAILER_RE = re.compile(
    r"(?im)^(?:co-authored-by|signed-off-by|reviewed-by|acked-by|claude-session|change-id): .*$\n?")
COAUTHOR_RE = re.compile(r"(?im)^co-authored-by: *([^<\n]+?) *(?:<[^>\n]*>)?$")
CURATED = ("note", "links")  # written by people and agents; a sync keeps them
BOUNDARY = "history of this clone starts here"


def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, encoding="utf-8",
                       errors="replace")
    if r.returncode:
        raise TrackerError(f"git {args[0]}: {r.stderr.strip()}")
    return r.stdout


def _files(repo: Path, sha: str, parents: list[str]) -> list[tuple[str, int, int, str]]:
    """(change, added, deleted, path) for one commit, against its first parent."""
    base = [parents[0], sha] if parents else ["--root", sha]
    out = git(repo, "diff-tree", "-r", "-M", "-z", "--no-commit-id", "--raw", "--numstat", *base)
    parts, change, rows, i = out.split("\0"), {}, [], 0
    while i < len(parts) and parts[i]:
        head = parts[i]
        if head.startswith(":"):
            letter = head.rsplit(" ", 1)[1][0]
            n = 2 if letter in "RC" else 1
            change[parts[i + n]] = letter
            i += n + 1
            continue
        add, dele, path = head.split("\t", 2)
        i += 1
        if not path:  # a rename: the two names follow
            old, path = parts[i], parts[i + 1]
            i += 2
            shown = f"{old} -> {path}"
        else:
            shown = path
        binary = add == "-"
        rows.append((change.get(path, "M"), -1 if binary else int(add), 0 if binary else int(dele), shown))
    return rows


def read_commit(repo: Path, sha: str, shallow: set[str]) -> dict:
    fmt = "%H%x00%P%x00%an%x00%aI%x00%s%x00%b"
    full, parents, author, date, subject, body = git(repo, "show", "-s", f"--format={fmt}", sha).split("\0")
    when = dt.datetime.fromisoformat(date.strip()).astimezone(dt.timezone.utc)
    clean = EMAIL_RE.sub("[email removed]", TRAILER_RE.sub("", body)).strip()
    rec = {"date": when.strftime("%Y-%m-%dT%H:%MZ"), "author": EMAIL_RE.sub("[email removed]", author),
           "subject": EMAIL_RE.sub("[email removed]", subject)}
    if clean:
        rec["body"] = clean
    if names := sorted(set(COAUTHOR_RE.findall(body))):
        rec["coauthors"] = names
    if full in shallow:
        return rec | {"files_omitted": BOUNDARY}
    if len(parents.split()) > 1:
        rec["parents"] = [p[:7] for p in parents.split()]
    rows = _files(repo, full, parents.split())
    rec["add"] = sum(max(a, 0) for _, a, _, _ in rows)
    rec["del"] = sum(d for _, _, d, _ in rows)
    if rows:
        rec["files"] = [f"{c} bin {p}" if a < 0 else f"{c} +{a} -{d} {p}" for c, a, d, p in rows]
    return rec


def _shallow(repo: Path) -> set[str]:
    path = Path(git(repo, "rev-parse", "--git-path", "shallow").strip())
    path = path if path.is_absolute() else repo / path
    return set(path.read_text().split()) if path.exists() else set()


def missing(store: Store, repo: Path, rev: str = "HEAD") -> list[str]:
    """Full hashes reachable from rev that the ledger lacks, oldest first."""
    have = {i[2:] for i, _ in store.of("C")}
    lengths = {len(h) for h in have}
    return [h for h in git(repo, "rev-list", "--reverse", "--topo-order", rev).split()
            if not any(h[:n] in have for n in lengths)]


def sync(store: Store, repo: Path, rev: str = "HEAD", only: list[str] | None = None) -> list[str]:
    """Add the commits the ledger lacks. With `only`, (re)read just those, for example from
    a deeper clone. Recorded commits never change, and curated fields survive."""
    shallow = _shallow(repo)
    todo = [git(repo, "rev-parse", "--verify", f"{h}^{{commit}}").strip() for h in only] if only else \
        missing(store, repo, rev)
    done = []
    for sha in todo:
        old = next((i for i, _ in store.of("C") if sha.startswith(i[2:])), None)
        rid = old or f"C-{sha[:7]}"
        if not old and rid in store.items:
            rid = f"C-{sha[:12]}"
        kept = {k: v for k, v in store.items.get(rid, {}).items() if k in CURATED}
        store.items[rid] = read_commit(repo, sha, shallow) | kept
        done.append(rid)
    if done:
        # By author date; commits of the same minute keep the order git gave them.
        ids = sorted((i for i, _ in store.of("C")), key=lambda i: store.items[i]["date"])
        store.items.update({i: store.items.pop(i) for i in ids})
        store._reverse = None
    return done
