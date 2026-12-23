"""Tests of the tracker tool. Run: python3 -m unittest discover -s scripts/tracker/tests"""

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tracker import check, cli  # noqa: E402
from tracker.schema import INVERSE, RELATIONS, TYPES, type_of  # noqa: E402
from tracker.store import Store  # noqa: E402

FORMAT_MD = Path(__file__).resolve().parents[3] / "docs" / "trackers" / "FORMAT.md"

DEF = {"title": "a defect", "status": "open", "severity": "high", "kind": "bug", "area": "AREA-core",
       "loc": ["src/a.rs:2#beta"], "evidence": "read", "proof": "p", "impact": "i", "fix": "f"}
TASK = {"title": "a task", "status": "proposed", "aspect": "testing", "priority": "p1", "accept": ["works"]}


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dir = self.root / "docs" / "trackers"
        (self.root / "src").mkdir()
        (self.root / "src" / "a.rs").write_text("alpha\nbeta\ngamma\n")
        self.ok("init")
        self.ok("add", "area", "title=Core", "paths=src/", "purpose=everything", "--id", "AREA-core")

    def run_cli(self, *args, stdin=""):
        out, err, old = io.StringIO(), io.StringIO(), sys.stdin
        sys.stdin = io.StringIO(stdin)
        try:
            with redirect_stdout(out), redirect_stderr(err):
                code = cli.main(["--dir", str(self.dir), *args])
        finally:
            sys.stdin = old
        return code, out.getvalue(), err.getvalue()

    def ok(self, *args, stdin=""):
        code, out, err = self.run_cli(*args, stdin=stdin)
        self.assertEqual(code, 0, out + err)
        return out

    def refused(self, *args, stdin="", says=""):
        before = {p.name: p.read_bytes() for p in self.dir.iterdir()}
        code, out, err = self.run_cli(*args, stdin=stdin)
        self.assertEqual(code, 2, out + err)
        self.assertIn(says, err)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.dir.iterdir()}, "a refused write changed a file")

    def add(self, kind, record, **changes):
        self.ok("add", kind, "--stdin", stdin=json.dumps({**record, **changes}))

    def poke(self, name, change):
        """Edit a file behind the tool's back."""
        path = self.dir / f"{name}.json"
        doc = json.loads(path.read_text())
        change(doc["items"])
        path.write_text(json.dumps(doc))

    def invalid(self, says):
        code, out, _ = self.run_cli("validate")
        self.assertEqual(code, 1, out)
        self.assertIn(says, out)


class Writing(Case):
    def test_ids_count_up_and_input_is_forgiving(self):
        self.add("def", DEF)
        self.add("defect", DEF, title="second")
        self.assertIn("DEF-002 second", self.ok("show", "def2"))
        self.assertIn("a defect", self.ok("show", "DEF-1"))

    def test_new_records_get_a_status_and_a_date(self):
        self.add("def", {k: v for k, v in DEF.items() if k != "status"})
        rec = Store(self.dir).items["DEF-001"]
        self.assertEqual(rec["status"], "open")
        self.assertRegex(rec["found"], r"^\d{4}-\d\d-\d\d$")

    def test_batch_may_refer_to_itself(self):
        batch = [{**TASK, "id": "T-001", "links": {"depends_on": ["T-002"]}}, {**TASK, "id": "T-002"}]
        self.ok("add", "t", "--stdin", stdin=json.dumps(batch))
        self.assertIn("required_by", self.ok("show", "T-002"))

    def test_list_operators_and_deletion(self):
        self.add("t", TASK, note="x")
        self.ok("set", "T-001", "accept+=second, with comma", "note=")
        self.assertEqual(Store(self.dir).items["T-001"]["accept"], ["works", "second, with comma"])
        self.assertNotIn("note", Store(self.dir).items["T-001"])
        self.ok("set", "T-001", "accept-=works", 'accept+=["a","b"]')
        self.assertEqual(Store(self.dir).items["T-001"]["accept"], ["second, with comma", "a", "b"])

    def test_bad_values_are_refused_and_nothing_is_written(self):
        self.add("def", DEF)
        self.refused("set", "DEF-001", "severity=huge", says="not one of")
        self.refused("set", "DEF-001", "colour=red", says="no field")
        self.refused("set", "DEF-001", "title=" + "x" * 200, says="limit")
        self.refused("set", "DEF-001", "note=write to someone@example.com", says="email")
        self.refused("set", "DEF-001", "note=see DEF-099", says="does not exist")
        self.refused("set", "DEF-001", "fix=", says="required")
        self.refused("set", "DEF-404", "fix=x", says="no such record")

    def test_done_needs_proof_and_sets_the_date(self):
        self.add("t", TASK)
        self.refused("set", "T-001", "status=done", says="needs proof")
        self.ok("set", "T-001", "status=done", "proof=tests pass")
        self.assertIn("closed", Store(self.dir).items["T-001"])
        self.ok("set", "T-001", "status=doing")
        self.assertNotIn("closed", Store(self.dir).items["T-001"])

    def test_old_errors_do_not_block_other_writes(self):
        self.add("def", DEF)
        self.poke("DEFECTS", lambda i: i["DEF-001"].pop("fix"))
        self.add("t", TASK)
        self.invalid("fix is required")

    def test_writes_are_canonical_and_leave_no_temporary_files(self):
        self.add("def", DEF)
        text = (self.dir / "DEFECTS.json").read_text()
        self.assertEqual(text, Store(self.dir).text("DEFECTS"))
        self.ok("set", "DEF-001", "severity=low")
        changed = set((self.dir / "DEFECTS.json").read_text().splitlines()) - set(text.splitlines())
        self.assertEqual(changed, {' "severity": "low",'})
        self.assertFalse([p for p in self.dir.iterdir() if p.suffix != ".json"])

    def test_concurrent_adds_are_not_lost(self):
        entry = Path(cli.__file__).resolve().parents[1] / "trk.py"
        jobs = [subprocess.Popen([sys.executable, str(entry), "--dir", str(self.dir), "add", "st", "kind=fix",
                                  f"text=entry {n}"], stdout=subprocess.DEVNULL) for n in range(8)]
        self.assertEqual([j.wait() for j in jobs], [0] * 8)
        self.assertEqual(len(list(Store(self.dir).of("ST"))), 8)


class Links(Case):
    def setUp(self):
        super().setUp()
        for n in (1, 2, 3):
            self.add("def", DEF, title=f"defect {n}")
        self.add("t", TASK)

    def test_inverse_name_is_stored_on_the_canonical_side(self):
        self.ok("link", "DEF-001", "fixed_by", "T-001")
        s = Store(self.dir)
        self.assertEqual(s.items["T-001"]["links"], {"fixes": ["DEF-001"]})
        self.assertNotIn("links", s.items["DEF-001"])
        self.assertIn(("fixed_by", "T-001"), s.reverse("DEF-001"))

    def test_related_is_stored_once_for_several_records(self):
        self.ok("link", "DEF-003", "related", "DEF-001", "DEF-002")
        self.ok("link", "DEF-001", "related", "DEF-003")
        s = Store(self.dir)
        self.assertEqual(s.items["DEF-001"]["links"], {"related": ["DEF-003"]})
        out = self.ok("refs", "DEF-003")
        self.assertIn("DEF-001", out)
        self.assertIn("DEF-002", out)

    def test_removal(self):
        self.ok("link", "T-001", "fixes", "DEF-001")
        self.ok("link", "DEF-001", "fixed_by", "T-001", "--remove")
        self.assertNotIn("links", Store(self.dir).items["T-001"])
        self.refused("link", "T-001", "fixes", "DEF-001", "--remove", says="no such link")

    def test_wrong_ends_and_circles_are_refused(self):
        self.refused("link", "DEF-001", "fixes", "T-001", says="goes from")
        self.refused("link", "DEF-001", "likes", "T-001", says="unknown relation")
        self.add("t", TASK)
        self.ok("link", "T-001", "depends_on", "T-002")
        self.refused("link", "T-002", "depends_on", "T-001", says="cycle")

    def test_referenced_records_cannot_be_removed(self):
        self.ok("link", "T-001", "fixes", "DEF-001")
        self.refused("rm", "DEF-001", says="T-001")
        self.ok("rm", "DEF-002")

    def test_status_rules(self):
        self.refused("set", "DEF-001", "status=duplicate", says="duplicate_of")
        self.ok("set", "DEF-002", "status=duplicate", "--link", "duplicate_of:DEF-001")
        self.refused("set", "DEF-001", "status=fixed", says="fixed_in")

    def test_every_relation_has_one_inverse_and_known_types(self):
        self.assertEqual(len(INVERSE), len(RELATIONS))
        self.assertFalse((set(INVERSE) & set(RELATIONS)) - {"related"})
        for r in RELATIONS.values():
            self.assertLessEqual({*r.src, *r.dst}, set(TYPES))


class Validation(Case):
    def test_finds_problems_made_by_hand(self):
        self.add("def", DEF)
        good = (self.dir / "DEFECTS.json").read_text()
        for change, says in [
            (lambda i: i["DEF-001"].update(links={"related": ["DEF-009"]}), "does not exist"),
            (lambda i: i["DEF-001"].update(links={"related": ["DEF-001"]}), "itself"),
            (lambda i: i["DEF-001"].update(links={"likes": ["DEF-001"]}), "unknown relation"),
            (lambda i: i["DEF-001"].update(links=["DEF-001"]), "links must map"),
            (lambda i: i["DEF-001"].update(loc=["src/none.rs:1"]), "no such file"),
            (lambda i: i["DEF-001"].update(loc="src/a.rs"), "list"),
            (lambda i: i["DEF-001"].update(area="AREA-nowhere"), "does not exist"),
            (lambda i: i["DEF-001"].update(area=["AREA-core"]), "non-empty string"),
            (lambda i: i["DEF-001"].update(loc=[1], links={"related": [1]}), "list of non-empty strings"),
            (lambda i: i["DEF-001"].update(found="yesterday"), "ISO date"),
            (lambda i: i.update({"DEF-1": i["DEF-001"]}), "malformed"),
            (lambda i: i.update({"T-001": TASK}), "belongs in PLAN"),
        ]:
            self.poke("DEFECTS", change)
            self.invalid(says)
            (self.dir / "DEFECTS.json").write_text(good)
        self.ok("validate")

    def test_reading_a_broken_record_points_to_validate(self):
        self.add("def", DEF)
        self.poke("DEFECTS", lambda i: i["DEF-001"].pop("severity"))
        code, _, err = self.run_cli("brief")
        self.assertEqual(code, 2)
        self.assertIn("run `validate`", err)

    def test_repeated_key_is_an_error(self):
        path = self.dir / "PLAN.json"
        path.write_text('{"format": "tracker/1", "items": {"T-001": {}, "T-001": {}}}')
        self.assertEqual(self.run_cli("validate")[0], 2)

    def test_moved_symbol_is_a_warning(self):
        self.add("def", DEF)
        (self.root / "src" / "a.rs").write_text("alpha\n" * 5)
        self.assertIn("'beta' is not near", self.ok("validate"))

    def test_milestone_and_pending_decision_rules(self):
        self.ok("add", "ms", "title=m", "status=doing", "goal=g", "accept=a")
        self.add("t", TASK, links={"part_of": ["MS-001"]})
        self.refused("set", "MS-001", "status=done", says="T-001 is not")
        self.refused("add", "dec", "title=q", "status=pending", "by=user", "asked=waiting", "context=c",
                     says="needs question")


class Reading(Case):
    def setUp(self):
        super().setUp()
        self.add("def", DEF, title="dropout mask differs", severity="low")
        self.add("def", DEF, title="wrong loss", severity="critical")
        self.ok("add", "dec", "--stdin", stdin=json.dumps(
            {"title": "may we?", "status": "pending", "by": "user", "asked": "waiting", "context": "c",
             "question": "q", "options": ["yes", "no"]}))
        self.ok("add", "ms", "title=m", "status=proposed", "goal=g", "accept=a", "--link", "blocked_by:DEC-001")
        self.add("t", TASK, title="free task")
        self.add("t", TASK, title="held by its milestone", links={"part_of": ["MS-001"], "fixes": ["DEF-002"]})
        self.add("t", TASK, title="held by a task", links={"depends_on": ["T-001"]})

    def test_next_respects_dependencies_and_milestones(self):
        out = self.ok("next").split("holding others up")
        self.assertIn("T-001", out[0])
        self.assertNotIn("T-002", out[0])
        self.assertNotIn("T-003", out[0])
        self.assertIn("DEC-001 holds 1", out[1])
        self.ok("set", "T-001", "status=done", "proof=x")
        self.ok("set", "DEC-001", "status=accepted", "asked=before", "decision=yes")
        out = self.ok("next")
        self.assertIn("T-002", out)
        self.assertIn("T-003", out)
        self.assertNotIn("T-001", out)

    def test_ls_filters_sorts_and_hides_finished(self):
        self.assertTrue(self.ok("ls", "def").startswith("DEF-002"))
        self.assertNotIn("DEF-001", self.ok("ls", "def", "--severity", "critical,high"))
        self.assertIn("DEF-001", self.ok("ls", "def", "--file", "a.rs", "--area", "core"))
        self.assertEqual(self.ok("ls", "def", "--file", "b.rs").strip(), "none")
        self.ok("set", "DEF-001", "status=invalid")
        self.assertIn("1 finished ones hidden", self.ok("ls", "def"))
        self.assertIn("DEF-001", self.ok("ls", "def", "--all"))
        self.assertIn("DEF-001 | invalid", self.ok("ls", "def", "--where", "status=invalid", "-f", "status"))
        self.refused("ls", "def", "--aspect", "x", says="no field")
        self.refused("ls", "def", "--severity", "hihg", says="one of")

    def test_limits_say_what_was_left_out(self):
        self.assertIn("+1 more", self.ok("ls", "def", "-n", "1"))
        batch = [{**DEF, "title": f"t{n} " + "x" * 90, "proof": "y" * 390} for n in range(60)]
        self.ok("add", "def", "--stdin", stdin=json.dumps(batch))
        ids = [f"DEF-{n:03d}" for n in range(3, 60)]
        out = self.ok("show", *ids)
        self.assertLess(len(out), cli.MAX_CHARS + 100)
        self.assertIn("characters cut", out)
        self.assertGreater(len(self.ok("show", *ids, "--all")), 20000)

    def test_file_finds_the_area_with_the_longest_path(self):
        (self.root / "src" / "deep").mkdir()
        self.ok("add", "area", "title=Deep", "paths=src/deep/", "purpose=x", "--id", "AREA-deep")
        self.assertIn("area AREA-deep", self.ok("file", "src/deep"))
        self.assertIn("area AREA-core", self.ok("file", "src/a.rs"))
        self.assertIn("DEF-002", self.ok("file", "a.rs"))
        self.assertIn("nothing recorded", self.ok("file", "other/x"))

    def test_find_searches_titles_and_text(self):
        self.assertTrue(self.ok("find", "MASK", "dropout").startswith("DEF-001"))
        self.ok("add", "dec", "title=z", "status=accepted", "by=agent", "asked=no", "context=needle", "decision=d")
        self.assertIn("context: needle", self.ok("find", "needle"))
        self.assertEqual(self.ok("find", "needle", "--in", "def").strip(), "none")

    def test_show_resolves_links_both_ways_and_by_depth(self):
        self.assertIn("fixed_by:\n  T-002", self.ok("show", "DEF-002"))
        self.assertIn("fixed_by: T-002", self.ok("show", "DEF-002", "-d", "0"))
        self.assertIn("may we?", self.ok("show", "DEF-002", "-d", "3"))
        self.assertEqual(self.ok("show", "DEF-002", "-f", "fix").strip(), "DEF-002.fix: f")
        self.assertEqual(json.loads(self.ok("show", "DEF-002", "--json"))["DEF-002"]["title"], "wrong loss")

    def test_every_read_command_works_on_data_and_on_an_empty_project(self):
        commands = ["brief", "next", "plan", "schema", "validate", "cost", "ls t", "file src/a.rs", "find a"]
        commands += [f"schema {k}" for k in TYPES]
        for c in commands:
            self.ok(*c.split())
        self.dir = self.root / "empty"
        self.ok("init")
        for c in commands:
            self.ok(*c.split())


@unittest.skipUnless(FORMAT_MD.exists(), "FORMAT.md is not here")
class Workflow(Case):
    RES = {"title": "why", "status": "ready", "date": "2026-01-02", "question": "q",
           "findings": ["f"], "recommend": "r", "doc": "src/a.rs"}
    REV = {"title": "round one", "status": "changes", "date": "2026-01-02", "round": 1,
           "findings": ["src/a.rs:2 wrong"], "checked": "ran the tests"}

    def test_brief_shows_the_stage_of_work_in_progress(self):
        self.add("t", TASK, status="doing")
        self.assertNotIn("in progress", self.ok("brief"))
        self.ok("set", "T-001", "stage=review")
        self.assertIn("T-001 stage review", self.ok("brief"))

    def test_a_finished_task_must_not_keep_its_stage(self):
        self.add("t", TASK, status="doing", stage="code")
        self.refused("set", "T-001", "status=done", "proof=p", says="clear the stage")
        self.ok("set", "T-001", "status=done", "proof=p", "stage=")

    def test_research_and_reviews_link_to_the_work(self):
        self.add("t", TASK)
        self.add("res", self.RES, links={"studies": ["T-001"]})
        self.add("rev", self.REV, links={"reviews": ["T-001"]})
        shown = self.ok("show", "T-001")
        self.assertIn("RES-001", shown)
        self.assertIn("REV-001", shown)

    def test_research_needs_its_document(self):
        self.refused("add", "res", "--stdin", stdin=json.dumps({**self.RES, "doc": "docs/none.md"}),
                     says="no such document")

    def test_asking_for_changes_needs_findings(self):
        self.refused("add", "rev", "--stdin",
                     stdin=json.dumps({k: v for k, v in self.REV.items() if k != "findings"}),
                     says="needs findings")


class Format(unittest.TestCase):
    """FORMAT.md is written by hand, so check that it still agrees with the schema."""

    def setUp(self):
        self.text = FORMAT_MD.read_text(encoding="utf-8")

    def test_it_names_every_type_field_value_and_relation(self):
        for kind, t in TYPES.items():
            for name in (kind, *t.fields, *(v for f in t.fields.values() for v in f.values)):
                self.assertTrue(f"`{name}`" in self.text, f"{kind}: {name}")
        for name, r in RELATIONS.items():
            self.assertTrue(f"| `{name}` | `{r.inverse}` |" in self.text, name)

    def test_its_examples_follow_the_schema(self):
        examples = [e for e in re.findall(r"```json\n(.*?)```", self.text, re.S) if not e.startswith("{")]
        self.assertGreaterEqual(len(examples), 4)
        for e in examples:
            for rid, rec in json.loads("{" + e + "}").items():
                fields = TYPES[type_of(rid)].fields
                for k, v in rec.items():
                    if k != "links":
                        self.assertIsNone(check._field(fields[k], v), f"{rid}.{k}")
                self.assertFalse([k for k, f in fields.items() if f.req and k not in rec], rid)
                self.assertLessEqual(set(rec.get("links", {})), set(RELATIONS))


class Ledger(Case):
    def git(self, *args, cwd=None):
        env = {**os.environ, "GIT_AUTHOR_NAME": "Ann", "GIT_COMMITTER_NAME": "Ann",
               "GIT_AUTHOR_EMAIL": "ann@example.com", "GIT_COMMITTER_EMAIL": "ann@example.com",
               "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        return subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=cwd or self.root, env=env,
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-m", message)
        return f"C-{self.git('rev-parse', 'HEAD')[:7]}"

    def setUp(self):
        super().setUp()
        self.git("init", "-q")
        self.first = self.commit("first\n\nmail bob@example.com\n\nCo-Authored-By: Bob <bob@example.com>")

    def test_sync_records_files_without_addresses(self):
        self.ok("ledger", "sync")
        r = Store(self.dir).items[self.first]
        self.assertIn("A +3 -0 src/a.rs", r["files"])
        self.assertEqual((r["author"], r["coauthors"], r["body"]), ("Ann", ["Bob"], "mail [email removed]"))
        self.assertNotIn("@", (self.dir / "LEDGER.json").read_text())
        self.ok("validate")

    def test_rename_delete_and_binary(self):
        (self.root / "gone.txt").write_text("x\n")
        (self.root / "b.bin").write_bytes(b"\0\1\2")
        two = self.commit("two")
        (self.root / "gone.txt").unlink()
        (self.root / "src" / "a.rs").rename(self.root / "src" / "new name.rs")
        three = self.commit("three")
        self.ok("ledger", "sync")
        items = Store(self.dir).items
        self.assertIn("A bin b.bin", items[two]["files"])
        self.assertIn("R +0 -0 src/a.rs -> src/new name.rs", items[three]["files"])
        self.assertIn("D +0 -1 gone.txt", items[three]["files"])

    def test_the_commit_with_the_ledger_is_added_by_the_next_sync(self):
        self.ok("ledger", "sync")
        second = self.commit("ledger")
        self.assertIn("1 missing", self.ok("ledger", "status"))
        self.assertIn("1 commit(s) not in the ledger", self.ok("validate"))
        self.ok("set", self.first, "note=kept")
        self.ok("ledger", "sync")
        self.assertIn("recorded 0", self.ok("ledger", "sync"))
        items = Store(self.dir).items
        self.assertEqual([i for i in items if type_of(i) == "C"], [self.first, second])
        self.assertEqual(items[self.first]["note"], "kept")
        self.assertIn(second[2:], self.ok("file", "docs/trackers/LEDGER.json"))

    def test_facts_of_a_commit_cannot_be_edited(self):
        self.ok("ledger", "sync")
        self.refused("set", self.first, "subject=other", says="only note")
        self.refused("add", "c", "subject=x", says="ledger sync")

    def test_shallow_boundary_and_filling_it_from_a_full_clone(self):
        (self.root / "src" / "a.rs").write_text("alpha\n")
        last = self.commit("last")
        clone = self.root.parent / (self.root.name + "-clone")
        self.addCleanup(lambda: __import__("shutil").rmtree(clone, ignore_errors=True))
        self.git("clone", "-q", "--depth", "1", f"file://{self.root}", str(clone))
        full, self.dir = self.root, clone / "docs" / "trackers"
        self.ok("ledger", "sync")
        self.assertIn("files_omitted", Store(self.dir).items[last])
        self.ok("ledger", "sync", "--git", str(full), "--commits", last[2:])
        self.assertEqual(Store(self.dir).items[last]["files"][-1], "M +0 -2 src/a.rs")


if __name__ == "__main__":
    unittest.main()
