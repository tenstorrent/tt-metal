# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Nothing lost: every function, class, constant, CLI option and test name that the integration branch this one
absorbed (the 66874 line) had in its files is still in the merged tree, or is listed in tests/superset_66874.json with
the name that now covers it and, where it is a check, the test that proves it.

The manifest is frozen data (CI has no ref to the other branch). Delete a name from the tree and this fails."""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

EXABOX = Path(__file__).resolve().parents[1]
REPO = EXABOX.parents[2]
DATA = json.loads((Path(__file__).parent / "superset_66874.json").read_text())
ROOTS = (EXABOX, REPO / "tests/ttnn/unit_tests/operations/ccl/blackhole_CI/galaxy")
OPT_RE = re.compile(r"""["'](--[a-z][a-z0-9-]+)["']""")
# Files whose options are checked in the file itself: a runner option that moved to another file is not the runner's.
OWN_PARSER_FILES = ("health_check_test_suite/diag_runner.py", "galaxy/chunk_load.py", "galaxy/chunk_sched.py")
KINDS = {"relocated", "test_renamed", "not_a_check"}


def _scan() -> tuple[set[str], set[str], set[str]]:
    names: set[str] = set()
    opts: set[str] = set()
    tests: set[str] = set()
    for root in ROOTS:
        for p in root.rglob("*"):
            if "__pycache__" in p.parts or not p.is_file() or p.suffix not in (".py", ".sh"):
                continue
            text = p.read_text(errors="ignore")
            opts |= set(OPT_RE.findall(text))
            if p.suffix != ".py":
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(n.name)
                    if n.name.startswith("test"):
                        tests.add(n.name)
                elif isinstance(n, ast.Assign):
                    names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
                elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                    names.add(n.target.id)
    return names, opts, tests


NAMES, OPTS, TESTS = _scan()


def _own_opts(path: str) -> set[str] | None:
    """The options quoted in the file itself, None when that file is gone (its options are then looked for anywhere)."""
    f = REPO / path
    return set(OPT_RE.findall(f.read_text(errors="ignore"))) if f.is_file() else None


def _missing() -> list[str]:
    out = []
    for path, v in DATA["files"].items():
        out += [f"{path}::{n}" for n in v["names"] if n not in NAMES]
        own = _own_opts(path) if path.endswith(OWN_PARSER_FILES) else None
        out += [f"{path}::{o}" for o in v["options"] if o not in (OPTS if own is None else own)]
    return out


class TestNothingLost(unittest.TestCase):
    def test_every_name_and_option_is_still_there_or_covered(self):
        gone = [m for m in _missing() if m not in DATA["covered"]]
        self.assertEqual(gone, [], "in the absorbed line but neither here nor covered: " + ", ".join(gone))

    def test_every_covered_entry_is_still_needed(self):
        stale = [k for k in DATA["covered"] if k not in set(_missing())]
        self.assertEqual(stale, [], "listed as covered but present again: remove from the manifest")

    def test_every_cover_names_something_that_exists_and_a_test_that_proves_it(self):
        bad = []
        for key, c in sorted(DATA["covered"].items()):
            if c["kind"] not in KINDS:
                bad.append(f"{key}: kind {c['kind']}")
            if c["by"] not in NAMES and c["by"] not in OPTS:
                bad.append(f"{key}: covering name {c['by']} not in the tree")
            if c["kind"] == "not_a_check":
                if not c["why"]:
                    bad.append(f"{key}: not_a_check needs a reason")
            elif c["test"] not in TESTS:
                bad.append(f"{key}: proving test {c['test']} not in the tests")
        self.assertEqual(bad, [])

    def test_the_carried_entry_points_are_defined_in_their_own_file_and_still_called(self):
        """noc_walk, tray_inject and the load top-up: 67606 carries them beyond the 66874 line (tray_inject has no caller
        here: tray-test restores its hooks with its next pin move). A name defined only in another file, or a call
        site that went, fails here."""
        bad = []
        for path, e in DATA["carried"]["entries"].items():
            f = REPO / path
            if not f.is_file():
                bad.append(f"{path}: file is gone")
                continue
            text = f.read_text()
            tree = ast.parse(text)
            defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            defined |= {
                t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)
            }
            bad += [f"{path}::{n} is not defined there" for n in e["names"] if n not in defined]
            bad += [f"{path}: call text {c!r} is gone" for c in e["calls"] if c not in text]
        self.assertEqual(bad, [])

    def test_the_manifest_is_not_empty(self):
        self.assertGreater(sum(len(v["names"]) for v in DATA["files"].values()), 1000)


if __name__ == "__main__":
    unittest.main()
