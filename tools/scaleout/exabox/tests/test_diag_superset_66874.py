# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Nothing lost: every function, class, constant, CLI option, test name and check or stage name literal that the
integration branch this one absorbed (the 66874 line) had in a file is still in that same file of the merged tree, or is
listed in tests/superset_66874.json with the name that now covers it, the file that holds it and, where it is a check, the
test that proves it. A name that left on purpose is kind "dropped" with its reason.

The manifest is frozen data (CI has no ref to the other branch). Every name is looked up in its own file's AST, never in
the tree as a whole: a name that moved or was renamed does not hide behind another file that happens to define it."""

from __future__ import annotations

import ast
import json
import re
import shutil
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

EXABOX = Path(__file__).resolve().parents[1]
REPO = EXABOX.parents[2]
DATA = json.loads((Path(__file__).parent / "superset_66874.json").read_text())
OPT_RE = re.compile(r"""["'](--[a-z][a-z0-9-]+)["']""")
KINDS = {"relocated", "test_renamed", "not_a_check", "dropped"}


@lru_cache(maxsize=None)
def _parse_file(f: str, mtime_ns: int, size: int) -> ast.Module | None:
    try:
        return ast.parse(Path(f).read_text(errors="ignore"))
    except SyntaxError:
        return None


def _parse(root: Path, path: str) -> ast.Module | None:
    f = root / path
    if not f.is_file() or f.suffix != ".py":
        return None
    st = f.stat()
    return _parse_file(str(f), st.st_mtime_ns, st.st_size)


def _names(root: Path, path: str) -> set[str]:
    return _names_of(_parse(root, path) or ast.parse(""))


@lru_cache(maxsize=None)
def _names_of(tree: ast.Module) -> set[str]:
    """Module- and class-level names: the walk does not enter function bodies, so locals and nested defs do not count."""
    out: set[str] = set()
    todo: list[ast.AST] = [tree]
    while todo:
        for n in ast.iter_child_nodes(todo.pop()):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(n.name)
                if isinstance(n, ast.ClassDef):
                    todo.append(n)
                continue
            if isinstance(n, ast.Assign):
                out |= {t.id for t in n.targets if isinstance(t, ast.Name)}
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                out.add(n.target.id)
            todo.append(n)
    return out


def _strings(root: Path, path: str) -> set[str]:
    """The string literals of one file, f-strings of module constants and literals included (f"{PREFIX}name")."""
    return _strings_of(_parse(root, path) or ast.parse(""))


@lru_cache(maxsize=None)
def _strings_of(tree: ast.Module) -> set[str]:
    consts = {
        t.id: n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.add(n.value)
        elif isinstance(n, ast.JoinedStr):
            parts = [
                v.value
                if isinstance(v, ast.Constant)
                else consts.get(v.value.id)
                if isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name)
                else None
                for v in n.values
            ]
            if None not in parts:
                out.add("".join(parts))
    return out


def _opts(root: Path, path: str) -> set[str]:
    f = root / path
    return set(OPT_RE.findall(f.read_text(errors="ignore"))) if f.is_file() else set()


def _missing(root: Path, files: dict, literals: dict) -> list[str]:
    """path::name for every manifest entry absent from its own file under root."""
    out = []
    for path, v in files.items():
        names, opts = _names(root, path), _opts(root, path)
        out += [f"{path}::{n}" for n in v["names"] if n not in names]
        out += [f"{path}::{o}" for o in v["options"] if o not in opts]
    for path, lits in literals.items():
        have = _strings(root, path)
        out += [f"{path}::{x}" for x in lits if x not in have]
    return out


def _tests() -> set[str]:
    return {
        n.name
        for p in (EXABOX / "tests").glob("test_*.py")
        for n in ast.walk(_parse(REPO, str(p.relative_to(REPO))) or ast.parse(""))
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test")
    }


class TestNothingLost(unittest.TestCase):
    def test_every_name_option_and_literal_is_still_in_its_file_or_covered(self):
        gone = [m for m in _missing(REPO, DATA["files"], DATA["literals"]) if m not in DATA["covered"]]
        self.assertEqual(gone, [], "in the absorbed line but neither in its file nor covered: " + ", ".join(gone))

    def test_every_covered_entry_is_still_needed(self):
        miss = set(_missing(REPO, DATA["files"], DATA["literals"]))
        self.assertEqual([k for k in DATA["covered"] if k not in miss], [], "present again: remove from the manifest")

    def test_every_cover_is_in_the_file_it_names_and_a_test_proves_it(self):
        bad, tests = [], _tests()
        for key, c in sorted(DATA["covered"].items()):
            if c["kind"] not in KINDS:
                bad.append(f"{key}: kind {c['kind']}")
            if c["kind"] in ("not_a_check", "dropped") and not c["why"]:
                bad.append(f"{key}: needs a reason")
            if c["kind"] == "dropped":
                continue
            where = c.get("in", key.split("::")[0])
            if c["by"] not in _names(REPO, where) | _opts(REPO, where) | _strings(REPO, where):
                bad.append(f"{key}: covering name {c['by']} not in {where}")
            if c["kind"] != "not_a_check" and c["test"] not in tests:
                bad.append(f"{key}: proving test {c['test']} not in the tests")
        self.assertEqual(bad, [])

    def test_the_carried_entry_points_are_defined_in_their_own_file_and_still_called(self):
        """noc_walk, tray_inject and the load top-up: 67606 carries them beyond the 66874 line. A name defined only in
        another file, or a call site that went, fails here."""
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
        self.assertGreater(sum(len(v) for v in DATA["literals"].values()), 100)


class TestGuardCatchesALoss(unittest.TestCase):
    """The guard itself: a name or literal taken out of one file in a temp copy is reported, even when another file
    still has it."""

    def _copy(self, tmp: Path, path: str, edit=None) -> None:
        dst = tmp / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / path, dst)
        if edit:
            dst.write_text(edit(dst.read_text()))

    def test_a_name_missing_from_its_own_file_is_reported_though_another_file_has_it(self):
        files = {p: v for p, v in DATA["files"].items() if (REPO / p).suffix == ".py" and (REPO / p).is_file()}
        owners = {}
        for p, v in files.items():
            for n in v["names"]:
                if n in _names(REPO, p):
                    owners.setdefault(n, []).append(p)
        name, (a, b) = next((n, ps[:2]) for n, ps in sorted(owners.items()) if len(ps) > 1 and not n.startswith("_"))
        sub = {a: dict(names=[name], options=[]), b: dict(names=[name], options=[])}
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            self._copy(tmp, b)
            self._copy(tmp, a, lambda s: re.sub(rf"\b{re.escape(name)}\b", "renamed_by_the_test", s))
            self.assertEqual(_missing(tmp, sub, {}), [f"{a}::{name}"])
            self._copy(tmp, a)
            self.assertEqual(_missing(tmp, sub, {}), [])

    def test_locals_and_nested_defs_are_not_names(self):
        tree = ast.parse("X = 1\ndef f():\n    y = 2\n    def g(): pass\nclass C:\n    z = 3\n    def m(self): w = 4\n")
        self.assertEqual(_names_of(tree), {"X", "f", "C", "z", "m"})

    def test_a_literal_missing_from_its_file_is_reported(self):
        path, lit = next((p, x) for p, lits in sorted(DATA["literals"].items()) for x in lits if x in _strings(REPO, p))
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            self._copy(tmp, path)
            self.assertNotIn(f"{path}::{lit}", _missing(tmp, {}, {path: [lit]}))
            self._copy(tmp, path, lambda s: re.sub(rf"\b{re.escape(lit)}\b", "renamed_by_the_test", s))
            self.assertEqual(_missing(tmp, {}, {path: [lit]}), [f"{path}::{lit}"])


if __name__ == "__main__":
    unittest.main()
