# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for python_imports.py and the checkers that load source through it."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_ttnn_tests_do_not_import_shared_helpers as helpers  # noqa: E402
import check_unit_tests_do_not_import_models as unit  # noqa: E402
import python_imports as imports  # noqa: E402


def test_static_import_records_module_level_aliases_and_relative_from():
    tree = imports.parse_python("import models as pkg, tests.foo\nfrom ..tests import helper as h\n", "sample.py")
    assert list(imports.iter_static_imports(tree)) == [
        imports.StaticImport(
            1,
            0,
            None,
            (imports.ImportAlias("models", "pkg"), imports.ImportAlias("tests.foo", None)),
        ),
        imports.StaticImport(2, 2, "tests", (imports.ImportAlias("helper", "h"),)),
    ]
    assert imports.static_import(tree) is None
    assert imports.package_root("models.demos") == "models"
    assert imports.package_root(None) is None


def test_bytes_keep_a_coding_cookie_and_a_bom():
    encoded = imports.parse_python(b"# coding: latin-1\nimport models  # \xff\n", "encoded.py")
    bom = imports.parse_python(b"\xef\xbb\xbfimport tests\n", "bom.py")
    assert list(imports.iter_static_imports(encoded)) == [
        imports.StaticImport(2, 0, None, (imports.ImportAlias("models", None),))
    ]
    assert list(imports.iter_static_imports(bom)) == [
        imports.StaticImport(1, 0, None, (imports.ImportAlias("tests", None),))
    ]


def test_undecodable_bytes_are_a_parse_failure():
    try:
        imports.parse_python(b"\xff\xfe", "bad.py")
    except SyntaxError as exc:
        assert imports.parse_failure("bad.py", exc) == f"bad.py:1: failed to parse ({exc.msg})"
    else:
        raise AssertionError("invalid bytes parsed")


def _repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tests" / "ttnn" / "unit_tests").mkdir(parents=True)
    return repo


def test_unit_checker_uses_the_shared_loader(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    unit_tests = repo / "tests" / "ttnn" / "unit_tests"
    encoded = unit_tests / "encoded.py"
    encoded.write_bytes(b"# coding: latin-1\nfrom models.tt_transformers.models import Transformer  # \xff\n")
    relative = unit_tests / "relative.py"
    relative.write_text("from ..models.demos import foo\n", encoding="utf-8")
    broken = unit_tests / "broken.py"
    broken.write_bytes(b"\xff\xfe")
    monkeypatch.setattr(unit, "_REPO_ROOT", repo)

    assert unit.violations_in(encoded) == [
        "tests/ttnn/unit_tests/encoded.py:2: from models.tt_transformers.models import ..."
    ]
    assert unit.violations_in(relative) == []
    assert unit.violations_in(broken)[0].startswith("tests/ttnn/unit_tests/broken.py:1: failed to parse")


def test_shared_helper_checker_uses_the_shared_loader(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    bom = repo / "tests" / "ttnn" / "bom.py"
    bom.write_bytes(b"\xef\xbb\xbfimport models.common.utility_functions\n")
    perf = repo / "tests" / "ttnn" / "perf.py"
    perf.write_text("from models import perf as perf_shims\n", encoding="utf-8")
    monkeypatch.setattr(helpers, "_REPO_ROOT", repo)

    assert helpers.violations_in(bom) == ["tests/ttnn/bom.py:1: import models.common.utility_functions"]
    assert helpers.violations_in(perf) == ["tests/ttnn/perf.py:1: from models import perf"]


def _checker_paths(repo, checker):
    script = repo / "scripts" / os.path.basename(checker.__file__)
    loader = repo / "scripts" / "python_imports.py"
    script.parent.mkdir(exist_ok=True)
    script.write_text("# checker\n", encoding="utf-8")
    loader.write_text("# loader\n", encoding="utf-8")
    return script, loader


def test_unit_checker_scans_changed_files_unless_the_checker_changed(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    unit_tests = repo / "tests" / "ttnn" / "unit_tests"
    keep = unit_tests / "keep.py"
    keep.write_text("x = 1\n", encoding="utf-8")
    script, loader = _checker_paths(repo, unit)
    monkeypatch.setattr(unit, "_REPO_ROOT", repo)
    monkeypatch.setattr(unit, "_UNIT_TESTS", unit_tests)
    monkeypatch.setattr(unit, "_SCRIPT", script.resolve())
    monkeypatch.setattr(unit, "_SHARED_LOADER", loader.resolve())

    assert unit.main([]) == 0
    assert "under tests/ttnn/unit_tests/" in capsys.readouterr().out

    other = unit_tests / "other.py"
    other.write_text("import models.demos\n", encoding="utf-8")
    outside = repo / "tests" / "ttnn" / "integration.py"
    outside.write_text("import models.demos\n", encoding="utf-8")
    notes = unit_tests / "notes.txt"
    notes.write_text("import models.demos\n", encoding="utf-8")

    assert unit.paths_to_check([str(keep)]) == [keep]
    assert unit.paths_to_check(["tests/ttnn/unit_tests/keep.py"]) == [keep]
    assert unit.paths_to_check([str(outside), str(notes)]) == []
    assert unit.main([str(keep)]) == 0
    assert "in the given files." in capsys.readouterr().out

    full = sorted(unit_tests.rglob("*.py"))
    assert unit.paths_to_check([]) == full
    assert unit.paths_to_check(["scripts/check_unit_tests_do_not_import_models.py"]) == full
    assert unit.paths_to_check([str(loader)]) == full
    assert unit.paths_to_check([str(keep), "scripts/python_imports.py"]) == full
    assert unit.main([]) == 1
    assert "import models.demos" in capsys.readouterr().out


def test_select_python_files_limits_a_changed_file_and_audits_for_a_trigger(tmp_path):
    repo = tmp_path / "repo"
    scan = repo / "tree"
    nested = scan / "nested"
    nested.mkdir(parents=True)
    keep = scan / "keep.py"
    keep.write_text("x = 1\n", encoding="utf-8")
    other = nested / "other.py"
    other.write_text("x = 2\n", encoding="utf-8")
    (scan / "notes.txt").write_text("import torch\n", encoding="utf-8")
    outside = repo / "outside.py"
    outside.write_text("x = 3\n", encoding="utf-8")
    trigger = repo / "scripts" / "checker.py"
    trigger.parent.mkdir()
    trigger.write_text("# checker\n", encoding="utf-8")
    triggers = [trigger.resolve()]

    assert imports.select_python_files([str(keep)], repo, scan, triggers) == [keep]
    assert imports.select_python_files(["tree/keep.py"], repo, scan, triggers) == [keep]
    assert imports.select_python_files([str(outside), str(scan / "notes.txt")], repo, scan, triggers) == []
    assert imports.requests_full_audit([str(keep)], repo, triggers) is False
    assert imports.requests_full_audit(["scripts/checker.py"], repo, triggers) is True
    full = sorted(scan.rglob("*.py"))
    assert imports.select_python_files([], repo, scan, triggers) == full
    assert imports.select_python_files([str(trigger), str(keep)], repo, scan, triggers) == full


def test_shared_helper_checker_scans_changed_files_unless_the_checker_changed(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    tests = repo / "tests" / "ttnn"
    keep = tests / "keep.py"
    keep.write_text("x = 1\n", encoding="utf-8")
    script, loader = _checker_paths(repo, helpers)
    monkeypatch.setattr(helpers, "_REPO_ROOT", repo)
    monkeypatch.setattr(helpers, "_TTNN_TESTS", tests)
    monkeypatch.setattr(helpers, "_SCRIPT", script.resolve())
    monkeypatch.setattr(helpers, "_SHARED_LOADER", loader.resolve())

    assert helpers.main([]) == 0
    assert capsys.readouterr().out.strip().endswith("under tests/ttnn/.")

    other = tests / "unit_tests" / "other.py"
    other.write_text("import models.perf\n", encoding="utf-8")
    outside = repo / "models" / "x.py"
    outside.parent.mkdir()
    outside.write_text("import models.perf\n", encoding="utf-8")

    assert helpers.paths_to_check([str(keep)]) == [keep]
    assert helpers.paths_to_check(["tests/ttnn/keep.py"]) == [keep]
    assert helpers.paths_to_check([str(outside)]) == []
    assert helpers.main(["tests/ttnn/keep.py"]) == 0
    assert "in the given files." in capsys.readouterr().out

    full = sorted(tests.rglob("*.py"))
    assert helpers.paths_to_check([]) == full
    assert helpers.paths_to_check(["scripts/check_ttnn_tests_do_not_import_shared_helpers.py"]) == full
    assert helpers.paths_to_check([str(script), str(keep)]) == full
    assert helpers.main([str(other)]) == 1
    assert "import models.perf" in capsys.readouterr().out
