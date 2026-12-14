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
