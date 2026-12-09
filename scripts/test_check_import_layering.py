# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for check_import_layering.py."""

import ast
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_import_layering as chk  # noqa: E402

_TTNN = ("models", "tests")
_MODELS = ("tests",)
_MODELS_FORMS = (
    "import models",
    "import models.foo",
    "from models import foo",
    "from models.foo import bar",
    "import models as pkg",
    "from models import foo as bar",
)
_TESTS_FORMS = (
    "import tests",
    "import tests.foo",
    "from tests import foo",
    "from tests.foo import bar",
    "import tests as t",
    "from tests import foo as bar",
)


def statements(source, forbidden):
    tree = ast.parse(textwrap.dedent(source))
    hits = chk.hits_in_tree(tree, forbidden)
    return [statement for _lineno, _package, statement in sorted(hits)]


def test_ttnn_rejects_every_models_import_form():
    for source in _MODELS_FORMS:
        assert statements(source, _TTNN) == [source]


def test_tests_import_forms_are_rejected_from_ttnn_and_models():
    for source in _TESTS_FORMS:
        assert statements(source, _TTNN) == [source]
        assert statements(source, _MODELS) == [source]


def test_from_import_of_several_names_is_one_hit():
    assert statements("from models import a, b", _TTNN) == ["from models import a, b"]


def test_one_statement_can_import_both_forbidden_packages():
    assert statements("import models, tests", _TTNN) == ["import models", "import tests"]


def test_parameter_named_models_is_not_an_import():
    found = statements(
        """
        def inspect_fixture(models):
            return models.common.tensor_utils
        """,
        _TTNN,
    )
    assert found == []


def test_parameter_named_tests_is_not_an_import():
    found = statements(
        """
        def inspect_fixture(tests):
            return tests.sweep_framework
        """,
        _TTNN,
    )
    assert found == []


def test_relative_tests_import_under_models_is_allowed():
    assert statements("from ...tests.test_factory import build", _MODELS) == []
    assert statements("from ..tests import helper", _MODELS) == []


def test_models_may_import_ttnn():
    assert statements("import ttnn", _MODELS) == []
    assert statements("from ttnn.device import Device", _MODELS) == []
    assert statements("import models", _MODELS) == []


def test_literal_dynamic_imports_are_rejected():
    target = "tests.sweep_framework.sweep_utils.pool2d_common"
    assert statements(f"importlib.import_module({target!r})", _TTNN) == [f"importlib.import_module({target!r})"]
    target = "models.demos.bert.tt"
    assert statements(f"__import__({target!r})", _TTNN) == [f"__import__({target!r})"]


def test_nonliteral_dynamic_import_is_ignored():
    assert statements("importlib.import_module(name)", _TTNN) == []
    assert statements("__import__(name)", _TTNN) == []


def test_pins_are_the_two_recorded_files():
    assert chk.PINS == {
        ("ttnn/ttnn/operations/pool.py", "tests"): 5,
        ("ttnn/tutorials/basic_python/ttnn_tracer_model.py", "models"): 2,
    }


def test_symlink_stays_in_the_tree_that_contains_it():
    rel = "models/demos/deepseek_v3_d_p/tests/didt/test_deepseek_v3_128k_matmul.py"
    path = chk._REPO_ROOT / rel
    assert path.is_symlink()
    assert chk._rel(path) == rel


def test_allowance_is_a_ceiling():
    hits = chk.hits_in_tree(ast.parse("import models\n"), ("models",))
    grouped = chk.group_hits("ttnn/example.py", hits)
    assert chk.messages_over_pin(grouped, {})
    assert chk.messages_over_pin(grouped, {("ttnn/example.py", "models"): 0})
    assert chk.messages_over_pin(grouped, {("ttnn/example.py", "models"): 1}) == []
