# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for check_unit_tests_do_not_import_models.py."""

import ast
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_unit_tests_do_not_import_models as chk  # noqa: E402


def statements(source):
    tree = ast.parse(textwrap.dedent(source))
    return [statement for _lineno, statement in chk.violations_in_tree(tree)]


def test_demo_and_transformer_packages_are_rejected():
    assert statements("import models.demos") == ["import models.demos"]
    assert statements("import models.demos.bert") == ["import models.demos.bert"]
    assert statements("from models.demos import foo") == ["from models.demos import ..."]
    assert statements("import models.tt_transformers") == ["import models.tt_transformers"]
    assert statements("from models.tt_transformers.models import Transformer") == [
        "from models.tt_transformers.models import ..."
    ]


def test_import_inside_a_function_is_rejected():
    assert (
        statements(
            """
            def load():
                import models.demos
            """
        )
        == ["import models.demos"]
    )


def test_line_number_follows_the_import():
    tree = ast.parse("x = 1\nfrom models.tt_transformers import Transformer\n")
    assert chk.violations_in_tree(tree) == [(2, "from models.tt_transformers import ...")]


def test_alias_reports_the_module_and_stops_at_the_first_hit():
    assert statements("import models.demos as demos") == ["import models.demos"]
    assert statements("import models.common, models.demos as demos, models.tt_transformers") == ["import models.demos"]


def test_relative_import_and_other_model_packages_are_allowed():
    assert statements("from ..models.demos import foo") == []
    assert statements("import models") == []
    assert statements("import models.common") == []
    assert statements("import models.demos_extra") == []
    assert statements("from models.experimental import foo") == []
