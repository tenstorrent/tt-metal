# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for check_ttnn_tests_do_not_import_shared_helpers.py."""

import ast
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_ttnn_tests_do_not_import_shared_helpers as chk  # noqa: E402


def statements(source):
    tree = ast.parse(textwrap.dedent(source))
    return [statement for _lineno, statement in chk.violations_in_tree(tree)]


def test_parameter_in_another_function_is_not_the_import():
    found = statements(
        """
        def load():
            from models import common
            return common.ci_failure

        def inspect_fixture(common):
            return common.tensor_utils
        """
    )
    assert found == []


def test_parameter_shadows_module_import():
    found = statements(
        """
        from models import common

        def inspect_fixture(common):
            return common.tensor_utils
        """
    )
    assert found == []


def test_inner_parameter_shadows_and_outer_use_remains():
    found = statements(
        """
        def load():
            from models import common

            def inspect_fixture(common):
                return common.tensor_utils

            return common.device_utils
        """
    )
    assert found == ["use of common.device_utils"]


def test_use_in_the_importing_function_is_rejected():
    found = statements(
        """
        def load():
            from models import common
            return common.tensor_utils
        """
    )
    assert found == ["use of common.tensor_utils"]


def test_module_import_used_from_a_function_is_rejected():
    found = statements(
        """
        from models import common

        def load():
            return common.utility_functions
        """
    )
    assert found == ["use of common.utility_functions"]


def test_aliased_import_does_not_leak_into_another_parameter():
    found = statements(
        """
        def load():
            import models.common as helpers
            return helpers.tensor_utils

        def inspect_fixture(helpers):
            return helpers.tensor_utils
        """
    )
    assert found == ["use of helpers.tensor_utils"]


def test_assignment_shadows_the_module_import():
    found = statements(
        """
        from models import common

        def load():
            value = common.tensor_utils
            common = object()
            return value
        """
    )
    assert found == []


def test_method_sees_module_import_but_not_a_class_body_import():
    assert (
        statements(
            """
        from models import common

        class Box:
            def load(self):
                return common.tensor_utils
        """
        )
        == ["use of common.tensor_utils"]
    )
    assert (
        statements(
            """
            class Box:
                from models import common

                def load(self):
                    return common.tensor_utils
            """
        )
        == []
    )


def test_comprehension_target_shadows_the_import():
    found = statements(
        """
        from models import common
        values = [common.tensor_utils for common in items]
        """
    )
    assert found == []


def test_package_alias_reaches_the_shim_and_a_shadowed_root_does_not():
    assert (
        statements(
            """
            import models as pkg

            def load():
                return pkg.common.tensor_utils
            """
        )
        == ["use of pkg.common.tensor_utils"]
    )
    assert (
        statements(
            """
            def inspect_fixture(models):
                return models.common.tensor_utils
            """
        )
        == []
    )
    assert (
        statements(
            """
            import models

            def inspect_fixture(models):
                return models.common.tensor_utils
            """
        )
        == []
    )
    assert (
        statements(
            """
            def load():
                import models as pkg
                return pkg.perf.benchmarking_utils

            def inspect_fixture(pkg):
                return pkg.common.tensor_utils
            """
        )
        == ["use of pkg.perf"]
    )


def test_parent_perf_import_and_dotted_helper_use_are_rejected():
    assert "from models import perf" in statements("from models import perf as perf_shims")
    assert statements("import models\nmodels.common.tensor_utils") == ["use of models.common.tensor_utils"]
    assert statements("from models.common.ci_failure import assert_perf_gate") == []
    assert statements("from tt_py_test_utils_common.utility_functions import is_blackhole") == []
