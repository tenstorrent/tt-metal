# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for check_import_layering.py."""

import ast
import json
import os
import subprocess
import sys
import textwrap

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_import_layering as chk  # noqa: E402
import python_imports  # noqa: E402
import test_run_checker_tests as hook_config  # noqa: E402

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


def statements(source, forbidden, package=None):
    tree = ast.parse(textwrap.dedent(source))
    hits = chk.hits_in_tree(tree, forbidden, package)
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


def test_literal_name_keyword_is_rejected():
    assert statements('importlib.import_module(name="models")', _TTNN) == ["importlib.import_module('models')"]
    assert statements('__import__(name="tests.foo")', _TTNN) == ["__import__('tests.foo')"]
    assert statements('importlib.import_module(package="pkg", name="models.foo")', _TTNN) == [
        "importlib.import_module('models.foo')"
    ]
    assert statements("importlib.import_module(name=module_name)", _TTNN) == []


def test_direct_and_aliased_import_module_are_rejected():
    assert (
        statements(
            """
        from importlib import import_module
        import_module("tests.foo")
        """,
            _TTNN,
        )
        == ["import_module('tests.foo')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        load(name="models.foo")
        """,
            _TTNN,
        )
        == ["load('models.foo')"]
    )
    assert (
        statements(
            """
        import importlib as il
        il.import_module("tests.foo")
        """,
            _TTNN,
        )
        == ["il.import_module('tests.foo')"]
    )
    assert (
        statements(
            """
        from importlib import import_module
        load = import_module
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        load = __import__
        load("models.foo")
        """,
            _TTNN,
        )
        == ["load('models.foo')"]
    )
    assert (
        statements(
            """
        import importlib
        load = importlib.import_module
        load("tests.foo")
        """,
            _TTNN,
        )
        == ["load('tests.foo')"]
    )
    assert (
        statements(
            """
        import importlib
        importlib = local_loader
        importlib.import_module("models")
        """,
            _TTNN,
        )
        == []
    )


def test_import_module_binding_follows_the_calling_scope():
    assert (
        statements(
            """
        def load():
            from importlib import import_module
            return import_module("tests.foo")
        """,
            _MODELS,
        )
        == ["import_module('tests.foo')"]
    )
    assert (
        statements(
            """
        from importlib import import_module

        def load(import_module):
            return import_module("tests.foo")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        def import_module(name):
            return name

        import_module("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        def load(importlib):
            return importlib.import_module("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module

        def run(items):
            for import_module in items:
                import_module("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        class Loader:
            from importlib import import_module

            imported = import_module("tests.foo")

            def load(self):
                return import_module("tests.bar")
        """,
            _MODELS,
        )
        == ["import_module('tests.foo')"]
    )


def test_class_body_keeps_the_previous_loader_binding():
    assert (
        statements(
            """
        from importlib import import_module as load
        class load:
            load("tests")
        load("models")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        class Box:
            load("tests")
        load("models")
        """,
            _TTNN,
        )
        == ["load('tests')", "load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        class load:
            load = other
            load("tests")
        load("models")
        """,
            _TTNN,
        )
        == []
    )


def test_nonliteral_dynamic_import_is_ignored():
    assert statements("importlib.import_module(name)", _TTNN) == []
    assert statements("__import__(name)", _TTNN) == []
    assert (
        statements(
            """
        from importlib import import_module
        import_module(module_name, __name__)
        """,
            _MODELS,
        )
        == []
    )


def test_loader_alias_below_the_definition_is_visible_in_the_body():
    assert (
        statements(
            """
        def load_models():
            return load("models")

        from importlib import import_module as load
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        def outer():
            def inner():
                return load("tests.foo")

            from importlib import import_module as load
            return inner()
        """,
            _MODELS,
        )
        == ["load('tests.foo')"]
    )
    assert (
        statements(
            """
        class Box:
            def fetch(self):
                return load("models")

        from importlib import import_module as load
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        load_models = lambda: load("models")

        from importlib import import_module as load
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_global_rebind_in_an_uncalled_function_does_not_hide_the_loader():
    assert (
        statements(
            """
        from importlib import import_module as load

        def configure(fake):
            global load
            load = fake

        def fetch():
            return load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load

        def configure(fake):
            global load
            load = fake
            return load("models")

        def fetch():
            return load("tests.foo")
        """,
            _TTNN,
        )
        == ["load('tests.foo')"]
    )
    assert (
        statements(
            """
        def outer(fake):
            from importlib import import_module as load

            def configure():
                nonlocal load
                load = fake

            def fetch():
                return load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_later_rebind_does_not_erase_a_loader_a_deferred_call_could_use():
    assert (
        statements(
            """
        from importlib import import_module as load

        def fetch():
            return load("models")

        fetch()
        load = other
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        load = other

        def fetch():
            return load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        def outer():
            from importlib import import_module as load

            def inner():
                return load("models")

            inner()
            load = other
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_restored_loader_after_a_fallback_stays_visible_to_a_deferred_call():
    assert (
        statements(
            """
        from importlib import import_module

        load = import_module
        load = other

        def fetch():
            return load("models")

        load = import_module
        fetch()
        load = other

        def later():
            return load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module

        load = import_module
        load = other
        load = import_module
        load = other

        def fetch():
            return load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        def outer():
            from importlib import import_module

            load = import_module
            load = other

            def fetch():
                return load("models")

            load = import_module
            load = other
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_conditional_override_keeps_a_reachable_loader():
    assert (
        statements(
            """
        from importlib import import_module as load
        if disabled:
            load = local_loader
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        if disabled:
            load = local_loader
        else:
            load = other
        load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        import importlib
        if disabled:
            importlib = other
        importlib.import_module("models")
        """,
            _TTNN,
        )
        == ["importlib.import_module('models')"]
    )
    assert (
        statements(
            """
        import importlib
        if disabled:
            importlib = importlib.import_module
        importlib.import_module("tests")
        importlib("models")
        """,
            _TTNN,
        )
        == ["importlib.import_module('tests')", "importlib('models')"]
    )


def test_conditional_expression_keeps_a_loader_from_either_arm():
    assert (
        statements(
            """
        from importlib import import_module
        load = import_module if enabled else fallback
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        load = other if enabled else load
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module
        load = fallback if enabled else other
        load("models")
        """,
            _TTNN,
        )
        == []
    )


def test_branch_join_keeps_every_loader_kind():
    assert (
        statements(
            """
        import importlib
        if cond:
            loader = importlib
        else:
            loader = __import__
        loader.import_module("models")
        loader("tests")
        """,
            _TTNN,
        )
        == ["loader.import_module('models')", "loader('tests')"]
    )
    assert (
        statements(
            """
        import importlib
        if cond:
            load = importlib.import_module
        else:
            load = __import__
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_builtin_dunder_import_stays_a_loader():
    assert (
        statements(
            """
        from builtins import __import__
        __import__("tests")
        """,
            _TTNN,
        )
        == ["__import__('tests')"]
    )
    assert (
        statements(
            """
        from builtins import __import__ as load
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from builtins import __import__ as load
        load = other
        load("models")
        """,
            _TTNN,
        )
        == []
    )


def test_qualified_builtins_import_is_rejected():
    assert (
        statements(
            """
        import builtins
        builtins.__import__("tests")
        """,
            _TTNN,
        )
        == ["builtins.__import__('tests')"]
    )
    assert (
        statements(
            """
        import builtins as blt
        load = blt.__import__
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        import builtins
        real_import = builtins.__import__
        real_import(name)
        """,
            _TTNN,
        )
        == []
    )


def test_match_cases_keep_a_loader_from_any_arm():
    assert (
        statements(
            """
        from importlib import import_module as load
        match value:
            case 0:
                load = fallback
            case 1:
                pass
        load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        match value:
            case 0:
                load = fallback
            case _:
                pass
        load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        match value:
            case 0:
                load = fallback
            case _:
                load = fallback
        load("tests")
        """,
            _TTNN,
        )
        == []
    )


def test_match_capture_replaces_a_loader_before_the_arm():
    assert (
        statements(
            """
        from importlib import import_module as load
        match {"callback": str}:
            case {"callback": load}:
                load("tests")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        match load:
            case callback:
                callback("tests")
        """,
            _TTNN,
        )
        == ["callback('tests')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        match value:
            case {"callback": load} if ready:
                load("tests")
        """,
            _TTNN,
        )
        == []
    )


def test_failed_match_guard_keeps_a_loader_for_the_next_arm():
    assert (
        statements(
            """
        from importlib import import_module
        load = other
        match value:
            case _ if (load := import_module) and False:
                pass
            case _:
                load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        match value:
            case 0 if (load := fallback) and False:
                pass
            case _:
                load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        match value:
            case _ if (load := fallback) and False:
                pass
            case 1:
                load("tests")
        """,
            _TTNN,
        )
        == []
    )


def test_decorators_and_defaults_keep_definition_order():
    assert (
        statements(
            """
        @load("models")
        def fetch():
            return load("tests")

        from importlib import import_module as load
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        def fetch(value=load("models")):
            return value

        from importlib import import_module as load
        """,
            _TTNN,
        )
        == []
    )


def test_parameter_default_keeps_a_loader():
    assert (
        statements(
            """
        from importlib import import_module
        def fetch(loader=import_module):
            return loader("models")
        """,
            _TTNN,
        )
        == ["loader('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module
        def fetch(loader=import_module, /):
            return loader("models")
        """,
            _TTNN,
        )
        == ["loader('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module
        def fetch(*, loader=import_module):
            return loader("models")
        """,
            _TTNN,
        )
        == ["loader('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module
        fetch = lambda loader=import_module: loader("models")
        """,
            _TTNN,
        )
        == ["loader('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module
        def fetch(loader=import_module if flag else fallback):
            return loader("models")
        """,
            _TTNN,
        )
        == ["loader('models')"]
    )
    assert (
        statements(
            """
        load = str
        def fetch(loader=load):
            return loader("models")

        from importlib import import_module as load
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        def fetch(load=other):
            return load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module
        def fetch(loader=import_module):
            loader = fallback
            return loader("models")
        """,
            _TTNN,
        )
        == []
    )


def test_relative_dynamic_imports_use_loader_arguments():
    assert statements('__import__("tests", globals(), level=1)', _MODELS, package="models.sub") == []
    assert statements('__import__("tests", level=2)', _MODELS, package="models") == []
    assert statements('__import__("tests", globals(), level=0)', _MODELS) == ["__import__('tests')"]
    assert statements('__import__("foo", level=1)', ("tests",), package="tests.sub") == ["__import__('tests.sub.foo')"]
    assert statements('__import__("tests", level=level)', _MODELS) == []
    assert statements('importlib.import_module(".sweep_framework", package="tests")', _MODELS) == [
        "importlib.import_module('tests.sweep_framework')"
    ]
    assert statements('importlib.import_module(package="tests.bar", name="..foo")', _TTNN) == [
        "importlib.import_module('tests.foo')"
    ]
    assert statements('importlib.import_module(".foo", package=anchor)', _MODELS) == []
    assert statements('importlib.import_module("...tests", package="models")', _MODELS) == []


def test_pins_are_empty():
    assert chk.PINS == {}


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


def test_notebook_violation_message_names_the_cell():
    hits = [((2, 4), "models", "import models")]
    grouped = chk.group_hits("ttnn/example.ipynb", hits)
    assert chk.messages_over_pin(grouped, {}) == [
        "ttnn/example.ipynb: 1 imports of models, allowance 0",
        "ttnn/example.ipynb:cell 2:4: import models",
    ]


def _notebook(cells):
    return json.dumps({"cells": cells})


def test_notebook_code_cell_import_is_rejected_and_markdown_is_not():
    text = _notebook(
        [
            {"cell_type": "markdown", "source": "import models\n"},
            {"cell_type": "code", "source": ["import models\n"]},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [(lineno, statement) for lineno, _package, statement in hits] == [((2, 1), "import models")]


def test_notebook_line_magic_keeps_a_following_import():
    text = _notebook(
        [
            {"cell_type": "code", "source": ["%time import models\n", "%matplotlib inline\n"]},
            {"cell_type": "code", "source": ["%%bash\n", "import models\n"]},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == ["import models"]


def test_empty_for_keeps_a_loader_the_body_would_rebind():
    assert (
        statements(
            """
        from importlib import import_module as load
        for load in []:
            load = other
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        for load in []:
            pass
        else:
            load = other
        load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        for item in overrides:
            break
        else:
            load = other
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        load = other
        for item in overrides:
            from importlib import import_module as load
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_break_keeps_the_loader_from_before_a_later_rebind():
    assert (
        statements(
            """
        from importlib import import_module as load
        for item in items:
            if stop:
                break
            load = fallback
        else:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        for item in items:
            load = fallback
            break
        else:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        for item in items:
            for inner in items:
                break
            load = fallback
        else:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        for item in items:
            while ready:
                pass
            else:
                break
        else:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_loop_else_ignores_a_loader_bound_only_on_break():
    assert (
        statements(
            """
        load = other
        for item in items:
            if stop:
                from importlib import import_module as load
                break
        else:
            load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        load = other
        for item in items:
            if stop:
                from importlib import import_module as load
                break
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        load = other
        while enabled:
            if stop:
                from importlib import import_module as load
                break
        else:
            load("models")
        """,
            _TTNN,
        )
        == []
    )


def test_inner_break_reaches_code_after_a_continuing_else():
    assert (
        statements(
            """
        while True:
            while True:
                break
            else:
                import tests
                continue
            import models
        """,
            _TTNN,
        )
        == ["import tests", "import models"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        for outer in items:
            for inner in items:
                break
            else:
                continue
            load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        load = other
        while True:
            while True:
                break
            else:
                from importlib import import_module as load
                continue
            load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        while True:
            while True:
                load = fallback
                break
            else:
                continue
            import tests
            load("models")
        """,
            _TTNN,
        )
        == ["import tests"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        for outer in items:
            for inner in items:
                break
            else:
                break
            import tests
        else:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == ["import tests", "load('models')"]
    )


def test_break_runs_finally_before_the_loop_exits():
    assert (
        statements(
            """
        load = other
        for item in items:
            try:
                break
            finally:
                from importlib import import_module as load
        else:
            load = other
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        load = other
        while items:
            try:
                break
            finally:
                from importlib import import_module as load
        else:
            load = other
        load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        load = other
        for item in items:
            try:
                from importlib import import_module as load
                break
            finally:
                load = other
        else:
            load = other
        load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        load = other
        for item in items:
            try:
                try:
                    break
                finally:
                    load = other
            finally:
                from importlib import import_module as load
        else:
            load = other
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_handler_runs_when_the_try_body_breaks():
    assert (
        statements(
            """
        for item in items:
            try:
                risky()
                break
            except Exception:
                import tests
            import models
        """,
            _TTNN,
        )
        == ["import tests", "import models"]
    )
    assert (
        statements(
            """
        for item in items:
            try:
                risky()
            except Exception:
                break
            import models
        """,
            _TTNN,
        )
        == ["import models"]
    )
    assert (
        statements(
            """
        load = other
        for item in items:
            try:
                from importlib import import_module as load
                break
            except Exception:
                load = fallback
            load("models")
        load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        load = other
        for item in items:
            try:
                break
            except Exception:
                pass
            finally:
                from importlib import import_module as load
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_while_keeps_a_loader_when_the_body_may_not_run():
    assert (
        statements(
            """
        from importlib import import_module as load
        while enabled:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        while enabled:
            if stop:
                break
            load = fallback
        else:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        while enabled:
            load = fallback
            break
        else:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        while enabled:
            load = fallback
            break
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        while enabled:
            pass
        else:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        for item in items:
            while ready:
                break
        else:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == []
    )


def test_short_circuit_keeps_a_loader_a_walrus_would_replace():
    assert (
        statements(
            """
        from importlib import import_module as load
        if enabled and (load := fallback):
            pass
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        if enabled and (load := fallback):
            load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        if enabled or (load := fallback):
            pass
        load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        result = enabled and (load := fallback)
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_assert_message_does_not_bind_on_success():
    assert (
        statements(
            """
        from importlib import import_module as load
        assert ready, (load := fallback)
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module
        load = fallback
        assert ready, (load := import_module)
        load("tests")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module
        load = fallback
        try:
            assert ready, (load := import_module)
        except AssertionError:
            load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert statements('assert ready, importlib.import_module("models")', _TTNN) == ["importlib.import_module('models')"]


def test_empty_comprehension_keeps_a_loader():
    assert (
        statements(
            """
        from importlib import import_module as load
        [(load := fallback) for item in items]
        load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        [(load := fallback) for item in items if keep]
        load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        {(load := fallback) for item in items}
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        {item: (load := fallback) for item in items}
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        [item for item in (load := fallback)]
        load("tests")
        """,
            _TTNN,
        )
        == []
    )
    assert statements('[importlib.import_module("models") for item in items]', _TTNN) == [
        "importlib.import_module('models')"
    ]


def test_generator_body_sees_a_later_loader():
    assert (
        statements(
            """
        load = str
        pending = (load("models") for _ in (0,))
        from importlib import import_module as load
        next(pending)
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        load = str
        pending = (item for item in load("models"))
        from importlib import import_module as load
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        load = str
        pending = (item for _ in (0,) for item in load("models"))
        from importlib import import_module as load
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        pending = (load("models") for load in items)
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        load = str
        values = [load("models") for _ in (0,)]
        from importlib import import_module as load
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        pending = (lambda: load("models") for _ in (0,))
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_next_iteration_sees_a_loader_bound_in_the_loop():
    assert (
        statements(
            """
        load = other
        while cond:
            load("models")
            from importlib import import_module as load
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        load = other
        while load("tests"):
            from importlib import import_module as load
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        load = other
        for item in items:
            from importlib import import_module as load
            if skip:
                continue
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        for item in items:
            if skip:
                continue
            load = fallback
        else:
            load = other
        load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        load = other
        for item in items:
            try:
                continue
            finally:
                from importlib import import_module as load
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_try_success_keeps_a_loader_the_handler_replaces():
    assert (
        statements(
            """
        from importlib import import_module as load
        try:
            risky()
        except Exception:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        try:
            load = fallback
        except Exception:
            load = other
        load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        try:
            risky()
        except Exception:
            from importlib import import_module as load
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        try:
            risky()
        finally:
            load = fallback
        load("models")
        """,
            _TTNN,
        )
        == []
    )


def test_handler_sees_a_loader_bound_before_a_nested_raise():
    assert (
        statements(
            """
        try:
            if cond:
                from importlib import import_module as load
                raise Error()
        except Exception:
            load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )


def test_uncaught_inner_try_reaches_the_enclosing_handler():
    assert (
        statements(
            """
        try:
            try:
                from importlib import import_module as load
                raise ValueError()
            finally:
                pass
        except ValueError:
            load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        try:
            try:
                from importlib import import_module as load
                raise ValueError()
            finally:
                load = fallback
        except ValueError:
            load("tests")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        try:
            try:
                from importlib import import_module as load
                raise ValueError()
            except TypeError:
                load = fallback
        except ValueError:
            load("tests")
        """,
            _TTNN,
        )
        == ["load('tests')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        try:
            try:
                load = fallback
                raise ValueError()
            finally:
                pass
        except ValueError:
            load = other
        load("tests")
        """,
            _TTNN,
        )
        == []
    )


def test_finally_sees_the_loader_when_an_earlier_statement_raises():
    assert (
        statements(
            """
        from importlib import import_module as load
        try:
            risky()
            load = fallback
        finally:
            load("models")
        load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        try:
            risky()
        finally:
            load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        try:
            risky()
            load = fallback
        finally:
            load = other
            load("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        try:
            risky()
            load = fallback
        finally:
            alias = load
        alias("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        from importlib import import_module as load
        try:
            risky()
            load = fallback
        finally:
            def fetch():
                return load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_finally_sees_a_loader_bound_before_a_handler_raises():
    assert (
        statements(
            """
        load = fallback
        try:
            risky()
        except Exception:
            from importlib import import_module as load
            helper()
            load = fallback
        finally:
            load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )
    assert (
        statements(
            """
        load = fallback
        try:
            risky()
        except Exception:
            from importlib import import_module as load
            helper()
            load = fallback
        finally:
            sent = load
        sent("models")
        """,
            _TTNN,
        )
        == []
    )
    assert (
        statements(
            """
        load = fallback
        try:
            risky()
        except Exception:
            helper()
        finally:
            load("models")
        """,
            _TTNN,
        )
        == []
    )


def _differing_finally_nest(depth, tail, distinct=False):
    source = tail
    for level in range(depth, 0, -1):
        name = f"load_{level}" if distinct else "load"
        source = (
            "try:\n"
            f"    from importlib import import_module as {name}\n"
            "    risky()\n"
            f"    {name} = fallback\n"
            "finally:\n" + textwrap.indent(source, "    ")
        )
    outer = "load_0" if distinct else "load"
    return f"from importlib import import_module as {outer}\n" + source


def test_nested_finally_reuses_cleanup_when_bindings_differ():
    class CountingCollector(chk._ImportCollector):
        def __init__(self):
            super().__init__(_TTNN)
            self.passes = 0

        def visit_Pass(self, node):
            self.passes += 1

    for depth in (4, 12):
        collector = CountingCollector()
        collector.visit(ast.parse(_differing_finally_nest(depth, "pass")))
        assert collector.passes == 2
        collector = CountingCollector()
        collector.visit(ast.parse(_differing_finally_nest(depth, "pass", distinct=True)))
        assert collector.passes <= chk._FINALLY_STATE_LIMIT + depth
    assert statements(_differing_finally_nest(12, 'load("models")') + '\nload("models")\n', _TTNN) == ["load('models')"]
    distinct = _differing_finally_nest(12, 'load_1("models")', distinct=True)
    assert statements(distinct + '\nload_1("models")\n', _TTNN) == ["load_1('models')"]


def test_nested_finally_skips_a_second_visit_when_bindings_match():
    source = "pass"
    for _level in range(12):
        source = "try:\n    pass\nfinally:\n" + textwrap.indent(source, "    ")
    tree = ast.parse(source)

    class CountingCollector(chk._ImportCollector):
        def __init__(self):
            super().__init__(_TTNN)
            self.passes = 0

        def visit_Pass(self, node):
            self.passes += 1

    collector = CountingCollector()
    collector.visit(tree)
    assert collector.passes == 13
    assert (
        statements(
            """
        from importlib import import_module as load
        try:
            risky()
            load = fallback
        finally:
            try:
                pass
            finally:
                load("models")
        """,
            _TTNN,
        )
        == ["load('models')"]
    )


def test_notebook_timing_magic_payload_is_scanned():
    text = _notebook(
        [
            {"cell_type": "code", "source": "%time result = importlib.import_module('models')\n"},
            {"cell_type": "code", "source": "%timeit -n 1 import models\n"},
            {"cell_type": "code", "source": "if ready:\n    %timeit -n1 -r 2 -q import tests\n"},
            {"cell_type": "code", "source": "%timeit -qo from tests import helper\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == [
        "importlib.import_module('models')",
        "import models",
        "import tests",
        "from tests import helper",
    ]


def test_prun_magic_payload_is_scanned():
    text = _notebook(
        [
            {"cell_type": "code", "source": "%prun -q import models\n"},
            {"cell_type": "code", "source": "%prun -s cumulative import tests\n"},
            {"cell_type": "code", "source": "%%prun -q import models.foo\n"},
            {"cell_type": "code", "source": "if ready:\n    %prun -T stats.txt from tests import helper\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == [
        "import models",
        "import tests",
        "import models.foo",
        "from tests import helper",
    ]


def test_subprocess_python_cell_is_checked_without_kernel_bindings():
    text = _notebook(
        [
            {"cell_type": "code", "source": "from importlib import import_module as load\n"},
            {"cell_type": "code", "source": "%%python\nimport models\n"},
            {"cell_type": "code", "source": "%%python3 --no-raise-error\nimport tests\nload('models')\n"},
            {"cell_type": "code", "source": "load('tests.foo')\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    found = [statement for _lineno, _package, statement in hits]
    assert "import models" in found
    assert "import tests" in found
    assert "load('tests.foo')" in found
    assert "load('models')" not in found


def test_script_python_cell_is_checked_in_a_fresh_collector():
    text = _notebook(
        [
            {"cell_type": "code", "source": "from importlib import import_module as load\n"},
            {"cell_type": "code", "source": "%%script python\nimport models\n"},
            {"cell_type": "code", "source": "%%script python3\nimport tests\nload('models')\n"},
            {"cell_type": "code", "source": "%%script --bg --out captured python3\nimport models.foo\n"},
            {"cell_type": "code", "source": "%%script bash\nimport tests.hidden\n"},
            {"cell_type": "code", "source": "load('tests.foo')\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    found = [statement for _lineno, _package, statement in hits]
    assert "import models" in found
    assert "import tests" in found
    assert "import models.foo" in found
    assert "load('tests.foo')" in found
    assert "load('models')" not in found
    assert "import tests.hidden" not in found


def test_notebook_later_cell_rebind_does_not_hide_an_earlier_call():
    text = _notebook(
        [
            {
                "cell_type": "code",
                "source": [
                    "from importlib import import_module as load\n",
                    "def fetch():\n",
                    "    return load('models')\n",
                    "fetch()\n",
                ],
            },
            {"cell_type": "code", "source": "load = other\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == ["load('models')"]
    text = _notebook(
        [
            {"cell_type": "code", "source": "from importlib import import_module as load\nload = other\n"},
            {"cell_type": "code", "source": "def fetch():\n    return load('models')\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert hits == []


def test_indented_line_magic_keeps_the_block_valid():
    text = _notebook(
        [
            {"cell_type": "code", "source": "if ready:\n    %matplotlib inline\nimport models\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == ["import models"]


def test_notebook_function_sees_loader_imported_in_a_later_cell():
    text = _notebook(
        [
            {"cell_type": "code", "source": "def fetch():\n    return import_module('tests.foo')\n"},
            {"cell_type": "code", "source": "from importlib import import_module\n"},
        ]
    )
    hits, errors = chk._notebook_hits("models/example.ipynb", text, _MODELS)
    assert errors == []
    assert [(lineno, statement) for lineno, _package, statement in hits] == [((1, 2), "import_module('tests.foo')")]


def test_notebook_modulo_continuation_stays_python():
    text = _notebook(
        [
            {"cell_type": "code", "source": "remainder = (10\n    % 3)\nimport models\n"},
            {"cell_type": "code", "source": ["%time\n", "remainder = (10\n", "    % 3)\n"]},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == ["import models"]


def test_magic_assignment_preserves_the_target_and_scans_python():
    text = _notebook(
        [
            {"cell_type": "code", "source": "directory = %pwd\nimport models\n"},
            {
                "cell_type": "code",
                "source": "from importlib import import_module as load\nload = %time fallback\nload('tests')\n",
            },
            {"cell_type": "code", "source": "alias = %time __import__\nalias('models')\n"},
            {"cell_type": "code", "source": "saved = %time importlib.import_module\nsaved('tests.foo')\n"},
            {"cell_type": "code", "source": "timing = %timeit -n 1 __import__('models')\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == [
        "import models",
        "alias('models')",
        "saved('tests.foo')",
        "__import__('models')",
    ]


def test_notebook_commands_stay_outside_strings_and_continuations():
    text = _notebook(
        [
            {"cell_type": "code", "source": 'text = """\n!command"""\n%matplotlib inline\nimport models\n'},
            {"cell_type": "code", "source": "value = 100 \\\n%divisor\n%matplotlib inline\nimport tests\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == ["import models", "import tests"]


def test_notebook_shell_escape_is_not_an_import():
    text = _notebook(
        [
            {"cell_type": "code", "source": "!echo import models\n"},
            {"cell_type": "code", "source": "files = !ls\n"},
            {"cell_type": "code", "source": "if ready:\n    !echo import tests\n"},
        ]
    )
    hits, errors = chk._notebook_hits("models/example.ipynb", text, _MODELS)
    assert errors == []
    assert hits == []


def test_notebook_import_module_binding_survives_later_cells():
    text = _notebook(
        [
            {"cell_type": "code", "source": "from importlib import import_module\n"},
            {"cell_type": "code", "source": "import_module('tests.foo')\n"},
        ]
    )
    hits, errors = chk._notebook_hits("models/example.ipynb", text, _MODELS)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == ["import_module('tests.foo')"]


def test_notebook_help_expression_keeps_the_cell_valid():
    text = _notebook(
        [
            {"cell_type": "code", "source": "ttnn.open_device?\nimport models\n"},
            {"cell_type": "code", "source": "if ready:\n    ??ttnn.open_device\n"},
            {"cell_type": "code", "source": "import tests\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == ["import models", "import tests"]


def test_handwritten_timeit_marker_is_not_a_payload():
    assert statements('_tt_layering_timeit("import models")', _TTNN) == []
    assert statements('_tt_layering_timeit("this is not python")', _TTNN) == []
    text = _notebook(
        [
            {"cell_type": "code", "source": "%timeit import models\n_tt_layering_timeit('import tests')\n"},
            {"cell_type": "code", "source": "_tt_layering_timeit('not python')\nimport tests\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == ["import models", "import tests"]


def test_timeit_assignment_does_not_hide_a_loader():
    text = _notebook(
        [
            {
                "cell_type": "code",
                "source": "from importlib import import_module as load\n%timeit load = str\nload('models')\n",
            },
            {"cell_type": "code", "source": "%%timeit\nload = str\n"},
            {"cell_type": "code", "source": "load('tests.foo')\n"},
            {"cell_type": "code", "source": "%timeit load('models.bar')\n"},
            {"cell_type": "code", "source": "%%timeit -n 1\nimport tests\n"},
        ]
    )
    hits, errors = chk._notebook_hits("ttnn/example.ipynb", text, _TTNN)
    assert errors == []
    assert [statement for _lineno, _package, statement in hits] == [
        "load('models')",
        "load('tests.foo')",
        "load('models.bar')",
        "import tests",
    ]


def test_tracer_tutorial_notebook_has_no_layering_violation():
    path = chk._REPO_ROOT / "ttnn/tutorials/ttnn_tracer_model.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    markdown = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "markdown":
            continue
        source = cell.get("source", "")
        markdown.append("".join(source) if isinstance(source, list) else source)
    text = "\n".join(markdown)
    assert "TTNN_TUTORIALS_MODELS_CLIP_PATH" not in text
    assert "TTNN_TUTORIALS_MODELS_TRACER_PATH" in text
    assert "config_google_bert.json" in text
    assert "BertConfig" in text
    assert "BertSelfOutput" in text
    grouped, errors = chk.scan([str(path)])
    assert errors == []
    assert chk.messages_over_pin(grouped, chk.PINS) == []


def test_source_encoding_cookie_and_bom_are_accepted(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "ttnn").mkdir(parents=True)
    encoded = repo / "ttnn" / "encoded.py"
    encoded.write_bytes(b"# coding: latin-1\nimport models  # \xff\n")
    bom = repo / "ttnn" / "bom.py"
    bom.write_bytes(b"\xef\xbb\xbfimport tests\n")
    monkeypatch.setattr(chk, "_REPO_ROOT", repo)
    monkeypatch.setattr(chk, "_symlinks_for_targets", lambda targets: [])

    grouped, errors = chk.scan([str(encoded), str(bom)])
    assert errors == []
    found = [statement for hits in grouped.values() for _lineno, statement in hits]
    assert found == ["import models", "import tests"]


def test_hook_scans_changed_files_and_symlinks():
    body = hook_config._hook_body("check-import-layering")
    assert "pass_filenames: true" in body
    assert "pass_filenames: false" not in body
    assert "types: []" in body
    assert "types_or: [file, symlink]" in body


def test_hook_filter_covers_notebooks_and_symlink_targets():
    pattern = hook_config._files_regex("check-import-layering")
    assert pattern.search("ttnn/tutorials/ttnn_tracer_model.ipynb")
    assert pattern.search("models/demos/example.py")
    assert pattern.search("scripts/check_import_layering.py")
    assert pattern.search("scripts/python_imports.py")
    assert pattern.search("tests/didt/test_deepseek_v3_128k_matmul.py")
    assert pattern.search("tests/other/target_only.py")
    assert pattern.search("tests/tt_metal/tt_metal/test_example.py")
    assert pattern.search("tests/other/notes.txt")
    assert pattern.search("shared/adapter.inc")
    assert pattern.search("shared/adapter")
    external = False
    for path in chk._tracked_scan_paths():
        if not path.is_symlink():
            continue
        target = path.resolve().relative_to(chk._REPO_ROOT).as_posix()
        assert pattern.search(target), target
        if not target.startswith(("ttnn/", "models/")):
            external = True
    assert external


def _git(repo, *args):
    subprocess.check_call(["git", *args], cwd=repo)


@pytest.fixture
def isolated_git_env(monkeypatch):
    # A leaked GIT_INDEX_FILE would make git add rewrite the caller's index.
    monkeypatch.setenv("GIT_INDEX_FILE", os.path.abspath("not-the-caller-index"))
    names = subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True)
    for name in names.splitlines():
        if name:
            monkeypatch.delenv(name, raising=False)
    assert "GIT_INDEX_FILE" not in os.environ


def test_full_scan_lists_tracked_files_in_a_temporary_repository(tmp_path, monkeypatch, isolated_git_env):
    repo = tmp_path / "repo"
    (repo / "ttnn").mkdir(parents=True)
    (repo / "models").mkdir()
    (repo / "tests").mkdir()
    tracked = repo / "ttnn" / "tracked.py"
    tracked.write_text("x = 1\n", encoding="utf-8")
    other = repo / "ttnn" / "other.py"
    other.write_text("import models\n", encoding="utf-8")
    (repo / "models" / "tracked.ipynb").write_text("{}\n", encoding="utf-8")
    (repo / "ttnn" / "note.txt").write_text("import models\n", encoding="utf-8")
    (repo / ".gitignore").write_text("ttnn/build/\n", encoding="utf-8")
    target = repo / "tests" / "target.py"
    target.write_text("import tests\n", encoding="utf-8")
    link = repo / "models" / "link.py"
    link.symlink_to("../tests/target.py")
    _git(repo, "init", "-q")
    _git(
        repo,
        "add",
        "--",
        "ttnn/tracked.py",
        "ttnn/other.py",
        "ttnn/note.txt",
        "models/tracked.ipynb",
        "models/link.py",
        "tests/target.py",
        ".gitignore",
    )
    ignored_dir = repo / "ttnn" / "build"
    ignored_dir.mkdir()
    (ignored_dir / "_import_layering_ignored.py").write_text("import models\n", encoding="utf-8")
    (repo / "ttnn" / "_import_layering_untracked.py").write_text("import models\n", encoding="utf-8")
    monkeypatch.setattr(chk, "_REPO_ROOT", repo)

    def listed(argv):
        paths = chk._iter_paths(argv)
        assert paths is not None
        return [chk._rel(path) for path in paths]

    full = listed([])
    assert "ttnn/tracked.py" in full
    assert "ttnn/other.py" in full
    assert "models/tracked.ipynb" in full
    assert "models/link.py" in full
    assert "ttnn/note.txt" not in full
    assert "ttnn/_import_layering_untracked.py" not in full
    assert "ttnn/build/_import_layering_ignored.py" not in full
    assert "tests/target.py" not in full

    staged = repo / "models" / "staged.py"
    staged.write_text("x = 1\n", encoding="utf-8")
    assert "models/staged.py" not in listed([])
    _git(repo, "add", "--", "models/staged.py")
    assert "models/staged.py" in listed([])

    assert listed([str(tracked)]) == ["ttnn/tracked.py"]
    assert listed([str(link)]) == ["models/link.py"]
    assert listed([str(target)]) == ["models/link.py"]
    unrelated = repo / "tests" / "unrelated.py"
    unrelated.write_text("import tests\n", encoding="utf-8")
    assert listed([str(unrelated)]) == []

    grouped, errors = chk.scan([str(tracked)])
    assert errors == []
    assert chk.messages_over_pin(grouped, {}) == []
    grouped, errors = chk.scan([str(other)])
    assert errors == []
    assert any("import models" in message for message in chk.messages_over_pin(grouped, {}))
    grouped, errors = chk.scan([str(link)])
    assert errors == []
    assert any(message.startswith("models/link.py") for message in chk.messages_over_pin(grouped, {}))

    script = os.path.abspath(chk.__file__)
    audited = listed([script])
    assert "ttnn/other.py" in audited
    assert "ttnn/_import_layering_untracked.py" not in audited
    assert "ttnn/other.py" in listed([os.path.abspath(python_imports.__file__)])


def test_in_tree_symlink_target_is_checked_under_the_link_rules(tmp_path, monkeypatch, isolated_git_env):
    repo = tmp_path / "repo"
    (repo / "ttnn").mkdir(parents=True)
    (repo / "models").mkdir()
    target = repo / "models" / "shared.py"
    target.write_text("import models\nimport tests\n", encoding="utf-8")
    link = repo / "ttnn" / "shared.py"
    link.symlink_to("../models/shared.py")
    notes = repo / "ttnn" / "notes.txt"
    notes.symlink_to("../models/shared.py")
    _git(repo, "init", "-q")
    _git(repo, "add", "--", "models/shared.py", "ttnn/shared.py", "ttnn/notes.txt")
    monkeypatch.setattr(chk, "_REPO_ROOT", repo)

    paths = chk._iter_paths([str(target)])
    assert paths is not None
    rels = [chk._rel(path) for path in paths]
    assert rels == ["models/shared.py", "ttnn/shared.py"]
    assert "ttnn/notes.txt" not in rels
    full = chk._iter_paths([])
    assert full is not None
    assert "ttnn/notes.txt" not in [chk._rel(path) for path in full]

    grouped, errors = chk.scan([str(target)])
    assert errors == []
    messages = chk.messages_over_pin(grouped, {})
    assert "ttnn/shared.py:1: import models" in messages
    assert "models/shared.py:2: import tests" in messages
    assert "ttnn/shared.py:2: import tests" in messages
    assert not any(message.startswith("models/shared.py") and "import models" in message for message in messages)


def test_symlink_target_of_any_suffix_is_checked_through_the_link(tmp_path, monkeypatch, isolated_git_env):
    repo = tmp_path / "repo"
    (repo / "ttnn").mkdir(parents=True)
    (repo / "models").mkdir()
    shared = repo / "shared"
    shared.mkdir()
    included = shared / "adapter.inc"
    included.write_text("import models\n", encoding="utf-8")
    current = shared / "current"
    current.symlink_to("adapter.inc")
    link = repo / "ttnn" / "adapter.py"
    link.symlink_to("../shared/current")
    _git(repo, "init", "-q")
    _git(repo, "add", "--", "ttnn/adapter.py")
    monkeypatch.setattr(chk, "_REPO_ROOT", repo)

    def listed(argv):
        paths = chk._iter_paths(argv)
        assert paths is not None
        return [chk._rel(path) for path in paths]

    assert listed([str(included)]) == ["ttnn/adapter.py"]
    assert listed([str(current)]) == ["ttnn/adapter.py"]
    assert "shared/adapter.inc" not in listed([])
    assert "ttnn/adapter.py" in listed([])
    grouped, errors = chk.scan([str(included)])
    assert errors == []
    messages = chk.messages_over_pin(grouped, {})
    assert any(message.startswith("ttnn/adapter.py") and "import models" in message for message in messages)

    other = shared / "other.inc"
    other.write_text("import tests\n", encoding="utf-8")
    current.unlink()
    current.symlink_to("other.inc")
    grouped, errors = chk.scan([str(current)])
    assert errors == []
    messages = chk.messages_over_pin(grouped, {})
    assert any(message.startswith("ttnn/adapter.py") and "import tests" in message for message in messages)
    assert not any("import models" in message for message in messages)


def test_symlink_outside_the_checkout_or_not_a_regular_file_is_not_read(tmp_path, monkeypatch, isolated_git_env):
    repo = tmp_path / "repo"
    (repo / "models").mkdir(parents=True)
    (repo / "ttnn").mkdir()
    (repo / "tests").mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("import tests\n", encoding="utf-8")
    external = repo / "models" / "external.py"
    external.symlink_to(outside)
    target = repo / "tests" / "target.py"
    target.write_text("import tests\n", encoding="utf-8")
    internal = repo / "models" / "internal.py"
    internal.symlink_to("../tests/target.py")
    fifo = repo / "tests" / "pipe"
    os.mkfifo(fifo)
    piped = repo / "models" / "piped.py"
    piped.symlink_to("../tests/pipe")
    nested = repo / "models" / "nested.py"
    nested.symlink_to("../tests")
    _git(repo, "init", "-q")
    _git(
        repo,
        "add",
        "--",
        "models/external.py",
        "models/internal.py",
        "models/piped.py",
        "models/nested.py",
        "tests/target.py",
    )
    monkeypatch.setattr(chk, "_REPO_ROOT", repo)

    grouped, errors = chk.scan([])
    assert errors == []
    messages = chk.messages_over_pin(grouped, {})
    assert any(message.startswith("models/internal.py") for message in messages)
    assert not any("external.py" in message for message in messages)
    assert not any("piped.py" in message for message in messages)
    assert not any("nested.py" in message for message in messages)


def test_symlink_cycle_is_skipped_instead_of_raising(tmp_path, monkeypatch, isolated_git_env):
    repo = tmp_path / "repo"
    (repo / "models").mkdir(parents=True)
    (repo / "ttnn").mkdir()
    left = repo / "models" / "left.py"
    right = repo / "models" / "right.py"
    left.symlink_to("right.py")
    right.symlink_to("left.py")
    good = repo / "models" / "good.py"
    good.write_text("import tests\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "--", "models/left.py", "models/right.py", "models/good.py")
    monkeypatch.setattr(chk, "_REPO_ROOT", repo)

    assert chk._regular_file_in_checkout(left) is False
    assert chk._requests_full_audit([str(left)]) is False
    assert chk._requests_full_audit([str(left), os.path.abspath(chk.__file__)]) is True
    assert chk._symlinks_for_targets([left]) == []
    assert chk._symlinks_for_targets([good]) == []

    grouped, errors = chk.scan([])
    assert errors == []
    messages = chk.messages_over_pin(grouped, {})
    assert any(message.startswith("models/good.py") and "import tests" in message for message in messages)
    assert not any("left.py" in message or "right.py" in message for message in messages)

    grouped, errors = chk.scan([str(left), str(good)])
    assert errors == []
    messages = chk.messages_over_pin(grouped, {})
    assert any(message.startswith("models/good.py") for message in messages)
    assert not any("left.py" in message for message in messages)
