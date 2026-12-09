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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_import_layering as chk  # noqa: E402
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


def test_tracer_tutorial_notebook_has_no_layering_violation():
    path = chk._REPO_ROOT / "ttnn/tutorials/ttnn_tracer_model.ipynb"
    grouped, errors = chk.scan([str(path)])
    assert errors == []
    assert chk.messages_over_pin(grouped, chk.PINS) == []


def test_hook_filter_covers_notebooks_and_symlink_targets():
    pattern = hook_config._files_regex("check-import-layering")
    assert pattern.search("ttnn/tutorials/ttnn_tracer_model.ipynb")
    assert pattern.search("models/demos/example.py")
    assert pattern.search("scripts/check_import_layering.py")
    assert not pattern.search("tests/ttnn/unit_tests/test_example.py")
    external = False
    for path in chk._tracked_scan_paths():
        if not path.is_symlink():
            continue
        target = path.resolve().relative_to(chk._REPO_ROOT).as_posix()
        assert pattern.search(target), target
        if not target.startswith(("ttnn/", "models/")):
            external = True
    assert external


def test_full_scan_lists_tracked_python_and_notebooks_only():
    scratch = chk._REPO_ROOT / "ttnn" / "_import_layering_untracked.py"
    ignored_dir = chk._REPO_ROOT / "ttnn" / "build"
    ignored = ignored_dir / "_import_layering_ignored.py"
    created_build = not ignored_dir.exists()
    ignored_dir.mkdir(parents=True, exist_ok=True)
    scratch.write_text("import models\n", encoding="utf-8")
    ignored.write_text("import models\n", encoding="utf-8")
    try:
        listed = [chk._rel(path) for path in chk._iter_paths([])]
        assert "ttnn/_import_layering_untracked.py" not in listed
        assert "ttnn/build/_import_layering_ignored.py" not in listed
        output = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "ttnn", "models"],
            cwd=chk._REPO_ROOT,
        )
        expected = sorted(raw.decode() for raw in output.split(b"\0") if raw.endswith((b".py", b".ipynb")))
        assert listed == expected
    finally:
        scratch.unlink(missing_ok=True)
        ignored.unlink(missing_ok=True)
        if created_build:
            ignored_dir.rmdir()
