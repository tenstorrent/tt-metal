# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Without the plugin the serving loop's tests are skipped with the reason, and nothing else is hidden.

A copy of this tree's ``fused/conftest.py`` and ``fused/serve/_plugin.py`` in an empty directory (no plugin beside
it, HY4_PLUGIN unset), with three test modules: one that imports the finder as the shims do, one that imports the
first, and one whose import fails for another reason. pytest runs on them in a process of its own. Where the plugin
is INSTALLED in this environment (the vLLM one) the finder finds it wherever the tree is, and this test has nothing
to show: skipped.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

FUSED = Path(__file__).resolve().parents[2]
PACKAGE = "models/experimental/hy4_preview/fused"


def test_modules_that_need_the_plugin_are_skipped_without_it(tmp_path):
    tree = tmp_path / "beside" / "tree"  # (the finder looks beside the tree and beside its parent: both in here)
    fused = tree / PACKAGE
    tests = fused / "serve" / "tests"
    tests.mkdir(parents=True)
    for d in [tests, *tests.parents][: len(Path(PACKAGE).parts) + 2]:  # (regular packages up to the tree's models/)
        (d / "__init__.py").write_text("")
    shutil.copy(FUSED / "conftest.py", fused / "conftest.py")
    shutil.copy(FUSED / "serve" / "_plugin.py", fused / "serve" / "_plugin.py")
    module = PACKAGE.replace("/", ".")
    (tests / "test_direct.py").write_text(f"from {module}.serve import _plugin\n\n\ndef test_a():\n    pass\n")
    (tests / "test_through.py").write_text(
        f"from {module}.serve.tests import test_direct  # noqa: F401\n\n\ndef test_b():\n    pass\n"
    )
    (tests / "test_other.py").write_text("import a_module_that_is_nowhere  # noqa: F401\n\n\ndef test_c():\n    pass\n")
    (tests / "test_plain.py").write_text("def test_d():\n    pass\n")
    env = {k: v for k, v in os.environ.items() if k not in ("HY4_PLUGIN", "PYTHONPATH")}
    env["PYTHONPATH"] = str(tree)
    probe = "import importlib.util as u; print(u.find_spec('vllm_tt_plugin') is not None)"
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    found = subprocess.run([sys.executable, "-c", probe], cwd=fused, env=env, capture_output=True, text=True)
    if found.stdout.strip() != "False":
        pytest.skip("vllm_tt_plugin is installed in this environment: the finder finds it from any tree")
    # bearer:disable python_lang_os_command_injection
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "--continue-on-collection-errors"]
        + ["--rootdir", str(fused), str(tests)],
        cwd=fused,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = run.stdout + run.stderr
    skipped = [line for line in out.splitlines() if line.startswith("SKIPPED")]
    assert len(skipped) == 2 and all("vllm-tt-plugin-hy4" in s and "HY4_PLUGIN" in s for s in skipped), out
    assert {s.split("]")[1].split(":")[0].strip().rsplit("/", 1)[-1] for s in skipped} == {
        "test_direct.py",
        "test_through.py",
    }, out
    assert "1 passed" in out and "2 skipped" in out and "1 error" in out, out  # (test_plain; the two; test_other)
    assert "a_module_that_is_nowhere" in out, out
