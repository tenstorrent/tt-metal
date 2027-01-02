# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the scope-sensitive torch import check."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_ttnn_test_imports as ttnn_runner  # noqa: E402
import python_imports as imports  # noqa: E402
import validate_no_global_torch_imports as chk  # noqa: E402


def statements(source):
    tree = imports.parse_python(source, "sample.py")
    return [statement for _lineno, statement in chk.violations_in_tree(tree)]


def test_only_module_scope_torch_imports_are_rejected():
    assert statements("import torch") == ["import torch"]
    assert statements("import torch, numpy") == ["import torch"]
    assert statements("from torch import nn") == ["from torch import ..."]
    # A submodule import loads torch as well.
    assert statements("import torch.nn as nn") == ["import torch.nn"]
    assert statements("import torch.distributed") == ["import torch.distributed"]
    assert statements("from torch.nn.functional import relu") == ["from torch.nn.functional import ..."]
    assert statements("import torchvision\nfrom torchtune import models") == []
    assert statements("from . import torch") == []
    assert statements("async def load():\n    import torch.nn\n    from torch.nn import Linear") == []
    assert (
        statements(
            """
def load():
    import torch
    from torch import nn
import torch
"""
        )
        == ["import torch"]
    )
    assert (
        statements(
            """
class Box:
    import torch
"""
        )
        == []
    )
    assert statements("import os\nimport torch\n") == ["import torch"]


def test_context_free_extraction_is_not_the_torch_rule():
    source = "def load():\n    import torch\n"
    tree = imports.parse_python(source, "sample.py")
    assert chk.violations_in_tree(tree) == []
    assert list(imports.iter_static_imports(tree)) == [
        imports.StaticImport(2, 0, None, (imports.ImportAlias("torch", None),))
    ]


def test_torch_rule_stays_out_of_the_ttnn_test_runner():
    text = open(ttnn_runner.__file__, encoding="utf-8").read()
    assert "validate_no_global_torch_imports" not in text
    assert "TorchImportVisitor" not in text


def _repo(tmp_path):
    repo = tmp_path / "repo"
    ttnn = repo / "ttnn" / "ttnn"
    ttnn.mkdir(parents=True)
    scripts = repo / "scripts"
    scripts.mkdir()
    script = scripts / "validate_no_global_torch_imports.py"
    loader = scripts / "python_imports.py"
    runner = scripts / "check_ttnn_test_imports.py"
    for path in (script, loader, runner):
        path.write_text("# checker\n", encoding="utf-8")
    return repo, ttnn, script, loader, runner


def _bind(monkeypatch, repo, ttnn, script, loader):
    monkeypatch.setattr(chk, "_REPO_ROOT", repo)
    monkeypatch.setattr(chk, "TTNN_DIR", ttnn)
    monkeypatch.setattr(chk, "_SCRIPT", script.resolve())
    monkeypatch.setattr(chk, "_SHARED_LOADER", loader.resolve())


def test_loader_accepts_a_coding_cookie_and_a_bom(tmp_path, monkeypatch):
    repo, ttnn, script, loader, _runner = _repo(tmp_path)
    encoded = ttnn / "encoded.py"
    encoded.write_bytes(b"# coding: latin-1\nimport torch  # \xff\n")
    bom = ttnn / "bom.py"
    bom.write_bytes(b"\xef\xbb\xbfimport torch\n")
    broken = ttnn / "broken.py"
    broken.write_bytes(b"\xff\xfe")
    _bind(monkeypatch, repo, ttnn, script, loader)

    assert chk.violations_in(encoded) == ["ttnn/ttnn/encoded.py:2: import torch"]
    assert chk.violations_in(bom) == ["ttnn/ttnn/bom.py:1: import torch"]
    assert chk.violations_in(broken)[0].startswith("ttnn/ttnn/broken.py:1: failed to parse")


def test_exceptions_stay_allowed_and_changed_files_do_not_audit_the_tree(tmp_path, monkeypatch, capsys):
    repo, ttnn, script, loader, runner = _repo(tmp_path)
    keep = ttnn / "keep.py"
    keep.write_text("x = 1\n", encoding="utf-8")
    other = ttnn / "ops" / "other.py"
    other.parent.mkdir()
    other.write_text("import torch\n", encoding="utf-8")
    example = ttnn / "examples" / "usage" / "sample.py"
    example.parent.mkdir(parents=True)
    example.write_text("import torch\n", encoding="utf-8")
    preprocess = ttnn / "model_preprocessing.py"
    preprocess.write_text("import torch\n", encoding="utf-8")
    tracer = ttnn / "torch_tracer.py"
    tracer.write_text("from torch import nn\n", encoding="utf-8")
    outside = repo / "tests" / "ttnn" / "unit_tests" / "uses_torch.py"
    outside.parent.mkdir(parents=True)
    outside.write_text("import torch\n", encoding="utf-8")
    notes = ttnn / "notes.txt"
    notes.write_text("import torch\n", encoding="utf-8")
    _bind(monkeypatch, repo, ttnn, script, loader)
    monkeypatch.chdir(repo)

    assert chk.paths_to_check([str(keep)]) == [keep]
    assert chk.paths_to_check(["ttnn/ttnn/keep.py"]) == [keep]
    assert chk.paths_to_check([str(example), str(preprocess), str(tracer), str(outside), str(notes)]) == []
    assert chk.main([str(keep)]) == 0
    assert "in the given files." in capsys.readouterr().out

    assert chk.main([str(example)]) == 0
    assert "in the given files." in capsys.readouterr().out
    assert chk.main([str(runner)]) == 0
    assert "in the given files." in capsys.readouterr().out

    full = chk.paths_to_check([])
    assert keep in full
    assert other in full
    assert example not in full
    assert preprocess not in full
    assert tracer not in full
    assert chk.paths_to_check([str(script)]) == full
    assert chk.paths_to_check(["scripts/python_imports.py"]) == full
    assert chk.paths_to_check([str(keep), str(loader)]) == full
    assert chk.main([str(other)]) == 1
    reported = capsys.readouterr().out
    assert reported == "Global torch imports found:\nttnn/ttnn/ops/other.py:1: import torch\n"
    assert chk.main([]) == 1
    assert "ttnn/ttnn/ops/other.py:1: import torch" in capsys.readouterr().out


def test_relative_cli_path_uses_the_callers_directory(tmp_path, monkeypatch, capsys):
    repo, ttnn, script, loader, _runner = _repo(tmp_path)
    pool = ttnn / "operations" / "pool.py"
    pool.parent.mkdir()
    pool.write_text("import torch\n", encoding="utf-8")
    _bind(monkeypatch, repo, ttnn, script, loader)
    monkeypatch.chdir(ttnn)

    assert chk.paths_to_check(["operations/pool.py"]) == [pool]
    assert chk.main(["operations/pool.py"]) == 1
    assert "ttnn/ttnn/operations/pool.py:1: import torch" in capsys.readouterr().out
    assert chk.paths_to_check(["ttnn/ttnn/operations/pool.py"]) == []
