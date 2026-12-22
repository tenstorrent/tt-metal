# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host tests for tt-train/tools/tokenize_folder.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MODULE_PATH = _REPO_ROOT / "tt-train" / "tools" / "tokenize_folder.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("tokenize_folder", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_merge_into_one_file_preserves_indentation(tmp_path):
    module = _load_module()
    src = tmp_path / "source.py"
    src.write_text("def f():\n    x  =\t1  \n\treturn x\t\n", encoding="utf-8")
    out = tmp_path / "merged.txt"

    module.merge_into_one_file([src], out)

    assert out.read_text(encoding="utf-8") == "def f():\n    x  =\t1\n\treturn x\n"
