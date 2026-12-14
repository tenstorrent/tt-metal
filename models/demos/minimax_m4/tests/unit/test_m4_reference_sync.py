# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the vendored reference (reference/m4ref) still matches the shared contract decode vendors too.

Compares every top-level function, class and assignment by AST, so formatting (black) and import order (isort) do
not matter. Allowed differences: DEFAULT_CONFIG (in-tree config) and the module docstrings. Skips when the shared
copy (M4_SHARED_M4REF, default /data/handrews/minimax-m4/shared/m4ref) is not on this machine, e.g. in CI.
RELEASE-DAY: drop this test if the vendored synthetic contract is retired.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

VENDORED = Path(__file__).resolve().parents[2] / "reference" / "m4ref"
SHARED = Path(os.environ.get("M4_SHARED_M4REF", "/data/handrews/minimax-m4/shared/m4ref"))
FILES = ("config.py", "model.py", "weights.py", "selfcheck.py", "__init__.py", "keymap_dequant.py", "fold.py")
ALLOWED = {"DEFAULT_CONFIG"}
ALLOWED_EXTRA = {"config.py": {"import os"}}  # the vendored DEFAULT_CONFIG reads M4_CONFIG


def _defs(path: Path) -> dict:
    tree = ast.parse(path.read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            out[node.name] = ast.dump(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            if names and not set(names) & ALLOWED:
                out["=" + ",".join(names)] = ast.dump(node)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                out[f"from {'.' * node.level}{node.module} import {a.name}"] = a.asname or ""
        elif isinstance(node, ast.Import):
            for a in node.names:
                out[f"import {a.name}"] = a.asname or ""
    return out


@pytest.mark.skipif(not SHARED.is_dir(), reason=f"shared m4ref not present ({SHARED})")
@pytest.mark.parametrize("name", FILES)
def test_vendored_matches_shared(name):
    a, b = _defs(VENDORED / name), _defs(SHARED / name)
    only_v = sorted(set(a) - set(b) - ALLOWED_EXTRA.get(name, set()))
    # imports only in shared: autoflake drops unused ones from the vendored copy (a needed one would NameError)
    only_s = sorted(k for k in set(b) - set(a) if not k.startswith(("from ", "import ")))
    changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
    assert not (only_v or only_s or changed), (
        f"{name}: vendored m4ref drifted from shared (only vendored {only_v[:4]}, only shared {only_s[:4]}, "
        f"changed {changed[:4]}). Re-vendor (and tell decode: both copies must stay identical)."
    )
