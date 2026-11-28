# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t960: did any function body the two commits edit change between two commits of ltx-rt? CPU only, reads git.

Run (in a checkout): python3 -I tt-project/t960/bodies960.py <old base> <new tip>
Exit 0 when the bodies are the same in both; 1 and the names when one differs (coordinator rule, 05:00 PST 11-28:
then the 12-shape job reruns).
"""
import ast
import subprocess
import sys

DIR = "models/tt_dit/pipelines/minimax_h3/"
EDITED = {"pipeline_minimax_h3.py": ("_requested_sol_schedule", "_sol_preset"),
          "pipeline_minimax_h3_turbo.py": ("_sol_preset",), "policy.py": ("sol_schedule",)}


def bodies(rev, name, functions):
    tree = ast.parse(subprocess.run(["git", "show", f"{rev}:{DIR}{name}"], check=True, capture_output=True, text=True).stdout)
    return {f: [ast.dump(n) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == f] for f in functions}


old, new = sys.argv[1:3]
changed = [f"{name}:{f}" for name, functions in EDITED.items()
           for f in functions if bodies(old, name, functions)[f] != bodies(new, name, functions)[f]]
print("changed: " + ", ".join(changed) if changed else "the edited function bodies are the same in both")
sys.exit(1 if changed else 0)
