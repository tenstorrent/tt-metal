#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""galaxy/fabric_repro.py --beat/--hw, deviceless.

The programs parse their arguments before they import ttnn, so a bad argument exits 2 with no device opened.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

GALAXY = Path(__file__).resolve().parents[1] / "health_check_test_suite" / "galaxy"
sys.path.insert(0, str(GALAXY))


def run(prog, *argv):
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run(
            [sys.executable, "-I", str(GALAXY / prog), "--rows", str(Path(tmp) / "rows"), *argv],
            capture_output=True,
            text=True,
            timeout=120,
        )
    return p.returncode, p.stderr


class TestFabricRepro(unittest.TestCase):
    def test_hw_must_be_multiples_of_32(self):
        for bad in ("100,32", "0,32", "32", "a,b"):
            with self.subTest(bad):
                rc, err = run("fabric_repro.py", "--hw", bad)
                self.assertEqual(rc, 2)
                self.assertIn("--hw:", err)

    def test_beat_writes_atomically_and_is_optional(self):
        tree = ast.parse((GALAXY / "fabric_repro.py").read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "beat")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "beat"
            ns = {"a": type("A", (), {"beat": str(path)})(), "time": time, "os": __import__("os")}
            exec(compile(ast.Module([fn], []), "beat", "exec"), ns)
            ns["beat"]("launch 3")
            self.assertTrue(path.read_text().startswith("launch 3 "))
            self.assertFalse(Path(str(path) + ".tmp").exists())
            ns["a"].beat = None
            path.unlink()
            ns["beat"]("done 3")
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
