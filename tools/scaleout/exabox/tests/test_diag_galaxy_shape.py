#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""galaxy/chunk_load.py --shape, galaxy/drop_shapes.py and galaxy/fabric_repro.py --beat/--hw, deviceless.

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

import drop_shapes as ds  # noqa: E402


def run(prog, *argv):
    with tempfile.TemporaryDirectory() as tmp:
        beat = ["--beat", str(Path(tmp) / "beat")] if prog == "chunk_load.py" else []
        p = subprocess.run(
            [sys.executable, "-I", str(GALAXY / prog), "--rows", str(Path(tmp) / "rows"), *beat, *argv],
            capture_output=True,
            text=True,
            timeout=120,
        )
    return p.returncode, p.stderr


class TestShapeArguments(unittest.TestCase):
    def test_every_shape_override_is_a_chunk_load_flag(self):
        src = (GALAXY / "chunk_load.py").read_text()
        for name, s in ds.SHAPES.items():
            for k in s["args"]:
                self.assertIn(f'"--{k.replace("_", "-")}"', src, f"{name}: {k}")

    def test_per_tray_shape_needs_trays(self):
        rc, err = run("chunk_load.py", "--shape", "h3-replay")
        self.assertEqual(rc, 2)
        self.assertIn("needs --trays", err)

    def test_unknown_shape_and_unloaded_target_tray(self):
        rc, err = run("chunk_load.py", "--shape", "nope", "--trays", "2")
        self.assertEqual((rc, "--shape takes" in err), (2, True))
        rc, err = run("chunk_load.py", "--shape", "weights", "--trays", "2", "--shape-tray", "3")
        self.assertEqual((rc, "tray 3 is not loaded" in err), (2, True))

    def test_env_lists_the_cli_env_and_minutes_is_gone(self):
        """env() names the shape in the env the CLI prints; minutes() has no caller and is gone."""
        self.assertIn("FLEET_BUSBAR_SHAPE=h3-replay", ds.env("h3-replay"))
        src = (GALAXY / "drop_shapes.py").read_text()
        self.assertNotIn("def minutes(", src)

    def test_state_is_seeded_and_parts_split_by_tray(self):
        a = ds.Shape("h3-replay", (1, 2), 2, 3290)
        b = ds.Shape("h3-replay", (1, 2), 2, 3290)
        self.assertEqual([a.state(t) for t in range(30)], [b.state(t) for t in range(30)])
        im = ds.Shape("imbalance", (1, 2, 3, 4), 2)
        self.assertEqual(im.parts(0.0, ("heavy", "dram"))["heavy"], (2,))
        self.assertEqual(im.parts(0.0, ("heavy", "dram"))["dram"], (1, 3, 4))
        self.assertIsNone(ds.Shape("weights", (1, 2)).parts(0.0, ("heavy",))["heavy"])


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
