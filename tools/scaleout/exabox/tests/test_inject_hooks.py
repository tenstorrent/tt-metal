#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""The TRAY_INJECT hooks reach the verdict (G3 DRAM read/write check) and chunk_load's nested helpers that are handed
to other code as values return something. Deviceless."""

from __future__ import annotations

import ast
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
GALAXY = TESTS_DIR.parent / "health_check_test_suite" / "galaxy"
sys.path.insert(0, str(GALAXY.parent))
sys.path.insert(0, str(GALAXY))


class TestG3Inject(unittest.TestCase):
    def test_the_named_chip_fails_and_the_others_do_not(self):
        try:
            import torch
        except ImportError:
            self.skipTest("no torch")
        import numeric_dram as nd

        chips = {i: {"pci": f"0000:{0x81 + i:02x}:00.0", "tray": 1} for i in range(3)}

        def burst(ttnn, torch_, mesh, on_check, *a, **kw):
            gold = torch.zeros(64 * 64, dtype=torch.int16)
            on_check([gold.clone() for _ in chips], gold, 1.0)
            return {}

        with (
            mock.patch.object(nd, "M", 64),
            mock.patch.object(nd, "N", 64),
            mock.patch.object(nd, "rw_burst", burst),
            mock.patch.dict(os.environ, {"TRAY_INJECT": "check=G3,bdf=82:00.0"}),
        ):
            r = nd.rw_check(None, torch, None, chips, 1, 1, nb=8)
        self.assertEqual({i: c["bad_checks"] for i, c in r["chips"].items()}, {"0": 0, "1": 1, "2": 0})


class TestPhysReturns(unittest.TestCase):
    def test_the_translator_handed_to_add_phys_ends_in_a_return(self):
        """phys() lost its return when other defs were inserted before its last lines; add_phys swallowed the error and
        every numeric FAIL location lost its translated worker core."""
        tree = ast.parse((GALAXY / "chunk_load.py").read_text())
        fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        given = {
            a.id
            for c in ast.walk(tree)
            if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "add_phys"
            for a in c.args
            if isinstance(a, ast.Name)
        }
        self.assertEqual(given, {"phys"})
        self.assertIsInstance(fns["phys"].body[-1], ast.Return)


if __name__ == "__main__":
    unittest.main()
