#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Each diag test file passes in a process of its own: a cache or fake that one file leaves behind (the sudo list
that ``raw_argv`` reads once per process) must not be what another file's tests rely on. Each runs with a sudo and
ipmitool first on PATH that leave a mark if called: conftest's fakes must keep every test off the host's own."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent


class TestRunAlone(unittest.TestCase):
    def test_each_diag_test_file_passes_alone(self):
        files = sorted(p for p in TESTS_DIR.glob("test_diag_*.py") if p != Path(__file__).resolve())
        self.assertTrue(files)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        host, called = Path(tmp.name), Path(tmp.name) / "called"
        for name in ("sudo", "ipmitool"):
            (host / name).write_text(f'#!/bin/sh\necho "$PYTEST_CURRENT_TEST {name} $*" >> {called}\nexit 97\n')
            (host / name).chmod(0o755)
        env = {**os.environ, "PATH": f"{host}{os.pathsep}{os.environ['PATH']}"}

        def run(path):
            root = str(TESTS_DIR.parent)
            cmd = [sys.executable, "-m", "pytest", "--rootdir", root, "--confcutdir", root, "-q", "-x", str(path)]
            cp = subprocess.run(cmd, cwd=TESTS_DIR.parent, env=env, capture_output=True, text=True, timeout=600)
            return path.name, cp.returncode, cp.stdout[-600:]

        with ThreadPoolExecutor(max_workers=8) as pool:
            failed = [(n, out) for n, rc, out in pool.map(run, files) if rc != 0]
        self.assertFalse(called.exists() and called.read_text(), "these tests reached the host's sudo or ipmitool")
        self.assertEqual(failed, [], "these files fail when run alone")


if __name__ == "__main__":
    unittest.main()
