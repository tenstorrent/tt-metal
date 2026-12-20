# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run the port's CPU checks in a fresh process without loading a device runtime."""

import importlib
import inspect
import sys
import unittest
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1]
DEVICE_MODULES = ("ttnn", "_ttnn", "tt_lib")


class DeviceGuard:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname.partition(".")[0] in DEVICE_MODULES:
            raise RuntimeError(f"Device dependency in CPU checks: {fullname}")


def main():
    if any(name in sys.modules for name in DEVICE_MODULES):
        raise RuntimeError("Start a fresh process to run CPU checks")
    sys.meta_path.insert(0, DeviceGuard())
    suite = unittest.TestSuite()
    # The evaluation driver also runs as a script in its own directory.
    for folder in ("reference", "tests", "tt/attention", "evals", "serving"):
        if folder == "evals":
            sys.path.insert(0, str(MODEL / folder))
        for path in sorted((MODEL / folder).glob("test_*.py")):
            relative = ".".join(path.relative_to(MODEL).with_suffix("").parts)
            module = importlib.import_module(f"models.autoports.{MODEL.name}.{relative}")
            tests = unittest.defaultTestLoader.loadTestsFromModule(module)
            for name, obj in inspect.getmembers(module, inspect.isfunction):
                if name.startswith("test_") and obj.__module__ == module.__name__:
                    tests.addTest(unittest.FunctionTestCase(obj))
            if not tests.countTestCases():
                raise RuntimeError(f"No tests discovered in {path}")
            suite.addTests(tests)
    if not suite.countTestCases():
        raise RuntimeError("Empty CPU test suite")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
