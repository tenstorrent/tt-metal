# SPDX-License-Identifier: Apache-2.0
"""Run a served comparison with the B1 shared W1 reader and rounded shadows."""

import os
import runpy
import sys


def main():
    all_batches = sys.argv[1:2] == ["--all-batches"]
    if all_batches:
        sys.argv.pop(1)
    if len(sys.argv) < 2 or sys.argv[1] not in {
        "sweep",
        "spec_sweep",
        "check_packed",
        "trajectory",
        "routes",
        "evaluate",
        "accuracy",
    }:
        raise ValueError("Select a served validation module")
    os.environ["NEMO_BFP8_W1"] = "2" if all_batches else "1"
    sys.argv.pop(0)
    runpy.run_module(f"{__package__}.{sys.argv[0]}", run_name="__main__")


if __name__ == "__main__":
    main()
