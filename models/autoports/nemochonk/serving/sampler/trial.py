# SPDX-License-Identifier: Apache-2.0
"""Select the exact signed-word scan for a device probe or trajectory benchmark."""

import argparse
import runpy
import sys

from .device import Sampler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy", action="store_true", help="Run the original full ordered scan as the timing control")
    p.add_argument("target", choices=("serving.sampler.probe", "serving.sampler.check_penalties", "tt.bench"))
    p.add_argument("args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    Sampler.fast_scan = not args.legacy
    sys.argv = [args.target, *args.args]
    runpy.run_module("models.autoports.nemochonk." + args.target, run_name="__main__")


if __name__ == "__main__":
    main()
