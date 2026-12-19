# SPDX-License-Identifier: Apache-2.0
"""Select the exact signed-word scan for a device probe or trajectory benchmark."""

import argparse
import runpy
import sys

from .device import Sampler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dual", action="store_true", help="Split sampler rows across the two worker processors")
    group.add_argument("--legacy", action="store_true", help="Run the original full ordered scan as the timing control")
    p.add_argument("--region", type=int, choices=(64, 128, 256, 1024), default=1024)
    p.add_argument("--score-first", action="store_true", help="Recover the first matching ID in the best region")
    p.add_argument("--rotate", action="store_true", help="Rotate vocabulary pages across row pairs")
    p.add_argument("target", choices=("serving.sampler.probe", "serving.sampler.check_penalties", "tt.bench"))
    p.add_argument("args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.legacy and args.region != 1024:
        p.error("The legacy scan does not support min-p region pruning")
    Sampler.score_first = args.score_first
    Sampler.rotate = args.rotate
    Sampler.region = args.region
    Sampler.fast_scan = not args.legacy
    Sampler.dual_scan = args.dual
    sys.argv = [args.target, *args.args]
    runpy.run_module("models.autoports.nemochonk." + args.target, run_name="__main__")


if __name__ == "__main__":
    main()
