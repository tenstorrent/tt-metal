# SPDX-License-Identifier: Apache-2.0
"""Launch an HTTP comparison with the chosen experimental routing schedule."""
import argparse
import os
import sys
from contextlib import chdir
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--padded-route", type=int, choices=(0, 1), required=True)
    parser.add_argument("--compare-skip", action="store_true", help="Sequential HTTP sweeps from one frozen job")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    os.environ["NEMO_PADDED_ROUTE"] = str(args.padded_route)
    print("Padded expert routing", args.padded_route, flush=True)
    from .serving import sweep

    sys.argv = ["serving.sweep", *args.arguments]
    if not args.compare_skip:
        sweep.main()
        return
    if not args.padded_route:
        parser.error("Skipping inactive expert products requires masked routing")
    for skip in (0, 1):
        os.environ["NEMO_SKIP_INACTIVE"] = str(skip)
        output = Path(f"skip_{skip}")
        output.mkdir()
        print("Skip inactive expert products", skip, flush=True)
        # Each sweep starts a fresh process and waits for a clean server
        # exit before the next launch. Keep each metrics stream separate.
        with chdir(output):
            sweep.main()


if __name__ == "__main__":
    main()
