# SPDX-License-Identifier: Apache-2.0
"""Launch an HTTP comparison with the chosen experimental routing schedule."""
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--padded-route", type=int, choices=(0, 1), required=True)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    os.environ["NEMO_PADDED_ROUTE"] = str(args.padded_route)
    print("Padded expert routing", args.padded_route, flush=True)
    from .serving import sweep

    sys.argv = ["serving.sweep", *args.arguments]
    sweep.main()


if __name__ == "__main__":
    main()
