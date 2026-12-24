# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Fail the Flash CI lane if a required pytest item did not pass."""

import argparse
from xml.etree import ElementTree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    cases = ElementTree.parse(args.report).findall(".//testcase")
    if not cases or (args.count is not None and len(cases) != args.count):
        raise SystemExit(f"Expected {args.count or 'at least one'} Flash CI item, found {len(cases)}")
    for case in cases:
        for status in ("skipped", "failure", "error"):
            outcome = case.find(status)
            if outcome is not None:
                raise SystemExit(f"{case.get('classname')}::{case.get('name')} {status}: {outcome.get('message')}")


if __name__ == "__main__":
    main()
