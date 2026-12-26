# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Every cell across every campaign job, one line per cell: a cell that failed even once is a failure, however
many later repeats passed. `invalid` runs (a kill that never fired, a timeout during the cold open) are listed but
not counted."""

import argparse
import glob
import json
import os
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", help="The results root (holds job-<id>/campaign/campaign-summary.json)")
    parser.add_argument("--jobs", help="Only these job ids (comma-separated)")
    parser.add_argument("--invalid", default="", help="job:cell pairs to list as invalid, comma-separated")
    args = parser.parse_args()
    wanted = set(args.jobs.split(",")) if args.jobs else None
    invalid = set(args.invalid.split(",")) if args.invalid else set()
    cells = {}
    for f in sorted(glob.glob(os.path.join(args.results, "job-*/campaign/campaign-summary.json"))):
        job = re.search(r"job-(\d+)", f).group(1)
        if wanted and job not in wanted:
            continue
        for cid, c in json.load(open(f))["cells"].items():
            base = cid.split("#")[0]
            v = c.get("verdict") or "not run"
            if v.startswith("skipped"):
                continue
            tag = f"{job}:{base}"
            rec = cells.setdefault(base, {"runs": [], "expect": c.get("expect")})
            rec["runs"].append((job, "invalid" if tag in invalid else v, c.get("R5"), c.get("R6")))
    print("| cell | runs | result | per run (job: verdict) |")
    print("|---|---|---|---|")
    for cid, rec in cells.items():
        valid = [r for r in rec["runs"] if r[1] != "invalid"]
        passes = sum(1 for r in valid if r[1] == "pass")
        result = "not run" if not valid else ("**FAIL**" if passes < len(valid) else "pass")
        if rec["expect"] == "fail":
            result += " (expected to fail on main)"
        per = "; ".join(f"{j}: {v}" for j, v, _, _ in rec["runs"])
        print(f"| {cid} | {passes} of {len(valid)} passed | {result} | {per} |")


if __name__ == "__main__":
    main()
