# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Preflight benchmark grading independently of inference with published solutions."""

import argparse
import json
import time
import traceback
from pathlib import Path

import pyarrow.parquet as parquet
from prepare import TB, WORK
from trials import container, docker, jobs, verify_swe, verify_terminal


def terminal(job, out):
    with container(job) as cid:
        docker("exec", cid, "mkdir", "-p", "/solution")
        docker("cp", str(TB / job["id"] / "solution") + "/.", cid + ":/solution")
        log = docker("exec", cid, "bash", "/solution/solve.sh", timeout=job["timeout"])
        (out / "solution.log").write_text(log)
        return verify_terminal(job, out, cid)


def main(suite, root):
    root.mkdir(parents=True, exist_ok=False)
    if suite != "terminal":
        patches = {
            row["instance_id"]: row["patch"]
            for row in parquet.read_table(WORK / "swe_v1.parquet", columns=["instance_id", "patch"]).to_pylist()
        }
    for i, job in enumerate(jobs(suite)):
        start = time.monotonic()
        out = root / str(i)
        out.mkdir()
        result = dict(index=i, id=job["id"])
        try:
            if suite == "terminal":
                result.update(passed=terminal(job, out))
            else:
                result.update(required=len(job["required"]), passed=verify_swe(job, out, patches[job["id"]]))
        except Exception:
            result.update(error=traceback.format_exc())
        result["elapsed"] = time.monotonic() - start
        (out / "result.json").write_text(json.dumps(result, indent=2))
        with (root / "results.jsonl").open("a") as f:
            print(json.dumps(result), file=f)
        print(i, job["id"], result.get("passed", "ERROR"), round(result["elapsed"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("swe2", "swe30", "terminal"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.suite, args.output)
