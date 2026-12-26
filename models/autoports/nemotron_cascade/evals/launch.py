# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Launch committed eval code against any committed server revision via job.py."""

import argparse
import os
import subprocess
import sys
import uuid
from pathlib import Path

from trials import docker

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
LIMITS = {"gpqa10": 21600, "gpqa198": 72000, "swe2": 21600, "swe30": 54000, "terminal": 28800, "tau": 28800}


def revision(name):
    rev = subprocess.check_output(["git", "rev-parse", "--verify", name + "^{commit}"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", rev, "HEAD"], cwd=ROOT, check=True)
    return rev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev", default="HEAD", help="Server revision")
    parser.add_argument("--harness", default="HEAD", help="Committed evaluator revision")
    parser.add_argument("suites", nargs="+", choices=LIMITS)
    args = parser.parse_args()
    if len(set(args.suites)) != len(args.suites):
        parser.error("A snapshot holds one run of each suite")
    server = revision(args.rev)
    harness = revision(args.harness)
    print("Server", server, "harness", harness, args.suites, flush=True)
    # Export the evaluator under a separate directory. Nothing in the committed
    # server package or in its import path is overwritten.
    path = HERE.relative_to(ROOT)
    command = (
        f'set -euo pipefail; mkdir harness; git -C "$TT_METAL_HOME" archive {harness} {path} | tar -xf - -C harness; '
        f'export CASCADE_HARNESS_REV={harness}; exec bash "$PWD/harness/{path}/serve_eval.sh" ' + " ".join(args.suites)
    )
    label = "nemotron.cascade.eval=" + uuid.uuid4().hex
    timeout = 1200 + sum(LIMITS[s] for s in args.suites)
    cmd = [
        sys.executable,
        str(HERE.parent / "job.py"),
        "--rev",
        server,
        "--timeout",
        str(timeout),
        "--idle",
        "600",
        "--",
        "bash",
        "-c",
        command,
    ]
    try:
        result = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, CASCADE_EVAL_LABEL=label))
    finally:
        # Also reap our own containers if the device watchdog killed the
        # entire snapshot process group before its normal exit guards ran.
        for cid in docker("ps", "-aq", "--no-trunc", "--filter", "label=" + label).splitlines():
            docker("rm", "-f", cid, timeout=60)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
