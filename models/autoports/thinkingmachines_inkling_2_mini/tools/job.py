# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run one frozen job on the allocated 1x4 host. Invoke with python_env/bin/python."""

import argparse
import datetime
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1]
ROOT = MODEL.parents[2]
LOCAL = MODEL / ".local"
NODES = [f"/dev/tenstorrent/{i}" for i in range(4)]


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def verify():
    if os.uname().nodename != "qb2-120-p02t05":
        raise RuntimeError("Job runner is scoped to the run host")
    allocation = subprocess.check_output(["scontrol", "show", "job", "294137"], text=True)
    if "JobState=RUNNING" not in allocation.split() or f"NodeList={os.uname().nodename}" not in allocation.split():
        raise RuntimeError("Allocation inactive")
    holders = subprocess.run(["lsof", "-w", "-nP", *NODES], capture_output=True, text=True)
    if holders.returncode != 1 or holders.stdout or holders.stderr:
        raise RuntimeError(f"Cannot establish idle nodes: {holders}")


def snapshot(rev, tree):
    archive = subprocess.check_output(["git", "archive", rev, str(MODEL.relative_to(ROOT))], cwd=ROOT)
    subprocess.run(["tar", "xf", "-"], input=archive, cwd=tree, check=True)
    for folder in ("models", "models/autoports"):
        (tree / folder / "__init__.py").write_text(
            "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", default="HEAD")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--idle", type=int, default=120)
    ap.add_argument("command", nargs="+")
    args = ap.parse_args()
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", args.revision + "^{commit}"], cwd=ROOT, text=True
    ).strip()
    LOCAL.mkdir(exist_ok=True)
    lock = (LOCAL / "job.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    verify()
    # Only temporary source trees are released. Logs and the commit
    # ledger persist, as do model data, goldens and verification outputs.
    parent = LOCAL / "snapshots"
    parent.mkdir(exist_ok=True)
    directory = tempfile.TemporaryDirectory(prefix=revision + "-", dir=parent)
    try:
        tree = Path(directory.name)
        snapshot(revision, tree)
        return run(args, revision, tree)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        # The repository import check walks every Python file. Never
        # remove this temporary tree under a running commit hook.
        with (LOCAL / "commits.lock").open("a") as commits:
            fcntl.flock(commits, fcntl.LOCK_EX)
            directory.cleanup()


def run(args, rev, tree):
    start = stamp()
    log = LOCAL / f"{rev[:10]}-{int(time.time())}.log"
    cmd = [w.replace("@model", str(tree / MODEL.relative_to(ROOT))) for w in args.command]
    env = dict(
        os.environ,
        TT_METAL_HOME=str(ROOT),
        TT_METAL_RUNTIME_ROOT=str(ROOT),
        PYTHONUNBUFFERED="1",
        PYTHONPATH=os.pathsep.join([str(tree), str(ROOT), os.getenv("PYTHONPATH", "")]),
        INKLING_LOCAL=str(LOCAL),
        TT_METAL_TRACE_ALLOC_TRACKING="1",
    )
    print(start, rev, log, cmd, flush=True)
    with log.open("wb") as out:
        proc = subprocess.Popen(cmd, cwd=tree, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        begin = time.time()
        triage = None
        try:
            while proc.poll() is None:
                now = time.time()
                if now - begin > args.timeout or now - log.stat().st_mtime > args.idle:
                    print("Timeout, collecting triage", flush=True)
                    triage = subprocess.Popen(
                        [sys.executable, "tools/tt-triage.py", "--disable-progress", "--skip-version-check"],
                        cwd=ROOT,
                        env=env,
                        stdout=out,
                        stderr=subprocess.STDOUT,
                    )
                    try:
                        triage.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        # A driver wait may be uninterruptible until the target closes.
                        triage.kill()
                    break
                time.sleep(0.25)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            if triage is not None:
                triage.wait(timeout=40)
            end = stamp()
            with (LOCAL / "jobs.jsonl").open("a") as ledger:
                ledger.write(
                    json.dumps(dict(commit=rev, start=start, end=end, command=cmd, log=str(log), rc=proc.returncode))
                    + "\n"
                )
            print(end, "rc", proc.returncode, flush=True)
            verify()
            if proc.returncode < 0 or any(msg in log.read_bytes() for msg in (b"TT_FATAL", b"TT_THROW")):
                subprocess.run(["tt-smi", "-r"], timeout=120, check=True)
                time.sleep(60)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
