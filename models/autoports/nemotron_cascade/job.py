# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run from checkout root. Each invocation exports a committed model snapshot."""

import argparse
import fcntl
import os
import signal
import struct
import subprocess as sp
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = Path(__file__).resolve().parent.relative_to(ROOT)
RUN = Path("/tmp/nemotron-cascade-qb2")


def check():
    for attempt in range(8):
        try:
            allocation = sp.check_output(["squeue", "-h", "-j", "312892", "-o", "%T %N"], text=True, stderr=sp.PIPE)
            break
        except sp.CalledProcessError as error:
            print(error.stderr.strip(), flush=True)
            if "socket timed out" not in error.stderr.lower() or attempt == 7:
                raise
            time.sleep(12)

    if allocation.strip() != "RUNNING qb2-120-p04t04":
        raise RuntimeError(f"Allocation changed: {allocation}")
    check_devices = sp.run(["lsof", "-w", "-nP", *map(str, Path("/dev/tenstorrent").glob("[0-9]*"))])
    if check_devices.returncode != 1:
        raise RuntimeError("Check board users before proceeding")


def unclean(rc, log):
    # The vLLM parent can exit normally after SIGKILL of its TT worker.
    # Require the process-manager message, not its generic shutdown banner.
    if rc < 0:
        return True
    with log.open("rb") as stream:
        for line in stream:
            if b"[shutdown] Process manager: force killing remaining process EngineCore pid " in line:
                return True
            # EngineCore may abort inside nanobind. The API parent
            # reports exit 1 even though the worker died by signal.
            if b"Critical nanobind error:" in line or b"Fatal Python error: Aborted" in line:
                return True
            if rc and any(w in line for w in (b"TT_FATAL", b"TT_THROW", b"TT_ASSERT")):
                return True
    return False


def progress(log, last_update, submitted):
    """vLLM may log nothing between the first and last chunks of a long prompt."""
    last_update = max(last_update, log.stat().st_mtime)
    try:
        with log.with_name("prefill_timing.bin").open("rb") as stream:
            calls, _ = struct.unpack("<QQ", stream.read(17))
            if calls > submitted:
                # The serving adapter publishes this count after submission
                # and draining the previous marker on the two-deep queue.
                last_update = max(last_update, os.fstat(stream.fileno()).st_mtime)
                submitted = calls
    except (FileNotFoundError, struct.error):
        # Non-serving jobs and the interval before the first full record.
        pass
    return last_update, submitted


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser()
    p.add_argument("--rev", default="HEAD")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--idle", type=int, default=240)
    p.add_argument("command", nargs="+")
    args = p.parse_args()
    # Bind the request at submission. A different agent may commit a new
    # program while this request waits on the device lock.
    rev = sp.check_output(["git", "rev-parse", "--verify", args.rev + "^{commit}"], text=True).strip()
    sp.run(["git", "merge-base", "--is-ancestor", rev, "HEAD"], check=True)
    RUN.mkdir(exist_ok=True)
    with (RUN / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        check()
        folder = RUN / (time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + rev[:11])
        folder.mkdir()
        print(folder, flush=True)
        sp.run(["tar", "xf", "-", "-C", folder], input=sp.check_output(["git", "archive", rev, str(MODEL)]), check=True)
        for part in ("models", "models/autoports"):
            (folder / part / "__init__.py").write_text(
                "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n"
            )
        env = dict(
            os.environ,
            TT_METAL_HOME=str(ROOT),
            PYTHONPATH=f"{folder}:{ROOT}:" + os.getenv("PYTHONPATH", ""),
            PYTHONUNBUFFERED="1",
            PWD=str(folder),
        )
        log = folder / "job.log"
        cmd = [a.replace("@", str(folder / MODEL)) for a in args.command]
        start = time.time()
        with log.open("w") as f:
            print(rev, cmd, start, file=f, flush=True)
            proc = sp.Popen(cmd, stdout=f, stderr=sp.STDOUT, env=env, start_new_session=True, cwd=folder)
            last_update, submitted = start, 0
            while proc.poll() is None:
                last_update, submitted = progress(log, last_update, submitted)
                if time.time() > min(start + args.timeout, last_update + args.idle):
                    # Triage itself can block in the PCI driver behind the
                    # stalled worker. Reap the worker before waiting for triage.
                    dump = sp.Popen(
                        ["python", ROOT / "tools/tt-triage.py"], stdout=f, stderr=f, env=env, start_new_session=True
                    )
                    try:
                        dump.wait(timeout=40)
                    except sp.TimeoutExpired:
                        os.killpg(dump.pid, signal.SIGKILL)
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                    dump.wait(timeout=30)
                    break
                time.sleep(1)
            rc = proc.wait()
            print("exit", rc, "elapsed", time.time() - start, file=f)
        sp.run(["tail", "-30", log])
        check()
        if unclean(rc, log):
            with log.open("a") as f:
                print("Unclean TT exit. Resetting after allocation and board-user checks.", file=f)
            rc = rc or 1
            sp.run(["tt-smi", "-r"], check=True)
            time.sleep(60)
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
