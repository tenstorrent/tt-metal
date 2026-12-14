# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Reproduce an Open MPI 5 sm BTL leak on one Linux host. Intentionally leaves its segments in /dev/shm.

Put the probe's matching mpirun on PATH. Run from the repository root:
    python3 tests/scripts/multihost/repro_mpi_shm_leak.py build/test/tt_metal/distributed/teardown_mpi_probe
"""

import argparse
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


def reproduce(probe, pid_dir):
    # Adopt the local ranks when their launcher dies, so we can reap them ourselves.
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "could not register as a child subreaper")

    env = dict(os.environ, PROBE_SCENARIO="all_hang", PROBE_PIDDIR=str(pid_dir))
    cmd = ["mpirun", "--host", "localhost:2", "-n", "2", "--mca", "pml", "ob1", "--mca", "btl", "self,sm", str(probe)]
    segments = {}
    with subprocess.Popen(cmd, env=env) as launcher:
        try:
            deadline = time.monotonic() + 20
            for rank in range(2):
                while not (pid_dir / f"rank_{rank}.ready").exists():
                    if launcher.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f"Rank {rank} did not become ready")
                    time.sleep(0.05)
                pid = int((pid_dir / f"rank_{rank}.pid").read_text())
                for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
                    if "/dev/shm/sm_segment." in line:
                        path = Path(line.split(maxsplit=5)[5])
                        segments[path] = int(line.split()[4])
                        print(f"Rank {rank} (PID {pid}) maps {path}, inode {segments[path]}", flush=True)
            if not segments:
                raise RuntimeError("No Open MPI sm_segment files found in the ranks' mappings")

            print(f"Killing bare mpirun (PID {launcher.pid})", flush=True)
            launcher.kill()
            launcher.wait(timeout=5)
        finally:
            if launcher.poll() is None:
                launcher.terminate()
                try:
                    launcher.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    launcher.kill()
                    launcher.wait()
            # After launcher.wait(), surviving descendants are our children. Take PIDs from the
            # kernel rather than signalling possibly stale PIDs from files. Repeat on reparenting.
            children = Path(f"/proc/self/task/{os.getpid()}/children")
            while pids := children.read_text().split():
                for child in map(int, pids):
                    os.kill(child, signal.SIGKILL)
                    _, status = os.waitpid(child, 0)
                    print(f"Reaped child {child}, exit {os.waitstatus_to_exitcode(status)}", flush=True)

    leaked = 0
    for path, inode in sorted(segments.items()):
        if path.exists() and path.stat().st_ino == inode:
            print(f"LEFT BEHIND: {path} (inode {inode}, {path.stat().st_size} bytes)")
            leaked += 1
    if not leaked:
        raise SystemExit("No leak reproduced: all observed segments were removed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="path to the built teardown_mpi_probe")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="bare-mpi-pids-") as tmp:
        reproduce(args.probe.resolve(strict=True), Path(tmp))
