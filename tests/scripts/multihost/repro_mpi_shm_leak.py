# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Compare a rank failure with a launcher crash on bare Open MPI 5 (Linux, two local ranks).
Use the mpirun matching teardown_mpi_probe. Intentionally leave any leaked segments in /dev/shm.
"""

import argparse
import ctypes
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import time


def reap_adopted_ranks(timeout):
    exits = {}
    deadline = time.monotonic() + timeout
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return exits
        if pid:
            exits[pid] = os.waitstatus_to_exitcode(status)
            print(f"Reaped PID {pid}, exit {exits[pid]}", flush=True)
        elif time.monotonic() < deadline:
            time.sleep(0.05)
        else:
            raise TimeoutError("Orphaned ranks did not exit on their own")


def reproduce(probe, pid_dir, case):
    # Adopt this local job's ranks if the launcher crashes. Disable core files for the injected crash.
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "could not register as a child subreaper")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    cmd = ["mpirun", "--host", "localhost:2", "--mca", "pml", "ob1", "--mca", "btl", "self,sm"]
    # In the crash case both ranks call _exit from the existing probe. In the controls
    # rank 0 waits in a barrier while rank 1 fails, leaving MPI to end the job.
    scenarios = {
        "launcher-crash": ("victim_exit0_nofinalize", "victim_exit1_nofinalize"),
        "rank-exit": ("clean", "victim_exit1_nofinalize"),
        "mpi-abort": ("clean", "victim_mpi_abort"),
    }
    for rank, scenario in enumerate(scenarios[case]):
        if rank:
            cmd.append(":")
        cmd.extend(["-n", "1", "env", f"PROBE_VICTIM={rank}", f"PROBE_SCENARIO={scenario}", str(probe)])
    segments = {}
    pids = []
    with subprocess.Popen(cmd, env=dict(os.environ, PROBE_PIDDIR=str(pid_dir), PROBE_DELAY_MS="2000")) as launcher:
        try:
            deadline = time.monotonic() + 20
            for rank in range(2):
                while not (pid_dir / f"rank_{rank}.ready").exists():
                    if launcher.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f"Rank {rank} did not become ready")
                    time.sleep(0.05)
                pid = int((pid_dir / f"rank_{rank}.pid").read_text())
                pids.append(pid)
                for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
                    if "/dev/shm/sm_segment." in line:
                        path = Path(line.split(maxsplit=5)[5])
                        segments[path] = int(line.split()[4])
                        print(f"Rank {rank} (PID {pid}) maps {path}, inode {segments[path]}", flush=True)
            if not segments:
                raise RuntimeError("No Open MPI sm_segment files found in the ranks' mappings")
            if case == "launcher-crash":
                print(f"Sending SIGSEGV to bare mpirun (PID {launcher.pid})", flush=True)
                launcher.send_signal(signal.SIGSEGV)
            rc = launcher.wait(timeout=20)
            print(f"Launcher exit {rc}", flush=True)
            exits = reap_adopted_ranks(timeout=8)
            if case == "launcher-crash" and (rc != -signal.SIGSEGV or [exits.get(pid) for pid in pids] != [0, 1]):
                raise RuntimeError("Expected launcher crash followed by rank exit codes 0 and 1")
            if case != "launcher-crash" and rc != (7 if case == "mpi-abort" else 1):
                raise RuntimeError(f"Unexpected launcher status {rc} for {case}")
        finally:
            # Emergency cleanup only if an expectation or deadline failed with processes still alive.
            if launcher.poll() is None:
                launcher.terminate()
                try:
                    launcher.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    launcher.kill()
                    launcher.wait()
            children = Path(f"/proc/self/task/{os.getpid()}/children")
            while survivors := children.read_text().split():
                for pid in map(int, survivors):
                    print(f"Emergency cleanup of child {pid}", flush=True)
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)

    leaked = 0
    for path, inode in sorted(segments.items()):
        if path.exists() and path.stat().st_ino == inode:
            print(f"LEFT BEHIND: {path} (inode {inode}, {path.stat().st_size} bytes)")
            leaked += 1
    print(f"{case}: {leaked} of {len(segments)} mapped segments remain")
    if bool(leaked) != (case == "launcher-crash"):
        raise SystemExit("Result differs from the observed Open MPI 5.0.7rc2 behavior")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="path to the built teardown_mpi_probe")
    parser.add_argument("--case", choices=("rank-exit", "mpi-abort", "launcher-crash"), default="launcher-crash")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="bare-mpi-pids-") as tmp:
        reproduce(args.probe.resolve(strict=True), Path(tmp), args.case)
