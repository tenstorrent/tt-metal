# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Teardown sanity for ttnn's Python API.

Run this file with pytest for the context and mock-mesh tests. For cases that
need a separate process per rank, tt-run executes this file as a script.
Pass --mesh to exercise exception unwinding through ttnn.close_mesh_device().
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
import os
import re
import signal
import sys
import time
from pathlib import Path


# Workload executed by tt-run on each rank.
def mark(msg: str) -> None:
    print(f"[probe r={RANK} pid={os.getpid()} t={time.time() - T0:.3f}] {msg}", flush=True)


def env(k: str, d: str) -> str:
    v = os.environ.get(k)
    return v if v else d


def _touch(name: str) -> None:
    """Let the parent signal this rank after it reaches the selected phase."""
    d = os.environ.get("PROBE_PIDDIR")
    if d:
        open(os.path.join(d, f"rank_{RANK}.{name}"), "w").close()


def inject_after_open() -> None:
    if not is_victim() or SCENARIO in ("clean", "slow_exit"):
        return
    time.sleep(DELAY_MS / 1000.0)
    mark(f"victim acting: {SCENARIO} at after_open")
    if SCENARIO == "raise":
        raise RuntimeError("injected failure\nat after_open\nbacktrace: test frame")
    if SCENARIO == "exit_nofinalize":
        os._exit(1)
    if SCENARIO == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    if SCENARIO == "ignore_sigterm":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # also replaces the context's C-level handler: nothing reacts
        mark("ignoring SIGTERM")
    if SCENARIO == "exit1":
        sys.exit(1)  # P26: no exception, so no hook fires; the atexit finalize fences on the peers
    if SCENARIO == "exit0":
        sys.exit(0)  # P27: no error anywhere; the finalize fence and the peers' collective wait on each other
    if SCENARIO == "sigint":
        # P23: a SIGINT to this rank only (a user interrupts one pid). Python's default handler raises
        # KeyboardInterrupt in the main thread at the next bytecode, so the sleep below is where it lands.
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(5)
        mark("sigint did not raise KeyboardInterrupt")


def is_victim() -> bool:
    return VICTIM == -1 or RANK == VICTIM


def timed(label: str, fn) -> None:
    """Run one call and print what it returned; on error either propagate (exit non-zero) or record and go on."""
    t = time.time()
    mark(f"{label}_enter")
    try:
        r = fn()
        mark(f"{label}_rc=SUCCESS dt={time.time() - t:.3f}" + (f" value={r!r}"[:80] if r is not None else ""))
    except BaseException as e:  # noqa: BLE001 - the error shape is the measurement
        mark(f"{label}_rc={type(e).__name__}: {str(e).splitlines()[0][:120]} dt={time.time() - t:.3f}")
        if ON_ERROR == "exit":
            raise


def peer_exit_notify_survivors_recover(open_mesh):
    import ttnn

    ttnn.init_distributed_context()
    rank = int(ttnn.distributed_context_get_rank())
    original_size = int(ttnn.distributed_context_get_size())
    scope = ttnn.create_mesh_device(mesh_shape=ttnn.MeshShape(8, 4)) if open_mesh else nullcontext()
    try:
        with scope:
            ttnn.distributed_context_barrier()
            if rank == 1:
                time.sleep(0.3)  # allow all survivors to enter their unbounded barrier
                os._exit(1)
            ttnn.distributed_context_barrier()
    except ttnn.DistributedException as error:
        if not error.peers:
            raise
        ttnn.distributed_context_revoke_and_shrink()
    else:
        raise AssertionError("the barrier did not report rank 1's exit")
    assert int(ttnn.distributed_context_get_size()) == original_size - 1
    assert int(ttnn.distributed_context_get_rank()) == (0 if rank == 0 else 1)
    ttnn.distributed_context_barrier()
    print(f"rank {rank} completed the barrier after shrink", flush=True)


def rank_main() -> None:
    """The rank's whole life: context init, (the mesh open), the fault and the collectives, (the close), exit."""
    global RANK
    if pid_dir := os.environ.get("PROBE_PIDDIR"):
        Path(pid_dir).mkdir(parents=True, exist_ok=True)
        (Path(pid_dir) / f"rank_{RANK}.pid").write_text(str(os.getpid()))
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation-timeout", metavar="SECONDS", type=float)
    parser.add_argument("--mesh", action="store_true")
    args = parser.parse_args()
    if SCENARIO == "recover":
        peer_exit_notify_survivors_recover(args.mesh)
        return
    timeout = args.operation_timeout
    if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
        parser.error("--operation-timeout requires a finite nonnegative duration")

    mark(f"start scenario={SCENARIO} victim={VICTIM} coll={COLL} on_error={ON_ERROR} ppid={os.getppid()}")
    import ttnn  # noqa: E402

    mark("import_done")
    ttnn.init_distributed_context()
    RANK = int(ttnn.distributed_context_get_rank())
    mark(f"ctx_init rank={RANK} size={int(ttnn.distributed_context_get_size())}")
    timed("barrier_init", ttnn.distributed_context_barrier)

    # ---- open: the control plane's distributed init (the mesh probe only) ----
    rows, cols = int(env("PROBE_MESH_ROWS", "8")), int(env("PROBE_MESH_COLS", "4"))
    t = time.time()
    mark(f"open_enter shape={rows}x{cols}" + ("" if args.mesh else " (no mesh)"))
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(rows, cols)) if args.mesh else None
    mark(f"open_done dt={time.time() - t:.3f}")
    timed("barrier_open", ttnn.distributed_context_barrier)

    # ---- the collectives section ----
    # The mesh owner closes on ordinary return and when STOP unwinds this scope.
    def barrier():
        ttnn.distributed_context_barrier(timeout_seconds=timeout)

    try:
        inject_after_open()
        _touch("coll_ready")  # past open; the parent can now signal while the ranks enter the deadlocking collective
        if SCENARIO == "ignore_sigterm" and is_victim():
            mark("stuck: sleeping 600 s with SIGTERM ignored")
            time.sleep(600)
        if COLL == "barrier":
            timed("coll_barrier", barrier)
        elif COLL == "barrier_skip":
            if is_victim():
                mark("coll_skip: victim skips the barrier, sleeps 10 s")
                time.sleep(10)
            else:
                timed("coll_barrier", barrier)
        elif COLL == "send_no_recv":
            if is_victim():
                timed(
                    "coll_send_1MB_to_0",
                    lambda: ttnn.distributed_context_send_bytes(b"x" * 1_000_000, 0, 7, timeout_seconds=timeout),
                )
            else:
                timed("coll_barrier", ttnn.distributed_context_barrier)
        elif COLL == "recv_bad_rank_peer_barrier":
            # rank 0's receive from a rank that does not exist raises at once; with PROBE_ON_ERROR=exit nothing catches
            # it, so the exception unwinds into the finally's close while every other rank waits in a barrier
            if RANK == 0:
                timed("coll_recv_8B_from_rank5_nonexistent", lambda: ttnn.distributed_context_recv_bytes(8, 5, 7))
            else:
                timed("coll_barrier", barrier)
        elif COLL == "split_peer_raises":
            # the victim raises while every other rank is inside a communicator split (MPI_Comm_split, a blocking
            # collective with no non-blocking form). Its peer-exit notification interrupts the split.
            if is_victim():
                time.sleep(1)
                mark("victim acting: raise while the peers are in split")
                raise RuntimeError("injected failure while the peers are in split")
            timed("coll_split", lambda: ttnn.distributed_context_split(0, RANK, timeout_seconds=timeout))
        elif COLL == "allgather_skip":
            if is_victim():
                mark("coll_skip: victim skips the all_gather, sleeps 30 s")
                time.sleep(30)
            else:
                timed(
                    "coll_allgather_int", lambda: ttnn.distributed_context_allgather_int(RANK, timeout_seconds=timeout)
                )
        elif COLL == "barrier_slow":
            if is_victim():
                slow = float(env("PROBE_SLOW_S", "4"))
                mark(f"coll_slow: victim joins the barrier {slow} s late (a legitimately slow peer, not a hang)")
                time.sleep(slow)
            timed("coll_barrier", barrier)
        elif COLL == "recv_no_send":
            if RANK == 0:
                timed(
                    f"coll_recv_16B_from_{VICTIM}",
                    lambda: ttnn.distributed_context_recv_bytes(16, VICTIM, 7, timeout_seconds=timeout),
                )
            elif is_victim():
                mark("coll_recv_no_send: victim never sends, goes to close")
        elif COLL == "sleep":
            if not is_victim():
                mark("coll_sleep: sleeping 60 s in own code, no collective")
                time.sleep(60)

    finally:
        t = time.time()
        mark("close_enter")
        if args.mesh:
            ttnn.close_mesh_device(mesh)
            mark("native_mesh_close_returned")
        mark(f"close_done dt={time.time() - t:.3f}")
    timed("barrier_close", ttnn.distributed_context_barrier)
    if SCENARIO == "slow_exit" and is_victim():
        # A rank that is still busy after the others have finished and exited 0 (a slow driver teardown, a log flush):
        # nothing may stop or kill the job meanwhile.
        slow = float(env("PROBE_SLOW_S", "15"))
        mark(f"slow_exit: still working {slow} s after the others finished")
        time.sleep(slow)
    mark("main_exit")


if __name__ == "__main__":
    T0 = time.time()
    RANK = int(os.environ.get("TT_RUN_RANK", os.environ.get("OMPI_COMM_WORLD_RANK", "-1")))
    SCENARIO = env("PROBE_SCENARIO", "clean")
    VICTIM = int(env("PROBE_VICTIM", "1"))
    COLL = env("PROBE_COLL", "barrier")
    DELAY_MS = int(env("PROBE_DELAY_MS", "300"))
    ON_ERROR = env("PROBE_ON_ERROR", "exit")
    rank_main()
    sys.exit(0)


# Python API and process teardown tests (pytest controller).
from functools import partial

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tests/tt_metal/distributed/multiprocess/teardown_sanity"))
from sanity_common import (  # noqa: E402
    CONFLICT_DESC,
    DEADLINE_END,
    DEADLINE_HANG,
    PYTHON,
    ROOT,
    THREE_RANK_BINDING,
    _singleton,
    check_uncaught_peer_exit,
    clean,
    closed,
    ended,
    failed_at,
    fault_delivered,
    mpirun_path,
    nonzero,
    rank_saw,
    rc_contains,
    reached,
    run_case as observe_case,
    stopped_at_ttrun,
    tore_down,
    ttrun_cmd,
)

context_cmd = partial(ttrun_cmd, rank_program=[PYTHON, __file__])
run_case = partial(observe_case, cmd=context_cmd())


class TestRankAPI:
    # Collected inside the fresh MPI job launched for each API case below.
    __test__ = "OMPI_COMM_WORLD_RANK" in os.environ

    def test_clean_barrier(self):
        import ttnn

        ttnn.init_distributed_context()
        ttnn.distributed_context_barrier()

    def test_invalid_rank(self, expect_error):
        import ttnn

        ttnn.init_distributed_context()
        if int(ttnn.distributed_context_get_rank()) == 0:
            with expect_error(RuntimeError, "MPI_ERR_RANK"):
                ttnn.distributed_context_recv_bytes(8, 5, 7)
        ttnn.distributed_context_barrier()

    def test_use_before_init(self, expect_error):
        import ttnn

        with expect_error(RuntimeError, "not initialized"):
            ttnn.distributed_context_barrier()
        ttnn.init_distributed_context()
        ttnn.distributed_context_barrier()


@pytest.mark.parametrize("case", ["clean_barrier", "invalid_rank", "use_before_init"])
def test_api_exits_cleanly(case):
    node = f"{__file__}::TestRankAPI::test_{case}"
    rank_program = [PYTHON, "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider", "-q", node]
    r = run_case(case, {"PYTEST_ADDOPTS": ""}, DEADLINE_END, cmd=ttrun_cmd(rank_program=["--", *rank_program]))
    ended(r)
    assert r.exit == 0 and r.log.count("1 passed") == 2, r.log
    clean(r)


def test_exit_nofinalize():
    """Rank 1 exits without running its hooks. Rank 0 receives DistributedException and requests STOP during teardown."""
    r = run_case("exit_nofinalize_after_open", {"PROBE_SCENARIO": "exit_nofinalize"}, DEADLINE_END)
    ended(r)
    failed_at(r, 1, "exited with code 1", 1)
    tore_down(r, ranks=(0,), reason="Python exception DistributedException", code=1)
    clean(r)


def test_barrier_timeout():
    """The barrier's four-second deadline names rank 1, asleep past it, and the uncaught DistributedException reports
    rank 0 as the original failure."""
    r = run_case(
        "barrier_skip", {"PROBE_COLL": "barrier_skip"}, DEADLINE_END, cmd=[*context_cmd(), "--operation-timeout", "4"]
    )
    ended(r)
    rc_contains(r, 0, "DistributedException: barrier did not complete within 4 s: rank 1 never arrived")
    failed_at(r, 0, "barrier did not complete within 4 s: rank 1 never arrived", 1)
    clean(r)


def test_send_timeout():
    """P16 on send: a send nobody receives gives up at its per-call timeout and the job is torn down."""
    r = run_case(
        "send_no_recv", {"PROBE_COLL": "send_no_recv"}, DEADLINE_END, cmd=[*context_cmd(), "--operation-timeout", "4"]
    )
    ended(r)
    rc_contains(r, 1, "send did not complete within 4 s")
    failed_at(r, 1, "send did not complete within 4 s", 1)
    clean(r)


def test_ctrl_c_in_deadlock():
    """SIGINT at tt-run while the ranks sit in the send/barrier deadlock: every rank gets SIGTERM, leaves its polled
    wait, closes its mesh and exits; tt-run returns 130."""
    r = run_case(
        "ctrl_c_in_deadlock",
        {"PROBE_COLL": "send_no_recv"},
        DEADLINE_END,
        launcher_signal=signal.SIGINT,
        launcher_ready=(0, "coll_ready"),  # wait until the ranks reach the collective, not a 45 s wall-clock guess
        signal_after=3.0,
    )
    fault_delivered(r)
    ended(r)
    stopped_at_ttrun(r, signal.SIGINT)
    clean(r)


def test_sigterm_at_ttrun():
    """SIGTERM at tt-run (scancel of the job step, a CI timeout): as Ctrl-C, exit 143."""
    r = run_case(
        "sigterm_at_ttrun",
        {"PROBE_COLL": "send_no_recv"},
        DEADLINE_END,
        launcher_signal=signal.SIGTERM,
        launcher_ready=(0, "coll_ready"),
        signal_after=3.0,
    )
    fault_delivered(r)
    ended(r)
    stopped_at_ttrun(r, signal.SIGTERM)
    clean(r)


def test_allgather_timeout():
    """Rank 0's all-gather reaches its own deadline while rank 1 is still alive and has not joined."""
    r = run_case(
        "allgather_missing_peer",
        {"PROBE_COLL": "allgather_skip"},
        DEADLINE_END,
        cmd=[*context_cmd(), "--operation-timeout", "4"],
    )
    ended(r)
    rc_contains(r, 0, "all_gather did not complete within 4 s")
    failed_at(r, 0, "all_gather did not complete within 4 s", 1)
    clean(r)


def test_recv_timeout():
    """P16 on recv: rank 0 waits in recv for a peer that never sends; the per-call timeout cancels it at the deadline
    and tears the job down."""
    r = run_case(
        "recv_without_send",
        {"PROBE_COLL": "recv_no_send"},
        DEADLINE_END,
        cmd=[*context_cmd(), "--operation-timeout", "4"],
    )
    ended(r)
    rc_contains(r, 0, "recv did not complete within 4 s")
    failed_at(r, 0, "recv did not complete within 4 s", 1)
    clean(r)


def test_singleton_shm(tmp_path):
    """A standalone TTNN context uses the single-host backend by default and leaves no MPI files."""
    r, session_dirs = _singleton("singleton", "import ttnn; ttnn.init_distributed_context()", tmp_path)
    ended(r)
    assert r.exit == 0, str(r)
    assert not r.shm_leaked, f"a tt-metal singleton left a shm segment {r.shm_leaked} (#63870)"
    assert not session_dirs, f"a tt-metal singleton left an Open MPI session directory {session_dirs} (#63870)"


def test_singleton_open_close_leaves_nothing(tmp_path):
    """The full path a one-host pytest takes without a launcher: init, open a 1x1 mesh on the mock, close, exit.
    Nothing may be left: no segment, no session directory (the #63870 regression)."""
    r, left = _singleton(
        "singleton_open_close",
        "import ttnn; ttnn.init_distributed_context(); m = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1)); "
        "ttnn.close_mesh_device(m)",
        tmp_path,
        env={"TT_METAL_MOCK_CLUSTER_DESC_PATH": str(ROOT / CONFLICT_DESC)},  # a one-galaxy mock: no device here
    )
    ended(r)
    assert r.exit == 0, str(r)
    assert not r.shm_leaked, f"a tt-metal singleton left a shm segment {r.shm_leaked} (#63870)"
    assert not left, f"a tt-metal singleton left an Open MPI session directory {left} (#63870)"


def test_singleton_raise_leaves_nothing(tmp_path):
    """An exception in a standalone TTNN workload using the default backend leaves no MPI files."""
    r, left = _singleton(
        "singleton_raise", "import ttnn; ttnn.init_distributed_context(); raise RuntimeError('boom')", tmp_path
    )
    ended(r)
    nonzero(r)
    assert not r.shm_leaked, f"a tt-metal singleton left a shm segment {r.shm_leaked} (#63870)"
    assert not left, f"a tt-metal singleton that raised left an Open MPI session directory {left} (P31)"


def test_singleton_killed_leaves_nothing(tmp_path):
    """A standalone workload using the default backend has no MPI files to leave after SIGKILL."""
    r, left = _singleton(
        "singleton_killed",
        "import ttnn, os, signal; ttnn.init_distributed_context(); os.kill(os.getpid(), signal.SIGKILL)",
        tmp_path,
    )
    ended(r)
    nonzero(r)
    assert not r.shm_leaked, f"a tt-metal singleton left a shm segment {r.shm_leaked} (#63870)"
    assert not left, f"the killed singleton left {left} (#63954 starts no MPI session for an unlaunched process)"


SINGLETON_MESH = {"TT_METAL_MOCK_CLUSTER_DESC_PATH": str(ROOT / CONFLICT_DESC)}  # a one-galaxy mock: no device here
SINGLETON_MESH_PROGRAM = """
import os, signal, sys, time
import ttnn
ttnn.init_distributed_context()
mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1))
try:
    print("open_done", flush=True)
    %s
finally:
    ttnn.close_mesh_device(mesh)
    print("mesh closed", flush=True)
"""


def _singleton_stopped(name, tmp_path, sig, body="time.sleep(30)", twice=False):
    """A single-host Python process with a 1x1 mock mesh open, signalled after it printed open_done."""
    program = SINGLETON_MESH_PROGRAM % body
    marker = tmp_path / "open_done"
    program = program.replace('print("open_done", flush=True)', f'open({str(marker)!r}, "w").close()')
    kill = [int(sig)] * (2 if twice else 1)
    code = f"import os, signal, subprocess, sys, time\n"
    code += f"p = subprocess.Popen([sys.executable, '-c', {program!r}])\n"
    code += f"while not os.path.exists({str(marker)!r}) and p.poll() is None: time.sleep(0.02)\n"
    code += "time.sleep(0.3)\n"
    code += f"for s in {kill!r}: os.kill(p.pid, s); time.sleep(0.2)\n"
    code += "sys.exit(p.wait())\n"
    return _singleton(name, code, tmp_path, env=SINGLETON_MESH)


@pytest.mark.parametrize(
    "sig, code, raised",
    [(signal.SIGTERM, 143, None), (signal.SIGINT, 130, "KeyboardInterrupt")],
    ids=["sigterm", "ctrl_c"],
)
def test_singleton_stop_closes_mesh(tmp_path, sig, code, raised):
    """SIGTERM at a single-host Python process raises DistributedException at the next bytecode, Ctrl-C raises
    KeyboardInterrupt as always: either unwinds through the finally, which closes the mesh, and the process ends
    128 + the signal with its teardown line. A stop is not an error, so it prints no traceback; Ctrl-C keeps
    CPython's. No wrapper exists, so nothing is reported anywhere else."""
    r, left = _singleton_stopped(f"singleton_{raised or 'DistributedException'}", tmp_path, sig)
    ended(r)
    assert r.exit == code and "mesh closed" in r.log, str(r)
    if raised:
        assert raised in r.log, r.log[-3000:]
    else:
        assert "Traceback" not in r.log, r.log[-3000:]
    assert "tt-run-rank" not in r.log, r.log[-3000:]
    tore_down(r, ranks=(0,), reason="SIGTERM" if sig == signal.SIGTERM else "KeyboardInterrupt", code=code)
    assert r.log.count("[rank 0] teardown initiated:") == 1, r.log[-3000:]
    assert r.wall_s < 15, f"the stop took too long: {r}"
    assert not r.shm_leaked and not left, f"the stopped singleton left {r.shm_leaked} {left}"


def test_singleton_second_sigterm_is_an_echo(tmp_path):
    """A second SIGTERM while the first unwinds cannot be claimed again: the finally still closes the mesh and the
    process ends 143 once."""
    r, left = _singleton_stopped("singleton_sigterm_twice", tmp_path, signal.SIGTERM, twice=True)
    ended(r)
    assert r.exit == 143 and "mesh closed" in r.log, str(r)
    assert r.log.count("[rank 0] teardown initiated:") == 1, r.log[-3000:]
    assert not r.shm_leaked and not left, f"the stopped singleton left {r.shm_leaked} {left}"


def test_singleton_sigterm_before_context(tmp_path):
    """Nothing is installed before a context exists: SIGTERM ends the process under the default disposition."""
    marker = tmp_path / "started"
    program = f"import ttnn, time; open({str(marker)!r}, 'w').close(); time.sleep(30)"
    code = "import os, signal, subprocess, sys, time\n"
    code += f"p = subprocess.Popen([sys.executable, '-c', {program!r}])\n"
    code += f"while not os.path.exists({str(marker)!r}) and p.poll() is None: time.sleep(0.02)\n"
    code += "os.kill(p.pid, signal.SIGTERM); sys.exit(p.wait())\n"
    r, left = _singleton("singleton_sigterm_no_context", code, tmp_path)
    ended(r)
    killed = (-signal.SIGTERM) & 0xFF  # the parent exits with the child's -15, which the shell shows as 241
    assert r.exit == killed and "teardown initiated" not in r.log, str(r)
    assert not r.shm_leaked and not left, f"the killed singleton left {r.shm_leaked} {left}"


def test_bare_mpirun_closes_mesh():
    """A caught workload error can unwind through native mesh close under plain, single-rank mpirun."""
    code = """
import ttnn

ttnn.init_distributed_context()
mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1))
try:
    try:
        raise ValueError("injected workload error")
    finally:
        ttnn.close_mesh_device(mesh)
        print("mesh closed", flush=True)
except ValueError as exc:
    assert str(exc) == "injected workload error"
"""
    r = run_case(
        "bare_mpirun_close",
        {"TT_METAL_MOCK_CLUSTER_DESC_PATH": str(ROOT / CONFLICT_DESC)},
        DEADLINE_END,
        cmd=[mpirun_path(), "--mca", "btl", "self,tcp", "--allow-run-as-root", "-np", "1", PYTHON, "-c", code],
    )
    ended(r)
    assert r.exit == 0 and "mesh closed" in r.log, str(r)
    clean(r)


def test_early_exit0_hangs_peer():
    """Rank 1 returns early with exit 0 (a logic bug) while rank 0 enters the barrier. Nothing is an error, so
    nothing aborts: rank 1 sits in its finalize fence, rank 0 in the barrier. P27: with the operation timeout set,
    rank 0's barrier expires and aborts the job, which releases rank 1's fence too. The fence itself is not bounded:
    a rank cannot tell a peer that is still working (compiling kernels, dumping a profile) from one that is stuck,
    and bounding it aborted real jobs whose ranks finish at different times (the streaming profiler torus test).
    With the default unbounded wait, the job needs an external stop."""
    r = run_case(
        "exit0_after_open",
        {"PROBE_SCENARIO": "exit0"},
        DEADLINE_HANG,
        cmd=[*context_cmd(), "--operation-timeout", "4"],
    )
    ended(r)
    nonzero(r)
    clean(r)


@pytest.mark.parametrize("stop", [False, True], ids=["healthy", "sigterm"])
def test_mesh_close_before_rank_exit(stop):
    """Both ranks must return from native mesh close, also when rank 0 receives SIGTERM inside its barrier."""
    options = {"rank_signal": (0, signal.SIGTERM, 0.5), "signal_on_marker": "coll_ready"} if stop else {}
    r = run_case(
        "mesh_close_sigterm" if stop else "mesh_close_healthy",
        {"PROBE_COLL": "barrier_slow", "PROBE_SLOW_S": "8"} if stop else {},
        DEADLINE_END,
        cmd=ttrun_cmd(rank_program=[PYTHON, __file__, "--mesh"]),
        **options,
    )
    ended(r)
    for rank in (0, 1):
        rank_saw(r, rank, "open_done")
    if stop:
        fault_delivered(r)
        rank_saw(r, 0, "coll_barrier_enter")
        failed_at(r, 0, "exited with code 143", 143)
    else:
        assert r.exit == 0, str(r)
    clean(r)
    for rank in (0, 1):
        rank_saw(r, rank, "native_mesh_close_returned")
    if stop:
        tore_down(r, ranks=(0,), code=143)
        tore_down(r, ranks=(1,), reason="Python exception DistributedException", code=1)


def test_bare_launch_dead_rank_leaves_no_shm():
    """P29 guard: tt-run --bare drops the TCP-only BTL line, so the shared-memory transport is back. A rank killed
    with the mesh open must still leave no sm_segment behind. If this row fails, the context should set the BTL
    default itself before MPI_Init instead of relying on tt-run's launch line."""
    cmd = context_cmd()
    cmd.insert(cmd.index(PYTHON), "--bare")
    r = run_case("bare_dead_rank", {"PROBE_SCENARIO": "sigkill"}, DEADLINE_END, cmd=cmd)
    ended(r)
    nonzero(r)
    clean(r)


def test_clean_exit_waits_for_a_slow_rank():
    """Rank 1 has finished and exits 0 while rank 0 is still working 8 s longer. A rank that exits 0 starts nothing: no stop, no warning, nothing killed; the job waits for rank 0 and
    exits 0."""
    r = run_case("slow_exit", {"PROBE_SCENARIO": "slow_exit", "PROBE_VICTIM": "0", "PROBE_SLOW_S": "8"}, DEADLINE_END)
    ended(r)
    assert r.exit == 0 and "outcome=clean exit=0" in r.log, str(r)
    assert r.wall_s >= 8, f"the job ended before the slow rank finished: {r}"
    for bad in ("stopping the job", "sent SIGTERM", "job forced down", "a leak", "still running"):
        assert bad not in r.log, f"{bad!r} on a clean job\n{r.log[-3000:]}"
    assert any("[probe r=0 " in line and "main_exit" in line for line in r.log.splitlines()), r.log[-3000:]
    clean(r)


@pytest.mark.parametrize("how", ["second_ctrl_c", "grace_expired"])
def test_stuck_rank_is_forced(how):
    """Ctrl-C while rank 1 is stuck and does not react to SIGTERM (a device wait): rank 0 closes, then the job is
    forced: on a second Ctrl-C by tt-run (the launcher kills every rank), or when the stop grace expires by rank 1's
    own wrapper (its --stop-grace is 2 s below tt-run's, so it fires first: SIGKILL to rank 1, the devices-may-need-a-
    reset line, and prterun ends the job). tt-run returns 130 either way."""
    env = {"PROBE_SCENARIO": "ignore_sigterm", "PROBE_COLL": "barrier"}
    options = ("--stop-grace", "4") if how == "grace_expired" else ()
    r = run_case(
        f"stuck_rank_{how}",
        env,
        DEADLINE_END,
        cmd=context_cmd(ttrun_extra=options),
        launcher_signal=signal.SIGINT,
        launcher_ready=(0, "coll_ready"),
        signal_after=3.0,
        second_launcher_signal_after=3.0 if how == "second_ctrl_c" else None,
    )
    fault_delivered(r)
    ended(r)
    assert r.exit == 130, str(r)
    if how == "second_ctrl_c":
        assert "job forced down" in r.log and "second SIGINT" in r.log and "tt-smi -r" in r.log, r.log[-3000:]
        assert "outcome=forced exit=130" in r.log, r.log[-3000:]
    else:
        assert re.search(r"\[rank 1\] did not exit within its stop grace of \d+ s: forced", r.log), r.log[-3000:]
        assert "tt-smi -r" in r.log and "job forced down" not in r.log, r.log[-3000:]
        assert "outcome=stopped exit=130" in r.log, r.log[-3000:]
    tore_down(r, ranks=(0,))
    clean(r)


def test_default_wait_ignores_operation_timeout_env():
    """A barrier with no timeout argument waits for a late peer despite the Metal runtime timeout."""
    r = run_case(
        "py_barrier_no_timeout",
        {"PROBE_COLL": "barrier_slow", "PROBE_SLOW_S": "2", "TT_METAL_OPERATION_TIMEOUT_SECONDS": "0.2"},
        DEADLINE_END,
    )
    ended(r)
    assert r.exit == 0, str(r)
    rank_saw(r, 0, "coll_barrier_rc=SUCCESS")
    clean(r)


def test_ctrl_z_pauses_and_resumes_the_job():
    """Ctrl-Z (SIGTSTP) at tt-run while the ranks are in a collective pauses every rank; SIGCONT (fg / bg) resumes
    them and the job finishes as if nothing happened: every rank closes its mesh, tt-run returns 0."""
    r = run_case(
        "ctrl_z_in_collective",
        {"PROBE_COLL": "barrier_slow", "PROBE_SLOW_S": "8"},
        DEADLINE_END,
        launcher_signal=signal.SIGTSTP,
        launcher_ready=(0, "coll_ready"),
        signal_after=1.0,
        then_signals=[(signal.SIGCONT, 3.0)],
    )
    fault_delivered(r)
    ended(r)
    paused = re.findall(r"ranks: ([^;]*)", r.signal_sent)[0]
    assert paused == "rank_0=T rank_1=T", f"SIGTSTP did not pause every rank: {paused!r}\n{r}"
    assert r.exit == 0, f"the paused and resumed job did not finish cleanly: {r}\n{r.log[-3000:]}"
    closed(r)
    clean(r)


def test_ttrun_killed_ranks_tear_down():
    """tt-run is SIGKILLed while the ranks sit in a deadlocked collective: its guard (tt-run-guard) stops the
    job, SIGTERM to every rank, and every rank leaves its wait and closes its mesh, as for a Ctrl-C at tt-run."""
    r = run_case(
        "ttrun_killed_in_deadlock",
        {"PROBE_COLL": "send_no_recv"},
        DEADLINE_END,
        launcher_signal=signal.SIGKILL,
        launcher_ready=(0, "coll_ready"),
        signal_after=3.0,
    )
    fault_delivered(r)
    reached(r, 0, "open_done")
    ended(r)
    assert "[tt-run guard] sent SIGTERM to all ranks" in r.log, r.log[-3000:]
    assert "job forced down" not in r.log, r.log[-3000:]
    tore_down(r)
    clean(r)


# ---------------------------------------------------------------------------------------------------------------
# Peer-exit delivery and recovery
# ---------------------------------------------------------------------------------------------------------------
def test_peer_exit_notify_is_an_exception():
    """Rank 0 catches DistributedException during receive and finishes. The job retains rank 1's failure."""
    r = run_case(
        "py_peer_exit_notify",
        {
            "PROBE_SCENARIO": "exit1",
            "PROBE_COLL": "recv_no_send",
            "PROBE_ON_ERROR": "continue",
        },
        DEADLINE_END,
    )
    ended(r)
    assert "the job goes on" in r.log, r.log[-3000:]
    rc_contains(r, 0, "DistributedException")
    reached(r, 0, "main_exit")
    assert r.exit == 1 and "origin=rank 1 on " in r.log, r.log[-3000:]
    assert "requested job-wide STOP" not in r.log, r.log[-3000:]
    clean(r)


def test_peer_exit_notify_survivors_recover():
    """Both survivors catch DistributedException and complete a new barrier after explicit revoke and shrink."""
    r = run_case(
        "py_peer_exit_recover",
        {"PROBE_SCENARIO": "recover"},
        DEADLINE_END,
        cmd=context_cmd(binding=THREE_RANK_BINDING, mapping=None),
    )
    ended(r)
    assert "the job goes on" in r.log, r.log[-3000:]
    for rank in (0, 2):
        assert f"rank {rank} completed the barrier after shrink" in r.log, r.log[-3000:]
    assert r.exit == 1 and "origin=rank 1 on " in r.log, r.log[-3000:]
    assert "requested job-wide STOP" not in r.log and "forced" not in r.log, r.log[-3000:]
    clean(r)


def test_peer_exit_can_recover_outside_mesh_scope():
    """Unwinding closes the mesh before an outer catch recovers the surviving rank."""
    r = run_case(
        "py_peer_recover_outside_mesh",
        {"PROBE_SCENARIO": "recover"},
        DEADLINE_END,
        cmd=ttrun_cmd(rank_program=[PYTHON, __file__, "--mesh"]),
    )
    ended(r)
    assert "rank 0 completed the barrier after shrink" in r.log, r.log[-3000:]
    assert "requested job-wide STOP" not in r.log, r.log[-3000:]
    assert r.exit == 1 and "origin=rank 1 on " in r.log, r.log[-3000:]
    clean(r)


def test_sigterm_during_finalize_and_outside_mpi():
    """The native dispatcher tears down ranks in Python sleep and MPI_Finalize on a launcher stop."""
    r = run_case(
        "py_exit0_peer_sleeps",
        {"PROBE_SCENARIO": "exit0", "PROBE_COLL": "sleep"},
        DEADLINE_END,
        cmd=context_cmd(ttrun_extra=("--stop-grace", "4")),
        launcher_signal=signal.SIGTERM,
        launcher_ready=(0, "coll_ready"),
        signal_after=1.5,
    )
    fault_delivered(r)
    ended(r)
    assert "sent SIGTERM to all ranks" in r.log, r.log[-3000:]
    tore_down(r)
    assert "forced (SIGKILL)" not in r.log, r.log[-3000:]
    assert r.exit == 143, str(r)
    clean(r)


# Python exceptions during mock-mesh close.
def run_mesh_case(name, env, deadline):
    cmd = ttrun_cmd(rank_program=[PYTHON, __file__, "--mesh"])
    return run_case(name, env, deadline, cmd=cmd)


def test_invalid_rank_uncaught_stops_the_job():
    """Rank 0 reports MPI_ERR_RANK. Its peer leaves the barrier with DistributedException and requests STOP."""
    r = run_mesh_case("recv_bad_rank_uncaught", {"PROBE_COLL": "recv_bad_rank_peer_barrier"}, DEADLINE_END)
    ended(r)
    failed_at(r, 0, "Python exception DistributedException: MPI_Irecv", 1)
    assert "MPI_ERR_RANK" in r.log, r.log[-3000:]
    tore_down(r, ranks=(1,), reason="Python exception DistributedException", code=1)
    tore_down(r, ranks=(0,), reason="Python exception DistributedException")
    clean(r)


def test_raise_while_peer_in_split():
    """Rank 1 raises while rank 0 is blocked in MPI_Comm_split. The peer exit interrupts the split."""
    r = run_mesh_case("raise_while_peer_in_split", {"PROBE_COLL": "split_peer_raises"}, DEADLINE_END)
    ended(r)
    failed_at(r, 1, "Python exception RuntimeError: injected failure while the peers are in split", 1)
    reached(r, 0, "coll_split_enter")
    tore_down(r, ranks=(0,), reason="Python exception DistributedException", code=1)
    tore_down(r, ranks=(1,), reason="Python exception")
    clean(r)


def test_raise_after_open():
    """Rank 1 reports its exception during mesh close. Rank 0 tears down after its uncaught peer exit."""
    r = run_mesh_case("raise_after_open", {"PROBE_SCENARIO": "raise"}, DEADLINE_END)
    ended(r)
    reason = "Python exception RuntimeError: injected failure at after_open"
    failed_at(r, 1, reason, 1)
    assert f"[rank 1] {reason} (on " in r.log, r.log[-3000:]
    tore_down(r, ranks=(0,), reason="Python exception DistributedException", code=1)
    tore_down(r, ranks=(1,), reason="Python exception")
    clean(r)


@pytest.mark.parametrize("operation", ["barrier", "sleep"], ids=["in_mpi", "outside_mpi"])
def test_uncaught_peer_exit_closes_mesh(operation):
    check_uncaught_peer_exit(
        ttrun_cmd(rank_program=[PYTHON, __file__, "--mesh"]),
        survivors=(0,),
        reason="Python exception DistributedException",
        mesh_marker="native_mesh_close_returned",
        operation=operation,
    )


def test_uncaught_peer_exit_on_both_survivors():
    check_uncaught_peer_exit(
        context_cmd(binding=THREE_RANK_BINDING, mapping=None),
        survivors=(0, 2),
        reason="Python exception DistributedException",
    )


def test_sigint_one_rank():
    """SIGINT to rank 1 raises KeyboardInterrupt. Rank 0 receives DistributedException and both meshes close."""
    r = run_mesh_case(
        "sigint_one_rank",
        {"PROBE_SCENARIO": "sigint", "TT_LOGGER_LEVEL": "info", "TT_LOGGER_TYPES": "UMD"},
        DEADLINE_END,
    )
    ended(r)
    failed_at(r, 1, "Python exception KeyboardInterrupt", 130)
    for rank in (0, 1):
        rank_saw(r, rank, "native_mesh_close_returned")
    # Each rank owns one cluster. Its destructor finishes after mesh close, during runtime shutdown.
    assert r.log.count("Cluster destructor completed.") == 2, r.log[-4000:]
    tore_down(r, ranks=(0,), reason="Python exception DistributedException", code=1)
    tore_down(r, ranks=(1,), reason="Python exception", code=130)
    clean(r)


def test_exit1_stops_the_job():
    """Rank 1 exits via SystemExit. Its peer leaves the barrier with an uncaught DistributedException."""
    r = run_mesh_case("exit1_after_open", {"PROBE_SCENARIO": "exit1"}, DEADLINE_END)
    ended(r)
    failed_at(r, 1, "Python exception SystemExit: 1", 1)
    tore_down(r, ranks=(0,), reason="Python exception DistributedException", code=1)
    tore_down(r, ranks=(1,), reason="Python exception")
    clean(r)
