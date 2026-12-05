# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Teardown sanity for ttnn's Python API.

Run this file with pytest for the context and mock-mesh tests. For cases that
need a separate process per rank, tt-run executes this file as a script.
Pass --mesh to exercise exception unwinding through ttnn.close_mesh_device().
"""

from __future__ import annotations

import argparse
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from textwrap import dedent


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
        raise RuntimeError("injected failure at after_open")  # the Python exception path: unwinds, atexit runs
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
    if SCENARIO == "fork_helper":
        # P24: a helper the rank forked (a compile worker, a profiler capture) that ignores SIGTERM and
        # outlives the rank. The rank then goes on and exits cleanly: on an abort prterun kills the rank's whole
        # process group, helper included, so the gap is the clean exit, where prterun only reaps the rank. Its
        # stdio goes to /dev/null so the row measures who ends the helper, not the launcher waiting on a pipe the
        # helper inherited (that second shape is noted in the plan).
        helper = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        mark(f"helper forked pid={helper.pid}; the rank goes on and exits cleanly")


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
    if is_victim() and env("PROBE_MESH_SHAPE_VICTIM", ""):
        rows, cols = (int(x) for x in env("PROBE_MESH_SHAPE_VICTIM", "").split("x"))
    t = time.time()
    mark(f"open_enter shape={rows}x{cols}" + ("" if args.mesh else " (no mesh)"))
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(rows, cols)) if args.mesh else None
    mark(f"open_done dt={time.time() - t:.3f}")
    timed("barrier_open", ttnn.distributed_context_barrier)

    # ---- the collectives section ----
    # The fault and the collectives run inside try/finally so the mesh is closed on every way out, the failing rank's
    # included and a SIGTERM's: ttnn turns SIGTERM into SystemExit (P28), and the finally is what a real rank program's
    # `with` block does.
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
            # collective with no non-blocking form): the split must still be left on the stop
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
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tests/tt_metal/distributed/multiprocess/teardown_sanity"))
from sanity_common import (  # noqa: E402
    DEADLINE_END,
    DEADLINE_HANG,
    PYTHON,
    ROOT,
    _session_dirs,
    clean,
    ended,
    fault_delivered,
    legacy_cmd,
    mpirun_path,
    nonzero,
    run_case,
)
from teardown_common import (  # noqa: E402
    CONFLICT_DESC,
    _singleton,
    closed,
    probe_fixture,
    rank_saw,
    rc_contains,
    reached,
    stopped_at_ttrun,
    stopped_by,
    tore_down,
)

_probe = probe_fixture(Path(__file__))


def run_python_ranks(name: str, code: str, *, ttrun_extra=()):
    cmd = legacy_cmd(ttrun_extra=ttrun_extra, rank_program=[PYTHON, "-c", dedent(code)])
    return run_case(name, {}, DEADLINE_END, cmd=cmd)


def test_clean():
    """Both Python ranks can initialize and complete a barrier."""
    r = run_python_ranks("clean", "import ttnn; ttnn.init_distributed_context(); ttnn.distributed_context_barrier()")
    ended(r)
    assert r.exit == 0, str(r)
    clean(r)


def test_exit_nofinalize():
    """Rank 1 calls os._exit(1) with the mesh open (no atexit, no hook): its wrapper stops the job, rank 0 closes."""
    r = run_case("exit_nofinalize_after_open", {"PROBE_SCENARIO": "exit_nofinalize"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 1, "exited with code 1", 1)
    tore_down(r, ranks=(0,))
    clean(r)


def test_invalid_rank():
    """An invalid source rank raises RuntimeError and the context remains usable."""
    r = run_python_ranks(
        "recv_bad_rank",
        """
        import ttnn

        ttnn.init_distributed_context()
        if int(ttnn.distributed_context_get_rank()) == 0:
            try:
                ttnn.distributed_context_recv_bytes(8, 5, 7)
            except RuntimeError as error:
                assert "MPI_ERR_RANK" in str(error)
            else:
                raise AssertionError("receive accepted an invalid rank")
        ttnn.distributed_context_barrier()
        """,
    )
    ended(r)
    assert r.exit == 0, str(r)
    clean(r)


def test_use_before_init():
    """Calling the barrier before initialization raises, then initialization succeeds."""
    r = run_python_ranks(
        "use_before_init",
        """
        import ttnn

        try:
            ttnn.distributed_context_barrier()
        except RuntimeError as error:
            assert "not initialized" in str(error)
        else:
            raise AssertionError("barrier succeeded before initialization")
        ttnn.init_distributed_context()
        ttnn.distributed_context_barrier()
        """,
    )
    ended(r)
    assert r.exit == 0, str(r)
    clean(r)


def test_barrier_timeout():
    """P16, the per-collective timeout: rank 1 never joins the barrier, so rank 0 would wait forever. With
    a four-second timeout argument, the barrier gives up at the deadline and tears the whole job down (both
    ranks end, nothing left), rather than one rank raising while the peer keeps waiting. Ends well before the hang
    deadline, which proves the operation timeout fired, not the harness kill."""
    r = run_case(
        "barrier_skip", {"PROBE_COLL": "barrier_skip"}, DEADLINE_END, cmd=[*legacy_cmd(), "--operation-timeout", "4"]
    )
    ended(r)
    rc_contains(r, 0, "barrier did not complete within 4 s")
    stopped_by(r, 0, "barrier did not complete within 4 s", 1)
    clean(r)


def test_send_timeout():
    """P16 on send: a send nobody receives gives up at its per-call timeout and the job is torn down."""
    r = run_case(
        "send_no_recv", {"PROBE_COLL": "send_no_recv"}, DEADLINE_END, cmd=[*legacy_cmd(), "--operation-timeout", "4"]
    )
    ended(r)
    rc_contains(r, 1, "send did not complete within 4 s")
    stopped_by(r, 1, "send did not complete within 4 s", 1)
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
    """The user's example on all_gather: rank 1 never joins, so the others would wait in distributed_context_allgather_int
    forever. With the operation timeout set, the call gives up at the deadline and aborts the job (every rank ends),
    not a local raise that leaves the peers waiting."""
    r = run_case(
        "allgather_missing_peer",
        {"PROBE_COLL": "allgather_skip"},
        DEADLINE_END,
        cmd=[*legacy_cmd(), "--operation-timeout", "4"],
    )
    ended(r)
    rc_contains(r, 0, "all_gather did not complete within 4 s")
    stopped_by(r, 0, "all_gather did not complete within 4 s", 1)
    clean(r)


def test_recv_timeout():
    """P16 on recv: rank 0 waits in recv for a peer that never sends; the per-call timeout cancels it at the deadline
    and tears the job down."""
    r = run_case(
        "recv_without_send",
        {"PROBE_COLL": "recv_no_send"},
        DEADLINE_END,
        cmd=[*legacy_cmd(), "--operation-timeout", "4"],
    )
    ended(r)
    rc_contains(r, 0, "recv did not complete within 4 s")
    stopped_by(r, 0, "recv did not complete within 4 s", 1)
    clean(r)


def test_singleton_shm(tmp_path):
    """A tt-metal process nobody launched inits the distributed context as an MPI singleton. Open MPI would leave
    both a 16 MB shared-memory segment and its session directory (``/tmp/ompi.<host>.<uid>/...``) behind, because the
    launcher that reaps them never ran (#63870). The DistributedContext init asks for the ``self`` transport only (no
    shm segment) and steers the session directory into a private ``TMPDIR`` it removes at exit (nothing left). This is
    the less-invasive counterpart of tt-metal #63954, which fixes the same leak by not initialising MPI at all for a
    singleton; both are carried in this PR. Slow, because it imports ttnn; kept in Python like the rest of the suite.

    ``TMPDIR`` is pointed at a fresh directory so the session-dir check is scoped to this job (the shared
    ``/tmp/ompi.*`` tree can hold a concurrent job's subdirs)."""
    sess = tmp_path / "mpi"
    sess.mkdir()
    r = run_case(
        "singleton",
        {"TMPDIR": str(sess)},
        DEADLINE_END,
        cmd=[PYTHON, "-c", "import ttnn; ttnn.init_distributed_context()"],
    )
    ended(r)
    assert r.exit == 0, str(r)
    assert not r.shm_leaked, f"a tt-metal singleton left a shm segment {r.shm_leaked} (#63870)"
    session_dirs = sorted(p.name for p in sess.iterdir() if p.name.startswith(("tt_mpi_singleton", "ompi.")))
    assert not session_dirs, f"a tt-metal singleton left an Open MPI session directory {session_dirs} (#63870)"


def test_singleton_open_close_leaves_nothing(tmp_path):
    """The full path a one-host pytest takes without a launcher: init, open a 1x1 mesh on the mock, close, exit.
    Nothing may be left: no segment, no session directory (the #63870 shape, the P11 fix on the clean path)."""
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
    """A plain pytest on one host hits an exception after init. P31: a world of one has nobody to abort for, so the
    exception exits normally and the atexit that removes the private session directory runs."""
    r, left = _singleton(
        "singleton_raise", "import ttnn; ttnn.init_distributed_context(); raise RuntimeError('boom')", tmp_path
    )
    ended(r)
    nonzero(r)
    assert not r.shm_leaked, f"a tt-metal singleton left a shm segment {r.shm_leaked} (#63870)"
    assert not left, f"a tt-metal singleton that raised left an Open MPI session directory {left} (P31)"


def test_singleton_killed_leaves_nothing(tmp_path):
    """A plain one-host process killed after init (OOM, kill -9) leaves nothing: since #63954 a process no launcher
    started initialises no MPI session, so there is no directory and no segment to remove. (P32's sweep of a stale
    tt_mpi_singleton directory stays in the context as the fallback for an older tree.)"""
    r, left = _singleton(
        "singleton_killed",
        "import ttnn, os, signal; ttnn.init_distributed_context(); os.kill(os.getpid(), signal.SIGKILL)",
        tmp_path,
    )
    ended(r)
    nonzero(r)
    assert not r.shm_leaked, f"a tt-metal singleton left a shm segment {r.shm_leaked} (#63870)"
    assert not left, f"the killed singleton left {left} (#63954 starts no MPI session for an unlaunched process)"


def test_helper_outlives_rank():
    """Rank 1 forks a helper that ignores SIGTERM, then finishes its work and exits cleanly. The launcher kills a rank's
    whole process group on an abort but only reaps the rank on a clean exit, so the helper used to live on until
    tt-run's session sweep found it (launch host only) and turned the clean job into exit 1. P24: the rank's own exit
    path ends the process group it leads (SIGTERM, a grace, SIGKILL) before MPI_Finalize, so the job is clean and exit 0
    without the launcher or tt-run having to sweep."""
    r = run_case("helper_outlives_rank", {"PROBE_SCENARIO": "fork_helper"}, DEADLINE_END)
    ended(r)
    clean(r)
    assert "process(es) of its job alive" not in r.log, (
        "the helper was ended by tt-run's sweep, not by the rank's own exit path\n" + r.log[-2000:]
    )
    assert r.exit == 0, str(r)


def test_helper_ended_by_rank_without_ttrun(tmp_path):
    """P24 at the MPI-context level alone: launched with mpirun directly, so neither tt-run's session sweep nor
    its exit-code handling is in the picture. A one-rank job inits the context, forks a helper that ignores SIGTERM,
    prints the helper's pid and exits cleanly. The MPIContext's exit path must have ended the helper by the time the
    launcher returns; the row checks the pid itself, not a log line."""
    import subprocess

    code = (
        "import ttnn, subprocess, signal, sys; ttnn.init_distributed_context(); "
        "h = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "print('HELPER_PID', h.pid, flush=True)"
    )
    cmd = [
        mpirun_path(),
        "--mca",
        "btl",
        "self,tcp",
        "--allow-run-as-root",
        "--oversubscribe",
        "-np",
        "1",
        PYTHON,
        "-c",
        code,
    ]
    r = run_case("helper_without_ttrun", {"TT_METAL_MOCK_CLUSTER_DESC_PATH": str(CONFLICT_DESC)}, DEADLINE_END, cmd=cmd)
    ended(r)
    assert r.exit == 0, str(r)
    m = re.search(r"HELPER_PID (\d+)", r.log)
    assert m, "the rank did not report its helper's pid\n" + r.log[-2000:]
    helper = int(m.group(1))
    alive = os.path.exists(f"/proc/{helper}")
    if alive:
        os.kill(helper, signal.SIGKILL)  # do not leave it for the next row
    assert not alive, (
        f"the helper (pid {helper}) outlived the rank: the MPIContext exit path did not end it\n" + r.log[-2000:]
    )
    assert "ending 1 process(es) this rank left behind" in r.log, (
        "the context did not report ending the helper\n" + r.log[-2000:]
    )
    clean(r)


def test_context_sweeps_stale_launcher_dir(tmp_path):
    """P25, the fail-safe inside the rank: tt-run's sweep (#65121) reaches the launch host only. A launcher killed on a
    remote host leaves its session directory where only the next job's ranks can see it, so a launched rank's context
    removes the stale launcher directories of its own host at init: the ones whose owner pid (in the name,
    prterun.<host>.<pid>.<uid>) is gone, found through PMIx's PMIX_SYSTEM_TMPDIR, never this job's own
    (PMIX_SERVER_TMPDIR). Launched with mpirun directly so tt-run's own sweep cannot be the one that removes it."""
    import socket
    import subprocess

    helper = subprocess.Popen(["true"])  # a pid that has exited: nobody owns it any more
    helper.wait()
    stale = Path(tempfile.gettempdir()) / f"prterun.{socket.gethostname()}.{helper.pid}.{os.getuid()}"
    (stale / "hwloc.sm").mkdir(parents=True, exist_ok=True)
    assert str(stale) in _session_dirs()
    code = "import ttnn; ttnn.init_distributed_context(); print('CTX_OK', flush=True)"
    cmd = [
        mpirun_path(),
        "--mca",
        "btl",
        "self,tcp",
        "--allow-run-as-root",
        "--oversubscribe",
        "-np",
        "1",
        PYTHON,
        "-c",
        code,
    ]
    r = run_case("context_sweeps_stale", {"TT_METAL_MOCK_CLUSTER_DESC_PATH": str(CONFLICT_DESC)}, DEADLINE_END, cmd=cmd)
    ended(r)
    assert r.exit == 0, str(r)
    assert "CTX_OK" in r.log, str(r)
    assert not stale.exists(), f"the stale launcher directory survived the next job's init: {stale}"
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
        cmd=[*legacy_cmd(), "--operation-timeout", "4"],
    )
    ended(r)
    nonzero(r)
    clean(r)


def test_sigterm_runs_close():
    """SIGTERM reaches rank 1 alone from outside the launcher (kill <pid>, scancel of one task). P28: rank 1 closes
    and exits 143; its wrapper saw no stop, so it reports the exit as a failure and stops the job: every rank leaves
    its wait, closes its mesh and exits; tt-run returns 143 naming rank 1."""
    r = run_case(
        "sigterm_one_rank",
        {"PROBE_COLL": "barrier_slow", "PROBE_SLOW_S": "8"},
        DEADLINE_END,
        rank_signal=(1, signal.SIGTERM, 0.5),
        signal_on_marker="coll_ready",
    )
    fault_delivered(r)
    ended(r)
    stopped_by(r, 1, "exited with code 143", 143)  # a SIGTERM its wrapper did not deliver: reported as a failure
    tore_down(r)
    clean(r)


def test_bare_launch_dead_rank_leaves_no_shm():
    """P29 guard: tt-run --bare drops the TCP-only BTL line, so the shared-memory transport is back. A rank killed
    with the mesh open must still leave no sm_segment behind. If this row fails, the context should set the BTL
    default itself before MPI_Init instead of relying on tt-run's launch line."""
    cmd = legacy_cmd()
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
    if how == "grace_expired":
        env["TT_RUN_STOP_GRACE_S"] = "4"
    r = run_case(
        f"stuck_rank_{how}",
        env,
        DEADLINE_END,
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
    """tt-run is SIGKILLed while the ranks sit in a deadlocked collective: its guard (tt-run-rank --guard) stops the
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
# a peer's exit while the job goes on (tt-run-rank --on-peer-exit notify): the receiver and the recovery
# ---------------------------------------------------------------------------------------------------------------
def test_peer_exit_notify_is_an_exception():
    """--on-peer-exit notify: rank 1 exits 1 while rank 0 waits in a receive from it; the job goes on. Rank 0's
    SIGUSR1 handler raises ttnn.PeerExitError in the main thread; the probe records it (PROBE_ON_ERROR=continue),
    closes and exits 0."""
    r = run_case(
        "py_peer_exit_notify",
        {
            "PROBE_SCENARIO": "exit1",
            "PROBE_COLL": "recv_no_send",
            "PROBE_ON_ERROR": "continue",
        },
        DEADLINE_END,
        cmd=legacy_cmd(ttrun_extra=("--on-peer-exit", "notify")),
    )
    ended(r)
    assert "the job goes on" in r.log, r.log[-3000:]
    rc_contains(r, 0, "PeerExitError")
    reached(r, 0, "main_exit")
    assert "stopping the job" not in r.log, r.log[-3000:]
    clean(r)


def test_peer_exit_notify_survivors_recover():
    """--on-peer-exit notify, the recovery: rank 1 exits 1, rank 0's barrier raises PeerExitError, rank 0 calls
    ttnn.distributed_context_revoke_and_shrink() (ULFM: the world becomes the survivors) and its next barrier works
    on the shrunken world; it exits 0. Nothing is stopped or forced."""
    r = run_python_ranks(
        "py_peer_exit_recover",
        """
        import sys
        import ttnn

        ttnn.init_distributed_context()
        rank = int(ttnn.distributed_context_get_rank())
        ttnn.distributed_context_barrier()
        if rank == 1:
            sys.exit(1)
        try:
            ttnn.distributed_context_barrier(timeout_seconds=5)
        except ttnn.PeerExitError:
            ttnn.distributed_context_revoke_and_shrink()
        else:
            raise AssertionError("the barrier did not report rank 1's exit")
        assert int(ttnn.distributed_context_get_size()) == 1
        assert int(ttnn.distributed_context_get_rank()) == 0
        ttnn.distributed_context_barrier(timeout_seconds=5)
        print("rank 0 completed the barrier after shrink", flush=True)
        """,
        ttrun_extra=("--on-peer-exit", "notify"),
    )
    ended(r)
    assert "the job goes on" in r.log, r.log[-3000:]
    assert any(line.endswith("rank 0 completed the barrier after shrink") for line in r.log.splitlines()), r.log[-3000:]
    assert r.exit == 1 and "origin=rank 1 on " in r.log, r.log[-3000:]
    assert "stopping the job" not in r.log and "forced" not in r.log, r.log[-3000:]
    clean(r)


def test_exit0_with_peer_in_own_code_is_forced_at_the_clock():
    """P27, the finalize fence: rank 1 exits 0 while rank 0 sleeps in its own code (no collective, no error anywhere).
    Rank 1 blocks in MPI_Finalize, which no signal interrupts and which this context never bounds (a bounded fence
    aborted real jobs). Only a stop ends it (here SIGTERM at tt-run once rank 0 is in its sleep; a --job-timeout is
    the same stop on a clock): rank 0's Python handler tears it down at the next bytecode, and rank 0's exit usually
    releases rank 1's finalize (ULFM reports the peer gone); when it does not in time, rank 1 is forced by its
    wrapper after the stop grace. Either way the job ends 143."""
    r = run_case(
        "py_exit0_peer_sleeps",
        {"PROBE_SCENARIO": "exit0", "PROBE_COLL": "sleep", "TT_RUN_STOP_GRACE_S": "4"},
        DEADLINE_END,
        launcher_signal=signal.SIGTERM,
        launcher_ready=(0, "coll_ready"),
        signal_after=1.5,
    )
    fault_delivered(r)
    ended(r)
    assert "sent SIGTERM to all ranks" in r.log, r.log[-3000:]
    tore_down(r, ranks=(0,))
    assert r.exit == 143, str(r)
    clean(r)


# Python exceptions during mock-mesh close.
def run_mesh_case(name, env, deadline):
    cmd = legacy_cmd(rank_program=[PYTHON, __file__, "--mesh"])
    return run_case(name, env, deadline, cmd=cmd)


def test_invalid_rank_uncaught_stops_the_job():
    """The same receive from a rank that does not exist, but nothing catches it: the RuntimeError unwinds into the
    mesh close, the close stops the job, rank 1 leaves the barrier it was in on the SIGTERM and closes, and tt-run
    returns 1 naming rank 0 and the MPI error."""
    r = run_mesh_case("recv_bad_rank_uncaught", {"PROBE_COLL": "recv_bad_rank_peer_barrier"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 0, "Python exception RuntimeError: MPI_Irecv", 1)
    assert "MPI_ERR_RANK" in r.log, r.log[-3000:]
    tore_down(r, ranks=(1,))
    tore_down(r, ranks=(0,), reason="Python exception RuntimeError")
    clean(r)


def test_raise_while_peer_in_split():
    """Rank 1 raises while rank 0 is inside a communicator split (the one context call with no non-blocking form,
    used by every mesh open and by the control plane): rank 0 must still leave it on the SIGTERM, close its mesh and
    exit, so the job ends with 1 naming rank 1 instead of rank 0 sitting in MPI_Comm_split until the force."""
    r = run_mesh_case("raise_while_peer_in_split", {"PROBE_COLL": "split_peer_raises"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 1, "Python exception RuntimeError: injected failure while the peers are in split", 1)
    reached(r, 0, "coll_split_enter")
    tore_down(r, ranks=(0,))
    tore_down(r, ranks=(1,), reason="Python exception")
    clean(r)


def test_raise_after_open():
    """Rank 1 raises after open: on the way out its finally closes the mesh, and that close stops the job first (the
    exception is in flight), so rank 0 leaves its barrier on the SIGTERM and closes too, instead of rank 1's close
    waiting on rank 0. tt-run returns 1 naming rank 1 and the exception."""
    r = run_mesh_case("raise_after_open", {"PROBE_SCENARIO": "raise"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 1, "Python exception RuntimeError: injected failure at after_open", 1)
    tore_down(r, ranks=(0,))
    tore_down(r, ranks=(1,), reason="Python exception")
    clean(r)


def test_bad_shape():
    """Rank 1 asks for a mesh the descriptor cannot hold: the shape check in open is a TT_FATAL (a C++ exception,
    raised in Python as RuntimeError, its message several lines long) on every rank. The job is stopped with code 1,
    and tt-run reads the wrapper's one-line stop line and names the rank, not prterun's banner."""
    r = run_mesh_case("bad_shape_rank1", {"PROBE_MESH_SHAPE_VICTIM": "9x9"}, DEADLINE_END)
    ended(r)
    m = re.search(
        r"\[rank (\d+)\] Python exception RuntimeError: TT_FATAL.*"
        r"ranks disagree on the requested mesh shape.* \(on \S+, pid \d+\); stopping the job \(exit 1\)",
        r.log,
    )
    assert m, f"no one-line stop line for the TT_FATAL\n{r.log[-3000:]}"
    assert r.exit == 1 and f"origin=rank {m.group(1)} on" in r.log and "outcome=failed exit=1" in r.log, str(r)
    assert "the launcher then killed the other ranks" not in r.log and "job forced down" not in r.log, r.log[-3000:]
    clean(r)


def test_sigint_one_rank():
    """SIGINT reaches rank 1 only (a user interrupts one pid): KeyboardInterrupt. P23: it stops the job with 130 (from
    the mesh close it unwinds through), so the peer leaves its collective and closes."""
    r = run_mesh_case("sigint_one_rank", {"PROBE_SCENARIO": "sigint"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 1, "Python exception KeyboardInterrupt", 130)
    tore_down(r, ranks=(0,))
    tore_down(r, ranks=(1,), reason="Python exception")
    clean(r)


def test_exit1_stops_the_job():
    """Rank 1 calls sys.exit(1) after open, the way click or a script's error return does. P26: sys.exit stops the job
    at the call (SIGTERM to every rank), then the SystemExit unwinds through the finally that closes the mesh. Every
    rank closes and leaves together; tt-run returns 1 naming rank 1."""
    r = run_mesh_case("exit1_after_open", {"PROBE_SCENARIO": "exit1"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 1, "Python exception SystemExit: 1", 1)
    tore_down(r, ranks=(0,))
    tore_down(r, ranks=(1,), reason="Python exception")
    clean(r)
