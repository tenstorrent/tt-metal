# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The rank program of the teardown sanity, shared by the two Python probes: context_probe.py (level 1: the
DistributedContext alone, no device) and mesh_probe.py (level 2: a mock MeshDevice open around the collectives).

Walks what a real rank walks after tt-run starts it: import ttnn, initialize the distributed context,
open a MeshDevice on the mock cluster in the mesh probe (the control plane's distributed init, the firmware
build environment, no kernels; 5-10 s a rank), one section of collectives on the distributed context, close, exit. Exactly one thing goes wrong, chosen by the environment, on the victim rank or in the
collectives section. Timestamped markers on stdout let the test see how far each rank got and what each
call returned.

Pass --operation-timeout SECONDS to bound a collective in the probe.

Env (all optional):
  PROBE_SCENARIO   clean | mesh_open | raise | exit_nofinalize | sigkill | segv | abort | use_before_init | sigint | fork_helper
                   segv: SIGSEGV to this rank (a crash; tt-run-rank stops the job in its place)
                   cxx_throw: an uncaught C++ exception (std::runtime_error) on this rank, as a C++ TT_FATAL escapes
                   ignore_sigterm: this rank ignores SIGTERM from here on (a rank stuck in a device wait)
                   slow_exit: this rank works PROBE_SLOW_S more after the final barrier, the others exit 0 first
                   sigint: SIGINT to this rank alone (KeyboardInterrupt), the peers untouched (P23)
                   exit1: sys.exit(1), no exception: click's exit, a script's error return (P26)
                   exit0: sys.exit(0) while the peers still work: a logic bug's early return (P27)
                   fork_helper: fork a helper that ignores SIGTERM, then go on and exit cleanly (P24)
  PROBE_PHASE      before_init | after_init | in_open | after_open   (where the scenario lands; default after_open)
  PROBE_VICTIM     the rank that misbehaves (default 1)
  PROBE_DELAY_MS   delay before the fault (default 300; in_open: after open_enter)
  PROBE_COLL       barrier | barrier_skip | barrier_slow | allgather_skip | send_no_recv | recv_no_send | recv_dead_peer | barrier_dead_peer | recv_bad_rank | recv_bad_rank_peer_barrier | split_peer_raises
  PROBE_SLOW_S     seconds a slow-but-arriving peer waits before joining (barrier_slow); must be < the operation timeout
  PROBE_ON_ERROR   exit (default: a failed collective propagates and the rank exits non-zero, as an
                   application would) | continue (record and go on)
  PROBE_FABRIC_RANK   rank that sets FABRIC_2D before open (-1 none): a fabric-config conflict across ranks
  PROBE_MESH_ROWS / PROBE_MESH_COLS   the mesh shape (default 8x4); PROBE_MESH_SHAPE_VICTIM "RxC" on the victim
  PROBE_START_DELAY_S / PROBE_START_DELAY_RANK   sleep before importing ttnn on that rank (a late rank)
  PROBE_PIDDIR     directory for rank_<r>.pid files, so the test can signal one rank from outside
  PROBE_CORE_UNLIMITED=1   raise the core limit before an abort, so the kernel writes a core (P8)
"""

from __future__ import annotations

import argparse
import atexit
import math
import os
import signal
import subprocess
import sys
import threading
import time

T0 = time.time()
RANK = int(os.environ.get("TT_RUN_RANK", os.environ.get("OMPI_COMM_WORLD_RANK", "-1")))


def mark(msg: str) -> None:
    print(f"[probe r={RANK} pid={os.getpid()} t={time.time() - T0:.3f}] {msg}", flush=True)


def env(k: str, d: str) -> str:
    v = os.environ.get(k)
    return v if v else d


SCENARIO = env("PROBE_SCENARIO", "clean")
VICTIM = int(env("PROBE_VICTIM", "1"))
PHASE = env("PROBE_PHASE", "after_open")
COLL = env("PROBE_COLL", "barrier")
DELAY_MS = int(env("PROBE_DELAY_MS", "300"))
ON_ERROR = env("PROBE_ON_ERROR", "exit")
FABRIC_RANK = env("PROBE_FABRIC_RANK", "-1")

_FILE_RANK = RANK  # the launch rank (OMPI_COMM_WORLD_RANK), stable for file names even after ctx_init reassigns RANK
if os.environ.get("PROBE_PIDDIR"):
    os.makedirs(os.environ["PROBE_PIDDIR"], exist_ok=True)
    with open(os.path.join(os.environ["PROBE_PIDDIR"], f"rank_{_FILE_RANK}.pid"), "w") as f:
        f.write(str(os.getpid()))


def _touch(name: str) -> None:
    """Drop a phase marker file the parent harness can wait on, e.g. to signal this rank from outside at a precise
    point. Needed where an in-process timer cannot fire — open_mesh_device holds the GIL, so a Python callback set
    before it only runs after open returns; a parent-sent signal, gated on this marker, lands during open."""
    d = os.environ.get("PROBE_PIDDIR")
    if d:
        open(os.path.join(d, f"rank_{_FILE_RANK}.{name}"), "w").close()


def throw_uncaught_cxx_exception(what: str) -> None:
    """Throw a std::runtime_error through libstdc++ with no C++ handler above it: the C++ runtime finds none and calls
    std::terminate with the exception in flight, the path a TT_FATAL escaping C++ code takes (whatever terminate
    handler is installed then runs, as it would in a C++ rank)."""
    import ctypes

    cxx = ctypes.CDLL("libstdc++.so.6")
    cxx.__cxa_allocate_exception.restype = ctypes.c_void_p
    cxx.__cxa_allocate_exception.argtypes = [ctypes.c_size_t]
    exc = cxx.__cxa_allocate_exception(64)  # room for a std::runtime_error (16 bytes on x86-64)
    getattr(cxx, "_ZNSt13runtime_errorC1EPKc")(ctypes.c_void_p(exc), what.encode())
    cxx.__cxa_throw(
        ctypes.c_void_p(exc),
        ctypes.c_void_p(ctypes.addressof(ctypes.c_char.in_dll(cxx, "_ZTISt13runtime_error"))),
        ctypes.cast(getattr(cxx, "_ZNSt13runtime_errorD1Ev"), ctypes.c_void_p),
    )


def do_fault() -> None:
    time.sleep(DELAY_MS / 1000.0)
    mark(f"victim acting: {SCENARIO} at {PHASE}")
    if SCENARIO == "raise":
        raise RuntimeError(f"injected failure at {PHASE}")  # the Python exception path: unwinds, atexit runs
    if SCENARIO == "abort":
        if env("PROBE_CORE_UNLIMITED", "0") == "1":
            import resource

            try:
                resource.setrlimit(resource.RLIMIT_CORE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
                mark("core limit raised")
            except (ValueError, OSError) as e:
                mark(f"core limit not raised: {e}")
        os.abort()  # the TT_FATAL / std::terminate shape: SIGABRT, no atexit
    if SCENARIO == "exit_nofinalize":
        os._exit(1)
    if SCENARIO == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    if SCENARIO == "segv":
        os.kill(os.getpid(), signal.SIGSEGV)
    if SCENARIO == "cxx_throw":
        throw_uncaught_cxx_exception("injected C++ failure")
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


def maybe_fault(phase: str) -> None:
    if (
        SCENARIO
        in (
            "raise",
            "abort",
            "exit_nofinalize",
            "sigkill",
            "segv",
            "sigint",
            "fork_helper",
            "exit1",
            "exit0",
            "cxx_throw",
            "ignore_sigterm",
        )
        and is_victim()
        and PHASE == phase
    ):
        do_fault()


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


def run(mesh: bool) -> None:
    """The rank's whole life: context init, (the mesh open), the fault and the collectives, (the close), exit."""
    global RANK, SIZE
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation-timeout", metavar="SECONDS", type=float)
    timeout = parser.parse_args().operation_timeout
    if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
        parser.error("--operation-timeout requires a finite nonnegative duration")

    MESH = mesh
    atexit.register(lambda: mark("py_atexit"))

    mark(f"start scenario={SCENARIO} victim={VICTIM} phase={PHASE} coll={COLL} on_error={ON_ERROR} ppid={os.getppid()}")
    _sd = float(env("PROBE_START_DELAY_S", "0"))
    if _sd > 0 and RANK == int(env("PROBE_START_DELAY_RANK", "1")):
        mark(f"start_delay {_sd}s")
        time.sleep(_sd)
    import ttnn  # noqa: E402

    mark("import_done")
    _touch("import_done")  # the parent can gate a signal on the rank being up (e.g. before a rank that waits in init)
    maybe_fault("before_init")
    if SCENARIO == "use_before_init" and is_victim():
        timed("barrier_before_init", ttnn.distributed_context_barrier)
    ttnn.init_distributed_context()
    RANK = int(ttnn.distributed_context_get_rank())
    SIZE = int(ttnn.distributed_context_get_size())
    mark(f"ctx_init rank={RANK} size={SIZE}")
    timed("barrier_init", ttnn.distributed_context_barrier)
    maybe_fault("after_init")

    # ---- open: the control plane's distributed init (the mesh probe only) ----
    fabric_on = MESH and FABRIC_RANK != "-1" and RANK == int(FABRIC_RANK)
    if fabric_on:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
        mark("fabric_config_set FABRIC_2D")
    rows, cols = int(env("PROBE_MESH_ROWS", "8")), int(env("PROBE_MESH_COLS", "4"))
    if is_victim() and env("PROBE_MESH_SHAPE_VICTIM", ""):
        rows, cols = (int(x) for x in env("PROBE_MESH_SHAPE_VICTIM", "").split("x"))
    # A signal fault at in_open (sigkill/sigterm) is sent by the parent harness, gated on the open_enter marker below:
    # open_mesh_device holds the GIL, so an in-process timer cannot fire inside it. Only the in-process faults (a Python
    # raise, an abort, a no-finalize exit) still self-inject here, DELAY_MS after open_enter.
    if SCENARIO in ("raise", "abort", "exit_nofinalize") and is_victim() and PHASE == "in_open":
        threading.Timer(0.0, do_fault).start()
    t = time.time()
    mark(f"open_enter shape={rows}x{cols}" + ("" if MESH else " (no mesh)"))
    _touch("open_enter")  # the parent waits on this to signal a rank precisely while it is inside open
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(rows, cols)) if MESH else None
    mark(f"open_done dt={time.time() - t:.3f}")
    timed("barrier_open", ttnn.distributed_context_barrier)

    # ---- the collectives section ----
    # The fault and the collectives run inside try/finally so the mesh is closed on every way out, the failing rank's
    # included and a SIGTERM's: ttnn turns SIGTERM into SystemExit (P28), and the finally is what a real rank program's
    # `with` block does.
    def barrier():
        ttnn.distributed_context_barrier(timeout_seconds=timeout)

    try:
        maybe_fault("after_open")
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
        elif COLL == "recv_dead_peer":
            if is_victim():
                mark("victim acting: sigkill before the peer's recv")
                os.kill(os.getpid(), signal.SIGKILL)
            elif RANK == 0:
                time.sleep(0.5)
                timed(
                    f"coll_recv_16B_from_{VICTIM}",
                    lambda: ttnn.distributed_context_recv_bytes(16, VICTIM, 7, timeout_seconds=timeout),
                )
        elif COLL == "barrier_dead_peer":
            if is_victim():
                mark("victim acting: sigkill before the peers' barrier")
                os.kill(os.getpid(), signal.SIGKILL)
            else:
                time.sleep(0.5)
                timed("coll_barrier", barrier)
        elif COLL == "recv_bad_rank":
            if RANK == 0:
                timed("coll_recv_8B_from_rank5_nonexistent", lambda: ttnn.distributed_context_recv_bytes(8, 5, 7))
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
        elif COLL == "recover":
            # the survivors of a peer's exit in notify mode: the barrier raises PeerExitError, the survivors shrink
            # the world to themselves (revoke_and_shrink, a collective) and the next barrier works on it
            if not is_victim():
                timed("coll_barrier", barrier)
                timed("coll_revoke_and_shrink", ttnn.distributed_context_revoke_and_shrink)
                mark(
                    f"recover_size={int(ttnn.distributed_context_get_size())} rank={int(ttnn.distributed_context_get_rank())}"
                )
                timed("coll_barrier_after_shrink", ttnn.distributed_context_barrier)
        elif COLL == "sleep":
            if not is_victim():
                mark("coll_sleep: sleeping 60 s in own code, no collective")
                time.sleep(60)

    finally:
        t = time.time()
        mark("close_enter")
        if MESH:
            ttnn.close_mesh_device(mesh)
        mark(f"close_done dt={time.time() - t:.3f}")
    if fabric_on:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    timed("barrier_close", ttnn.distributed_context_barrier)
    if SCENARIO == "slow_exit" and is_victim():
        # A rank that is still busy after the others have finished and exited 0 (a slow driver teardown, a log flush):
        # nothing may stop or kill the job meanwhile.
        slow = float(env("PROBE_SLOW_S", "15"))
        mark(f"slow_exit: still working {slow} s after the others finished")
        time.sleep(slow)
    mark("main_exit")
    sys.exit(0)
