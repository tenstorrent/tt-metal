# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Teardown sanity, level 1, C++: the DistributedContext alone, no device.

Two C++ ranks (``rank_probe.cpp`` built as ``teardown_context_probe``) under tt-run on the CPU, one injected fault
per row. What the rank side must do, with no Python above it: a signal is seen (the C handler sets the flag, the
wait in flight throws, the uncaught exception reaches ``std::terminate`` and ``teardown``); a failure (an uncaught
exception, ``exit(n)``, ``abort(n)``) writes the failed word to the wrapper and reaches ``teardown`` with the right
code; a peer's death or exit is delivered as an exception; a wait past the operation timeout fails the rank.
Python binding and interpreter behavior are covered in test_teardown_sanity.py.

Run: pytest tests/tt_metal/distributed/multiprocess/teardown_sanity/test_context_cpp.py -v (a tree built with
BUILD_TESTS, the python environment; the rows skip when the probe is not built).
"""

from __future__ import annotations

import re
import signal
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sanity_common import (  # noqa: E402
    DEADLINE_END,
    DEADLINE_HANG,
    ROOT,
    clean,
    ended,
    fault_delivered,
    legacy_cmd,
    nonzero,
    run_case,
)
from teardown_common import (  # noqa: E402
    _both_ranks_were_in_the_collective,
    probe_fixture,
    rank_checkpoints,
    rank_saw,
    rc_contains,
    reached,
    stopped_at_ttrun,
    stopped_by,
    tore_down,
)

PROBE_BIN = ROOT / "build/test/tt_metal/distributed/teardown_context_probe"
_probe = probe_fixture(PROBE_BIN)
UNCAUGHT = "uncaught C++ exception: injected failure at after_open"


# ---------------------------------------------------------------------------------------------------------------
# the stop: SIGTERM is seen wherever the rank is
# ---------------------------------------------------------------------------------------------------------------
def test_clean():
    """Two ranks, a barrier, exit 0: no teardown line, nothing stopped, nothing left."""
    r = run_case("cpp_clean", {}, DEADLINE_END)
    ended(r)
    assert r.exit == 0 and "outcome=clean exit=0" in r.log, str(r)
    assert "teardown initiated" not in r.log and "stopping the job" not in r.log, r.log[-3000:]
    clean(r)


@pytest.mark.parametrize(
    "coll, victim, waiting_rank",
    [("barrier_slow", 0, 1), ("recv_no_send", 1, 0), ("split_slow", 0, 1)],
    ids=["in_barrier", "in_recv", "in_split"],
)
def test_sigterm_in_a_wait(coll, victim, waiting_rank):
    """SIGTERM interrupts a pending barrier, receive, or split before its per-call deadline."""
    r = run_case(
        f"cpp_sigterm_{coll}",
        {"PROBE_COLL": coll, "PROBE_VICTIM": str(victim), "PROBE_SLOW_S": "8"},
        DEADLINE_END,
        cmd=[*legacy_cmd(), "--operation-timeout", "5"],
        rank_signal=(waiting_rank, signal.SIGTERM, 1.5),
        signal_on_marker="coll_ready",
    )
    fault_delivered(r)
    ended(r)
    stopped_by(r, waiting_rank, "exited with code 143", 143)
    tore_down(r, ranks=(waiting_rank, 1 - waiting_rank), reason="SIGTERM")
    rc_contains(r, waiting_rank, "abandoned, the job is stopping")
    assert "did not complete within 5 s" not in r.log, r.log[-3000:]
    clean(r)


def test_sigterm_outside_any_wait_is_forced():
    """SIGTERM lands on rank 1 while it sleeps in its own code, never calling the context again: the C handler only
    sets the flag and nothing reads it (a C++ rank has no Python handler to run at the next bytecode). Documented:
    the job's --job-timeout stops the job and the wrapper forces rank 1 after its stop grace, with the tt-smi line."""
    r = run_case(
        "cpp_sigterm_idle",
        {"PROBE_SCENARIO": "hang", "PROBE_PHASE": "after_open", "TT_RUN_STOP_GRACE_S": "4"},
        DEADLINE_END,
        cmd=legacy_cmd(ttrun_extra=("--job-timeout", "6")),
    )
    ended(r)
    assert re.search(r"\[rank 1\] did not exit within its stop grace of \d+ s: forced", r.log), r.log[-3000:]
    assert "tt-smi -r" in r.log, r.log[-3000:]
    tore_down(r, ranks=(0,))
    clean(r)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["ctrl_c", "sigterm"])
def test_stop_at_ttrun(sig):
    """Ctrl-C or SIGTERM at tt-run while both ranks sit in a slow barrier: every rank's wait throws on the SIGTERM
    and leaves through teardown; 130 / 143."""
    r = run_case(
        f"cpp_stop_{sig.name}",
        {"PROBE_COLL": "barrier_slow", "PROBE_SLOW_S": "8"},
        DEADLINE_END,
        launcher_signal=sig,
        launcher_ready=(0, "coll_ready"),
        signal_after=1.0,
    )
    fault_delivered(r)
    stopped_at_ttrun(r, sig)
    clean(r)


def test_sigterm_to_one_rank():
    """SIGTERM to rank 1's pid only (kill, scancel of one task) while it waits: it leaves with 143 without a stop
    having reached its wrapper, which reports "exited with code 143" and stops the job."""
    r = run_case(
        "cpp_sigterm_one_rank",
        {"PROBE_COLL": "barrier_slow", "PROBE_VICTIM": "0", "PROBE_SLOW_S": "8"},
        DEADLINE_END,
        rank_signal=(1, signal.SIGTERM, 1.0),
        signal_on_marker="coll_ready",
    )
    ended(r)
    stopped_by(r, 1, "exited with code 143", 143)
    tore_down(r)
    clean(r)


# ---------------------------------------------------------------------------------------------------------------
# a failure: the failed word reaches the wrapper, the rank leaves through teardown with its code
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "scenario, reason, code",
    [
        ("throw", UNCAUGHT, 1),
        ("exit1", "exited with code 1", 1),
        ("abort_n", "abort(2)", 2),
    ],
    ids=["uncaught_exception", "exit_1", "abort_2"],
)
def test_failure_stops_the_job(scenario, reason, code):
    """Rank 1 fails in its own code while rank 0 waits in a barrier: an uncaught exception (the TT_FATAL shape,
    std::terminate), exit(1) (on_exit sees the status), DistributedContext::abort(2). The rank writes the failed
    word and leaves through teardown with its code; the wrapper stops the job with that reason; rank 0 tears down."""
    r = run_case(f"cpp_{scenario}", {"PROBE_SCENARIO": scenario, "PROBE_PHASE": "after_open"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 1, reason, code)
    tore_down(r, ranks=(1,), reason=reason)
    tore_down(r, ranks=(0,))
    clean(r)


def test_exit_without_hooks():
    """Rank 1 _exit(1)s: no hook runs and no teardown line; its wrapper sees the exit and stops the job."""
    r = run_case(
        "cpp_exit_nofinalize", {"PROBE_SCENARIO": "exit_nofinalize", "PROBE_PHASE": "after_open"}, DEADLINE_END
    )
    ended(r)
    stopped_by(r, 1, "exited with code 1", 1)
    assert "[rank 1] teardown initiated" not in r.log, r.log[-3000:]
    tore_down(r, ranks=(0,))
    clean(r)


@pytest.mark.parametrize(
    "scenario, signum",
    [("sigkill", 9), ("segv", 11), ("abort", 6), ("sigint", 2)],
    ids=["sigkill", "segv", "abort", "sigint"],
)
def test_death_stops_the_job(scenario, signum):
    """Rank 1 dies on a signal (SIGKILL, SIGSEGV, abort(), a SIGINT to its pid: the default disposition for a C++
    rank): its wrapper stops the job in its place, naming the signal; rank 0 tears down; 128 + the signal."""
    r = run_case(f"cpp_{scenario}", {"PROBE_SCENARIO": scenario, "PROBE_PHASE": "after_open"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 1, f"killed by signal {signum}", 128 + signum)
    tore_down(r, ranks=(0,))
    clean(r)


def test_throw_while_peer_in_split():
    """Rank 1 throws while rank 0 is inside a communicator split (no non-blocking form in MPI; it runs on a helper
    thread and is polled): rank 0 leaves it on the SIGTERM and tears down; 1 naming rank 1."""
    r = run_case("cpp_split_peer_throws", {"PROBE_COLL": "split_peer_throws"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 1, "uncaught C++ exception: injected failure while the peers are in split", 1)
    reached(r, 0, "coll_split_enter")
    tore_down(r, ranks=(0,))
    clean(r)


# ---------------------------------------------------------------------------------------------------------------
# a peer's death or exit, delivered to the survivor
# ---------------------------------------------------------------------------------------------------------------
def test_peer_dead_ulfm_leaves_as_stopped():
    """Rank 1 SIGKILLed with ULFM on, so rank 0's barrier sees MPI_ERR_PROC_FAILED: the wait gives the dead rank's
    wrapper's SIGTERM up to 2 s and rank 0 leaves as a stopped rank (the wait throws "abandoned", std::terminate,
    teardown(SIGTERM)), not as a second failure."""
    r = run_case(
        "cpp_peer_dead_ulfm",
        {"PROBE_COLL": "barrier_dead_peer", "TT_RUN_STOP_GRACE_S": "6"},
        DEADLINE_HANG,
        cmd=legacy_cmd("--with-ft ulfm"),
    )
    ended(r)
    assert re.search(r"\[rank 1\] .*killed by signal 9.*stopping the job \(exit 137\)", r.log), r.log[-3000:]
    tore_down(r, ranks=(0,), reason="SIGTERM")
    assert "[rank 0] teardown initiated: uncaught" not in r.log, r.log[-3000:]
    clean(r)


def test_peer_dead_with_its_wrapper_is_named_by_the_survivor():
    """Rank 1 and its wrapper SIGKILLed together (a lost node): no stop line, no SIGTERM. Rank 0's barrier sees
    MPI_ERR_PROC_FAILED, waits its 2 s for a signal that never comes, then fails on its own naming the dead world
    rank (MPIX_Comm_get_failed): "world rank(s) 1 gone and no stop reached this rank within 2 s". Its wrapper
    stops the job; nothing left."""
    r = run_case(
        "cpp_peer_dead_with_wrapper",
        {"PROBE_COLL": "barrier_dead_peer", "PROBE_SCENARIO": "sigkill_with_wrapper", "TT_RUN_STOP_GRACE_S": "6"},
        DEADLINE_HANG,
        cmd=legacy_cmd("--with-ft ulfm"),
    )
    ended(r)
    assert "world rank(s) 1 gone and no stop reached this rank within 2 s" in r.log, r.log[-3000:]
    tore_down(r, ranks=(0,), reason="uncaught C++ exception: MPI_Test failed: world rank(s) 1 gone")
    clean(r)


def test_peer_exit_notify_is_an_exception():
    """tt-run --on-peer-exit notify: rank 1 exits 1 while rank 0 waits in a receive from it, and the job goes on.
    Rank 0's wait throws PeerExitError (the SIGUSR1 receiver); the probe catches it (PROBE_ON_ERROR=continue),
    closes and exits 0."""
    r = run_case(
        "cpp_peer_exit_notify",
        {
            "PROBE_SCENARIO": "exit1",
            "PROBE_PHASE": "after_open",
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
    """tt-run --on-peer-exit notify, the recovery: rank 1 exits 1, rank 0's barrier throws PeerExitError, rank 0
    calls revoke_and_shrink() (ULFM: the world becomes the survivors) and its next barrier works on the shrunken
    world; it exits 0. The job goes on, nothing is stopped or forced."""
    r = run_case(
        "cpp_peer_exit_recover",
        {
            "PROBE_SCENARIO": "exit1",
            "PROBE_PHASE": "after_open",
            "PROBE_COLL": "recover",
            "PROBE_ON_ERROR": "continue",
        },
        DEADLINE_END,
        cmd=[*legacy_cmd(ttrun_extra=("--on-peer-exit", "notify")), "--operation-timeout", "5"],
    )
    ended(r)
    assert "the job goes on" in r.log, r.log[-3000:]
    rc_contains(r, 0, "PeerExitError")
    assert "did not complete within 5 s" not in r.log, r.log[-3000:]
    rank_saw(r, 0, "recover_size=1 rank=0")
    rank_saw(r, 0, "coll_barrier_after_shrink_rc=SUCCESS")
    reached(r, 0, "main_exit")
    assert "stopping the job" not in r.log and "forced" not in r.log, r.log[-3000:]
    clean(r)


def test_exit0_with_peer_in_own_code_is_forced_at_the_clock():
    """P27, the finalize fence: rank 1 exits 0 while rank 0 sleeps in its own code (no collective, no error anywhere).
    Rank 1 blocks in MPI_Finalize, which no signal interrupts and which this context never bounds (a bounded fence
    aborted real jobs). Only a stop ends it (here SIGTERM at tt-run once rank 0 is in its sleep; a --job-timeout is
    the same stop on a clock): rank 0's C++ sleep never reads the flag either, so both are forced by their wrappers
    after the stop grace; the job ends 143. Documented; the stop is the backstop."""
    r = run_case(
        "cpp_exit0_peer_sleeps",
        {"PROBE_SCENARIO": "exit0", "PROBE_PHASE": "after_open", "PROBE_COLL": "sleep", "TT_RUN_STOP_GRACE_S": "4"},
        DEADLINE_END,
        launcher_signal=signal.SIGTERM,
        launcher_ready=(0, "coll_ready"),
        signal_after=1.5,
    )
    fault_delivered(r)
    ended(r)
    assert "sent SIGTERM to all ranks" in r.log, r.log[-3000:]
    assert re.search(r"\[rank 1\] did not exit within its stop grace of \d+ s: forced", r.log), r.log[-3000:]
    assert r.exit == 143, str(r)
    clean(r)


@pytest.mark.parametrize(
    "coll, what, waiting_rank",
    [
        ("barrier_skip", "barrier", 0),
        ("send_no_recv", "send", 1),
        ("recv_no_send", "recv", 0),
        ("irecv_no_send", "wait", 0),
        ("allgather_skip", "all_gather", 0),
        ("split_slow", "split", 0),
    ],
)
def test_operation_timeout_fails_the_rank(coll, what, waiting_rank):
    """An explicit four-second timeout raises at the pending call and reports the failing rank."""
    r = run_case(
        f"cpp_timeout_{coll}",
        {"PROBE_COLL": coll, "PROBE_SLOW_S": "8"},
        DEADLINE_END,
        cmd=[*legacy_cmd(), "--operation-timeout", "4"],
    )
    ended(r)
    reason = f"{what} did not complete within 4 s"
    rc_contains(r, waiting_rank, reason)
    stopped_by(r, waiting_rank, reason, 1)
    tore_down(r, ranks=(waiting_rank,), reason=reason)
    clean(r)


def test_slow_collective_is_not_a_timeout():
    """Rank 1 joins the barrier 2 s late under a 5 s timeout: nothing fails, exit 0."""
    r = run_case(
        "cpp_slow_collective_ok",
        {"PROBE_COLL": "barrier_slow", "PROBE_SLOW_S": "2"},
        DEADLINE_END,
        cmd=[*legacy_cmd(), "--operation-timeout", "5"],
    )
    ended(r)
    assert r.exit == 0 and "stopping the job" not in r.log, str(r)
    clean(r)


def test_default_wait_ignores_operation_timeout_env():
    """A barrier with no timeout argument waits for a late peer despite the Metal runtime timeout."""
    r = run_case(
        "cpp_barrier_no_timeout",
        {"PROBE_COLL": "barrier_slow", "PROBE_SLOW_S": "2", "TT_METAL_OPERATION_TIMEOUT_SECONDS": "0.2"},
        DEADLINE_END,
    )
    ended(r)
    assert r.exit == 0, str(r)
    rank_saw(r, 0, "coll_barrier_rc=SUCCESS")
    clean(r)


def test_launch_timeout_ends_stalled_mpi_init():
    """Both programs start, but rank 0 waits in MPI_Init_thread for the delayed rank 1."""
    from ttnn.distributed.ttrun import CheckpointState, ReportCode

    r = run_case(
        "cpp_init_timeout",
        {"PROBE_START_DELAY_S": "20", "TT_RUN_STOP_GRACE_S": "5"},
        DEADLINE_END,
        cmd=legacy_cmd(ttrun_extra=("--launch-timeout", "6")),
    )
    ended(r)
    assert "[rank 1] up" in r.log, r.log[-3000:]
    observed = [(p.rank, p.checkpoint_state) for p in rank_checkpoints(r.log, ReportCode.MPI_INITIALIZATION)]
    assert observed == [(0, CheckpointState.ENTERED)], r.log[-3000:]
    assert "MPI_Init_thread did not finish within --launch-timeout 6 s (ranks 0 on " in r.log, r.log[-3000:]
    assert r.exit == 242, str(r)
    clean(r)


def test_application_checkpoint():
    """Check that the wrapper adds rank identity and preserves a C++ checkpoint's payload."""
    from ttnn.distributed.ttrun import CheckpointState, ReportCode

    r = run_case("cpp_application_checkpoint", {"PROBE_COLL": "checkpoint"}, DEADLINE_END)
    ended(r)
    assert r.exit == 0, str(r)
    reports = list(rank_checkpoints(r.log, ReportCode.APPLICATION_CHECKPOINT))
    assert sorted(p.rank for p in reports) == [0, 1], r.log[-3000:]
    for p in reports:
        assert p.host and p.checkpoint_state == CheckpointState.REACHED and p.detail == 'loaded "weights"\nready', p
    clean(r)


def test_early_exit0_peer_times_out():
    """Rank 1 exits 0 while rank 0 enters a barrier (P27: no error anywhere): with the operation timeout set, rank
    0's barrier gives up and fails the rank; the job ends 1 naming rank 0."""
    r = run_case(
        "cpp_exit0_early",
        {"PROBE_SCENARIO": "exit0", "PROBE_PHASE": "after_open"},
        DEADLINE_END,
        cmd=[*legacy_cmd(), "--operation-timeout", "4"],
    )
    ended(r)
    stopped_by(r, 0, "barrier did not complete within", 1)
    clean(r)


def test_ctrl_z_pauses_and_resumes():
    """SIGTSTP then SIGCONT at tt-run while the ranks are in a slow barrier: the job pauses, resumes, and ends 0."""
    r = run_case(
        "cpp_ctrl_z",
        {"PROBE_COLL": "barrier_slow", "PROBE_SLOW_S": "6"},
        DEADLINE_END,
        launcher_signal=signal.SIGTSTP,
        launcher_ready=(0, "coll_ready"),
        signal_after=1.0,
        then_signals=[(signal.SIGCONT, 3.0)],
    )
    fault_delivered(r)
    ended(r)
    assert r.exit == 0 and "outcome=clean exit=0" in r.log, str(r)
    reached(r, 0, "main_exit")
    clean(r)


def test_dead_peer_barrier():
    """Rank 1 is SIGKILLed before a barrier. Its wrapper (tt-run-rank) stops the job in its place: rank 0 leaves the
    barrier on the SIGTERM, enters teardown, and tt-run returns 137 naming rank 1."""
    r = run_case("dead_peer_barrier", {"PROBE_COLL": "barrier_dead_peer"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 1, "was killed by signal 9 (SIGKILL)", 137)
    tore_down(r, ranks=(0,))
    clean(r)


def test_dead_peer_recv():
    """Rank 1 is SIGKILLed before rank 0's recv: rank 0 leaves the recv on the SIGTERM and tears down; 137, rank 1."""
    r = run_case("dead_peer_recv", {"PROBE_COLL": "recv_dead_peer"}, DEADLINE_END)
    ended(r)
    stopped_by(r, 1, "was killed by signal 9 (SIGKILL)", 137)
    tore_down(r, ranks=(0,))
    clean(r)


def test_sigkill_before_init():
    """Rank 1 is SIGKILLed before the context exists: its wrapper stops the job, rank 0 leaves MPI_Init's wait."""
    r = run_case("sigkill_before_init", {"PROBE_SCENARIO": "sigkill", "PROBE_PHASE": "before_init"}, DEADLINE_HANG)
    ended(r)
    assert r.exit == 137 and "[rank 1] " in r.log, str(r)
    clean(r)


def test_ctrl_c_in_init():
    """SIGINT at tt-run while rank 0 waits in MPI_Init for a rank 1 that starts 75 s late: nothing may be left."""
    r = run_case(
        "ctrl_c_in_init",
        {"PROBE_START_DELAY_S": "75", "PROBE_START_DELAY_RANK": "1"},
        DEADLINE_END + 30,
        launcher_signal=signal.SIGINT,
        launcher_ready=(0, "import_done"),  # rank 0 is up and about to block in init waiting for the late rank 1
        signal_after=5.0,
    )
    fault_delivered(r)
    ended(r)
    clean(r)


def test_job_timeout():
    """The job deadline interrupts the pending send and barrier on both ranks."""
    r = run_case(
        "send_no_recv+job_timeout20",
        {"PROBE_COLL": "send_no_recv"},
        DEADLINE_END + 60,
        cmd=legacy_cmd(ttrun_extra=("--job-timeout", "20")),
    )
    ended(r)
    assert r.exit == 241, str(r)
    _both_ranks_were_in_the_collective(r)
    tore_down(r)
    assert "the job reached its --job-timeout of 20 s: sent SIGTERM to all ranks" in r.log, r.log[-3000:]
    assert "outcome=stopped exit=241" in r.log and "job forced down" not in r.log, r.log[-3000:]
    clean(r)


def test_prte_timeout():
    """PRRTE's own deadline forces a stop. Both ranks enter teardown and tt-run preserves exit 241."""
    r = run_case(
        "send_no_recv+prte_timeout20", {"PROBE_COLL": "send_no_recv"}, DEADLINE_END + 20, cmd=legacy_cmd("--timeout 20")
    )
    ended(r)
    assert r.exit == 241, str(r)
    _both_ranks_were_in_the_collective(r)
    tore_down(r)
    assert "PRRTE --timeout from --mpi-args" in r.log and "outcome=forced exit=241" in r.log, r.log[-3000:]
    clean(r)


def test_launcher_killed_no_session_dir():
    """kill -9 of prterun while the ranks sit in a collective: tt-run ends the orphaned ranks and, since prterun's exit
    path never ran, removes its session directory under /tmp itself (P25, #65121). Nothing may be left, directories
    included."""
    r = run_case(
        "launcher_killed",
        {"PROBE_COLL": "send_no_recv"},
        DEADLINE_END,
        launcher_ready=(0, "coll_ready"),
        signal_after=3.0,
        kill_launcher=True,
    )
    fault_delivered(r)
    ended(r)
    nonzero(r)
    clean(r)
