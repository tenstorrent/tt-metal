# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Observe C++ ranks and their launcher during context and mock-mesh teardown."""

from __future__ import annotations

import os
import re
import signal
import sys
from functools import partial
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sanity_common import (  # noqa: E402
    CONFLICT_DESC,
    DEADLINE_END,
    DEADLINE_HANG,
    THREE_RANK_BINDING,
    MGD,
    ROOT,
    _both_ranks_were_in_the_collective,
    check_uncaught_peer_exit,
    clean,
    closed,
    conflict_mapping,
    ended,
    fault_delivered,
    ttrun_cmd,
    mpirun_path,
    nonzero,
    rank_checkpoints,
    rank_saw,
    rc_contains,
    reached,
    run_case as observe_case,
    stopped_at_ttrun,
    failed_at,
    tore_down,
)

PROBE_BIN = ROOT / "build/test/tt_metal/distributed/teardown_rank_probe"
pytestmark = pytest.mark.skipif(not os.access(PROBE_BIN, os.X_OK), reason="teardown_rank_probe is not built")
context_cmd = partial(ttrun_cmd, rank_program=[str(PROBE_BIN)])
mesh_cmd = partial(ttrun_cmd, rank_program=[str(PROBE_BIN), "--mesh"])
run_case = partial(observe_case, cmd=context_cmd())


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
        cmd=[*context_cmd(), "--operation-timeout", "5"],
        rank_signal=(waiting_rank, signal.SIGTERM, 1.5),
        signal_on_marker="coll_ready",
    )
    fault_delivered(r)
    ended(r)
    failed_at(r, waiting_rank, "exited with code 143", 143)
    tore_down(r, ranks=(waiting_rank,), code=143)
    tore_down(r, ranks=(1 - waiting_rank,), reason="uncaught C++ exception", code=1)
    assert r.log.count(f"[rank {waiting_rank}] teardown initiated:") == 1, r.log[-3000:]
    assert "did not complete within 5 s" not in r.log, r.log[-3000:]
    clean(r)


def test_sigterm_outside_any_wait():
    """A launcher stop tears down all three ranks, including rank 1 asleep outside MPI."""
    r = run_case(
        "cpp_sigterm_idle",
        {"PROBE_SCENARIO": "hang", "PROBE_PHASE": "after_open"},
        DEADLINE_END,
        cmd=context_cmd(
            binding=THREE_RANK_BINDING, mapping=None, ttrun_extra=("--stop-grace", "4", "--job-timeout", "6")
        ),
    )
    ended(r)
    tore_down(r, ranks=(0, 1, 2))
    for rank in range(3):
        assert r.log.count(f"[rank {rank}] teardown initiated:") == 1, r.log[-3000:]
    assert "forced (SIGKILL)" not in r.log, r.log[-3000:]
    clean(r)


@pytest.mark.parametrize(
    "sig,command",
    [
        (signal.SIGINT, context_cmd),
        (signal.SIGTERM, context_cmd),
        (signal.SIGTERM, mesh_cmd),
        (signal.SIGINT, mesh_cmd),
    ],
    ids=["ctrl_c", "sigterm", "sigterm_with_mesh", "ctrl_c_with_mesh"],
)
def test_stop_at_ttrun(sig, command):
    """Ctrl-C or SIGTERM at tt-run while both ranks sit in a slow barrier: every rank enters teardown and the launcher returns 130 / 143."""
    r = run_case(
        f"cpp_stop_{sig.name}",
        (
            {"PROBE_COLL": "disjoint_barriers"}
            if command is mesh_cmd
            else {"PROBE_COLL": "barrier_slow", "PROBE_SLOW_S": "8"}
        ),
        DEADLINE_END,
        cmd=command(),
        launcher_signal=sig,
        launcher_ready=(0, "coll_ready"),
        signal_after=1.0,
    )
    fault_delivered(r)
    stopped_at_ttrun(r, sig)
    if command is mesh_cmd:
        for rank in (0, 1):
            rank_saw(r, rank, "coll_barrier_enter")
            rank_saw(r, rank, "close_done")
    clean(r)


def test_sigterm_to_one_rank():
    """SIGTERM to rank 1's pid only (kill, scancel of one task) while it waits: it leaves with 143 without a stop
    having reached its wrapper. The survivor lets DistributedException escape and requests STOP."""
    r = run_case(
        "cpp_sigterm_one_rank",
        {"PROBE_COLL": "barrier_slow", "PROBE_VICTIM": "0", "PROBE_SLOW_S": "8"},
        DEADLINE_END,
        rank_signal=(1, signal.SIGTERM, 1.0),
        signal_on_marker="coll_ready",
    )
    ended(r)
    failed_at(r, 1, "exited with code 143", 143)
    tore_down(r, ranks=(1,), code=143)
    tore_down(r, ranks=(0,), reason="uncaught C++ exception", code=1)
    clean(r)


# ---------------------------------------------------------------------------------------------------------------
# a failure: the failed word reaches the wrapper, the rank leaves through teardown with its code
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "scenario, reason, code, command",
    [
        ("throw", UNCAUGHT, 1, context_cmd),
        ("throw", UNCAUGHT, 1, mesh_cmd),
        ("exit1", "exited with code 1", 1, context_cmd),
        ("abort_n", "abort(2)", 2, context_cmd),
    ],
    ids=["uncaught_exception", "uncaught_exception_with_mesh", "exit_1", "abort_2"],
)
def test_failure_stops_the_job(scenario, reason, code, command):
    """Rank 1 fails in its own code while rank 0 waits in a barrier: an uncaught exception (the TT_FATAL shape,
    std::terminate), exit(1) (on_exit sees the status), DistributedContext::abort(2). The rank writes the failed
    report and exits with its code. Explicit abort requests STOP. Otherwise rank 0 escalates its uncaught peer exit."""
    r = run_case(
        f"cpp_{scenario}", {"PROBE_SCENARIO": scenario, "PROBE_PHASE": "after_open"}, DEADLINE_END, cmd=command()
    )
    ended(r)
    failed_at(r, 1, reason, code)
    tore_down(r, ranks=(1,), reason=reason)
    if scenario == "abort_n":
        assert "rank 1 requested job-wide STOP" in r.log, r.log[-3000:]
        tore_down(r, ranks=(0,), code=143)
    else:
        tore_down(r, ranks=(0,), reason="uncaught C++ exception", code=1)
    clean(r)


def test_explicit_abort_without_rank_wrapper():
    """DistributedContext::abort under bare mpirun still invokes MPI_Abort with the requested code."""
    r = run_case(
        "cpp_bare_abort",
        {"PROBE_SCENARIO": "abort_n", "PROBE_PHASE": "after_open"},
        DEADLINE_END,
        cmd=[
            mpirun_path(),
            "--allow-run-as-root",
            "--oversubscribe",
            "--mca",
            "btl",
            "self,tcp",
            "-np",
            "2",
            str(PROBE_BIN),
        ],
    )
    ended(r)
    assert r.exit == 2 and re.search(r"MPI_Abort.*rank 1", r.log, re.I | re.S), r.log[-3000:]
    assert "requested job-wide STOP" not in r.log, r.log[-3000:]
    clean(r)


def test_exit_without_hooks():
    """Rank 1 _exit(1)s: no hook runs. Its wrapper notifies the survivor, which lets DistributedException escape."""
    r = run_case(
        "cpp_exit_nofinalize", {"PROBE_SCENARIO": "exit_nofinalize", "PROBE_PHASE": "after_open"}, DEADLINE_END
    )
    ended(r)
    failed_at(r, 1, "exited with code 1", 1)
    assert "[rank 1] teardown initiated" not in r.log, r.log[-3000:]
    tore_down(r, ranks=(0,), reason="uncaught C++ exception", code=1)
    clean(r)


@pytest.mark.parametrize(
    "scenario, signum, command",
    [
        ("sigkill", 9, context_cmd),
        ("segv", 11, context_cmd),
        ("abort", 6, context_cmd),
        ("sigint", 2, context_cmd),
        ("sigkill", 9, mesh_cmd),
        ("segv", 11, mesh_cmd),
        ("abort", 6, mesh_cmd),
    ],
    ids=["sigkill", "segv", "abort", "sigint", "sigkill_with_mesh", "segv_with_mesh", "abort_with_mesh"],
)
def test_death_stops_the_job(scenario, signum, command):
    """Rank 1 dies on a signal (SIGKILL, SIGSEGV, abort(), a SIGINT to its pid: the default disposition for a C++
    rank). Its wrapper names the signal and rank 0 tears down after an uncaught DistributedException."""
    r = run_case(
        f"cpp_{scenario}", {"PROBE_SCENARIO": scenario, "PROBE_PHASE": "after_open"}, DEADLINE_END, cmd=command()
    )
    ended(r)
    failed_at(r, 1, f"killed by signal {signum}", 128 + signum)
    if command is mesh_cmd:
        rank_saw(r, 0, "retained_mesh_closed_at_exit")
    tore_down(r, ranks=(0,), reason="uncaught C++ exception", code=1)
    clean(r)


@pytest.mark.parametrize("command", [context_cmd, mesh_cmd], ids=["context", "mesh"])
def test_throw_while_peer_in_split(command):
    """Rank 1 throws while rank 0 is inside a communicator split (no non-blocking form in MPI; it runs on a helper
    thread and is polled). Rank 0 leaves split with DistributedException and requests STOP."""
    r = run_case(
        "cpp_split_peer_throws",
        {"PROBE_COLL": "split_peer_throws"},
        DEADLINE_END,
        cmd=command(),
    )
    ended(r)
    failed_at(r, 1, "uncaught C++ exception: injected failure while the peers are in split", 1)
    reached(r, 0, "coll_split_enter")
    tore_down(r, ranks=(0,), reason="uncaught C++ exception", code=1)
    clean(r)


# ---------------------------------------------------------------------------------------------------------------
# a peer's death or exit, delivered to the survivor
# ---------------------------------------------------------------------------------------------------------------
def test_peer_dead_ulfm_requests_stop():
    """A peer death observed through ULFM and the wrapper reaches the survivor only once."""
    r = run_case(
        "cpp_peer_dead_ulfm",
        {"PROBE_COLL": "barrier_dead_peer"},
        DEADLINE_HANG,
        cmd=context_cmd("--with-ft ulfm", ttrun_extra=("--stop-grace", "6")),
    )
    ended(r)
    failed_at(r, 1, "killed by signal 9", 137)
    rc_contains(r, 0, "DistributedException")
    tore_down(r, ranks=(0,), reason="uncaught C++ exception", code=1)
    clean(r)


def test_peer_dead_with_its_wrapper_is_named_by_the_survivor():
    """Rank 1 and its wrapper SIGKILLed together (a lost node): no stop line, no SIGTERM. Rank 0's barrier sees
    MPI_ERR_PROC_FAILED, waits its 2 s for a signal that never comes, then throws naming the dead world rank
    (MPIX_Comm_get_failed): "world rank(s) 1 gone and no stop reached this rank within 2 s". Uncaught, that fails
    rank 0 and its wrapper stops the job; nothing left."""
    r = run_case(
        "cpp_peer_dead_with_wrapper",
        {"PROBE_COLL": "barrier_dead_peer", "PROBE_SCENARIO": "sigkill_with_wrapper"},
        DEADLINE_HANG,
        cmd=context_cmd("--with-ft ulfm", ttrun_extra=("--stop-grace", "6")),
    )
    ended(r)
    assert "world rank(s) 1 gone and no stop reached this rank within 2 s" in r.log, r.log[-3000:]
    tore_down(
        r,
        ranks=(0,),
        reason="uncaught C++ exception: [MPIContext] rank 0: barrier abandoned, MPI_Test failed: world rank(s) 1 gone",
    )
    clean(r)


@pytest.mark.parametrize("budget", [None, "0.15"])
def test_poll_after_losing_rank_and_wrapper(budget):
    """A single test() never waits for the wrapper. A later wait() keeps its own short deadline."""
    cmd = context_cmd("--with-ft ulfm", ttrun_extra=("--stop-grace", "6"))
    if budget:
        cmd = [*cmd, "--operation-timeout", budget]
    r = run_case(
        "cpp_poll_lost_wrapper",
        {"PROBE_COLL": "poll_lost_peer", "PROBE_SCENARIO": "sigkill_with_wrapper"},
        DEADLINE_END,
        cmd=cmd,
    )
    ended(r)
    assert "test() blocked waiting for the wrapper report" not in r.log
    if budget:
        rank_saw(r, 0, "polled_before_deadline")
        rc_contains(r, 0, "wait did not complete within 0.15 s")
        duration = re.search(r"coll_wait_after_poll_rc=.*? dt=([0-9.]+)", r.log)
        assert duration and float(duration[1]) < 1.0, r.log[-3000:]
    else:
        rc_contains(r, 0, "MPI_Test failed: world rank(s) 1 gone")
    clean(r)


def test_peer_exit_notify_is_an_exception():
    """rank 1 exits 1 while rank 0 waits in a receive from it, and the job goes on.
    Rank 0's wait throws DistributedException naming rank 1; the probe catches it (PROBE_ON_ERROR=continue),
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
        cmd=context_cmd(),
    )
    ended(r)
    assert "the job goes on" in r.log, r.log[-3000:]
    rc_contains(r, 0, "DistributedException")
    reached(r, 0, "main_exit")
    assert "requested job-wide STOP" not in r.log, r.log[-3000:]
    clean(r)


@pytest.mark.parametrize("operation", ["recover", "recover_receive"])
def test_peer_exit_notify_survivors_recover(operation):
    """Two survivors catch rank 1's exit and complete a delayed barrier on the recovered communicator."""
    r = run_case(
        f"cpp_peer_exit_{operation}",
        {
            "PROBE_SCENARIO": "exit1",
            "PROBE_PHASE": "after_open",
            "PROBE_COLL": operation,
            "PROBE_ON_ERROR": "continue",
        },
        DEADLINE_END,
        cmd=context_cmd(binding=THREE_RANK_BINDING, mapping=None),
    )
    ended(r)
    assert "the job goes on" in r.log, r.log[-3000:]
    for original, recovered in [(0, 0), (2, 1)]:
        if operation == "recover":
            rc_contains(r, original, "DistributedException")
        else:
            rank_saw(r, original, "receive_buffer_released")
        rank_saw(r, original, "peer_still_failed_before_shrink")
        rank_saw(r, original, f"recover_size=2 rank={recovered}")
        rank_saw(r, original, "coll_barrier_after_shrink_rc=SUCCESS")
        reached(r, original, "main_exit")
    assert "requested job-wide STOP" not in r.log and "forced" not in r.log, r.log[-3000:]
    clean(r)


def test_uncaught_peer_exit_stops_survivor_in_shrink():
    r = run_case(
        "cpp_mixed_recovery",
        {"PROBE_SCENARIO": "sigkill", "PROBE_COLL": "mixed_recovery"},
        DEADLINE_END,
        cmd=context_cmd(binding=THREE_RANK_BINDING, mapping=None),
    )
    ended(r)
    rank_saw(r, 0, "coll_revoke_and_shrink_enter")
    rank_saw(r, 2, "peer_recovery_revoked")
    from ttnn.distributed.ttrun import ReportCode

    assert {m.rank for m in rank_checkpoints(r.log, ReportCode.JOB_STOP_REQUESTED)} == {2}, r.log[-4000:]
    tore_down(r, ranks=(0,), reason="SIGTERM", code=143)
    assert r.exit == 137 and "origin=rank 1 on " in r.log, r.log[-4000:]
    assert "job forced down" not in r.log and "forced (SIGKILL)" not in r.log, r.log[-4000:]
    clean(r)


@pytest.mark.parametrize("remote_child", [False, True], ids=["mesh", "with_remote_submesh"])
def test_uncaught_peer_exit_closes_mesh(remote_child):
    check_uncaught_peer_exit(
        [*mesh_cmd(), "--submeshes"] if remote_child else mesh_cmd(),
        survivors=(0,),
        reason="uncaught C++ exception",
        mesh_marker="remote_child_and_parent_closed_locally" if remote_child else "retained_mesh_closed_at_exit",
    )


def test_uncaught_peer_exit_on_both_survivors():
    check_uncaught_peer_exit(
        context_cmd(binding=THREE_RANK_BINDING, mapping=None),
        survivors=(0, 2),
        reason="uncaught C++ exception",
    )


def test_sigterm_during_finalize_and_outside_mpi():
    """A launcher stop reaches rank 1 inside MPI_Finalize and rank 0 asleep outside MPI."""
    r = run_case(
        "cpp_exit0_peer_sleeps",
        {"PROBE_SCENARIO": "exit0", "PROBE_PHASE": "after_open", "PROBE_COLL": "sleep"},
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


@pytest.mark.parametrize(
    "coll, what, waiting_rank",
    [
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
        cmd=[*context_cmd(), "--operation-timeout", "4"],
    )
    ended(r)
    reason = f"{what} did not complete within 4 s"
    rc_contains(r, waiting_rank, reason)
    failed_at(r, waiting_rank, reason, 1)
    tore_down(r, ranks=(waiting_rank,), reason=reason)
    clean(r)


@pytest.mark.parametrize(
    "gtest,env",
    [
        ("LatePeerWithinDeadline", {}),
        ("NoDeadlineWithMetalOperationTimeout", {"TT_METAL_OPERATION_TIMEOUT_SECONDS": "0.2"}),
        ("TwoTimedBarriersInARow", {}),
    ],
    ids=[
        "slow_collective_is_not_a_timeout",
        "default_wait_ignores_operation_timeout_env",
        "timed_barriers_leave_nothing_behind",
    ],
)
def test_context_wait_exits_cleanly(gtest, env):
    case = f"DistributedContextWait.{gtest}"
    binary = PROBE_BIN.with_name("distributed_mpi_cleanup_tests")
    r = run_case(
        case,
        env,
        DEADLINE_END,
        cmd=ttrun_cmd(rank_program=[str(binary), "--gtest_color=no", f"--gtest_filter={case}"]),
    )
    ended(r)
    assert r.exit == 0 and "stopping the job" not in r.log, str(r)
    assert len(re.findall(rf"\[ +OK +\] {re.escape(case)}\b", r.log)) == 2, r.log
    clean(r)


def test_launch_timeout_ends_stalled_mpi_init():
    """Both programs start, but rank 0 waits in MPI_Init_thread for the delayed rank 1."""
    from ttnn.distributed.ttrun import CheckpointState, ReportCode

    r = run_case(
        "cpp_init_timeout",
        {"PROBE_START_DELAY_S": "20"},
        DEADLINE_END,
        cmd=context_cmd(ttrun_extra=("--stop-grace", "5", "--launch-timeout", "6")),
    )
    ended(r)
    assert "[rank 1] up" in r.log, r.log[-3000:]
    observed = [(p.rank, p.checkpoint_state) for p in rank_checkpoints(r.log, ReportCode.MPI_INITIALIZATION)]
    assert observed == [(0, CheckpointState.ENTERED)], r.log[-3000:]
    assert "MPI_Init_thread did not finish within --launch-timeout 6 s (ranks 0 on " in r.log, r.log[-3000:]
    assert r.exit == 242, str(r)
    clean(r)


def test_application_checkpoint():
    """Both launch phases report MPI initialization. The workload also reports an application milestone."""
    from ttnn.distributed.ttrun import CheckpointState, ReportCode

    cmd = context_cmd(mesh_graph=MGD)
    r = run_case("cpp_application_checkpoint", {"PROBE_COLL": "checkpoint"}, DEADLINE_END, cmd=cmd)
    ended(r)
    assert r.exit == 0, r.log
    generation, separator, workload = r.log.partition("[tt-run] job end:")
    assert separator, r.log
    for phase in (generation, workload):
        assert sorted(p.rank for p in rank_checkpoints(phase, ReportCode.PROGRAM_STARTED)) == [0, 1], phase
        init = list(rank_checkpoints(phase, ReportCode.MPI_INITIALIZATION))
        for rank in (0, 1):
            assert [p.checkpoint_state for p in init if p.rank == rank] == [
                CheckpointState.ENTERED,
                CheckpointState.COMPLETED,
            ], phase
    reports = list(rank_checkpoints(workload, ReportCode.APPLICATION_CHECKPOINT))
    assert sorted(p.rank for p in reports) == [0, 1], r.log[-3000:]
    for p in reports:
        assert p.host and p.checkpoint_id == 17 and p.checkpoint_state == CheckpointState.COMPLETED, p
        assert p.detail == 'loaded "weights"\nready', p
    clean(r)


@pytest.mark.parametrize("victim, waiting_rank", [(1, 0), (0, 1)], ids=["peer_missing", "root_missing"])
def test_barrier_timeout_names_the_missing_rank(victim, waiting_rank):
    """A timed barrier names the rank that never arrived, whichever rank it is, and stops the job like any other
    timed call: the waiting rank fails with the name, the late rank gets the stop."""
    r = run_case(
        f"cpp_barrier_timeout_victim{victim}",
        {"PROBE_COLL": "barrier_skip", "PROBE_VICTIM": str(victim)},
        DEADLINE_END,
        cmd=[*context_cmd(), "--operation-timeout", "4"],
    )
    ended(r)
    reason = f"barrier did not complete within 4 s: rank {victim} never arrived"
    rc_contains(r, waiting_rank, f"DistributedException: {reason}")
    failed_at(r, waiting_rank, reason, 1)
    tore_down(r, ranks=(waiting_rank,), reason=reason)
    clean(r)


def test_early_exit0_peer_times_out():
    """Rank 1 exits 0 while rank 0 enters a barrier (P27: no error anywhere). Rank 1's wrapper reports it finalizing;
    rank 0's barrier, which can never complete now, gives up 2 s later naming rank 1, and the uncaught exception
    fails rank 0: the job ends 1 naming rank 0, with no operation timeout needed."""
    r = run_case("cpp_exit0_early", {"PROBE_SCENARIO": "exit0", "PROBE_PHASE": "after_open"}, DEADLINE_END)
    ended(r)
    failed_at(r, 0, "barrier abandoned, rank 1 finalizing", 1)
    assert "did not complete within" not in r.log, r.log[-3000:]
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
    """Rank 1 is SIGKILLed. Rank 0 leaves its barrier with an uncaught DistributedException. tt-run returns 137."""
    r = run_case("dead_peer_barrier", {"PROBE_COLL": "barrier_dead_peer"}, DEADLINE_END)
    ended(r)
    failed_at(r, 1, "was killed by signal 9 (SIGKILL)", 137)
    tore_down(r, ranks=(0,), reason="uncaught C++ exception", code=1)
    clean(r)


def test_dead_peer_recv():
    """Rank 0 leaves a pending receive when rank 1 dies, then escalates the uncaught DistributedException."""
    r = run_case("dead_peer_recv", {"PROBE_COLL": "recv_dead_peer"}, DEADLINE_END)
    ended(r)
    failed_at(r, 1, "was killed by signal 9 (SIGKILL)", 137)
    tore_down(r, ranks=(0,), reason="uncaught C++ exception", code=1)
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
        cmd=context_cmd(ttrun_extra=("--job-timeout", "20")),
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
        "send_no_recv+prte_timeout20",
        {"PROBE_COLL": "send_no_recv"},
        DEADLINE_END + 20,
        cmd=context_cmd("--timeout 20"),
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


# Failures during mesh open and shutdown with devices open.
def test_open_close_clean():
    """Both ranks open the mock mesh, meet in a barrier, close, exit 0: nothing stopped, nothing left."""
    r = run_case("cppmesh_clean", {}, DEADLINE_END, cmd=mesh_cmd())
    ended(r)
    assert r.exit == 0 and "outcome=clean exit=0" in r.log, str(r)
    closed(r)
    assert "teardown initiated" not in r.log, r.log[-3000:]
    clean(r)


def test_peer_dies_in_open():
    """Delay rank 0 from opening so rank 1 is still in mesh startup when SIGKILL arrives."""
    r = run_case(
        "cppmesh_sigkill_in_open",
        {"PROBE_SCENARIO": "clean", "PROBE_VICTIM": "0"},
        DEADLINE_END,
        cmd=[*mesh_cmd(), "--open-delay", "3"],
        rank_signal=(1, signal.SIGKILL, 0.2),
        signal_on_marker="open_enter",
    )
    ended(r)
    fault_delivered(r)
    assert not any("[probe r=1 " in line and "open_done" in line for line in r.log.splitlines()), r.log[-3000:]
    nonzero(r)
    clean(r)


def test_stop_inside_open():
    """Rank 1 delays opening the mesh so SIGTERM interrupts rank 0 during the control-plane collective."""
    r = run_case(
        "cppmesh_sigterm_in_open",
        {},
        DEADLINE_END,
        cmd=[*mesh_cmd(), "--open-delay", "3"],
        launcher_signal=signal.SIGTERM,
        launcher_ready=(0, "open_enter"),
        signal_after=0.3,
    )
    fault_delivered(r)
    ended(r)
    assert r.exit == 143 and "sent SIGTERM to all ranks" in r.log, str(r)
    assert "job forced down" not in r.log, r.log[-3000:]
    assert not any("[probe r=0 " in line and "open_done" in line for line in r.log.splitlines()), r.log[-3000:]
    tore_down(r)
    clean(r)


def test_fabric_mismatch():
    """Rank 1 sets FABRIC_2D before its open, rank 0 none: the fabric-config check across ranks fails the open on
    every rank; 1, no hang."""
    r = run_case("cppmesh_fabric_mismatch", {"PROBE_FABRIC_RANK": "1"}, DEADLINE_END, cmd=mesh_cmd())
    ended(r)
    nonzero(r)
    assert "outcome=failed" in r.log and "origin=rank " in r.log, r.log[-3000:]
    clean(r)


def test_descriptor_conflict(tmp_path):
    """Rank 1 gets a different Blackhole machine's cluster descriptor: the control plane cannot place the mesh,
    the open fails with a clear error on every rank; 1, no hang."""
    r = run_case(
        "cppmesh_descriptor_conflict",
        {"PROBE_SCENARIO": "mesh_open"},
        DEADLINE_HANG,
        cmd=mesh_cmd(mapping=conflict_mapping(tmp_path)),
    )
    ended(r)
    nonzero(r)
    assert "outcome=failed" in r.log and "origin=rank " in r.log, r.log[-3000:]
    clean(r)


def test_caught_peer_exit_allows_local_mesh_close():
    """The survivor can close its mesh and exit cleanly after catching the peer exception."""
    r = run_case(
        "cppmesh_caught_peer_exit",
        {"PROBE_SCENARIO": "sigkill", "PROBE_ON_ERROR": "continue"},
        DEADLINE_HANG,
        cmd=mesh_cmd("--with-ft ulfm", ttrun_extra=("--stop-grace", "6")),
    )
    ended(r)
    failed_at(r, 1, "killed by signal 9", 137)
    rc_contains(r, 0, "DistributedException")
    rank_saw(r, 0, "close_done")
    assert "requested job-wide STOP" not in r.log, r.log[-3000:]
    clean(r)


def test_abort_core_dump():
    """An abort with core dumps enabled must release the peer and end within the job's 20-second budget."""
    program = [
        "bash",
        "-c",
        'ulimit -Sc "$(ulimit -Hc)" && exec "$@"',
        "rank",
        str(PROBE_BIN),
        "--mesh",
        "--operation-timeout",
        "4",
    ]
    r = run_case(
        "abort_with_core",
        {"PROBE_SCENARIO": "abort"},
        DEADLINE_END,
        cmd=ttrun_cmd(rank_program=program),
    )
    ended(r)
    failed_at(r, 1, "killed by signal 6", 134)
    # tt-run's own job time (launch to the end of the job), not the harness wall clock, which also counts tt-run's and
    # the ranks' start-up on a loaded runner.
    m = re.search(r"job end: .* elapsed=([0-9.]+)s", r.log)
    assert m, r.log[-2000:]
    assert float(m.group(1)) < 20, f"P8: the aborting rank's core dump held the job for {m.group(1)} s\n{r.log[-2000:]}"
    clean(r)


# ---------------------------------------------------------------------------------------------------------------
# single host: no launcher, no wrapper, the same rank control
# ---------------------------------------------------------------------------------------------------------------
SINGLE_HOST_ENV = {"PROBE_VICTIM": "0", "PROBE_MESH_ROWS": "1", "PROBE_MESH_COLS": "1"}
single_host_cmd = [str(PROBE_BIN), "--mesh"]


def _single_host(name, env, **options):
    """One probe process on its own: SingleHostContext, a 1x1 mock mesh, no launcher and no wrapper."""
    mock = {"TT_METAL_MOCK_CLUSTER_DESC_PATH": str(ROOT / CONFLICT_DESC)}
    r = observe_case(name, {**SINGLE_HOST_ENV, **mock, **env}, DEADLINE_END, cmd=single_host_cmd, **options)
    ended(r)
    assert "tt-run-rank" not in r.log and "stopping the job" not in r.log, r.log[-3000:]
    return r


def test_single_host_clean():
    """Alone, the probe opens and closes its mesh and exits 0 with no teardown line."""
    r = _single_host("single_host_clean", {})
    assert r.exit == 0 and "teardown initiated" not in r.log, str(r)
    reached(r, 0, "main_exit")
    clean(r)


@pytest.mark.parametrize(
    "sig, scenario, code, name",
    [
        (signal.SIGTERM, "hang", 143, "SIGTERM"),
        (signal.SIGINT, "hang", 130, "SIGINT"),
        (signal.SIGTERM, "shm_hang", 143, "SIGTERM"),
    ],
    ids=["sigterm", "ctrl_c", "sigterm_with_shm"],
)
def test_single_host_stop(sig, scenario, code, name):
    """A stop at a single-host C++ process asleep outside any call ends it 1 s later with its teardown line, as the
    stop thread does for a rank under tt-run; Ctrl-C reaches the same handler. A tracked shm segment (its tracker
    installs a SIGTERM handler of its own over rank control's) is unlinked first and the signal still arrives."""
    env = {"PROBE_SCENARIO": "hang"} if scenario == "hang" else {"PROBE_COLL": scenario}
    # The hang acts 0.3 s after the open and never reaches coll_ready; the shm scenario is a collective.
    marker, after = ("open_enter", 1.5) if scenario == "hang" else ("coll_ready", 0.5)
    r = _single_host(f"single_host_{scenario}_{name}", env, rank_signal=(0, sig, after), signal_on_marker=marker)
    fault_delivered(r)
    assert r.exit == code, str(r)
    tore_down(r, ranks=(0,), reason=name, code=code)
    assert r.log.count("[rank 0] teardown initiated:") == 1, r.log[-3000:]
    assert r.wall_s < 10, f"the stop took too long: {r}"
    if scenario == "shm_hang":
        rank_saw(r, 0, "shm_tracked")
        assert not [p for p in Path("/dev/shm").glob("tt_probe_*")], "the tracked segment was left behind"
    clean(r)


def test_single_host_stop_requested_unwinds():
    """An application loop that polls rank_control::stop_requested() claims the stop, closes its mesh and exits
    143 itself: the stop thread stood down."""
    r = _single_host(
        "single_host_stop_poll",
        {"PROBE_COLL": "stop_poll"},
        rank_signal=(0, signal.SIGTERM, 0.5),
        signal_on_marker="coll_ready",
    )
    fault_delivered(r)
    rank_saw(r, 0, "stop_claimed")
    reached(r, 0, "close_done")
    tore_down(r, ranks=(0,), reason="SIGTERM", code=143)  # logged by the exit hook, not by the stop thread
    assert r.exit == 143 and r.log.count("[rank 0] teardown initiated:") == 1, str(r)
    clean(r)


def test_single_host_uncaught_exception():
    """An uncaught exception in a single-host process is reported by the same terminate handler and ends it 1."""
    r = _single_host("single_host_throw", {"PROBE_SCENARIO": "throw", "PROBE_PHASE": "after_open"})
    assert r.exit == 1, str(r)
    assert "[MPIContext] std::terminate: uncaught exception: injected failure at after_open" in r.log, r.log[-3000:]
    clean(r)
