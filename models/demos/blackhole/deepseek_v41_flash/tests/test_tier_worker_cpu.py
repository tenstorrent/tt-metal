# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of tt/tier_worker.py (the persist worker of the tiered prefix cache; flag DSV41_TIER_WORKER, default off).

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/deepseek_v41_flash/tests/test_tier_worker_cpu.py -q -p no:cacheprovider --confcutdir=models/demos/blackhole/deepseek_v41_flash/tests
"""
import threading
import time

from models.demos.blackhole.deepseek_v41_flash.tt import tier_worker as TW


class Job:
    def __init__(self, name, lands=True, boom=None, gate=None, log=None):
        self.name, self.lands, self.boom, self.gate, self.log = name, lands, boom, gate, log if log is not None else []
        self.state = "new"
        self.thread = None

    def wait(self, timeout):
        if self.gate is not None:
            self.gate.wait(5.0)
        if not self.lands:
            time.sleep(min(timeout, 0.05))
            return False
        return True

    def commit(self):
        if self.boom:
            raise self.boom
        self.thread = threading.current_thread().name
        self.state = "committed"
        self.log.append(("commit", self.name))

    def abort(self, why):
        self.state = "aborted:" + why
        self.log.append(("abort", self.name, why))


def test_flag_default_off():
    assert not TW.worker_enabled({})
    assert not TW.worker_enabled({"DSV41_TIER_WORKER": "0"})
    assert TW.worker_enabled({"DSV41_TIER_WORKER": "1"})


def test_jobs_commit_in_order_on_the_worker_thread_not_the_caller():
    w = TW.PersistWorker(maxsize=4, log=lambda *_: None)
    jobs = [Job(f"j{i}") for i in range(4)]
    assert all(w.submit(j) for j in jobs)
    assert w.drain(5)
    assert [j.state for j in jobs] == ["committed"] * 4
    assert {j.thread for j in jobs} == {"tier-persist"} and threading.current_thread().name != "tier-persist"
    assert w.stats["completed"] == 4 and w.stats["submitted"] == 4
    assert w.close(flush=True, timeout=5)


def test_full_queue_refuses_without_blocking_and_counts():
    gate = threading.Event()
    w = TW.PersistWorker(maxsize=2, log=lambda *_: None)
    a, b, c = Job("a", gate=gate), Job("b", gate=gate), Job("c")
    assert w.submit(a) and w.submit(b)
    t0 = time.perf_counter()
    assert w.submit(c) is False  # (a is running, b queued: the bound counts the running job)
    assert time.perf_counter() - t0 < 0.05
    assert w.stats["refused_full"] == 1 and not w.has_room()
    gate.set()
    assert w.drain(5) and a.state == b.state == "committed" and c.state == "new"
    assert w.has_room() and w.submit(c) and w.drain(5) and c.state == "committed"
    w.close()


def test_close_with_flush_finishes_the_queue_and_refuses_new_jobs():
    w = TW.PersistWorker(maxsize=8, log=lambda *_: None)
    jobs = [Job(f"j{i}") for i in range(6)]
    for j in jobs:
        assert w.submit(j)
    assert w.close(flush=True, timeout=5)
    assert all(j.state == "committed" for j in jobs)
    assert w.submit(Job("late")) is False and w.stats["refused_closed"] == 1


def test_close_without_flush_aborts_the_queued_jobs_so_the_caller_can_requeue_their_blocks():
    gate = threading.Event()
    w = TW.PersistWorker(maxsize=8, log=lambda *_: None)
    run, q1, q2 = Job("run", gate=gate), Job("q1"), Job("q2")
    for j in (run, q1, q2):
        assert w.submit(j)
    time.sleep(0.05)  # (run is in flight, the others wait)
    th = threading.Thread(target=lambda: w.close(flush=False, timeout=5))
    th.start()
    time.sleep(0.05)
    gate.set()
    th.join(5)
    assert run.state == "committed"  # (the job in flight is never cut: its read is on the device)
    assert q1.state == q2.state == "aborted:shutdown" and w.stats["aborted"] == 2


def test_a_failing_commit_aborts_that_job_only_and_the_thread_survives():
    log = []
    w = TW.PersistWorker(maxsize=4, log=lambda *_: None)
    bad, good = Job("bad", boom=OSError("disk"), log=log), Job("good", log=log)
    w.submit(bad)
    w.submit(good)
    assert w.drain(5)
    assert bad.state == "aborted:failed" and good.state == "committed"
    assert w.stats["failed"] == 1 and w.stats["completed"] == 1 and not w.tripped
    w.close()


def test_stuck_reads_abort_and_trip_the_worker_after_the_limit_then_it_refuses():
    w = TW.PersistWorker(maxsize=8, wait_s=0.05, trip_after=2, log=lambda *_: None)
    jobs = [Job(f"s{i}", lands=False) for i in range(2)]
    for j in jobs:
        w.submit(j)
    assert w.drain(5)
    assert all(j.state == "aborted:stuck" for j in jobs) and w.stats["stuck"] == 2
    assert w.tripped and w.submit(Job("x")) is False  # the caller falls back to the model-thread path
    w.close()


def test_a_good_job_resets_the_consecutive_failure_count():
    w = TW.PersistWorker(maxsize=8, wait_s=0.05, trip_after=2, log=lambda *_: None)
    for j in (Job("s", lands=False), Job("g"), Job("s2", lands=False)):
        w.submit(j)
    assert w.drain(5) and not w.tripped
    w.close()


def test_the_submit_path_is_cheap_while_the_worker_is_busy():
    gate = threading.Event()
    w = TW.PersistWorker(maxsize=1000, log=lambda *_: None)
    w.submit(Job("hold", gate=gate))
    t0 = time.perf_counter()
    for i in range(500):
        w.submit(Job(f"q{i}"))
    assert (time.perf_counter() - t0) / 500 < 1e-3
    gate.set()
    assert w.drain(10)
    w.close()


def test_on_idle_is_called_on_the_worker_thread_when_a_job_ended_and_nothing_is_queued():
    calls = []
    gate = threading.Event()
    w = TW.PersistWorker(
        maxsize=4, log=lambda *_: None, on_idle=lambda: calls.append((threading.current_thread().name, w.depth()))
    )
    j1, j2 = Job("a", gate=gate), Job("b")
    assert w.submit(j1) and w.submit(j2)
    time.sleep(0.05)
    assert calls == []  # (j1 running, j2 queued)
    gate.set()
    assert w.drain(5)
    time.sleep(0.05)
    assert calls == [("tier-persist", 0)]  # once, after the last job, with an empty queue
    w.close()


def test_a_failing_on_idle_never_kills_the_worker():
    def boom():
        raise RuntimeError("log failed")

    w = TW.PersistWorker(maxsize=4, log=lambda *_: None, on_idle=boom)
    a, b = Job("a"), Job("b")
    w.submit(a)
    assert w.drain(5)
    w.submit(b)
    assert w.drain(5) and a.state == b.state == "committed"
    w.close()
