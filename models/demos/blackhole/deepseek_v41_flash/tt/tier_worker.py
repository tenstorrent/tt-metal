# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Persist worker of the tiered prefix cache (``DSV41_TIER_WORKER=1``, default OFF; nothing in the tier calls it yet: tiercache/WORKER_DESIGN.md).

The model thread keeps the device ENQUEUE (ids upload, gathers into the staging, the CQ1 reads, the events: non-blocking, one thread talks to the mesh) and hands the rest to this worker:
wait for the read to land (``ttnn.event_synchronize``: no tt-metal API lock, the GIL is released), unpack, copy into the host arena, checksum, SSD write-behind, release the pins. The queue is
bounded (one job per staging set); a full queue REFUSES the job (the caller re-queues the blocks and counts it, never blocks the model thread). ``close`` drains (flush) or aborts (the blocks go
back to the queue of the index: nothing is lost that a pin held).

A job is any object with ``wait(timeout) -> bool`` (the device read landed), ``commit()`` (host half), ``abort(why)`` (give the blocks back); ``name`` for logs. Exceptions of ``commit`` /
``wait`` never escape the thread: they abort the job and are counted.
"""

import collections
import os
import threading
import time


def worker_enabled(env=None):
    e = os.environ if env is None else env
    return str(e.get("DSV41_TIER_WORKER", "0")) == "1"


class PersistWorker:
    def __init__(
        self,
        maxsize=2,
        wait_s=30.0,
        trip_after=3,
        name="tier-persist",
        log=print,
        clock=time.perf_counter,
        on_idle=None,
    ):
        self.maxsize = int(maxsize)
        self.wait_s = float(wait_s)
        self.trip_after = int(
            trip_after
        )  # consecutive stuck / failed jobs after which ``tripped`` is set (the caller falls back to the model-thread path)
        self.log = log
        self.on_idle = on_idle  # called on the worker thread when a job ended and nothing else is queued (the owner logs the summary then: the jobs end after the tick that enqueued them)
        self.clock = clock
        self._q = collections.deque()
        self._cv = threading.Condition()
        self._cur = None
        self._closing = False
        self._consec_bad = 0
        self.tripped = False
        self.stats = collections.Counter()
        self.times = collections.Counter()  # busy_s (wait + commit), wait_s, commit_s
        self._t = threading.Thread(target=self._run, name=name, daemon=True)
        self._t.start()

    # ---- model thread side (never blocks)
    def submit(self, job):
        """-> True when queued; False (counted) when the queue is full, the worker is closing or tripped: the caller keeps the blocks queued in the index"""
        with self._cv:
            if self._closing or self.tripped:
                self.stats["refused_closed"] += 1
                return False
            if len(self._q) + (1 if self._cur is not None else 0) >= self.maxsize:
                self.stats["refused_full"] += 1
                return False
            self._q.append(job)
            self.stats["submitted"] += 1
            self.stats["max_depth"] = max(self.stats["max_depth"], len(self._q) + (1 if self._cur is not None else 0))
            self._cv.notify_all()
            return True

    def depth(self):
        with self._cv:
            return len(self._q) + (1 if self._cur is not None else 0)

    def has_room(self):
        return not self.tripped and not self._closing and self.depth() < self.maxsize

    def idle(self):
        return self.depth() == 0

    def drain(self, timeout=None):
        """wait until every submitted job finished (tests, the drain at a restart / shutdown). -> True when idle"""
        t_end = None if timeout is None else self.clock() + timeout
        with self._cv:
            while self._q or self._cur is not None:
                left = None if t_end is None else t_end - self.clock()
                if left is not None and left <= 0:
                    return False
                self._cv.wait(0.05 if left is None else min(0.05, left))
        return True

    def close(self, flush=True, timeout=60.0):
        """stop the thread. flush: finish the queued jobs first (the 30 s / shutdown drain of the tier); otherwise abort them (blocks back to the index queue). -> True when the thread ended"""
        with self._cv:
            self._closing = True
            if not flush:
                dropped, self._q = list(self._q), collections.deque()
            else:
                dropped = []
            self._cv.notify_all()
        for j in dropped:
            self._abort(j, "shutdown")
        if flush:
            self.drain(timeout)
        with self._cv:
            self._cv.notify_all()
        self._t.join(timeout)
        return not self._t.is_alive()

    # ---- worker thread
    def _abort(self, job, why):
        self.stats["aborted"] += 1
        try:
            job.abort(why)
        except Exception as ex:  # noqa: BLE001
            self.stats["abort_errors"] += 1
            self.log(f"tier worker: abort of {getattr(job, 'name', job)} failed: {ex!r}")

    def _run(self):
        while True:
            with self._cv:
                while not self._q and not self._closing:
                    self._cv.wait(0.2)
                if not self._q:
                    return
                job = self._q.popleft()
                self._cur = job
            t0 = self.clock()
            ok = False
            try:
                if not job.wait(self.wait_s):
                    self.stats["stuck"] += 1
                    self.log(f"tier worker: {getattr(job, 'name', 'job')} did not land in {self.wait_s:.0f} s")
                    self._abort(job, "stuck")
                else:
                    t1 = self.clock()
                    self.times["wait_s"] += t1 - t0
                    job.commit()
                    self.times["commit_s"] += self.clock() - t1
                    self.stats["completed"] += 1
                    ok = True
            except Exception as ex:  # noqa: BLE001
                self.stats["failed"] += 1
                self.log(f"tier worker: {getattr(job, 'name', 'job')} failed: {ex!r}")
                self._abort(job, "failed")
            self.times["busy_s"] += self.clock() - t0
            with self._cv:
                self._cur = None
                self._consec_bad = 0 if ok else self._consec_bad + 1
                if self._consec_bad >= self.trip_after and not self.tripped:
                    self.tripped = True
                    self.stats["tripped"] += 1
                    self.log(
                        f"tier worker: {self._consec_bad} jobs in a row did not complete: tripped, the model-thread path takes over"
                    )
                self._cv.notify_all()
                idle = not self._q
            if idle and self.on_idle is not None:
                try:
                    self.on_idle()
                except Exception as ex:  # noqa: BLE001
                    self.log(f"tier worker: on_idle failed: {ex!r}")
