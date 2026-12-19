# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prefill admission work run in the shadow of a decode round (DSV41_ADMIT_*, every flag default off).

A speculative decode round enqueues its traces without blocking and then waits for the device (``SpecRunner._round``). The host is
idle during that wait. Admission work that does not have to happen before the round's traces is queued here and run in that wait:

* ``prehash`` items (DSV41_ADMIT_PREHASH): the key tokens and the hashed 512-token chain of a waiting request, the inputs of its
  prefix-cache plan. Host only, no device op: they fill the caches ``plan_hit`` already reads (same digests, same plan).
* ``prebind`` items (DSV41_ADMIT_SHADOW): a pre-bind the plugin handed over for this step. It runs after the round's traces are
  enqueued instead of before them; its device ops queue behind the round on CQ 0, ahead of the next P chunk.

Budget: optional items (prehash) run only while their cost estimate fits the pass budget. The budget follows the round: after the wait,
the device time left after the shadow work is known (spent + wait), and the next budget is that minus a guard, capped by
DSV41_ADMIT_BUDGET_MS. So optional work never makes the host return after the device. A prebind is not optional: the next prefill step
would pay it with the device idle, so it runs in the first shadow after it was queued (DSV41_ADMIT_PREBIND_IN_BUDGET=1 holds it to the
budget too, then it runs at the latest at the next forward, ``flush_must``).

Off: ``ON`` is False and the round's hook is one attribute test.
"""

import os
import time
from collections import OrderedDict

from models.demos.blackhole.deepseek_v41_flash.tt import srv292 as SRV

pc = time.perf_counter


def _env_on(name):
    return os.environ.get(name, "0") == "1"


def prehash_on():
    return _env_on("DSV41_ADMIT_PREHASH")


def shadow_prebind_on():
    return _env_on("DSV41_ADMIT_SHADOW")


def peek_cache_on():
    return _env_on("DSV41_ADMIT_PEEK_CACHE")


def shadow_ordered_on():
    """DSV41_ADMIT_SHADOW_ORDERED (default off): a queued pre-bind never runs while its round is on the device. Its host-to-device
    writes (key restore, carry, page table) are not ordered behind a trace that is still executing, and that round's idle rows write
    base-0 positions of the same user; the pre-bind runs at the forward's flush instead, after a device sync."""
    return _env_on("DSV41_ADMIT_SHADOW_ORDERED")


def tl_on():
    return _env_on("DSV41_ADMIT_TL")


class _Item:
    __slots__ = ("key", "kind", "fn", "must", "t_add", "passes")

    def __init__(self, key, kind, fn, must, t_add):
        self.key, self.kind, self.fn, self.must, self.t_add, self.passes = key, kind, fn, must, t_add, 0


class ShadowQueue:
    """FIFO of admission work keyed for de-duplication. ``run`` is called in a round's device wait, ``note_wait`` right after it."""

    def __init__(self, cap_ms=None, guard_ms=None, must_in_budget=None, clock=pc, log=None):
        self.cap = float(os.environ.get("DSV41_ADMIT_BUDGET_MS", "8") if cap_ms is None else cap_ms)
        self.guard = float(os.environ.get("DSV41_ADMIT_GUARD_MS", "0.5") if guard_ms is None else guard_ms)
        self.must_in_budget = (
            _env_on("DSV41_ADMIT_PREBIND_IN_BUDGET") if must_in_budget is None else bool(must_in_budget)
        )
        self.clock, self.log = clock, log
        self.items = OrderedDict()
        self.budget = self.cap
        self.est = {}  # kind -> EMA of the measured ms of one item
        self.stats = {
            "added": 0,
            "dup": 0,
            "dropped": 0,
            "ran": 0,
            "ran_flush": 0,
            "failed": 0,
            "passes": 0,
            "spent_ms": 0.0,
            "wait_ms": 0.0,
            "overrun_ms": 0.0,
            "deferred": 0,
            "held_ordered": 0,
        }

    def __len__(self):
        return len(self.items)

    def add(self, key, kind, fn, must=False):
        """queue ``fn()``; a key already queued keeps its place and its function (-> False)"""
        if key in self.items:
            self.stats["dup"] += 1
            return False
        self.items[key] = _Item(key, kind, fn, bool(must), self.clock())
        self.stats["added"] += 1
        return True

    def drop(self, key):
        it = self.items.pop(key, None)
        if it is not None:
            self.stats["dropped"] += 1
        return it is not None

    def pending(self, kind=None):
        return [k for k, it in self.items.items() if kind is None or it.kind == kind]

    def _estimate(self, kind):
        return self.est.get(kind, 0.0)

    def _run_one(self, it, flush=False):
        t = self.clock()
        # shadow work must not break the round; the same work runs again on its normal path
        try:
            it.fn()
        except Exception as e:  # noqa: BLE001
            self.stats["failed"] += 1
            if self.log is not None:
                self.log(f"DSV4.1 admit shadow: {it.kind} {it.key} failed: {e!r}")
        ms = 1e3 * (self.clock() - t)
        e = self.est.get(it.kind)
        self.est[it.kind] = ms if e is None else 0.75 * e + 0.25 * ms
        self.stats["ran_flush" if flush else "ran"] += 1
        return ms

    def run(self, budget_ms=None):
        """one shadow pass -> host ms spent. Items run in FIFO order; an optional item whose estimate does not fit what is left of
        the budget stays queued (the items behind it may still fit)."""
        if not self.items:
            return 0.0
        b = self.budget if budget_ms is None else float(budget_ms)
        t0 = self.clock()
        self.stats["passes"] += 1
        ordered = shadow_ordered_on()
        for key in list(self.items):
            it = self.items.get(key)
            if it is None:
                continue
            if it.must and ordered:
                self.stats["held_ordered"] += 1
                continue
            left = b - 1e3 * (self.clock() - t0)
            in_budget = (not it.must) or self.must_in_budget
            if in_budget and self._estimate(it.kind) > left:
                it.passes += 1
                self.stats["deferred"] += 1
                continue
            del self.items[key]
            self._run_one(it)
        spent = 1e3 * (self.clock() - t0)
        self.stats["spent_ms"] += spent
        if spent > b:
            self.stats["overrun_ms"] += spent - b
        return spent

    def note_wait(self, spent_ms, wait_ms):
        """after the round's wait: the device time that was left after the shadow work sets the next pass's budget"""
        self.stats["wait_ms"] += wait_ms
        self.budget = max(0.0, min(SRV.admit_cap(self.cap), spent_ms + wait_ms - self.guard))

    def flush_must(self, sync=None):
        """run every queued must item now (a forward that has no round shadow before the work is needed) -> how many ran.
        ``sync``: with DSV41_ADMIT_SHADOW_ORDERED, called once first (the device sync that puts the items behind the last round).
        """
        n = 0
        keys = [k for k, it in self.items.items() if it.must]
        if keys and sync is not None and shadow_ordered_on():
            sync()
        for key in keys:
            it = self.items.pop(key)
            self._run_one(it, flush=True)
            n += 1
        return n

    def line(self):
        s = self.stats
        return (
            f"DSV4.1 admit shadow: queued {len(self.items)} added {s['added']} ran {s['ran']} (flush {s['ran_flush']}) deferred {s['deferred']} "
            f"dropped {s['dropped']} failed {s['failed']} passes {s['passes']} spent {s['spent_ms']:.1f} ms wait-after {s['wait_ms']:.1f} ms "
            f"overrun {s['overrun_ms']:.1f} ms budget {self.budget:.2f} ms est {{{', '.join(f'{k}: {v:.2f}' for k, v in self.est.items())}}}"
        )


ON = prehash_on() or shadow_prebind_on()
Q = ShadowQueue() if ON else None


def round_shadow():
    """``SpecRunner._round``, after the round's traces (and their read-backs) are enqueued, before the host waits: -> (t0, spent ms)"""
    if Q is None or not Q.items:
        return None
    spent = Q.run()
    return pc(), spent


def round_waited(tok):
    """right after the round's wait, with ``round_shadow``'s token"""
    if tok is None:
        return
    t, spent = tok
    Q.note_wait(spent, 1e3 * (pc() - t))
    every = int(os.environ.get("DSV41_ADMIT_LOG_EVERY", "512"))
    if Q.log is not None and every > 0 and Q.stats["passes"] % every == 0:
        Q.log(Q.line())


def flush_must(sync=None):
    if Q is None or not Q.items:
        return 0
    return Q.flush_must(sync)


def reset(cap_ms=None, guard_ms=None, must_in_budget=None, on=True, log=None):
    """(tests) a fresh queue, on or off"""
    global ON, Q
    ON = bool(on)
    Q = ShadowQueue(cap_ms, guard_ms, must_in_budget, log=log) if on else None
    return Q


# ---- admission timeline (DSV41_ADMIT_TL=1): perf_counter marks of one prefill round on the model side, merged with the plugin's marks
_TL = {}


def tl_mark(name, t=None):
    if not TL:
        return
    _TL[name] = pc() if t is None else t


def tl_take():
    out = dict(_TL)
    _TL.clear()
    return out


TL = tl_on()
