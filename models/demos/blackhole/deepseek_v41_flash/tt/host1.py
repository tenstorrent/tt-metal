# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side levers of the speculative round that change no result bit (rel10 lever agent host1). Every switch defaults OFF.

    DSV41_HOST1_SPLIT_A=1     trace A (and the greedy mono trace) is captured in parts cut right before each Engram layer (1, 14). The round uploads the
                              tokens / positions, enqueues the first part, and only then computes the n-gram hash and the Engram rows of each layer,
                              uploading them in front of the part that reads them: the host work that sat in front of trace A with the device idle now
                              runs under the device's first layers. Same ops, same order (only the rows' slice / tilize of a layer moves from the top of
                              the trace to right before that layer), same uploaded bytes; the rows of each layer have their own device buffer.
                              Read at capture time (a runner's bound traces decide the feed of its rounds).
    DSV41_HOST1_GC_PROBE=1    gc.callbacks probe: every collection's pause, generation and round phase; a summary line every DSV41_HOST1_GC_EVERY
                              rounds (default 256) and, with DSV41_HOST1_GC_DUMP=<path>, one JSON line per round that saw a pause.
    DSV41_HOST1_GC_FREEZE=1   after DSV41_HOST1_GC_FREEZE_AT served rounds (default 64): gc.collect(), gc.freeze(), gc.disable(); from then on the
                              collections CPython would have run are run at the round's safe point (every trace of the round enqueued, the host
                              about to wait for the device), with CPython's own generation thresholds. Entries outside the round loop collect
                              only past DSV41_HOST1_GC_CAP x threshold0 pending allocations (default 20), so a stretch without rounds cannot grow
                              the young generation without bound.
"""

import gc
import json
import os
import threading
import time


def split_a_on():
    return os.environ.get("DSV41_HOST1_SPLIT_A", "0") == "1"


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# GC: probe + freeze / safe-point collection
# ---------------------------------------------------------------------------------------------------------------------------------------------------
PHASES = ("pre", "wait", "post", "safe", "guard", "other")


class GcCtl:
    """One per process. ``round_begin`` at the top of every speculative round, ``set_phase`` at the round's phase changes, ``safe_point`` once all
    device work of the round is enqueued, ``guard`` at the other model entries (prefill, release, plain decode)."""

    def __init__(
        self,
        probe=False,
        freeze=False,
        every=256,
        freeze_at=64,
        cap=20,
        dump=None,
        log=None,
        gcmod=gc,
        clock=time.perf_counter,
    ):
        self.probe, self.freeze, self.every, self.freeze_at, self.cap, self.dump = (
            probe,
            freeze,
            every,
            freeze_at,
            cap,
            dump,
        )
        self.log = log or (lambda s: print(s, flush=True))
        self.gc, self.clock = gcmod, clock
        self.phase = "other"
        self.rounds = 0
        self.frozen = False
        self.thr = None  # CPython's thresholds, saved before gc.disable()
        self._t0 = None
        self._ph0 = None
        self._cur = []  # pauses of the round in flight: (generation, ms, phase, explicit)
        self._explicit = False
        self._lock = threading.Lock()
        self._dump_f = None
        self._reset_win()
        self.installed = False

    @property
    def active(self):
        return self.probe or self.freeze

    def _reset_win(self):
        self.win = dict(
            rounds=0,
            n={g: 0 for g in range(3)},
            ms={g: 0.0 for g in range(3)},
            max={g: 0.0 for g in range(3)},
            by_phase={p: 0.0 for p in PHASES},
            n_phase={p: 0 for p in PHASES},
            round_max=0.0,
            rounds_hit=0,
        )

    def install(self):
        if self.probe and not self.installed:
            self.gc.callbacks.append(self._cb)
            self.installed = True

    def uninstall(self):
        if self.installed:
            try:
                self.gc.callbacks.remove(self._cb)
            except ValueError:
                pass
            self.installed = False

    def _cb(self, phase, info):
        # must never raise: an exception in a gc callback is printed and ignored by CPython, but costs a traceback per collection
        try:
            if phase == "start":
                self._t0, self._ph0 = self.clock(), self.phase
                return
            t0 = self._t0
            if t0 is None:
                return
            self._t0 = None
            ms = 1e3 * (self.clock() - t0)
            with self._lock:
                self._cur.append((int(info.get("generation", -1)), ms, self._ph0, self._explicit))
        except Exception:  # noqa: BLE001
            pass

    def set_phase(self, p):
        self.phase = p

    # ---- round boundary ------------------------------------------------------------------------------------------------------------------------
    def round_begin(self):
        if not self.active:
            return
        if self.probe:
            self._close_round()
        self.rounds += 1
        self.phase = "pre"
        if self.freeze and not self.frozen and self.rounds >= self.freeze_at:
            self._freeze()
        if self.probe and self.every > 0 and self.rounds % self.every == 0:
            self._summary()

    def _close_round(self):
        if self.rounds == 0:  # (collections before the first round stay in the first round's record)
            return
        with self._lock:
            cur, self._cur = self._cur, []
        w = self.win
        w["rounds"] += 1
        if not cur:
            return
        tot = 0.0
        for g, ms, ph, _ex in cur:
            if 0 <= g <= 2:
                w["n"][g] += 1
                w["ms"][g] += ms
                w["max"][g] = max(w["max"][g], ms)
            ph = ph if ph in w["by_phase"] else "other"
            w["by_phase"][ph] += ms
            w["n_phase"][ph] += 1
            tot += ms
        w["rounds_hit"] += 1
        w["round_max"] = max(w["round_max"], tot)
        if self.dump:
            try:
                if self._dump_f is None:
                    self._dump_f = open(self.dump, "a", buffering=1)
                self._dump_f.write(
                    json.dumps(
                        {
                            "r": self.rounds,
                            "t": round(self.clock(), 6),
                            "p": [[g, round(ms, 4), ph, int(ex)] for g, ms, ph, ex in cur],
                        }
                    )
                    + "\n"
                )
            except OSError:
                self.dump = None

    def _summary(self):
        w = self.win
        n = max(w["rounds"], 1)
        gens = ", ".join(
            f"gen{g} {w['n'][g]} x {w['ms'][g] / max(w['n'][g], 1):.3f} ms (max {w['max'][g]:.2f})" for g in range(3)
        )
        phs = ", ".join(f"{p} {w['by_phase'][p]:.1f} ms/{w['n_phase'][p]}" for p in PHASES if w["n_phase"][p])
        self.log(
            f"HOST1_GC over {w['rounds']} rounds: {gens}; pause per round {sum(w['ms'].values()) / n:.3f} ms, rounds with a pause {w['rounds_hit']}, "
            f"worst round {w['round_max']:.2f} ms; by phase (sum/count) {phs or 'none'}; frozen {self.frozen}"
            + (f" (gc counts {self.gc.get_count()}, thresholds {self.thr})" if self.frozen else "")
        )
        self._reset_win()

    # ---- freeze mode ---------------------------------------------------------------------------------------------------------------------------
    def _freeze(self):
        self.thr = tuple(self.gc.get_threshold())
        t = self.clock()
        self._explicit = True
        ph, self.phase = self.phase, "guard"
        try:
            self.gc.collect()
            self.gc.freeze()
        finally:
            self._explicit = False
            self.phase = ph
        self.gc.disable()
        self.frozen = True
        self.log(
            f"HOST1_GC: froze {self.gc.get_freeze_count()} objects after {self.rounds} rounds ({1e3 * (self.clock() - t):.1f} ms); automatic collection off, "
            f"thresholds {self.thr} applied at the round's safe point"
        )

    def due(self):
        """The generation CPython would collect now (oldest first, count > threshold), or None."""
        if self.thr is None:
            return None
        c = self.gc.get_count()
        for g in (2, 1, 0):
            if self.thr[g] > 0 and c[g] > self.thr[g]:
                return g
        return None

    def _collect(self, g, phase):
        self._explicit = True
        ph, self.phase = self.phase, phase
        try:
            self.gc.collect(g)
        finally:
            self._explicit = False
            self.phase = ph

    def safe_point(self):
        """All device work of the round is enqueued and the host is about to wait for it: the collection is hidden under the device."""
        if not self.frozen:
            if self.active:
                self.phase = "wait"
            return
        g = self.due()
        if g is not None:
            self._collect(g, "safe")
        self.phase = "wait"

    def guard(self):
        """Outside the round loop: collect the young generation only when far past its threshold."""
        if not self.frozen or self.thr is None or self.thr[0] <= 0:
            return
        if self.gc.get_count()[0] > self.cap * self.thr[0]:
            self._collect(0, "guard")


def _from_env():
    return GcCtl(
        probe=os.environ.get("DSV41_HOST1_GC_PROBE", "0") == "1",
        freeze=os.environ.get("DSV41_HOST1_GC_FREEZE", "0") == "1",
        every=int(os.environ.get("DSV41_HOST1_GC_EVERY", "256")),
        freeze_at=int(os.environ.get("DSV41_HOST1_GC_FREEZE_AT", "64")),
        cap=int(os.environ.get("DSV41_HOST1_GC_CAP", "20")),
        dump=os.environ.get("DSV41_HOST1_GC_DUMP") or None,
    )


GC = _from_env()
GC.install()
