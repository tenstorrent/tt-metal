# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The host kept BUSY while it waits for a decode pass (``DecodeModel.spin``; BoardEngine.open(spin_wait=True), POST
/admin/model?spin_wait=1).

Why. The device thread waits for a pass inside a blocking read: it sleeps for the pass's 30 to 40 ms, and the host's
governor (schedutil on this host, 1.5 to 3.8 GHz, idle state C2 with 0.8 ms of exit latency) takes a thread that
sleeps most of the time for an idle one. The pass's host calls then run on a slow core: measured on the board
(serve/tests/test_host_calls.py, log g50e_hc_board2), the same calls back to back / after 30 ms asleep / after 30 ms
of spinning: a page written to the 32 chips 0.15 / 0.40 to 0.63 / 0.18 to 0.31 ms, an id page read 0.22 / 0.48 to
0.61 / 0.29 to 0.40 ms. A pass with a rejected block has 4 such writes and 4 such reads.

What. For most of the wait the thread spins instead of sleeping; the blocking read then waits for what is left.
How long to spin is learnt: a PROBE pass (the first with a given number of live rows, then one in ``probe_every``)
does not spin and measures the whole wait; the passes between spin for ``share`` of the shortest of the last
``keep`` probes less ``margin_s``. A pass that turns out to have ended inside its spin (the read came back at once)
makes the next pass with those rows a probe. The spin holds no more of the interpreter lock than the blocking read
does (that read never releases it; the spin gives it up at every switch interval).
"""

from __future__ import annotations

from collections import deque


class SpinWait:
    AT_ONCE_S = 0.0006  # a read that returns this soon after the spin found the pass already over

    def __init__(self, share: float = 0.9, margin_s: float = 0.001, probe_every: int = 12, keep: int = 3):
        self.share, self.margin_s, self.probe_every, self.keep = float(share), float(margin_s), int(probe_every), int(keep)
        self.est = {}  # live rows -> the last ``keep`` probed waits, seconds
        self.since = {}  # live rows -> passes since the last probe
        self.spun_s, self.spins, self.probes, self.over = 0.0, 0, 0, 0
        self._spin = 0.0

    def target(self, live: int) -> float:
        """Seconds the pass that was just queued should spin before its blocking read (0.0: a probe)."""
        probes = self.est.get(live)
        if not probes or self.since.get(live, 0) >= self.probe_every:
            self._spin = 0.0
        else:
            self._spin = max(0.0, self.share * min(probes) - self.margin_s)
        return self._spin

    def note(self, live: int, wait_s: float) -> None:
        """The pass's whole wait (from the launch to the ids on the host), after ``target``."""
        if self._spin == 0.0:
            self.est.setdefault(live, deque(maxlen=self.keep)).append(float(wait_s))
            self.since[live] = 0
            self.probes += 1
            return
        self.spins += 1
        self.spun_s += self._spin
        self.since[live] = self.since.get(live, 0) + 1
        if wait_s <= self._spin + self.AT_ONCE_S:  # the pass was over before the spin was: measure again
            self.over += 1
            self.since[live] = self.probe_every

    def snapshot(self) -> dict:
        return {
            "spin wait (the host busy during the pass)": [round(self.spun_s, 6), self.spins],
            "spin probes (passes that slept)": [0.0, self.probes],
            "spins longer than their pass": [0.0, self.over],
        }
