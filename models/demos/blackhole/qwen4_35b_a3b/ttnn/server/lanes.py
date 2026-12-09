# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Plugin state slot -> physical decode lane (pure Python, no ttnn / torch).

The plugin front-packs rows and moves a request between state slots with ``slot_remap`` (an absolute permutation over the whole slot
capacity: destination slot i reads old slot ``remap[i]``).  Our per-user state (GDN, QSA KV, PLE ring, MTP draft layer) is resident in
a physical lane of the fixed-B traced round and cannot move, so the slot -> lane table moves instead: ``lane[i]`` = the lane that holds
the state of slot i.  Every slot always maps to a distinct lane; a slot without a live request simply points at an idle lane.
"""

from __future__ import annotations

import numpy as np


class LaneTable:
    def __init__(self, n: int):
        self.n = int(n)
        self.lane = list(range(self.n))

    def remap(self, slot_remap) -> None:
        """Apply ``slot_remap`` once (``None`` = identity).  Must be a permutation of 0..n-1: a duplicate would make two slots share one lane."""
        if slot_remap is None:
            return
        r = [int(j) for j in slot_remap]
        if sorted(r) != list(range(self.n)):
            raise ValueError(f"slot_remap must be a permutation of 0..{self.n - 1}, got {r}")
        self.lane = [self.lane[j] for j in r]

    def to_lane(self, slot: int, lane: int) -> int:
        """Give ``slot`` the physical ``lane`` by swapping labels with the slot that holds it (ADM-1 routing: put a request on the DP pair of its cached prefix).  Both slots must be IDLE (no live state): the caller's rule;
        every slot still maps to a distinct lane.  Returns the slot that took ``slot``'s old lane."""
        other = self.lane.index(int(lane))
        self.lane[slot], self.lane[other] = self.lane[other], self.lane[slot]
        return other

    def to_lanes(self, rows) -> np.ndarray:
        """Row-order values [n, ...] (padding rows included) -> physical-lane order: row i lands on lane ``lane[i]``."""
        rows = np.asarray(rows)
        out = np.empty_like(rows)
        out[self.lane] = rows
        return out

    def to_rows(self, lane_vals) -> np.ndarray:
        """Physical-lane order -> row order (inverse of ``to_lanes``)."""
        return np.asarray(lane_vals)[self.lane]
