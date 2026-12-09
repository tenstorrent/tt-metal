# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Per-DP-pair routing of a prefill (ADM-1; pure Python): which pair should a request run on?

The plugin hands the adapter a state SLOT, the slot's lane decides the pair, and a prefix chain lives on ONE pair (its pages are on that pair's chips).  A request whose slot is on the other pair would MISS a hit the
scheduler confirmed (counted as phantom + wrong_pair).  The adapter may relabel an idle slot onto a lane of any pair (``LaneTable.to_lane``), so the choice is free: ``pick_pair`` takes the pair with the longest resume among
those that can take the request at all (an idle lane and the pages), keeps the slot's own pair on a tie (no relabel without a reason), and answers None when no pair can.
"""

from __future__ import annotations

from typing import Sequence


def pick_pair(resume: Sequence[int], usable: Sequence[bool], prefer: int) -> int | None:
    """``resume[p]`` = tokens pair p would skip, ``usable[p]`` = pair p has an idle lane and the pages, ``prefer`` = the pair of the plugin's slot."""
    ok = [p for p in range(len(resume)) if usable[p]]
    if not ok:
        return None
    best = max(resume[p] for p in ok)
    top = [p for p in ok if resume[p] == best]
    return prefer if prefer in top else top[0]
