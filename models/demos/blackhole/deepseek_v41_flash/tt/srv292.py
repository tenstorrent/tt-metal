# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Serving-side levers of lane srv292, default off.

    DSV41_SRV292_GSPLIT=1   a verify round whose rows are all greedy runs the split round (trace A | sampler S | B1, then the drafter B2
                            while the host returns) with temperature 0 on every row, as the greedy rows of a sampled round already do,
                            instead of the single trace. The host's work between two rounds (plugin accept / commit, scheduler,
                            output, input build: ~2 ms at B=8) then runs under B2 instead of with the device idle. Greedy rows take the
                            same argmax tokens either way (the sampler's temperature-0 rows are the exact argmax); the uniforms of these
                            rounds come from a generator of their own, so no request's generator moves.
    DSV41_SRV292_GSPLIT_SWITCH=f   a file whose first byte switches GSPLIT at run time ('1' on, else off; re-read at most every 0.5 s)
"""

import os
import time

_SW = {"t": -1.0, "v": None}


def gsplit_on():
    sw = os.environ.get("DSV41_SRV292_GSPLIT_SWITCH")
    if sw:
        t = time.monotonic()
        if t - _SW["t"] > 0.5:
            _SW["t"] = t
            try:
                with open(sw, "rb") as f:
                    _SW["v"] = f.read(1) == b"1"
            except OSError:
                _SW["v"] = None
        if _SW["v"] is not None:
            return _SW["v"]
    return os.environ.get("DSV41_SRV292_GSPLIT", "0") == "1"


def greedy_cfg(owner, B):
    """Sampler config of an all-greedy split round: temperature 0 / top_k 0 / top_p 1 on every runner row (what the greedy and idle rows
    of a sampled round get), uniforms from a generator kept on ``owner`` for these rounds only."""
    import torch

    if getattr(owner, "_srv292_gsplit", None) is None:
        owner._srv292_gsplit = torch.Generator().manual_seed(0)
    return dict(temperature=[0.0] * B, top_k=[0] * B, top_p=[1.0] * B, gens=owner._srv292_gsplit)
