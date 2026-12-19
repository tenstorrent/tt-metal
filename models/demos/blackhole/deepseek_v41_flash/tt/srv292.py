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
    DSV41_SRV292_PREHASH=1  the admission shadow (DSV41_ADMIT_PREHASH) gets the budget its prehash items need: the cap of a pass's budget
                            is DSV41_SRV292_PREHASH_CAP_MS (default 20) instead of DSV41_ADMIT_BUDGET_MS (8, below the items' ~8.75 ms
                            estimate, so 0.29.1 never runs one; the budget stays min(cap, measured device wait - guard)), and a request's
                            queued prehash is dropped once its hit is planned (DSV41_PFINT_PREHASH_DROP's fix). Host-only: the same
                            hash and key tokens, computed earlier.
    DSV41_SRV292_PREHASH_SWITCH=f  its run-time switch file
"""

import os
import time

_SW = {}


def _flag(name):
    sw = os.environ.get(f"DSV41_SRV292_{name}_SWITCH")
    if sw:
        st = _SW.setdefault(name, {"t": -1.0, "v": None})
        t = time.monotonic()
        if t - st["t"] > 0.5:
            st["t"] = t
            try:
                with open(sw, "rb") as f:
                    st["v"] = f.read(1) == b"1"
            except OSError:
                st["v"] = None
        if st["v"] is not None:
            return st["v"]
    return os.environ.get(f"DSV41_SRV292_{name}", "0") == "1"


def gsplit_on():
    return _flag("GSPLIT")


def prehash_on():
    return _flag("PREHASH")


def admit_cap(cap):
    """The admission shadow's budget cap: DSV41_SRV292_PREHASH_CAP_MS while PREHASH is on, else ``cap``."""
    return float(os.environ.get("DSV41_SRV292_PREHASH_CAP_MS", "20")) if prehash_on() else cap


def greedy_cfg(owner, B):
    """Sampler config of an all-greedy split round: temperature 0 / top_k 0 / top_p 1 on every runner row (what the greedy and idle rows
    of a sampled round get), uniforms from a generator kept on ``owner`` for these rounds only."""
    import torch

    if getattr(owner, "_srv292_gsplit", None) is None:
        owner._srv292_gsplit = torch.Generator().manual_seed(0)
    return dict(temperature=[0.0] * B, top_k=[0] * B, top_p=[1.0] * B, gens=owner._srv292_gsplit)
