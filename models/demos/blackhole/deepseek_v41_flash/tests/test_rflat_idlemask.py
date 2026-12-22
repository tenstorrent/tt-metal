# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""rf-lat idle-row remap of the router (DSV41_RFL_IDLEMASK, router_fused_writer IDLE_REMAP), one chip (1x1 mesh), random gate weights.
Per (T, rows per user n, idle pattern, path): the router's weights / ids with the remap against the stock router of the same inputs:
live rows bit-identical to stock, every idle row equal to the donor row (first live row; row 0 when every user is idle).
Paths: the T <= 16 one-program router (router_fused, S = 5 split-K) and the T 17..24 chained split-K (DSV41_ROUTER_T24_S / _CHAIN).
Then the traced us per call, stock vs remap. IDLEM lines; IDLEM_DONE ok=.
"""

import json
import os

for _k, _v in (
    ("DSV41_ROUTER", "fused2"),
    ("DSV41_ROUTER_S", "5"),
    ("DSV41_ROUTER_T24_S", "5"),
    ("DSV41_ROUTER_T24_CHAIN", "1"),
):
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_kft_one import _make_gate, _wall  # noqa: E402

CASES = [(4, 4), (6, 6), (8, 4), (12, 6), (16, 4), (24, 6)]  # (T, rows per user): B=4 / 8 / 16 x k = 3 / 5 per mesh row
PATTERNS = {
    "all_live": lambda U: [False] * U,
    "first_idle": lambda U: [True] + [False] * (U - 1),
    "last_live": lambda U: [True] * (U - 1) + [False],
    "all_idle": lambda U: [True] * U,
}


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@torch.no_grad()
def test_rflat_idlemask(mesh_device):
    md = mesh_device
    ok_all = True
    for T, n in CASES:
        U = T // n
        gate = _make_gate(md, T)
        g = torch.Generator().manual_seed(T)
        x = ttnn.from_torch(
            torch.randn(1, 1, T, 5120, generator=g).to(torch.bfloat16),
            device=md,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        def run(pos):
            if pos is None:
                os.environ["DSV41_RFL_IDLEMASK"] = "0"
                gate._idle = None
            else:
                os.environ["DSV41_RFL_IDLEMASK"] = "1"
                gate._idle = (pos, n)
            try:
                return gate.forward(x)
            finally:
                os.environ["DSV41_RFL_IDLEMASK"] = "0"
                gate._idle = None

        def host(o):
            w, i = o
            return ttnn.to_torch(w).reshape(T, -1).contiguous(), ttnn.to_torch(i).reshape(T, -1).to(torch.int64)

        sw, si = host(run(None))
        for pname, pat in PATTERNS.items():
            if U == 1 and pname in ("first_idle", "last_live"):
                continue
            idle_u = pat(U)
            posv = []
            for u in range(U):
                b = 0 if idle_u[u] else 8000 + 7 * u
                posv += [b + j for j in range(n)]
            pos = ttnn.from_torch(
                torch.tensor(posv, dtype=torch.int32),
                device=md,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                dtype=ttnn.int32,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            cw, ci = host(run(pos))
            idle_r = [idle_u[r // n] for r in range(T)]
            donor = next((r for r in range(T) if not idle_r[r]), 0)
            live_ok = all(
                torch.equal(cw[r].view(torch.int16), sw[r].view(torch.int16)) and torch.equal(ci[r], si[r])
                for r in range(T)
                if not idle_r[r] or r == donor
            )
            idle_ok = all(
                torch.equal(cw[r].view(torch.int16), sw[donor].view(torch.int16)) and torch.equal(ci[r], si[donor])
                for r in range(T)
                if idle_r[r] and r != donor
            )
            res = dict(T=T, n=n, pattern=pname, live_bits=live_ok, idle_eq_donor=idle_ok, donor=donor)
            if pname == "first_idle":
                res["us_stock"] = round(_wall(md, lambda: run(None)), 2)
                res["us_remap"] = round(_wall(md, lambda: run(pos)), 2)
            ok_all &= live_ok and idle_ok
            print("IDLEM " + json.dumps(res), flush=True)
            ttnn.deallocate(pos)
    print("IDLEM_DONE ok=" + str(ok_all), flush=True)
    assert ok_all
