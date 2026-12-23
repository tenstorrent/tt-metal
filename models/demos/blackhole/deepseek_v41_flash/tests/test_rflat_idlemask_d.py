# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""rf-lat drafter idle-row remap (DSV41_RFL_IDLEMASK_D, router_select.cpp IDLE_REMAP), one chip (1x1 mesh), random fp32 rank / score.
Per (users U, verify rows per user n, draft rows T_d = 5 U, router rows T >= T_d (pad rows past T_d), idle pattern): the router_select
outputs with the remap vs without: live users' draft rows (row r -> user r % U) bit-identical, every idle-user row and pad row equal to
the donor (the first live row; row 0 when none). Then traced us per call. IDLEMD lines; IDLEMD_DONE ok=.
"""

import json

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_kft_one import _wall
from models.demos.blackhole.deepseek_v41_flash.tt.router_select import router_select

CASES = [(1, 4, 5), (1, 4, 8), (2, 6, 10), (2, 4, 16), (4, 4, 20), (4, 6, 24)]  # (U, n, T)
PATTERNS = {
    "all_live": lambda U: [False] * U,
    "first_idle": lambda U: [True] + [False] * (U - 1),
    "last_live": lambda U: [True] * (U - 1) + [False],
    "all_idle": lambda U: [True] * U,
}


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@torch.no_grad()
def test_rflat_idlemask_d(mesh_device):
    md = mesh_device
    ok_all = True
    E, k = 128, 3
    for U, n, T in CASES:
        Td = 5 * U
        g = torch.Generator().manual_seed(17 * T + U)
        score = torch.rand(1, 1, T, E, generator=g) + 0.01
        rank = score + torch.randn(1, 1, 1, E, generator=g) * 0.1
        up = lambda t: ttnn.from_torch(  # noqa: E731
            t, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        tr, ts = up(rank), up(score)

        def run(idle):
            w, i = router_select(tr, ts, k, 1e-20, 2.5, idle=idle)
            return w, i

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
            cw, ci = host(run((pos, U, n, Td)))
            idle_r = [r >= Td or idle_u[r % U] for r in range(T)]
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
            res = dict(U=U, n=n, T=T, Td=Td, pattern=pname, live_bits=live_ok, idle_eq_donor=idle_ok, donor=donor)
            if pname == "first_idle" or (U == 1 and pname == "all_live"):
                res["us_stock"] = round(_wall(md, lambda: run(None)), 2)
                res["us_remap"] = round(_wall(md, lambda: run((pos, U, n, Td))), 2)
            ok_all &= live_ok and idle_ok
            print("IDLEMD " + json.dumps(res), flush=True)
            ttnn.deallocate(pos)
    print("IDLEMD_DONE ok=" + str(ok_all), flush=True)
    assert ok_all
