# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hy4 NAN49 class check for DeepSeek: all-reduce (reduce_scatter_minimal_async + all_gather_async, RING fabric, ping-pong semaphores) exactness vs the fp32 sum over the 8 devices of each mesh row,
on the production 4x8 mesh, for CONSECUTIVE calls (ping-pong sets 0/1/0/1...), at DeepSeek's real hidden size D=5120 and several row counts (decode 32, spec 128, prefill chunk 512, 4096).
Both the production lean path (tt/ccl_lean.py, DSV41_CCL_LEAN default on) and the stock gpt_oss MeshConfig.allreduce. LINKS env: 2 = the delivered CCLManager default, 1 = the Hy4 safe setting.
Fails (listing the bad calls) if any call is wrong; DSV41_CCL_LEAN=0 selects the stock path. Evidence of exposure to the 'silent wrong all-reduce on odd ping-pong calls with num_links=2' defect."""
import json
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.ccl_full_grid import make_ccl
from models.demos.blackhole.deepseek_v41_flash.tt.ccl_lean import make_lean, make_lean_sems
from models.demos.gpt_oss.config import mesh_4x8

D = 5120
ROWS = [int(x) for x in os.environ.get("CCL_ROWS", "32,128,512,4096").split(",")]
CALLS = int(os.environ.get("CCL_CALLS", "8"))
LINKS = int(os.environ.get("LINKS", "2"))


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"l1_small_size": 16384, "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 100_000_000}],
    indirect=True,
)
@torch.no_grad()
def test_ccl_pingpong_exact(mesh_device):
    md = mesh_device
    ccl = make_ccl(md, LINKS, ttnn.Topology.Ring)  # DSV41_CCL_FULL_GRID=1 selects the full-grid semaphore reservation
    mc = make_lean(mesh_4x8())
    make_lean_sems(ccl)
    g = torch.Generator().manual_seed(7)
    bad_all = []
    for n in ROWS:
        for it in range(CALLS):
            x = torch.randn(32, 1, n, D, generator=g).to(torch.bfloat16)
            t = ttnn.from_torch(
                x,
                device=md,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            o = mc.allreduce(t, ccl, axis=1)
            ttnn.synchronize_device(md)
            want = x.float().reshape(4, 8, n, D).sum(1)
            bad = []
            for d, td in enumerate(ttnn.get_device_tensors(o)):
                h = ttnn.to_torch(td).float().reshape(n, D)
                fin = bool(torch.isfinite(h).all())
                err = float((h - want[d // 8]).abs().max()) if fin else float("inf")
                if (not fin) or err > 0.5:
                    bad.append((d, fin, None if not fin else round(err, 3)))
            print("RES " + json.dumps(dict(links=LINKS, n=n, call=it, bad=bad[:8], nbad=len(bad))), flush=True)
            if bad:
                bad_all.append((n, it, len(bad)))
            ttnn.deallocate(o)
    print(
        "CCL_SUMMARY "
        + json.dumps(
            dict(
                links=LINKS,
                lean=os.environ.get("DSV41_CCL_LEAN", "1"),
                full_grid=os.environ.get("DSV41_CCL_FULL_GRID", "0"),
                bad_calls=bad_all,
            )
        ),
        flush=True,
    )
    assert not bad_all, f"wrong all-reduce results (links={LINKS}): {bad_all}"
