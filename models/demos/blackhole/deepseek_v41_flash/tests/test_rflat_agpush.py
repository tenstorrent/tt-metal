# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""rf-lat XC3: the push-gather of tt/ag_push.py (DSV41_RFL_AGPUSH=1) against all_gather_async(dim=3, cluster_axis=1) of
ccl_lean._allgather_raw, 4x8 galaxy, served fabric, every shape a served round gathers (RESULTS 14a).
Per case: AGP_CALLS consecutive calls with new data each (the landing instances rotate), push output vs the host concat of the 8 column
shards on every chip, bit for bit; the stock op the same; then chained us per call of both (traced). AGP lines; AGP_DONE ok=.
"""

import json
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_moe_stages import chain_ms

CALLS = int(os.environ.get("AGP_CALLS", "5"))
TIME = os.environ.get("AGP_TIME", "1") == "1"
_T, _R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
CASES = [
    ("bf16", _T, 4, 3200),
    ("bf16", _T, 16, 3200),
    ("bf16", _T, 24, 3200),
    ("bf16", _T, 4, 640),
    ("bf16", _T, 5, 640),
    ("bf16", _T, 8, 640),
    ("bf16", _T, 10, 640),
    ("bf16", _T, 16, 640),
    ("bf16", _T, 20, 640),
    ("bf16", _T, 24, 640),
    ("bf16", _T, 32, 640),
    ("f32", _T, 1, 64),
    ("f32", _T, 2, 64),
    ("f32", _T, 4, 64),
    ("f32", _T, 8, 64),
    ("f32", _T, 16, 64),
    ("f32", _T, 24, 64),
    ("u16", _T, 8, 32),
    ("u16", _T, 16, 32),
    ("u16", _T, 24, 32),
    ("bf16", _T, 8, 32),
    ("bf16", _T, 16, 32),
    ("bf16", _T, 24, 32),
    ("bf16", _R, 16, 640),
    ("bf16", _R, 20, 640),
    ("bf16", _R, 24, 640),
]
DT = {"bf16": (ttnn.bfloat16, torch.bfloat16), "f32": (ttnn.float32, torch.float32), "u16": (ttnn.uint16, torch.int32)}


def _rc():
    rc = ttnn._ttnn.fabric.FabricRouterConfig()
    rc.max_packet_payload_size_bytes = 5184
    return rc


def _bits(x):
    x = x.contiguous()
    if x.dtype == torch.bfloat16:
        return x.view(torch.int16).long()
    if x.dtype == torch.float32:
        return x.view(torch.int32).long()
    return x.long()


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        {
            "l1_small_size": 16384,
            "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING,
            "fabric_router_config": _rc(),
            "trace_region_size": 200_000_000,
        }
    ],
    indirect=True,
)
@torch.no_grad()
def test_rflat_agpush(mesh_device):
    from models.demos.blackhole.deepseek_v41_flash.tt import ccl_lean
    from models.demos.gpt_oss.tt.ccl import CCLManager

    md = mesh_device
    rows, cols = tuple(md.shape)
    ccl = CCLManager(md, num_links=2, topology=ttnn.Topology.Ring)
    ok_all = True
    res = []
    for name, lay, R, w in CASES:
        tdt, hdt = DT[name]

        def make(seed):
            g = torch.Generator().manual_seed(seed)
            if name == "u16":
                x = torch.randint(0, 65536, (rows, cols, R, w), generator=g, dtype=torch.int32)
            else:
                x = (torch.randn(rows, cols, R, w, generator=g) * 3).to(hdt)
            t = ttnn.from_torch(
                x,
                device=md,
                layout=lay,
                dtype=tdt,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, 1), mesh_shape=(rows, cols)),
            )
            return x, t

        def run(t, push):
            os.environ["DSV41_RFL_AGPUSH"] = "1" if push else "0"
            return ccl_lean._allgather_raw(None, t, ccl, None, axis=1, dim=3, lean_ag=True)

        def check(x, y):
            got = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMesh2dToTensor(md, dims=(0, 1), mesh_shape=(rows, cols)))
            got = got.reshape(rows, cols, R, 8 * w)
            exp = torch.cat([x[:, c] for c in range(cols)], dim=-1)  # [rows, R, 8w]
            exp = exp[:, None].expand(rows, cols, R, 8 * w)
            return bool(torch.equal(_bits(got.to(x.dtype) if name == "u16" else got), _bits(exp)))

        case = dict(dtype=name, layout="T" if lay == _T else "RM", R=R, w=w, push=[], stock=[])
        for k in range(CALLS):
            x, t = make(1000 * R + w + k)
            for arm in ("push", "stock"):
                y = run(t, arm == "push")
                ttnn.synchronize_device(md)
                case[arm].append(check(x, y))
                ttnn.deallocate(y)
            ttnn.deallocate(t)
        ok = all(case["push"]) and all(case["stock"])
        ok_all &= ok
        if TIME:
            _, t = make(7)
            case["us_stock"] = round(chain_ms(md, lambda: run(t, False)) * 1e3, 2)
            case["us_push"] = round(chain_ms(md, lambda: run(t, True)) * 1e3, 2)
            ttnn.deallocate(t)
        os.environ["DSV41_RFL_AGPUSH"] = "0"
        res.append(case)
        print("AGP " + json.dumps(case), flush=True)
    print("AGP_DONE ok=" + str(ok_all), flush=True)
    assert ok_all
