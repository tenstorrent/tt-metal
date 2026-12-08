# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Zone-profile driver (TT_METAL_DEVICE_PROFILER=1, one 1x8 mesh row: SkinnyShared needs the 8 columns): SkinnyShared then the fused2 router as two programs, then the two merged into one
(tt/router_shared.py) plain and with DSV41_ROUTER_SHARED_SEQ, eager, RSP_REPS times each after a warm-up whose zones are dropped. Ops in launch
order: sk, router, merged, merged-seq, sk, ...
Needs DSV41_ROUTER=fused2 and DSV41_ROUTER_S. Env: RSP_T (8), RSP_REPS (3)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_router_v2 import make_gate
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS
from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared


@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@torch.no_grad()
def test_router_shared_prof(mesh_device):
    md = mesh_device
    assert os.environ.get("DSV41_ROUTER") == "fused2"
    torch.manual_seed(5)
    T = int(os.environ.get("RSP_T", "8"))
    bf = lambda *s: (torch.randn(*s) * 0.03).bfloat16().float()
    sk = SkinnyShared(md, bf(1, 1, 5120, 2304), bf(1, 1, 5120, 2304), bf(1, 1, 2304, 5120))
    gate, _ = make_gate(md, 2, T)
    h = ttnn.from_torch(
        (torch.randn(1, 1, T, 5120) * 1.5).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=md,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )

    def once():
        for t in [sk(h, T)] + list(gate._forward_fused2(h)):
            ttnn.synchronize_device(md)
            ttnn.deallocate(t)
        for seq in ("0", "1"):
            os.environ["DSV41_ROUTER_SHARED_SEQ"] = seq
            part, (w, i) = RS.run(gate, sk, h, T)
            ttnn.synchronize_device(md)
            for t in (part, w, i):
                ttnn.deallocate(t)
        os.environ["DSV41_ROUTER_SHARED_SEQ"] = "0"

    once()
    ttnn.ReadDeviceProfiler(md)
    for _ in range(int(os.environ.get("RSP_REPS", "3"))):
        once()
    ttnn.ReadDeviceProfiler(md)
    print("RSP_DONE", flush=True)
