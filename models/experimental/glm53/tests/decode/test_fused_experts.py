# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 decode MoE through ``fused_experts`` against the prefill sparse-matmul path (a 32-row chunk with one real
row), on one TP4 stage with a real MoE layer's weights: same output (PCC per token), and the traced decode step time.
At H = 6144 on Wormhole the op runs two 64-column down shards per core (6x8 grid; see
``fused_experts_serial_shards_per_core``).
"""

from __future__ import annotations

import os
import time

import pytest
import torch

import ttnn

os.environ.setdefault("GLM_PP_FUSED_EXPERTS", "1")  # before the MoE modules are imported
os.environ.setdefault("GLM_PP_FUSED_KEEP_SPARSE", "1")  # the sparse path is the reference
os.environ.setdefault("GLM_MOE_SINGLE_OP", "0")  # decode_forward with the bf8 shared expert outside the op

from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, build_moe_layer, pcc
from models.experimental.glm53.tt.prefill.moe import GLM53PrefillMoE

pytestmark = CHECKPOINT_SKIP

TOKENS = int(os.environ.get("GLM_FE_TOKENS", 16))
ITERS = int(os.environ.get("GLM_FE_ITERS", 50))


@pytest.fixture(scope="module")
def moe_layer(stage):
    return build_moe_layer(stage, GLM53PrefillMoE)


def _row0(ctx, y):
    return ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()[0, 0, 0]


def _traced_us(device, fn, x):
    fn(x)
    ttnn.synchronize_device(device)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    fn(x)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(ITERS):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    us = (time.perf_counter() - t0) / ITERS * 1e6
    ttnn.release_trace(device, tid)
    return us


def test_fused_experts_decode_matches_sparse(stage, moe_layer):
    ctx, cfg, moe, fused = moe_layer

    torch.manual_seed(0)
    valid = ctx.upload((torch.arange(32) < 1).float().reshape(1, 1, -1, 1), ttnn.float32)
    worst = 1.0
    for i in range(TOKENS):
        h = torch.zeros(1, 1, 32, cfg.hidden_size)
        h[0, 0, 0] = torch.randn(cfg.hidden_size)
        x = ttnn.from_torch(
            h,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=stage,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ctx.replicate(),
        )
        moe.fused = fused
        got = _row0(ctx, moe.decode_forward(x, None))
        moe.fused = None
        ref = _row0(ctx, moe.forward(x, valid))
        moe.fused = fused
        p = float(pcc(got, ref))
        worst = p if not p >= worst else worst  # NaN sticks
        print(f"token {i}: fused vs sparse PCC {p:.6f}")
    # 0.997: matmul_decode (the shared expert's gate_up) accumulates K in bf16, ~0.9986 vs fp32 on its own
    assert worst > 0.997, worst  # False for NaN

    x = ttnn.from_torch(
        torch.randn(1, 1, 32, cfg.hidden_size),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=stage,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ctx.replicate(),
    )
    if os.environ.get("GLM_FE_PROFILE"):
        # device kernel times: eager runs, read out, then exit without closing the mesh (closing hangs with the device
        # profiler on). Run under ``python -m tracy -r --dump-device-data-mid-run``.
        for _ in range(3):
            moe.decode_forward(x, None)
            ttnn.synchronize_device(stage)
        ttnn.ReadDeviceProfiler(stage)
        if os.environ.get("GLM_FE_PROFILE") == "zones":
            # the op's own zones (a RISC keeps ~125): flush, then one step alone
            moe.decode_forward(x, None)
            ttnn.synchronize_device(stage)
            ttnn.ReadDeviceProfiler(stage)
        time.sleep(2)
        os._exit(0)
    fused_us = _traced_us(stage, lambda a: moe.decode_forward(a, None), x)
    print(f"MoE decode step (traced, incl. router, shared expert, all-reduce): fused {fused_us:.0f} us")
