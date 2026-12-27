# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The sparse attention of a prefill slab (ttnn/fused/slab_qsa) on random rows against torch, and its time.

Run: QWEN38_FUSED_DEVICE_TEST=1 pytest <this file> -s
ATTEND_P: the slab's position; ATTEND_ROWS: its rows, comma separated; ATTEND_LIVE: the part of the key tiles a query tile's rows select from."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_qsa

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held four-chip line (the no-device sets are masked)",
)
HEADS, DIM, BUDGET, FIRST, EPS = 6, 256, 512, 8, 1e-6


def _reference(projection, kv, bits, p, cos, sin, gamma):
    rows, keys = projection.shape[0], p + projection.shape[0]
    qg = projection[:, FIRST * 32 :].reshape(rows, HEADS, 2, DIM).double()
    q, gate = qg[:, :, 0], qg[:, :, 1]
    q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + EPS) * gamma.double()
    a, b, c, s = q[..., :32], q[..., 32:64], cos.double()[:, None], sin.double()[:, None]
    q = torch.cat([a * c[..., :32] - b * s[..., :32], b * c[..., 32:] + a * s[..., 32:], q[..., 64:]], -1)
    v, k = kv[:keys, :DIM].double(), kv[:keys, DIM:].double()
    seen = bits.repeat_interleave(4, 1)[:, :keys].clone()
    for r in range(rows):
        t = p + r
        if t % 4 != 3:
            seen[r, t // 4 * 4 : t + 1] = True
    out = []
    for h in range(HEADS):
        logits = (q[:, h] @ k.T / 16).masked_fill(~seen, -torch.inf)
        out.append(logits.softmax(-1) @ v * torch.sigmoid(gate[:, h]))
    return torch.cat(out, -1)


@run_for_blackhole()
@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 32 << 20}], indirect=True)
@pytest.mark.parametrize("rows", [int(r) for r in os.environ.get("ATTEND_ROWS", "2048,8192").split(",")])
def test_attend(mesh_device, rows):
    mesh, dram = mesh_device, ttnn.DRAM_MEMORY_CONFIG
    p = int(os.environ.get("ATTEND_P", "14336"))
    live = float(os.environ.get("ATTEND_LIVE", "0.8"))
    context = max(16384, p + rows)
    generator = torch.Generator().manual_seed(1)
    random = lambda *shape: torch.randn(*shape, generator=generator)
    projection = random(rows, (FIRST + 2 * HEADS * 8) * 32).to(torch.bfloat16)
    kv = random(context, 2 * DIM)
    kv[:, DIM:] *= 1.5
    kv = kv.to(torch.bfloat16)
    angle = random(rows, 32).repeat(1, 2)
    cos, sin, gamma = (
        angle.cos().to(torch.bfloat16),
        angle.sin().to(torch.bfloat16),
        (1 + random(DIM) / 8).to(torch.bfloat16),
    )
    bits = torch.zeros(rows, context // 4, dtype=torch.bool)
    for tile in range(rows // 32):
        tiles = (torch.rand((p + tile * 32) // 32, generator=generator) < live).repeat_interleave(8)
        choice = tiles.nonzero()[:, 0]
        for r in range(32):
            if len(choice):
                bits[tile * 32 + r, choice[torch.randperm(len(choice), generator=generator)[:BUDGET]]] = True
    words = (bits.reshape(rows, -1, 32).long() << torch.arange(32)).sum(-1)
    put = lambda host, dtype, layout: ttnn.from_torch(
        host[None, None],
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=dram,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    tile, rm = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    args = (
        put(projection, ttnn.bfloat16, tile), FIRST, put(kv, ttnn.bfloat16, rm), put(words, ttnn.uint32, rm),
        put(torch.tensor([[p]]), ttnn.uint32, rm), put(cos, ttnn.bfloat16, tile), put(sin, ttnn.bfloat16, tile),
        put(gamma[None], ttnn.bfloat16, tile),
    )  # fmt: skip
    want = _reference(projection, kv, bits, p, cos, sin, gamma)
    call = lambda: slab_qsa.attend(*args, epsilon=EPS)
    ttnn.deallocate(call())
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    out = call()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    times = []
    for _ in range(7):
        start = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times.append((time.perf_counter() - start) * 1e3)
    got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).double()[0, 0]
    ttnn.release_trace(mesh, trace)
    error = ((got - want).norm() / want.norm()).item()
    logger.info(f"SLAB attend {rows} rows at {p}: {sorted(times)[3]:.3f} ms, relative error {error:.5f}")
    ttnn.deallocate(out)
    assert error < 0.02
