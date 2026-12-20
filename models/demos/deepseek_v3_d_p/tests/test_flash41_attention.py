# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Layer 0 over a full dynamic window, including chip and history boundaries."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tests.flash41_checkpoint import check_flash_reference
from models.demos.deepseek_v3_d_p.tests.test_flash41_front import _host
from models.demos.deepseek_v3_d_p.tests.test_flash41_input import _read, _request
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.attention import DEPTH, SlidingAttention
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.input import FlashInput
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import FlashAngles


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(l1_small_size=24576, trace_region_size=128 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_layer_zero_attention(mesh_device):
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Requires Flash checkpoint and native last chunk")
    root = Path(os.environ["DSV41_HF"])
    check_flash_reference(root)
    d = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    tokens = torch.tensor(json.loads((d.parent / "metadata.json").read_text())["token_ids"])
    assert len(tokens) == 56320 and d.name == "chunk_10"
    mesh = mesh_device
    weights = PrefillCheckpoint(root)
    stage = FlashInput(mesh, 2, len(tokens), serving=True)
    embedding = ttnn.from_torch(
        weights.load("embed.weight")["embed.weight"], device=mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
    )
    angle = FlashAngles(mesh, len(tokens), theta=10000)
    op = SlidingAttention(mesh, weights, 0, 2)
    start = 51200
    cache = torch.zeros((1, 1, 2 * DEPTH, 512), dtype=torch.bfloat16)
    with safe_open(d.parent / "kv_cache" / "layer_0_at_51200.safetensors", framework="pt") as f:
        previous = f.get_tensor("window_kv_cache_layer_0").reshape(128, 512)
        cache[0, 0, torch.arange(start - 128, start) % DEPTH] = previous.bfloat16()
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(cache, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), op.window.cache
    )

    def request(slot, lo, hi):
        return _request(mesh, PrefillChunk(slot, lo, hi), 0, prompt=tokens, capacity=len(tokens))[:2]

    ids, meta = [ttnn.to_device(t, mesh) for t in request(0, start, len(tokens))]

    def forward():
        local, positions, _ = stage(ids, meta)
        x = ttnn.embedding(local, embedding, layout=ttnn.TILE_LAYOUT)
        return op(ttnn.unsqueeze_to_4D(x), angle(positions), meta)

    for _ in range(2):
        forward()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        out = forward()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        for slot, lo, hi in ((1, 0, 5120), (1, 32, 241), (0, start, len(tokens))):
            for src, dst in zip(request(slot, lo, hi), (ids, meta), strict=True):
                ttnn.copy_host_to_device_tensor(src, dst)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            indices = _read(op.window.indices).reshape(5120, 128)
            positions = torch.arange(lo, hi // 64 * 64)[:, None]
            cols = torch.arange(128)[None, :]
            first = (positions - 127).clamp(min=0)
            expected = (first + cols) % DEPTH + slot * DEPTH
            expected[first + cols > positions] = 2**32 - 1
            assert torch.equal(indices[: len(positions)], expected)
        with safe_open(d / "layer_00.safetensors", framework="pt") as f:
            gold = f.get_tensor("attn_out").float()
            got = _host(out).float()
            assert torch.isfinite(got).all()
            pcc = torch.corrcoef(torch.stack((got.flatten(), gold.flatten())))[0, 1]
            relative = (gold - got).norm() / gold.norm()
            print(f"Layer zero attention PCC {pcc.item()} relative L2 {relative.item()}")
            assert pcc >= 0.99 and relative <= 0.15
    finally:
        ttnn.release_trace(mesh, trace)
