# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash layer-zero routing and distributed expert checks."""

import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_config import FlashConfig
from models.demos.deepseek_v3_d_p.tests.flash41.payload import gather_rows
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.expert_cache import LOCAL, MESH, expert_cache
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_device_params


def _source():
    if not os.getenv("SC1_CACHE"):
        pytest.skip("Requires prepared SC1_CACHE, DSV41_HF and DSV41_GOLDEN_CHUNK")
    root = Path(os.environ["DSV41_HF"])
    return (
        FlashCheckpoint(root),
        Path(os.environ["SC1_CACHE"]),
        Path(os.environ["DSV41_GOLDEN_CHUNK"]) / "layer_00.safetensors",
    )


def _routing_metrics(got, expected):
    overlap = ((got > 0) & (expected > 0)).sum().item() / (5120 * 6)
    print(f"[SC1] expert selection overlap {overlap}", flush=True)
    assert (got.count_nonzero(dim=-1) == 6).all()
    assert ((got.sum(dim=-1) - 1.5).abs() < 0.01).all()
    assert overlap > 0.98


def test_flash_expert_cache():
    ck, cache, source = _source()
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import block_order_perm, host_weights
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.deepseek_v41_flash import FlashAdapter

    root = expert_cache(ck, cache, 0)
    mesh = SimpleNamespace(shape=MESH)
    perm = block_order_perm(mesh, LOCAL)
    assert torch.equal(perm.sort().values, torch.arange(384))
    for slot in (0, LOCAL - 1):
        for proj, native in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
            path = root / f"layer_0.routed_expert.local_{slot}_{proj}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
            shards = ttnn.get_device_tensors(ttnn.load_tensor(str(path)))
            assert len(shards) == 32
            for chip, shard in enumerate(shards):
                expert = int(perm[chip * LOCAL + slot])
                name = f"layers.0.ffn.experts.{expert}.{native}.weight"
                # Match the old per-chip host conversion, including its BF16 intermediate.
                matrix = ck.load(name)[name].bfloat16().T.contiguous()
                expected = ttnn.from_torch(matrix, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
                assert torch.equal(ttnn.to_torch(shard).reshape(matrix.shape), ttnn.to_torch(expected)), name
    host = host_weights(mesh, SimpleNamespace(num_experts=384), 0, FlashAdapter(), ck)
    for i, key in enumerate(("gate", "down", "up"), 1):
        name = f"layers.0.ffn.shared_experts.w{i}.weight"
        assert torch.equal(host[key], ck.load(name)[name].float())
    gate, bias = ("layers.0.ffn.gate." + k for k in ("weight", "bias"))
    w = ck.load(gate, bias)
    assert torch.equal(host["router_weight"], w[gate].float()[perm])
    assert torch.equal(host["router_bias"], w[bias].float()[perm])
    with safe_open(source, framework="pt") as f:
        x = f.get_tensor("ffn_norm")
        scores = torch.nn.functional.softplus(x.float() @ w[gate].float().T).sqrt()
        ids = (scores + w[bias].float()).topk(6, dim=-1).indices
        winners = scores.gather(1, ids)
        dense = torch.zeros_like(scores).scatter_(1, ids, winners / winners.sum(dim=1, keepdim=True) * 1.5)
        _routing_metrics(dense, f.get_tensor("router"))


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        moe_block_device_params(
            FlashConfig,
            dict(l1_small_size=24576, trace_region_size=128 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY),
            moe_impl="block",
        )
    ],
    indirect=True,
)
def test_shared_flash_experts(mesh_device):
    """Run the real layer-zero expert input through main's MoEBlock and both exchanges."""
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.shared_experts import SharedFlashExperts

    ck, cache, source = _source()
    mesh = mesh_device
    started = perf_counter()
    op = SharedFlashExperts(mesh, ck, 0, ck.text, cache)
    assert op.ffn.host_sd is None
    setup = perf_counter() - started
    with safe_open(source, framework="pt") as f:
        x = ttnn.from_torch(
            f.get_tensor("ffn_norm").bfloat16().reshape(1, 1, 5120, 5120),
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
        )
        target = f.get_tensor("mlp_out").float()

    def bounds(n):
        return ttnn.from_torch(
            torch.tensor([0, 0, n]).reshape(1, 1, 1, 3), dtype=ttnn.uint32, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )

    span = ttnn.to_device(bounds(5120), mesh)

    def run():
        return op.normalized(x, span)

    ttnn.synchronize_device(mesh)
    started = perf_counter()
    initial = run()
    ttnn.synchronize_device(mesh)
    first = perf_counter() - started
    print(f"[SC1] expert setup {setup:.3f}s first forward {first:.3f}s total {setup + first:.3f}s", flush=True)
    baseline = gather_rows(initial).float()
    assert torch.equal(gather_rows(run()).float(), baseline)
    error = (baseline - target).norm() / target.norm()
    corr = torch.corrcoef(torch.stack([baseline.flatten(), target.flatten()]))[0, 1]
    print(f"[SC1] shared expert PCC {corr.item()} relative L2 {error.item()}", flush=True)
    assert corr >= 0.95 and error <= 0.32
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        out = run()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        for end in (5120, 640, 64, 0, 5120):
            ttnn.copy_host_to_device_tensor(bounds(end), span)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            observed = gather_rows(out).float()
            assert torch.equal(observed[:end], baseline[:end])
            assert not observed[end:].count_nonzero()
        # Queued replays must preserve the full result after the padded requests.
        for _ in range(2):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        assert torch.equal(gather_rows(out).float(), baseline)
    finally:
        ttnn.release_trace(mesh, trace)
