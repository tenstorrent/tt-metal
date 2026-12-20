# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash layer-zero routing and distributed expert checks."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.flash41_checkpoint import check_flash_reference
from models.demos.deepseek_v3_d_p.tests.test_flash41_front import _host
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.expert_cache import INNER, load_experts
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.experts import FlashExperts
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.shared_experts import FlashMoEDims
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_device_params


def _source():
    if not os.getenv("SC1_CACHE"):
        pytest.skip("Requires prepared SC1_CACHE, DSV41_HF and DSV41_GOLDEN_CHUNK")
    root = Path(os.environ["DSV41_HF"])
    check_flash_reference(root)
    return root, Path(os.environ["SC1_CACHE"]), Path(os.environ["DSV41_GOLDEN_CHUNK"]) / "layer_00.safetensors"


def _routing_metrics(got, expected):
    overlap = ((got > 0) & (expected > 0)).sum().item() / (5120 * 6)
    print(f"[SC1] expert selection overlap {overlap}", flush=True)
    assert (got.count_nonzero(dim=-1) == 6).all()
    assert ((got.sum(dim=-1) - 1.5).abs() < 0.01).all()
    assert overlap > 0.98


def test_flash_expert_cache():
    root, cache, source = _source()
    ck = PrefillCheckpoint(root)
    gu = load_experts(cache, 0, "gate_up")[0]
    down = load_experts(cache, 0, "down")[0]
    for i in (0, 11, 12, 383):
        for key, packed in enumerate((gu[i, :, :INNER], down[i], gu[i, :, INNER:]), 1):
            name = f"layers.0.ffn.experts.{i}.w{key}.weight"
            assert torch.equal(packed, ck.load(name)[name].T.bfloat16())
    gate, bias = ("layers.0.ffn.gate." + k for k in ("weight", "bias"))
    w = ck.load(gate, bias)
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
    [dict(l1_small_size=24576, trace_region_size=128 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_flash_expert_layer(mesh_device):
    root, cache, source = _source()
    config = json.loads((root / "config.json").read_text())["text_config"]
    mesh = mesh_device
    op = FlashExperts(mesh, PrefillCheckpoint(root), 0, config, cache)
    with safe_open(source, framework="pt") as f:
        x = ttnn.from_torch(
            f.get_tensor("ffn_norm").bfloat16().reshape(1, 1, 5120, 5120),
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
        )
        target = f.get_tensor("mlp_out")
        router = f.get_tensor("router")
    positions = ttnn.from_torch(
        torch.arange(5120).reshape(1, -1),
        dtype=ttnn.uint32,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1),
    )

    def run():
        scores = op.route(x, positions)
        return scores, op.combine(x, scores)

    for _ in range(2):
        run()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        weights, out = run()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        scores = _host(weights).float()
        _routing_metrics(scores, router)
        matched = ((scores > 0) == (router > 0)).all(dim=-1)
        assert matched.any()
        weight_error = (scores[matched] - router[matched]).norm() / router[matched].norm()
        print(
            f"[SC1] identical expert sets {matched.sum().item()}/5120 weight relative L2 {weight_error.item()}",
            flush=True,
        )
        assert weight_error <= 0.05
        got = _host(out).float()
        pcc = torch.corrcoef(torch.stack((got.flatten(), target.flatten())))[0, 1]
        error = (got - target).norm() / target.norm()
        print(f"[SC1] layer zero experts PCC {pcc.item()} relative L2 {error.item()}", flush=True)
        assert pcc >= 0.95 and error <= 0.32
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        assert torch.equal(_host(out).float(), got)
    finally:
        ttnn.release_trace(mesh, trace)

    # Repeat a real token across the mesh so every token selects the same six experts.
    # Every output must agree with that token under the original routing distribution.
    repeated = _host(x)[:1].expand(5120, -1).contiguous().view(1, 1, 5120, -1)
    skew = ttnn.from_torch(
        repeated,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
    )
    skew_scores = op.route(skew, positions)
    assert torch.equal(_host(skew_scores).float(), scores[:1].expand_as(scores))
    skew_output = _host(op.combine(skew, skew_scores)).float()
    error = (skew_output - got[:1]).norm(dim=1) / got[0].norm()
    print(f"[SC1] all 5120 tokens on six experts, maximum row relative L2 {error.max().item()}", flush=True)
    assert error.max() <= 0.01


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        moe_block_device_params(
            FlashMoEDims,
            dict(l1_small_size=24576, trace_region_size=128 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY),
            moe_impl="block",
        )
    ],
    indirect=True,
)
def test_shared_flash_experts(mesh_device):
    """Run the real layer-zero expert input through main's MoEBlock and both exchanges."""
    from time import perf_counter

    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.shared_experts import SharedFlashExperts

    root, cache, source = _source()
    config = json.loads((root / "config.json").read_text())["text_config"]
    mesh = mesh_device
    op = SharedFlashExperts(mesh, PrefillCheckpoint(root), 0, config, cache)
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

    for _ in range(2):
        initial = run()
    baseline = _host(initial).float()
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
            observed = _host(out).float()
            assert torch.equal(observed[:end], baseline[:end])
            assert not observed[end:].count_nonzero()
        start = perf_counter()
        for _ in range(40):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        elapsed = perf_counter() - start
        print(f"[SC1] normalized expert with two exchanges {elapsed*1000/40:.4f} ms per layer", flush=True)
        assert torch.equal(_host(out).float(), baseline)
    finally:
        ttnn.release_trace(mesh, trace)
