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
from models.demos.deepseek_v3_d_p.tests.measure.trace import recorded_call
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

    gate_up, down = expert_cache(ck, cache, 0)
    assert gate_up.stat().st_size > down.stat().st_size > 0
    mesh = SimpleNamespace(shape=MESH)
    perm = block_order_perm(mesh, LOCAL)
    assert torch.equal(perm.sort().values, torch.arange(384))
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
        return op(x, span)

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
    with recorded_call(mesh, run) as (trace, out):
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


def _layer_zero_tail_inputs(mesh, prompt, weights, cache, monkeypatch):
    """Capture both operands from the first prompt chunk's production layer-zero tail."""
    from models.demos.common.prefill.prefill_chunk import PrefillChunk
    from models.demos.deepseek_v3_d_p.tests.flash41.payload import build_payload
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.attention import FlashAttention
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.input import FlashInput
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.residual import FlashResidual
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import FlashAngles
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.shared_experts import SharedFlashExperts
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import SlotStorage
    from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand

    storage = SlotStorage(mesh, 2, 5120)
    front = FlashInput(storage)
    # Layer zero has no Engram. Remap the first chunk's IDs to their exact checkpoint
    # embedding rows to avoid transferring the entire vocabulary to every chip.
    vocab, indices = torch.unique(prompt[:5120], return_inverse=True)
    ids, metadata, _ = build_payload(mesh, PrefillChunk(0, 0, 5120), 0, prompt=indices)
    local, positions, _ = front(ttnn.to_device(ids, mesh), ttnn.to_device(metadata, mesh))
    table = ttnn.from_torch(
        weights.load("embed.weight")["embed.weight"][vocab.long()], device=mesh, dtype=ttnn.bfloat16
    )
    embedded = ttnn.embedding(local, table, layout=ttnn.TILE_LAYOUT)
    streams = mhc_expand(ttnn.unsqueeze_to_4D(embedded), 4)
    pre = torch.zeros(1, 1, 160, 4)
    pre[..., 0] = 1
    mix = ttnn.from_torch(pre, device=mesh, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    rope = FlashAngles(mesh, 5120, theta=weights.text["rope_theta"])(positions)
    attention = FlashAttention(mesh, weights, 0, storage)
    residual = FlashResidual(mesh, weights, weights.roles[0], weights.text)
    experts = SharedFlashExperts(mesh, weights, 0, weights.text, cache)
    native = ttnn.experimental.moe_block.moe_tail
    calls = []

    def capture(routed, shared, *, owner_output, **kwargs):
        assert owner_output and kwargs["row_blocks"] == 1
        calls.append((routed, shared, kwargs))
        return native(routed, shared, owner_output=True, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ttnn.experimental.moe_block, "moe_tail", capture)
        residual(
            streams,
            mix,
            rows=None,
            attention=lambda x: attention(x, rope, front.compute_record),
            ffn=lambda x: experts(x, front.expert_span),
            prepared=None,
            following=None,
        )
    (operands,) = calls
    return experts, operands


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        moe_block_device_params(
            FlashConfig,
            dict(l1_small_size=24576, trace_region_size=32 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY),
            moe_impl="block",
        )
    ],
    indirect=True,
)
def test_flash_owner_tail(mesh_device, monkeypatch, expect_error):
    """Matched real routed/shared inputs; persistent output, span and cache-hit address rebinding."""
    import hashlib
    from statistics import median

    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.shared_experts import _exchange

    if not os.getenv("SC1_CACHE"):
        pytest.skip("Requires Flash checkpoint and prepared expert cache")
    coding = os.getenv("FLASH_SC1_PROBE_IDS")
    if coding:
        with safe_open(coding, framework="pt") as f:
            prompt = f.get_tensor("token_ids")
        assert hashlib.sha256(prompt.numpy().tobytes()).hexdigest() == (
            "2bb825f13d7fcea71abdeab14ab1181c82739be7a4c637620e9fe941bcac463d"
        )
    else:
        # Blaze components always stages the reference prompt with its checkpoint.
        import json

        source = Path(os.environ["DSV41_GOLDEN_CHUNK"]).parent / "metadata.json"
        prompt = torch.tensor(json.loads(source.read_text())["token_ids"])
        assert len(prompt) == 56320
    mesh = mesh_device
    weights = FlashCheckpoint(Path(os.environ["DSV41_HF"]))
    # The FFN owns the persistent resources referenced by both captured tails.
    experts, (routed, shared, kwargs) = _layer_zero_tail_inputs(
        mesh, prompt, weights, Path(os.environ["SC1_CACHE"]), monkeypatch
    )
    native = ttnn.experimental.moe_block.moe_tail
    assert tuple(routed.shape) == tuple(shared.shape) == (1, 1, 160, 5120)
    assert routed.layout == ttnn.ROW_MAJOR_LAYOUT and shared.layout == ttnn.TILE_LAYOUT
    span = kwargs.pop("metadata")

    def bounds(end):
        return ttnn.from_torch(
            torch.tensor([0, 0, end]).reshape(1, 1, 1, 3),
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def output(rows, width, fill):
        return ttnn.full((1, 1, rows, width), fill, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)

    old = output(640, 1280, -27)
    owner = output(160, 5120, 27)
    rebound = output(160, 5120, -29)
    active = ttnn.to_device(bounds(5120), mesh)
    empty = ttnn.to_device(bounds(0), mesh)
    alternate_routed = ttnn.from_torch(torch.ones(1, 1, 160, 5120, dtype=torch.bfloat16), device=mesh)
    alternate_shared = output(160, 5120, 2)
    invalid_span = ttnn.to_device(bounds(5120), mesh, memory_config=ttnn.L1_MEMORY_CONFIG)

    def baseline():
        split = native(routed, shared, metadata=span, output=old, **kwargs)
        return _exchange(split, 3, 2)

    def candidate():
        result = native(routed, shared, owner_output=True, metadata=span, output=owner, **kwargs)
        assert result.buffer_address() == owner.buffer_address()
        return result

    def read(tensor):
        return gather_rows(tensor).contiguous().view(torch.int16)

    full = read(baseline())
    assert full.shape == (5120, 5120) and full.reshape(32, -1).count_nonzero(dim=1).min() > 0
    assert torch.equal(read(candidate()), full)
    with expect_error(RuntimeError, "owner span"):
        native(routed, shared, metadata=invalid_span, owner_output=True, output=owner, **kwargs)
    with expect_error(RuntimeError, "must not overlap"):
        native(routed, shared, owner_output=True, metadata=span, output=shared, **kwargs)
    word = ttnn.from_torch(
        torch.zeros(1, 1, 1, 1, dtype=torch.int32),
        dtype=ttnn.uint32,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    with expect_error(RuntimeError, "distinct buffers"):
        native(routed, shared, actual_start=word, actual_end=word, owner_output=True, output=owner, **kwargs)
    with recorded_call(mesh, baseline) as (ta, a), recorded_call(mesh, candidate) as (tb, b):
        for end in (0, 173, 5120):
            ttnn.copy_host_to_device_tensor(bounds(end), span)
            expected = read(baseline())
            assert torch.equal(read(candidate()), expected)
            kept = (end + 31) // 32 * 32
            assert torch.equal(expected[:kept], full[:kept])
            assert not expected[kept:].count_nonzero()
            # Dirty the capture destination, then move every cached program address.
            native(routed, shared, owner_output=True, metadata=empty if end else active, output=owner, **kwargs)
            native(alternate_routed, alternate_shared, owner_output=True, metadata=active, output=rebound, **kwargs)
            assert (read(rebound).view(torch.bfloat16) == 3).all()
            for trace in (ta, tb):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            assert torch.equal(read(a), expected) and torch.equal(read(b), expected)

        samples = {ta: [], tb: []}
        for trace in (ta, tb, tb, ta) * 2:
            start = perf_counter()
            for _ in range(16):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            samples[trace].append((perf_counter() - start) * 1e6 / 16)
        print(
            f"{'coding' if coding else 'golden'} layer 0 tail, wall us/replay (16 queued), legacy {samples[ta]} owner {samples[tb]}; "
            f"medians {median(samples[ta]):.2f} and {median(samples[tb]):.2f}",
            flush=True,
        )
    del experts  # Both recorded_call contexts have released their traces.
