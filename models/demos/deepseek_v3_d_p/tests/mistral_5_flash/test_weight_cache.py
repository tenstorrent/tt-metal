# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""BFP4_B checkpoint loading, expert order and cache reuse across ranks and layers."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.moe_reference import checkpoint_ids
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import build_moe
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.weight_cache import claim_routed_cache
from models.demos.deepseek_v3_d_p.tt.moe_block import routed_weights
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_5_flash import FlashAdapter


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "weights").write_bytes(b"first")
    return SimpleNamespace(path=tmp_path, weight_map={"one": "weights", "two": "weights"})


def test_optional_cache(tmp_path, monkeypatch):
    adapter = FlashAdapter()
    monkeypatch.delenv("PREFILL_TTNN_CACHE", raising=False)
    assert adapter.weight_cache_path((4, 4)) is None
    monkeypatch.setenv("PREFILL_TTNN_CACHE", str(tmp_path))
    assert adapter.weight_cache_path((4, 4)) == tmp_path / "mistral_5_flash" / "4x4_sp0"


def test_claim_from_both_ranks(tmp_path, checkpoint, expect_error):
    folder = tmp_path / "cache"

    def claim(_):
        return claim_routed_cache(folder, checkpoint, "blackhole")

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(claim, range(2))) == [folder, folder]
    # A new index order with the same contents is allowed.
    checkpoint.weight_map = dict(reversed(checkpoint.weight_map.items()))
    assert claim(None) == folder
    with expect_error(ValueError, "identity mismatch"):
        claim_routed_cache(folder, checkpoint, "other")
    del checkpoint.weight_map["two"]
    with expect_error(ValueError, "identity mismatch"):
        claim(None)
    checkpoint.weight_map["two"] = "weights"
    (checkpoint.path / "weights").write_bytes(b"replaced")
    with expect_error(ValueError, "identity mismatch"):
        claim(None)


def test_mismatched_cache_fails_before_any_layer_load(tmp_path, checkpoint, expect_error, cfg):
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.transformer import FlashDecoderStage

    folder = claim_routed_cache(tmp_path / "cache", checkpoint, "blackhole")
    weights = SimpleNamespace(ckpt=checkpoint, cfg=cfg)
    mesh = SimpleNamespace(arch=lambda: "different")
    with expect_error(ValueError, "identity mismatch"):
        FlashDecoderStage(mesh, weights, 0, users=4, forward_chunks=1, cache_path=folder)


def test_reject_unclaimed_and_broken_sources(tmp_path, checkpoint, expect_error):
    folder = tmp_path / "cache"
    (folder / "expert_order").mkdir(parents=True)
    (folder / "expert_order" / "source.tensorbin").touch()
    with expect_error(ValueError, "without a checkpoint identity"):
        claim_routed_cache(folder, checkpoint, "blackhole")
    (folder / "identity.json").write_text("{}")
    with expect_error(ValueError, "identity mismatch"):
        claim_routed_cache(folder, checkpoint, "blackhole")


class _Source:
    n = 512

    def __init__(self):
        self.read = []

    def weight(self, expert, name):
        self.read.append((expert, name))
        # Retain each projection's full K axis and two complete 16-output groups.
        width = {"w1": 1536, "w2": 7168}[name]
        return torch.randn(32, width, generator=torch.Generator().manual_seed(expert), dtype=torch.bfloat16)


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setattr(routed_weights, "dominant_input", lambda w: w[:, 0].contiguous())
    return {
        "experts": _Source(),
        "gate.weight": torch.zeros(512, 1),
        "router_biases": torch.zeros(512),
        "shared_experts.w1.weight": None,
        "shared_experts.w2.weight": None,
        "routed_expert_down_proj.weight": torch.ones(1536, 1),
        "routed_expert_norm.weight": None,
        "routed_expert_up_proj.weight": None,
    }


@pytest.mark.parametrize("layer", [5, 41])
def test_both_stages_use_shared_combine_planner(inputs, layer):
    moe = build_moe(SimpleNamespace(shape=(4, 4)), layer, inputs)
    assert moe.options.combine_landing is None
    assert moe.options.align_head_to_chunks


def test_checkpoint_projection_is_order_independent(inputs):
    source = routed_weights.CheckpointExperts(inputs["experts"], inputs["routed_expert_down_proj.weight"])
    for expert in (511, 0):
        for name in ("w2", "w1"):
            data = source.weight(expert, name)
            assert torch.equal(data, _bfp4_round_trip(data))
            assert inputs["experts"].read.count((expert, name)) == 1


def test_versioned_tensorbins_survive_a_missing_matrix(inputs, tmp_path, monkeypatch, expect_error):
    mesh = SimpleNamespace(shape=(4, 4))
    cache = {}

    def read(_, *, preprocess, cache_file_name, **options):
        assert options["dtype"] == ttnn.bfloat4_b and options["layout"] == ttnn.TILE_LAYOUT
        if cache_file_name not in cache:
            cache[cache_file_name] = preprocess(None)
        return cache[cache_file_name]

    monkeypatch.setattr(ttnn, "as_tensor", read)
    monkeypatch.setattr(ttnn, "ShardTensorToMesh", lambda mesh, dim: None)

    def block():
        return build_moe(mesh, 3, inputs, cache_path=tmp_path)

    kwargs = {"nongated": True}
    cold = block()
    saved = cold._host_sources([0], **kwargs)
    assert len(saved) == len(cache) == 2
    assert all(p.parent.name == "projected-v1" and p.parent.parent.parent == tmp_path for p in cache)
    assert len(set(inputs["experts"].read)) == len(inputs["experts"].read) == 32

    warm = block()
    inputs["experts"].read.clear()
    assert all(a is b for a, b in zip(saved, warm._host_sources([0], **kwargs), strict=True))
    assert not inputs["experts"].read and "direction" not in vars(warm.host_sd["routed_expert_weights"][0].source)
    missing = "up_proj"
    del cache[next(p for p in cache if p.name.endswith(missing))]
    recovered = warm._host_sources([0], **kwargs)
    assert all(torch.equal(a, b) for a, b in zip(saved, recovered, strict=True))
    assert len(inputs["experts"].read) == 16
    assert {name for _, name in inputs["experts"].read} == {"w1"}

    def fail(data, **kwargs):
        raise RuntimeError("transfer failed")

    monkeypatch.setattr(ttnn, "from_torch", fail)
    warm.host_source_cache = None
    with expect_error(RuntimeError, "transfer failed"):
        warm._host_sources([0], **kwargs)


def test_routed_reference_cache(tmp_path, inputs, monkeypatch):
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash import moe_reference

    calls = []

    def experts(w, x, routes):
        calls.append(1)
        return x + routes

    ref = SimpleNamespace(
        dtype=torch.float32, w={3: inputs, 4: inputs}, component=lambda *_: lambda ctx, x: x, _experts=experts
    )
    identity = tmp_path / "identity.json"
    identity.write_text("checkpoint-a")

    def check(layer=3, value=2.0, route=1.0):
        x, routes = torch.tensor([value]), torch.tensor([route])
        result = moe_reference.stored_routed(ref, layer, x, routes, cache=tmp_path)
        torch.testing.assert_close(result, x + routes)

    check()
    check()
    assert len(calls) == 1
    check(layer=4)
    check(value=3.0)
    check(route=2.0)
    identity.write_text("checkpoint-b")
    check()
    monkeypatch.setattr(moe_reference, "ROUTED_CONVERSION", "changed")
    check()
    assert len(calls) == 6


@pytest.fixture
def router_weights(inputs):
    ids = torch.arange(512)
    return {**inputs, "gate.weight": ids[:, None].bfloat16(), "router_biases": ids.float() * 0.125}


def test_program_cache_separates_models_but_shares_layers(monkeypatch, router_weights):
    from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as ffn

    mesh = SimpleNamespace(shape=(4, 4))
    weights = router_weights
    released = []

    def fake_block(mesh, resources, **options):
        spec = SimpleNamespace(memory_config=SimpleNamespace(shard_spec=SimpleNamespace(shape=(1,))))
        return SimpleNamespace(arena_spec=spec, expert_kw=options, accumulators=16)

    monkeypatch.setattr(ffn, "MoEBlock", fake_block)
    monkeypatch.setattr(
        ffn.moe_block_utils,
        "MoEBlockResources",
        lambda *args: SimpleNamespace(release=lambda: released.append(True)),
    )
    monkeypatch.setattr(ffn.moe_block_utils, "plan_moe_head", lambda *args: SimpleNamespace(ok=False))

    first, other = (build_moe(mesh, i, weights) for i in (0, 2))
    second = build_moe(mesh, 1, {**weights, "gate.weight": weights["gate.weight"].flip(0)})
    assert not torch.equal(checkpoint_ids(first), checkpoint_ids(second))
    assert torch.equal(*(checkpoint_ids(op)[op.host_sd["router_to_expert"]] for op in (first, second)))
    # A different adapter can share mesh and options but need another layout.
    other.model_config = type("OtherConfig", (first.model_config,), {})
    try:
        for width in (1, 4):
            args = (width * 2560, width)
            block = first._block(*args)
            assert second._block(*args) is block
            assert other._block(*args) is not block
            assert block.expert_kw["layout"].split_down_k
    finally:
        ffn.release_blocks(mesh)
    assert len(released) == 4


def test_checkpoint_router_and_flat_sources_share_the_blaze_chip_order(router_weights):
    mesh = SimpleNamespace(shape=(4, 4))
    original = torch.arange(512)
    w = router_weights
    op = build_moe(mesh, 5, w)
    # Checkpoint groups run down SP before moving to the next TP column.
    checkpoint = original.view(4, 4, 32).transpose(0, 1).flatten()
    assert op.options.align_head_to_chunks
    assert not type(op.options)().align_head_to_chunks
    assert op.dims.router.remap_experts
    assert torch.equal(checkpoint_ids(op).sort().values, original)
    assert not torch.equal(checkpoint_ids(op), checkpoint)
    slots = op.host_sd["router_to_expert"]
    assert torch.equal(checkpoint_ids(op)[slots], checkpoint)
    gate = op.host_sd["gate_weights"]
    assert torch.equal(gate["weight"], w["gate.weight"][checkpoint])
    assert torch.equal(gate["e_score_correction_bias"], w["router_biases"][checkpoint])
    assert all(e.source.source is w["experts"] for e in op.host_sd["routed_expert_weights"])
