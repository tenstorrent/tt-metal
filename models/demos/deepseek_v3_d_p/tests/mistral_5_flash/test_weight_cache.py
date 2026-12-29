# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""BFP4_B checkpoint loading, expert order and cache reuse across ranks and layers."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.moe_reference import checkpoint_ids
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import SampleExperts
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import build_moe
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.weight_cache import claim_routed_cache
from models.demos.deepseek_v3_d_p.tt.moe_block import routed_weights


def test_claim_from_both_ranks(tmp_path, cfg, expect_error):
    """Racing stage constructors can share a claim, but must reject a stale cache before loading."""
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.transformer import FlashDecoderStage

    (tmp_path / "weights").write_bytes(b"first")
    checkpoint = SimpleNamespace(path=tmp_path, weight_map={"one": "weights", "two": "weights"})
    folder = tmp_path / "cache"

    def claim(_):
        return claim_routed_cache(folder, checkpoint, "blackhole")

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(claim, range(2))) == [folder, folder]
    assert (folder / "identity.json").stat().st_mode & 0o777 == 0o644
    # A new index order with the same contents is allowed.
    checkpoint.weight_map = dict(reversed(checkpoint.weight_map.items()))
    assert claim(None) == folder
    weights = SimpleNamespace(ckpt=checkpoint, cfg=cfg)
    mesh = SimpleNamespace(arch=lambda: "different")
    with expect_error(ValueError, "identity mismatch"):
        FlashDecoderStage(mesh, weights, 0, users=4, forward_chunks=1, cache_path=folder)


def test_published_cache_is_read_only(tmp_path, monkeypatch, expect_error):
    """Even the publisher must never populate a missing marker or tensor during startup."""
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash import weight_cache
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_5_flash import FlashAdapter

    adapter = FlashAdapter()
    monkeypatch.delenv("PREFILL_TTNN_CACHE", raising=False)
    assert adapter.weight_cache_path((4, 4)) == weight_cache.SHARED_ROOT / "prefill/mistral_5_flash/4x4_sp0"
    monkeypatch.setattr(weight_cache, "SHARED_ROOT", tmp_path / "shared")
    checkpoint = SimpleNamespace(path=tmp_path, weight_map={})
    folder = weight_cache.SHARED_ROOT / "prefill/mistral_5_flash/4x4_sp0"
    with expect_error(FileNotFoundError, "identity.json"):
        with weight_cache.open_weight_cache(folder, checkpoint, "blackhole"):
            pytest.fail("Missing published identity was accepted")
    assert not folder.exists()

    def load(cache):
        return ttnn.as_tensor(torch.ones(1, 32), dtype=ttnn.bfloat16, cache_file_name=cache / "weight")

    monkeypatch.setenv("PREFILL_TTNN_CACHE", str(tmp_path / "override"))
    private = adapter.weight_cache_path((4, 4))
    assert private == tmp_path / "override/mistral_5_flash/4x4_sp0"
    with weight_cache.open_weight_cache(private, checkpoint, "blackhole") as cache:
        load(cache)
    folder.parent.mkdir(parents=True)
    private.rename(folder)
    with weight_cache.open_weight_cache(folder, checkpoint, "blackhole") as cache:
        assert torch.equal(ttnn.to_torch(load(cache)), torch.ones(1, 32))
        (tensor,) = cache.glob("*.tensorbin")
        tensor.unlink()
        with expect_error(FileNotFoundError, "Missing TTNN cache file"):
            load(cache)
        assert not tensor.exists()


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setattr(routed_weights, "dominant_input", lambda w: w[:, 0].contiguous())
    ids = torch.arange(FlashConfig.NUM_ROUTED_EXPERTS)
    return {
        "experts": SampleExperts(FlashConfig),
        "gate.weight": ids[:, None].bfloat16(),
        "router_biases": ids.float() * 0.125,
        "shared_experts.w1.weight": None,
        "shared_experts.w2.weight": None,
        "routed_expert_down_proj.weight": torch.ones(FlashConfig.ROUTED_EXPERT_HIDDEN_SIZE, 1),
        "routed_expert_norm.weight": None,
        "routed_expert_up_proj.weight": None,
    }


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

    reads = inputs["experts"].read
    cold = block()
    saved = cold._host_sources([0], nongated=True)
    assert len(saved) == len(cache) == 2
    assert all(p.parent == cold.host_source_cache for p in cache)
    assert cold.host_source_cache.name == "projected-v1" and cold.host_source_cache.parent.parent == tmp_path
    assert len(set(reads)) == len(reads) == 32

    warm = block()
    reads.clear()
    assert all(a is b for a, b in zip(saved, warm._host_sources([0], nongated=True), strict=True))
    assert not reads and "direction" not in vars(warm.host_sd["routed_expert_weights"][0].source)
    with monkeypatch.context() as shared:
        shared.setattr("models.demos.deepseek_v3_d_p.tt.mistral_5_flash.weight_cache.SHARED_ROOT", tmp_path)
        published = block()
    assert all(a is b for a, b in zip(saved, published._host_sources([0], nongated=True), strict=True))
    del cache[cold.host_source_cache / "layer_3.local_0_up_proj"]
    with expect_error(FileNotFoundError, "Missing cached up_proj"):
        published._host_sources([0], nongated=True)
    assert not reads
    recovered = warm._host_sources([0], nongated=True)
    assert all(torch.equal(a, b) for a, b in zip(saved, recovered, strict=True))
    assert len(set(reads)) == len(reads) == 16 and {name for _, name in reads} == {"w1"}

    def fail(data, **kwargs):
        raise RuntimeError("transfer failed")

    monkeypatch.setattr(ttnn, "from_torch", fail)
    warm.host_source_cache = None
    with expect_error(RuntimeError, "transfer failed"):
        warm._host_sources([0], nongated=True)


@pytest.mark.parametrize("layer", [5, 41])
def test_checkpoint_router_and_flat_sources_share_one_order(inputs, tmp_path, layer):
    mesh = SimpleNamespace(shape=(4, 4))
    original = torch.arange(FlashConfig.NUM_ROUTED_EXPERTS)
    w = inputs
    op = build_moe(mesh, layer, w, cache_path=tmp_path)
    assert op.options.combine_landing is None
    checkpoint = checkpoint_ids(op)
    assert torch.equal(checkpoint.sort().values, original)
    assert torch.equal(checkpoint_ids(build_moe(mesh, layer, w)), checkpoint)
    other = build_moe(mesh, layer, {**w, "gate.weight": w["gate.weight"].flip(0)}, cache_path=tmp_path)
    assert not torch.equal(checkpoint, checkpoint_ids(other))
    assert other.host_source_cache != op.host_source_cache
    gate = op.host_sd["gate_weights"]
    assert torch.equal(gate["weight"], w["gate.weight"][checkpoint])
    assert torch.equal(gate["e_score_correction_bias"], w["router_biases"][checkpoint])
    assert all(e.source.source is w["experts"] for e in op.host_sd["routed_expert_weights"])
