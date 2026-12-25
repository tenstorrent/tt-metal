# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the serving conversion on bounded source batches with cold, partial and warm tensorbins."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn
from models.demos.nemochonk_flash_422b_a24b_preview.scripts import routed_rounding
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_conversion import checkpoint_experts
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE, _order_folder
from models.demos.nemochonk_flash_422b_a24b_preview.tt.routed_source import RoutedSource, serving_conversion


class _Source:
    n = 512

    def __init__(self):
        self.read = []

    def weight(self, expert, name):
        self.read.append((expert, name))
        # Retain each projection's full K axis and two complete 16-output groups.
        width = {"w1": 1536, "w2": 7168}[name]
        return torch.randn(32, width, generator=torch.Generator().manual_seed(expert), dtype=torch.bfloat16)


def _layer():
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


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setattr(routed_rounding, "dominant_input", lambda w: w[:, 0].contiguous())
    return _layer()


def test_uniform_source_selection(expect_error):
    field = "PREFILL_FLASH_ROUTED_CONVERSION"
    assert serving_conversion({}) == "projected"
    assert serving_conversion({"M5_MOE_CONVERSION": "plain"}) == "projected"
    assert serving_conversion({field: "plain"}) is None
    name = "projected"
    assert serving_conversion({field: name}) == name
    for key in (
        "M5_MOE_CONVERSION",
        "M5_MOE_CALIBRATION",
        "M5_MOE_UP_RESIDUAL",
        "M5_STORED_REPLAY",
        "M5_HELD_OUT_STORED_REPLAY",
    ):
        assert serving_conversion({key: "other"}) is None
        with expect_error(ValueError, "mixed"):
            serving_conversion({field: name, key: "other"})
    for name in ("half-w1", "full-both", "full-both-v1", "", "../plain", "fitted"):
        with expect_error(ValueError, "Flash serving"):
            serving_conversion({field: name})


@pytest.mark.parametrize("mode", ["projected", "half-w1", "full-both"])
def test_serving_and_verified_matrices_match_in_either_order(inputs, mode):
    source = RoutedSource(inputs, mode)
    expected, correction = checkpoint_experts(inputs, mode)
    for e in (511, 0):
        for projection in ("w2", "w1"):
            data = expected.weight(e, projection)
            if mode == "projected":
                assert source.delta is source.down_delta is correction is None
                assert source.per_chip == source.k_blocks == source.down_k_blocks == 0
            elif projection == "w1":
                actual = source.delta[e]
                assert torch.equal(actual, correction.delta[e]) and torch.equal(actual, _bfp4_round_trip(actual))
            elif mode == "full-both":
                actual = source.down_delta[e]
                assert torch.equal(actual, correction.down_delta[e]) and torch.equal(actual, _bfp4_round_trip(actual))
            assert torch.equal(source.weight(e, projection), data)
            assert torch.equal(data, _bfp4_round_trip(data))
            assert inputs["experts"].read.count((e, projection)) == 2
        source.release_batch()
        weights, terms = source.converted
        assert not weights.pairs and not getattr(terms, "delta", {}) and not getattr(terms, "down_delta", {})


@pytest.mark.parametrize("mode", ["projected", "half-w1", "full-both"])
def test_versioned_tensorbins_survive_a_missing_matrix(inputs, mode, tmp_path, monkeypatch, expect_error):
    mesh = SimpleNamespace(shape=(4, 4))
    plain = FlashMoE(mesh, 3, inputs)
    cache = {}

    def read(_, *, preprocess, cache_file_name, **options):
        assert options["dtype"] == ttnn.bfloat4_b and options["layout"] == ttnn.TILE_LAYOUT
        if cache_file_name not in cache:
            cache[cache_file_name] = preprocess(None)
        return cache[cache_file_name]

    monkeypatch.setattr(ttnn, "as_tensor", read)
    monkeypatch.setattr(ttnn, "ShardTensorToMesh", lambda mesh, dim: None)

    def block():
        moe = FlashMoE(mesh, 3, inputs, routed_conversion=mode, cache_path=tmp_path)
        moe.dims = SimpleNamespace(num_experts=512, routed_width=32, routed_expert_hidden_dim=32)
        assert torch.equal(moe.checkpoint_ids, plain.checkpoint_ids)
        if mode == "projected":
            assert moe._router_to_expert is plain._router_to_expert is None
            assert moe.options == plain.options
        else:
            assert moe._router_to_expert == list(range(512))
        return moe

    down = 7168 if mode == "full-both" else 0
    kwargs = {"nongated": True, "down_rows": down}
    cold = block()
    folder = _order_folder(tmp_path, plain.checkpoint_ids)
    if mode != "projected":
        with expect_error(ValueError, "uncached"):
            TtMoEBlockFfn._host_sources(cold, [0], cache_path=folder, **kwargs)
    with expect_error(ValueError, "versioned"):
        TtMoEBlockFfn._host_sources(cold, [0], cache_path=folder, residual_cache_key="../stale", **kwargs)
    with expect_error(ValueError, "disagree"):
        cold._host_sources([0], nongated=True, down_rows=32)
    saved = cold._host_sources([0], **kwargs)
    assert len(saved) == len(cache) == 2 + int(mode != "projected") + int(bool(down))
    assert all(p.parent == folder / (mode + "-v1") for p in cache)
    assert len(set(inputs["experts"].read)) == len(inputs["experts"].read) == 32
    assert not cold._stream.converted[0].pairs

    warm = block()
    inputs["experts"].read.clear()
    assert all(a is b for a, b in zip(saved, warm._host_sources([0], **kwargs), strict=True))
    assert not inputs["experts"].read and "converted" not in vars(warm._stream)

    missing = "up_proj" if mode == "projected" else ("down_residual" if down else "up_residual")
    del cache[next(p for p in cache if p.name.endswith(missing))]
    recovered = warm._host_sources([0], **kwargs)
    assert all(torch.equal(a, b) for a, b in zip(saved, recovered, strict=True))
    assert len(inputs["experts"].read) == 16
    assert {name for _, name in inputs["experts"].read} == {"w2" if down else "w1"}

    def fail(data, **kwargs):
        raise RuntimeError("transfer failed")

    monkeypatch.setattr(ttnn, "from_torch", fail)
    warm.cache = None
    with expect_error(RuntimeError, "transfer failed"):
        warm._host_sources([0], **kwargs)
    assert not warm._stream.converted[0].pairs and not getattr(warm._stream.converted[1], "delta", {})


def test_projected_remap_never_reads_plain_tensorbins(inputs, tmp_path, monkeypatch):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import moe

    mesh = SimpleNamespace(shape=(4, 4))
    inputs["gate.weight"] = torch.randn(512, 32, generator=torch.Generator().manual_seed(13))
    op = FlashMoE(mesh, 3, inputs, cache_path=tmp_path, routed_conversion="projected", balance_experts=True)
    assert not torch.equal(op.checkpoint_ids, op._router_ids)
    assert torch.equal(op.checkpoint_ids[op._router_to_expert], op._router_ids)
    assert torch.equal(op._router_ids[op._cached_slots.flatten()], op.checkpoint_ids)
    original = _order_folder(tmp_path, op._router_ids)
    reordered = _order_folder(tmp_path, op.checkpoint_ids)
    requests = []

    def gather(folder, layer, slots, experts, shape, width, hidden):
        assert folder == original / "projected-v1"
        assert slots is op._cached_slots and shape == (4, 4) and layer == 3
        assert experts == (3, 1)
        requests.append(folder)
        return None if len(requests) == 1 else [SimpleNamespace(to=lambda target, memory: target)]

    def build(self, experts, *, nongated, cache_path, down_rows):
        assert cache_path == reordered / "projected-v1"
        assert self is op and nongated and not down_rows and experts == (3, 1)
        return ["converted"]

    monkeypatch.setattr(moe, "_cached_batch", gather)
    monkeypatch.setattr(TtMoEBlockFfn, "_host_sources", build)
    assert op._host_sources(iter([3, 1]), nongated=True) == ["converted"]
    assert op._host_sources(iter([3, 1]), nongated=True) == [mesh]
    assert len(requests) == 2 and not inputs["experts"].read


def test_projected_f4_reuses_a_balanced_f1_cache(inputs, tmp_path, monkeypatch):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import moe

    mesh = SimpleNamespace(shape=(4, 4))
    inputs["gate.weight"] = torch.randn(512, 32, generator=torch.Generator().manual_seed(17))
    f1 = FlashMoE(mesh, 3, inputs, cache_path=tmp_path, routed_conversion="projected", balance_experts=True)
    f4 = FlashMoE(mesh, 3, inputs, cache_path=tmp_path, routed_conversion="projected")
    assert not torch.equal(f1.checkpoint_ids, f4.checkpoint_ids)
    cached = f1._source_folder(f1.checkpoint_ids)
    direct = f4._source_folder(f4.checkpoint_ids)
    reads = []

    def gather(folder, layer, slots, experts, shape, width, hidden):
        assert folder == cached and cached.name == "projected-v1"
        assert torch.equal(f1.checkpoint_ids[slots.flatten()], f4.checkpoint_ids)
        reads.append(experts)
        return [SimpleNamespace(to=lambda target, memory: target)]

    def build(self, experts, *, nongated, cache_path, down_rows):
        assert self is f4 and cache_path == direct and experts == (3, 1)
        return ["direct"]

    monkeypatch.setattr(moe, "_cached_batch", gather)
    monkeypatch.setattr(TtMoEBlockFfn, "_host_sources", build)
    assert f4._host_sources(iter([3, 1]), nongated=True) == [mesh]
    direct.mkdir(parents=True)
    for local in (3, 1):
        for projection in ("up_proj", "down_proj"):
            moe._shard_file(direct, 3, local, projection).touch()
    assert f4._host_sources(iter([3, 1]), nongated=True) == ["direct"]
    assert reads == [(3, 1)] and not inputs["experts"].read


def test_reject_incompatible_routing(inputs, expect_error):
    for override in (dict(routed_bf8=True), dict(up_residuals=object()), dict(balance_experts=True)):
        with expect_error(ValueError, "4x4 BFP4_B"):
            FlashMoE(SimpleNamespace(shape=(4, 4)), 5, inputs, routed_conversion="full-both", **override)
