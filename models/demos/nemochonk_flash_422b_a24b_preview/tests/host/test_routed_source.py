# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the serving conversion on bounded source batches with cold, partial and warm tensorbins."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip
from models.demos.nemochonk_flash_422b_a24b_preview.tt import routed_weights
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE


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
    monkeypatch.setattr(routed_weights, "dominant_input", lambda w: w[:, 0].contiguous())
    return _layer()


@pytest.mark.parametrize("layer", [5, 41])
def test_both_stages_use_shared_combine_planner(inputs, layer):
    moe = FlashMoE(SimpleNamespace(shape=(4, 4)), layer, inputs)
    assert moe.options.combine_landing is None
    assert moe.options.align_head_to_chunks


def test_checkpoint_projection_is_order_independent(inputs):
    source = routed_weights.CheckpointExperts(inputs)
    for expert in (511, 0):
        for name in ("w2", "w1"):
            data = source.weight(expert, name)
            assert torch.equal(data, _bfp4_round_trip(data))
            assert source.weight(expert, name) is data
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
        return FlashMoE(mesh, 3, inputs, cache_path=tmp_path)

    kwargs = {"nongated": True}
    cold = block()
    saved = cold._host_sources([0], **kwargs)
    assert len(saved) == len(cache) == 2
    assert all(p.parent.name == "projected-v1" and p.parent.parent.parent == tmp_path for p in cache)
    assert len(set(inputs["experts"].read)) == len(inputs["experts"].read) == 32
    assert not cold.source.pairs

    warm = block()
    inputs["experts"].read.clear()
    assert all(a is b for a, b in zip(saved, warm._host_sources([0], **kwargs), strict=True))
    assert not inputs["experts"].read and "direction" not in vars(warm.source)
    missing = "up_proj"
    del cache[next(p for p in cache if p.name.endswith(missing))]
    recovered = warm._host_sources([0], **kwargs)
    assert all(torch.equal(a, b) for a, b in zip(saved, recovered, strict=True))
    assert len(inputs["experts"].read) == 16
    assert {name for _, name in inputs["experts"].read} == {"w1"}

    def fail(data, **kwargs):
        raise RuntimeError("transfer failed")

    monkeypatch.setattr(ttnn, "from_torch", fail)
    warm.cache = None
    with expect_error(RuntimeError, "transfer failed"):
        warm._host_sources([0], **kwargs)
    assert not warm.source.pairs


def test_routed_reference_cache(tmp_path, inputs, monkeypatch):
    from models.demos.nemochonk_flash_422b_a24b_preview.tests import moe_reference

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
