# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for GLM-5.4's balanced expert placement (the shard placement itself: test_kimi_k3_1_variant.py)."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockFfnOptions, TtMoEBlockFfn
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter

NUM_EXPERTS, NUM_CHIPS = GLM54Config.NUM_ROUTED_EXPERTS, 32


@pytest.fixture
def adapter():
    adapter = GLM54Adapter()
    adapter._release_path = "GLM-5.4-BF16"  # (the placement reads no checkpoint)
    return adapter


def test_balanced_placement_is_opt_in_for_the_release_on_8x4(monkeypatch, adapter):
    monkeypatch.delenv("TT_PREFILL_BALANCED_EXPERTS", raising=False)
    assert adapter.moe_block_expert_chips(3, 8, 4) is None
    monkeypatch.setenv("TT_PREFILL_BALANCED_EXPERTS", "1")
    assert adapter.moe_block_expert_chips(3, 4, 8) is None
    assert adapter.moe_block_expert_chips(3, 4, 4) is None
    assert adapter.moe_block_expert_chips(GLM54Config.NUM_LAYERS, 8, 4) is None  # (the MTP layer)
    for layer in range(3, GLM54Config.NUM_LAYERS):
        chips = adapter.moe_block_expert_chips(layer, 8, 4)
        assert [chips.count(c) for c in range(NUM_CHIPS)] == [NUM_EXPERTS // NUM_CHIPS] * NUM_CHIPS, f"layer {layer}"
    adapter._release_path = None  # (GLM-5.3's weights with synthetic gates)
    assert adapter.moe_block_expert_chips(3, 8, 4) is None


def test_moe_layer_takes_the_balanced_placement(monkeypatch, adapter):
    monkeypatch.setenv("TT_PREFILL_BALANCED_EXPERTS", "1")
    monkeypatch.setattr("models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn.model_adapter", lambda cfg: adapter)
    ffn = TtMoEBlockFfn(SimpleNamespace(shape=(8, 4)), GLM54Config, 3, options=MoEBlockFfnOptions(sp_axis=0))
    chips = torch.tensor(adapter.moe_block_expert_chips(3, 8, 4))
    assert ffn.placed
    assert torch.equal(chips[ffn.expert_order], torch.arange(NUM_CHIPS).repeat_interleave(NUM_EXPERTS // NUM_CHIPS))
