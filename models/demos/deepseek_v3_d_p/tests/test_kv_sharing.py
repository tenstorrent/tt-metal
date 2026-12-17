# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the KV-sharing helpers (utils/kv_sharing.py): which layers own KV and which layer shares it, for
a hand-made schedule and for models without one. Reject invalid schedules, stage cuts and MLA configurations. Mistral
Large 4's schedule itself (layers 39, 43, ..., 71 attend to layer 35) is test_mistral_large_4_config.py's; that the
model's one layout keeps the source with its consumers is test_mistral_large_4_layout.py's.
"""

import types

import pytest

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.demos.deepseek_v3_d_p.utils import kv_sharing

ML4 = mistral_large_4_hf_config()


def test_owners_and_sources_follow_the_schedule():
    # Layers 3 and 5 attend to layer 1's KV; every other layer owns its own.
    config = types.SimpleNamespace(kv_source_layers=[0, 1, 2, 1, 4, 1])
    assert [layer for layer in range(6) if not kv_sharing.owns_kv(config, layer)] == [3, 5]
    assert [kv_sharing.kv_source(config, layer) for layer in range(6)] == [0, 1, 2, 1, 4, 1]
    assert kv_sharing.kv_shared_source(config) == 1


def test_models_without_a_schedule_share_nothing():
    for config in (glm_5_3_hf_config(), types.SimpleNamespace()):
        assert kv_sharing.kv_shared_source(config) is None
        for layer in range(72):
            assert kv_sharing.owns_kv(config, layer) and kv_sharing.kv_source(config, layer) == layer


def test_a_kv_sharing_model_runs_one_chunk_a_forward(expect_error):
    """No packed forward carries KV records: a stage of a KV-sharing model is refused at more than one chunk a forward
    before it touches a device."""
    with expect_error(ValueError, "forward_chunks=2: a model with KV sharing"):
        TtPrefillTransformer(None, ML4, None, {}, num_layers=36, seq_len=2560, forward_chunks=2)


@pytest.mark.parametrize(
    "sources, reason",
    [
        pytest.param([0, 1, 0], "one entry per layer", id="short"),
        pytest.param([0, 1, -1, 3], "itself or an earlier layer", id="negative"),
        pytest.param([0, 2, 2, 3], "itself or an earlier layer", id="future"),
        pytest.param([0, 1, 0.5, 3], "itself or an earlier layer", id="noninteger"),
        pytest.param([0, 1, 0, 1], "one source layer", id="two-sources"),
        pytest.param([0, 0, 1, 3], "one source layer", id="consumer-as-source"),
    ],
)
def test_invalid_schedule_is_rejected_before_building_layers(sources, reason, expect_error):
    config = types.SimpleNamespace(num_hidden_layers=4, kv_source_layers=sources)
    with expect_error(ValueError, reason):
        TtPrefillTransformer(None, config, None, {}, num_layers=4, seq_len=2560)


def test_stage_cannot_read_a_kv_record_from_a_previous_stage(expect_error):
    with expect_error(ValueError, "require KV source 35 on the same stage"):
        TtPrefillTransformer(None, ML4, None, {}, first_layer_idx=36, num_layers=36, seq_len=2560)


@pytest.mark.parametrize("layer", [pytest.param(35, id="source"), pytest.param(39, id="consumer")])
def test_kv_sharing_requires_sparse_direct_q(layer, expect_error):
    # Use a RoPE schedule for q-LoRA so the per-layer NoPE check cannot mask the fused stem's lifetime error.
    config = mistral_large_4_hf_config()
    config.no_rope_layers = None
    with expect_error(ValueError, "KV sharing requires sparse attention with direct Q"):
        ttMLA.check_supported(config, layer, has_indexer=False, tp_factor=4)
    config.q_lora_rank = 2048
    with expect_error(ValueError, "KV sharing requires sparse attention with direct Q"):
        ttMLA.check_supported(config, layer, has_indexer=True, tp_factor=4)
