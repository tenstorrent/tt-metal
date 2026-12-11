# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the KV-sharing helpers (tt/mla/kv_sharing.py): which layers own KV and which layer shares it, for
a hand-made schedule and for models without one; and the model's refusal of a packed forward under KV sharing. Mistral
Large 4's schedule itself (layers 39, 43, ..., 71 attend to layer 35) is test_mistral_large_4_config.py's, as are the
schedule refusals (check_binding); that no stage cut of the model's one layout separates a source from its consumers is
test_mistral_large_4_layout.py's.
"""

import types

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla import kv_sharing
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer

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
        for layer in (0, 27, 36, 63):
            assert kv_sharing.owns_kv(config, layer) and kv_sharing.kv_source(config, layer) == layer
            assert not kv_sharing.kv_record_crosses(config, layer)


def test_a_kv_sharing_model_runs_one_chunk_a_forward(expect_error):
    """No packed forward carries KV records: a stage of a KV-sharing model is refused at more than one chunk a forward
    before it touches a device (the runner refuses it too, packed_forward_refusals)."""
    with expect_error(ValueError, "forward_chunks=2: a model with KV sharing"):
        TtPrefillTransformer(None, ML4, None, {}, num_layers=36, seq_len=2560, forward_chunks=2)
