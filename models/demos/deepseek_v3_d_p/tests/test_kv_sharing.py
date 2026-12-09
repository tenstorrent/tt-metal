# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the KV-sharing helpers (tt/mla/kv_sharing.py): which layers own KV and which layer shares it, for
Mistral Large 4's schedule (layers 39, 43, ..., 71 attend to layer 35) and for models without a schedule, and the
refusal of a second source. Which stage boundaries the record crosses is test_mistral_large_4_layout.py's.
"""

import types

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla import kv_sharing

ML4 = mistral_large_4_hf_config()
CONSUMERS = [39, 43, 47, 51, 55, 59, 63, 67, 71]
SOURCE = 35


def test_ml4_owners_and_sources():
    assert [layer for layer in range(72) if not kv_sharing.owns_kv(ML4, layer)] == CONSUMERS
    assert all(kv_sharing.kv_source(ML4, layer) == SOURCE for layer in CONSUMERS)
    assert kv_sharing.kv_source(ML4, SOURCE) == SOURCE and kv_sharing.owns_kv(ML4, SOURCE)
    assert kv_sharing.kv_shared_source(ML4) == SOURCE


def test_models_without_a_schedule_share_nothing():
    for config in (glm_5_3_hf_config(), types.SimpleNamespace()):
        assert kv_sharing.kv_shared_source(config) is None
        for layer in (0, 27, 36, 63):
            assert kv_sharing.owns_kv(config, layer) and kv_sharing.kv_source(config, layer) == layer
            assert not kv_sharing.kv_record_crosses(config, layer)


def test_a_second_source_is_refused(expect_error):
    # Layers 2 and 3 attend to layers 0 and 1: the model tracks one live record, so two sources cannot run.
    config = types.SimpleNamespace(kv_source_layers=[0, 1, 0, 1], num_hidden_layers=4)
    with expect_error(ValueError, r"layers \[0, 1\] are each attended to; prefill relays one KV source"):
        kv_sharing.check_kv_schedule(config)
