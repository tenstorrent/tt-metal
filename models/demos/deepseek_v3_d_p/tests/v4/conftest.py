# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.fixture
def text_config():
    return {
        "model_type": "deepseek_v41_text",
        "num_hidden_layers": 40,
        "num_nextn_predict_layers": 3,
        "candidate_source_layer_id": 20,
        "compress_ratios": [0] * 2 + [2] * 18 + [1] * 20 + [0] * 3,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "engram_layer_ids": [1, 14],
    }
