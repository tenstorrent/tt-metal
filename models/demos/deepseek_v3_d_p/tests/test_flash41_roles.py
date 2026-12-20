# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host tests for the DeepSeek V4.1 Flash prefill graph."""

import json
import os
from pathlib import Path

import pytest

from models.demos.deepseek_v3_d_p.tt.deepseek_v41.roles import PrefillRole, prefill_roles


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


def _check_flash(roles: tuple[PrefillRole, ...]) -> None:
    # Frozen 554541d6bae, ds41_ref.Config and serving_contract.md KV cache table,
    # restricted to tt/model.py's prefill load (the last layer is a KV head).
    assert [r.layer_id for r in roles] == list(range(21))
    assert [r.layer_id for r in roles if r.engram] == [1, 14]
    assert [r.layer_id for r in roles if r.writes_compressed_kv] == [2, 8, 14, 20]
    assert [r.layer_id for r in roles if r.runs_indexer] == [2, 8, 14]
    assert [r.layer_id for r in roles if r.kv_only] == [20]
    owners = [None, None, 2, 2, 2, 2, 2, 2, 8, 8, 8, 8, 8, 8, 14, 14, 14, 14, 14, 14]
    assert [r.kv_source for r in roles[:-1]] == owners
    assert [r.topk_source for r in roles[:-1]] == owners
    assert [r.compress_ratio for r in roles[:-1]] == [0, 0] + [2] * 18
    assert roles[20] == PrefillRole(20, 1, 20, None, False, True)


def test_flash_schedule(text_config):
    _check_flash(prefill_roles(text_config))


def test_checkpoint_schedule():
    root = os.getenv("DSV41_HF")
    if not root:
        pytest.skip("set DSV41_HF to the V4.1 Flash checkpoint directory")
    config = json.loads((Path(root) / "config.json").read_text())
    _check_flash(prefill_roles(config["text_config"]))


def test_source_boundary_follows_config(text_config):
    text_config["kv_source_layer_ids"][1] = 9
    text_config["index_source_layer_ids"][1] = 9
    text_config["engram_layer_ids"] = [8]
    roles = prefill_roles(text_config)
    assert roles[8] == PrefillRole(8, 2, 2, 2, True, False)
    assert roles[9] == PrefillRole(9, 2, 9, 9, False, False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_type", "deepseek_v4"),
        ("num_hidden_layers", 20),
        ("num_nextn_predict_layers", 0),
        ("candidate_source_layer_id", 19),
        ("candidate_source_layer_id", 20.0),
        ("compress_ratios", [0, 0, 2]),
        ("compress_ratios", [0, 0] + [2] * 19 + [1] * 19 + [0] * 3),
        ("kv_source_layer_ids", []),
        ("kv_source_layer_ids", [3, 8, 14, 20]),
        ("kv_source_layer_ids", [2, 8, 14]),
        ("kv_source_layer_ids", [2, 14, 8, 20]),
        ("index_source_layer_ids", [2, 8, 20]),
        ("index_source_layer_ids", [2, 8, 14, 20, 40]),
        ("engram_layer_ids", [-1]),
        ("engram_layer_ids", [1, 1]),
        ("engram_layer_ids", [True]),
        ("engram_layer_ids", [20]),
        ("engram_layer_ids", None),
    ],
)
def test_invalid_schedule(text_config, field, value, expect_error):
    text_config[field] = value
    with expect_error(ValueError, field):
        prefill_roles(text_config)


def test_missing_schedule(text_config, expect_error):
    del text_config["index_source_layer_ids"]
    with expect_error(ValueError, "index_source_layer_ids"):
        prefill_roles(text_config)
