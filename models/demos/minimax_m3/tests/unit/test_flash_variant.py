# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from models.demos.minimax_m3.utils.model_variant import VARIANT_ENV, load_config, select_variant


@pytest.mark.parametrize("requested", [None, "MiniMax-M3.1"], ids=["auto", "explicit"])
def test_select_m31_flash_checkpoint(monkeypatch, tmp_path, requested):
    # Flash uses the M3 architecture name and omits the internal M3.1 sparse switches.
    text_config = load_config("MiniMax-M3.1", architectures=["MiniMaxM3SparseForCausalLM"])
    for key in (
        "sparse_enable_kv_share",
        "sparse_enable_vo_rope",
        "sparse_enable_estimate_lse",
        "sparse_kvshare_value_drop_rope_dim",
    ):
        del text_config["sparse_attention_config"][key]
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text_config}))
    monkeypatch.setenv("HF_MODEL", str(tmp_path))
    if requested is None:
        monkeypatch.delenv(VARIANT_ENV, raising=False)
    else:
        monkeypatch.setenv(VARIANT_ENV, requested)

    variant = select_variant()
    assert variant.name == "MiniMax-M3.1"
    assert variant.precise_prefill
