# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests of the Hy4 (hy_v4_vl) config reader (reference/hy4_vl_config.py, #68937) and of the guards that keep
the Hy4-preview readers from reading Hy4's text_config. No device, no transformers. The dicts are built from the
constants; the tests against the real config.json files skip when those files are absent.
"""

import copy
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from models.demos.deepseek_v3_d_p.reference.hy4.config import Hy4RefConfig, tiny_random_config
from models.demos.deepseek_v3_d_p.reference.hy4.golden import GoldenTraceWriter
from models.demos.deepseek_v3_d_p.reference.hy4_config import Hy4Config, validate_hy4_config_dict
from models.demos.deepseek_v3_d_p.reference.hy4_vl_config import (
    Hy4VLTextConfig,
    load_hy4_vl_config,
    read_hy4_vl_config,
    validate_hy4_vl_config_dict,
)

# Small files of tencent/Hy4 and of tencent/Hy4-preview (config.json only); override with these variables.
HY4_CONFIG = Path(os.environ.get("HY4_CONFIG_JSON", "/mnt/tt-data/dwadhwani/hy4/hf/Hy4/config.json"))
HY4_FP8_CONFIG = Path(os.environ.get("HY4_FP8_CONFIG_JSON", "/mnt/tt-data/dwadhwani/hy4/hf/Hy4-FP8/config.json"))
PREVIEW_CONFIG = Path(os.environ.get("HY4_PREVIEW_CONFIG_JSON", "/mnt/tt-data/Hy4-Preview/config.json"))
FULL_LAYERS = [0, 1] + list(range(5, 78, 4))


def _preview_text() -> dict:
    """A Hy4-preview config.json equivalent, built from the constants."""
    c = Hy4Config
    return {
        "architectures": ["HYV4ForCausalLM"],
        "model_type": "hy_v4",
        "hidden_size": c.EMB_SIZE,
        "num_hidden_layers": c.NUM_LAYERS,
        "intermediate_size": c.INTERMEDIATE_SIZE,
        "moe_intermediate_size": c.MOE_INTERMEDIATE_SIZE,
        "vocab_size": c.VOCAB_SIZE,
        "max_position_embeddings": c.MAX_POSITION_EMBEDDINGS,
        "num_attention_heads": c.NUM_ATTENTION_HEADS,
        "num_key_value_heads": 8,
        "q_lora_rank": c.Q_LORA_RANK,
        "kv_lora_rank": c.KV_LORA_RANK,
        "qk_nope_head_dim": c.QK_NOPE_HEAD_DIM,
        "qk_rope_head_dim": c.QK_ROPE_HEAD_DIM,
        "v_head_dim": c.V_HEAD_DIM,
        "n_routed_experts": c.NUM_ROUTED_EXPERTS,
        "num_experts_per_tok": c.NUM_EXPERTS_PER_TOKEN,
        "n_shared_experts": c.NUM_SHARED_EXPERTS,
        "n_group": 1,
        "topk_group": 1,
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_n_heads": 32,
        "rms_norm_eps": 1e-5,
        "routed_scaling_factor": 2.827,
        "swiglu_limit": 10.0,
        "gated_mla": True,
        "gating_type": "elementwise",
        "learnable_sink": True,
        "enable_ihc": True,
        "hc_mult": 4,
        "hc_eps": 1e-6,
        "hc_magnitude": 2.0,
        "num_nextn_predict_layers": 1,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "indexer_types": ["full" if i in FULL_LAYERS else "shared" for i in range(78)],
        "mlp_layer_types": ["dense"] + ["sparse"] * 77,
        "use_mla": True,
        "use_dsa": True,
    }


def _hy4() -> dict:
    """A Hy4 config.json equivalent: the preview's backbone with Hy4's deltas as text_config, plus the top level."""
    text = _preview_text()
    for key in ("use_mla", "use_dsa"):
        text.pop(key)
    text.update(
        architectures=["HYV4VLForConditionalGeneration"],
        num_nextn_predict_layers=0,
        qk_norm=True,
        first_k_dense_replace=1,
        image_newline_token_id=120121,
        video_token_id=120124,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [12, 10, 10],
            "rope_theta": 10000000,
            "rope_type": "default",
        },
    )
    top = {k: copy.deepcopy(v) for k, v in text.items() if k not in ("mlp_layer_types",)}
    top.update(
        architectures=["HYV4VLForConditionalGeneration"],
        model_type="hy_v4_vl",
        transformers_version="5.24.0",
        text_config=text,
        vision_config={
            "model_type": "hy_v4_vl",
            "hidden_size": 1536,
            "intermediate_size": 6144,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
            "out_hidden_size": 6144,
            "text_hidden_size": 6144,
            "img_max_token_num": 4096,
            "max_image_size": 2048,
            "rms_norm_eps": 1e-5,
            "hidden_act": "gelu",
            "projector_type": "rmsnorm_mlp_adapter",
        },
        image_start_token_id=120118,
        image_end_token_id=120119,
        image_token_id=120120,
        video_start_token_id=120122,
        video_end_token_id=120123,
        dfly_enable_ihc=False,
        dfly_mtp_fusion="slot0",
        dfly_target_index_topk=2048,
        dfly_context_local_window=None,
        dfly_enable_hidden_correction=True,
        dfly_num_hidden_layers=5,
        dfly_mlp_type="dense",
        dfly_mask_token_id=120009,
        dfly_target_index_layer=[61, 65, 69, 73, 77],
        dfly_target_kv_layers=[61, 65, 69, 73, 77],
        dfly_attn_causal=True,
        dfly_block_size=7,
    )
    return top


def test_hy4_dict_reads():
    cfg = read_hy4_vl_config(_hy4())
    assert cfg.qk_norm is True
    assert cfg.mrope_section == (12, 10, 10) and cfg.mrope_interleaved
    assert cfg.dfly.block_size == 7 and cfg.dfly.mask_token_id == 120009
    assert cfg.dfly.target_kv_layers == (61, 65, 69, 73, 77) == cfg.dfly.target_index_layer
    assert cfg.vision.num_hidden_layers == 40 and cfg.vision.out_hidden_size == 6144
    assert cfg.token_ids["image_token_id"] == 120120
    assert Hy4VLTextConfig.NUM_MTP_LAYERS == 0 and Hy4Config.NUM_MTP_LAYERS == 1


def test_preview_config_refused_where_hy4_is_expected(expect_error):
    with expect_error(ValueError, "Hy4-preview config.json"):
        validate_hy4_vl_config_dict(_preview_text())


def test_hy4_config_and_the_preview_readers(expect_error):
    """hy4_config.validate_hy4_config_dict reads a hy_v4_vl file through its text view (hy4/dev: the stack runs
    tencent/Hy4 with Hy4Config's constants); its text_config alone names no class and is refused. The CPU
    reference's own reader (Hy4RefConfig.from_dict) keeps refusing Hy4's text_config."""
    hy4 = _hy4()
    assert validate_hy4_config_dict(hy4) == []
    problems = validate_hy4_config_dict(hy4["text_config"])
    assert any("architectures" in p for p in problems), problems
    with expect_error(NotImplementedError, "HYV4ForCausalLM"):
        Hy4RefConfig.from_dict(hy4["text_config"])
    with expect_error(ValueError, "expected model_type hy_v4"):
        Hy4RefConfig.from_dict(hy4)
    # the preview's own dict still passes both
    assert validate_hy4_config_dict(_preview_text()) == []
    assert Hy4RefConfig.from_dict(_preview_text()).num_nextn_predict_layers == 1


@pytest.mark.parametrize(
    "path, value",
    [
        (("architectures",), ["HYV4VLForCausalLM"]),
        (("model_type",), "hy_v4_vl_text"),
    ],
)
def test_unknown_architecture_is_refused(path, value, expect_error):
    d = _hy4()
    d[path[0]] = value
    with expect_error(ValueError, path[0]):
        validate_hy4_vl_config_dict(d)


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda d: d["text_config"].__setitem__("qk_norm", False), "qk_norm"),
        (lambda d: d["text_config"]["rope_parameters"].__setitem__("mrope_section", [16, 8, 8]), "mrope_section"),
        (lambda d: d["text_config"]["rope_parameters"].__setitem__("mrope_interleaved", False), "mrope_interleaved"),
        (lambda d: d["text_config"]["rope_parameters"].__setitem__("rope_type", "yarn"), "rope_type"),
        (lambda d: d["text_config"].__setitem__("num_nextn_predict_layers", 1), "num_nextn_predict_layers"),
        (lambda d: d["text_config"].__setitem__("hidden_size", 7168), "hidden_size"),
        (lambda d: d["text_config"].__setitem__("model_type", "hy_v4_vl"), "text_config model_type"),
        (lambda d: d.__setitem__("hidden_size", 7168), "top-level hidden_size"),
        (lambda d: d.__setitem__("image_token_id", 1), "image_token_id"),
        (lambda d: d["vision_config"].__setitem__("num_hidden_layers", 32), "vision_config.num_hidden_layers"),
        (lambda d: d["vision_config"].__setitem__("spatial_merge_size", 1), "spatial_merge_size"),
        (lambda d: d.__setitem__("dfly_block_size", 1), "dfly_block_size"),
        (lambda d: d.__setitem__("dfly_mask_token_id", 120832), "dfly_mask_token_id"),
        (lambda d: d.__setitem__("dfly_target_kv_layers", [61, 65, 69, 73]), "dfly_target_kv_layers"),
        (lambda d: d.__setitem__("dfly_target_kv_layers", [61, 61, 69, 73, 77]), "distinct"),
        (lambda d: d.__setitem__("dfly_target_index_layer", [62, 65, 69, 73, 77]), "own indexer"),
        (lambda d: d.__setitem__("dfly_target_index_topk", 1024), "dfly_target_index_topk"),
        (lambda d: d.__setitem__("dfly_mtp_fusion", "all"), "dfly_mtp_fusion"),
        (lambda d: d.__setitem__("dfly_new_field", 1), "unknown"),
        (lambda d: d.pop("dfly_block_size"), "missing"),
    ],
)
def test_mismatch_is_reported(mutate, needle, expect_error):
    d = _hy4()
    mutate(d)
    problems = validate_hy4_vl_config_dict(d)
    assert any(needle in p for p in problems), problems
    with expect_error(ValueError, "does not match the Hy4 plan"):
        read_hy4_vl_config(d)


@pytest.mark.skipif(not HY4_CONFIG.is_file(), reason="tencent/Hy4 config.json not downloaded")
def test_real_hy4_config_json():
    cfg = load_hy4_vl_config(HY4_CONFIG)
    assert [i for i, t in enumerate(cfg.text["indexer_types"]) if t == "full"] == FULL_LAYERS
    assert cfg.dfly.target_kv_layers == (61, 65, 69, 73, 77)
    raw = json.loads(HY4_CONFIG.read_text())
    assert raw["transformers_version"] == "5.24.0"


@pytest.mark.skipif(not HY4_FP8_CONFIG.is_file(), reason="tencent/Hy4-FP8 config.json not downloaded")
def test_real_hy4_fp8_config_json():
    """The FP8 release is the same config with a quantization_config (compressed-tensors, 128 x 128 FP8 blocks)."""
    raw = json.loads(HY4_FP8_CONFIG.read_text())
    assert raw.pop("quantization_config")["quant_method"] == "compressed-tensors"
    read_hy4_vl_config(raw)


@pytest.mark.skipif(not PREVIEW_CONFIG.is_file(), reason="Hy4-preview checkpoint not on this host")
def test_real_preview_config_json_is_refused_and_still_valid_for_the_preview(expect_error):
    raw = json.loads(PREVIEW_CONFIG.read_text())
    with expect_error(ValueError, "Hy4-preview config.json"):
        validate_hy4_vl_config_dict(raw)
    assert validate_hy4_config_dict(raw) == []


def test_reference_config_from_hy4_vl():
    """The streaming reference's config from Hy4's config.json: the official low-rank norm eps, no MTP layer."""
    cfg = Hy4RefConfig.from_any(_hy4())
    assert cfg.model_family == "hy4" and cfg.num_nextn_predict_layers == 0
    assert cfg.low_rank_norm_eps == cfg.rms_norm_eps == 1e-5  # modeling_hy_v4_vl.py:299-300
    assert cfg.mrope_section == (12, 10, 10)
    preview = Hy4RefConfig.from_any(_preview_text())
    assert preview.model_family == "hy4_preview" and preview.low_rank_norm_eps == 1e-6  # the preview path unchanged


def test_golden_files_carry_the_stamp(tmp_path):
    cfg = tiny_random_config()
    stamp = {"checkpoint": {"repo_id": "tencent/Hy4", "revision": "d5189e504c"}, "reference": {"rope_pairing": "x"}}
    w = GoldenTraceWriter(tmp_path, cfg, list(range(8)), stamp=stamp)
    w.on_layer(0, kvpe=torch.zeros(8, cfg.kvpe_dim), index_k=torch.zeros(8, cfg.index_head_dim), topk=torch.zeros(8, 4))
    w.on_final(logits=torch.zeros(cfg.vocab_size), position=7)
    files = sorted(tmp_path.rglob("*.safetensors"))
    assert len(files) == 4
    for f in files:
        with safe_open(str(f), framework="pt") as h:
            assert json.loads(h.metadata()["hy4_golden_stamp"]) == stamp, f
    assert json.loads((tmp_path / "metadata.json").read_text())["stamp"] == stamp
