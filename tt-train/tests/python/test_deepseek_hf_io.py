# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek's HF table (``ttml.models.deepseek.hf_format`` / ``DeepSeek.hf_spec``), against ``transformers.DeepseekV3ForCausalLM``.

Covers:
  - ``WeightRule.fuse(..., combine="stack_dim0")`` (dim-0 stacked experts for ``SparseMoEEP`` at EP > 1),
  - ``_expert_bias`` buffer <-> ``mlp.gate.e_score_correction_bias`` (while ignoring internal ``_token_counts``),
  - MLA with and without Q-LoRA (``q_lora_rank > 0`` and ``q_lora_rank == 0``),
  - both ``moe_type="dense"`` and ``moe_type="sparse_ep"``,
  - non-tile-multiple ``vocab_size`` padding via ``checkpoint_layout``,
  - forward logit parity against ``transformers.DeepseekV3ForCausalLM``,
  - live ``hf.export`` (including FP32 master weights + BF16 ``_expert_bias``) and offline ``hf.export_from_checkpoint``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from bf16_ulp import assert_within_bf16_ulp
from hf_io_test_helpers import (
    DEEPSEEK_DIM as DIM,
    DEEPSEEK_LAYERS as LAYERS,
    DEEPSEEK_LOGITS_MAX_ULP as LOGITS_MAX_ULP,
    DEEPSEEK_LOGITS_P99_ULP as LOGITS_P99_ULP,
    DEEPSEEK_QK_NOPE_DIM as QK_NOPE_DIM,
    DEEPSEEK_QK_ROPE_DIM as QK_ROPE_DIM,
    DEEPSEEK_ROPE_THETA as ROPE_THETA,
    DEEPSEEK_ROUTED_EXPERTS as ROUTED_EXPERTS,
    DEEPSEEK_SEQ as SEQ,
    DEEPSEEK_VOCAB as VOCAB,
    assert_hf_reloaded_matches,
    assert_hf_spec_root_contract,
    hf_deepseek,
    ttml_causal_logits,
    ttml_deepseek_config,
)
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir, store_as
from ttml.formats import hf
from ttml.formats.hf import HfCheckpoint
from ttml.models.deepseek import (
    DeepSeek,
    DeepSeekConfig,
    load_from_safetensors,
    patch_hf_config,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_numpy = pytest.importorskip("safetensors.numpy")


# ---------------------------------------------------------------------------
# Device-free unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "moe_type,q_lora_rank",
    [("dense", 32), ("sparse_ep", 32), ("sparse_ep", 0)],
    ids=["dense_qlora", "sparse_ep_qlora", "sparse_ep_no_qlora"],
)
def test_the_spec_names_every_tensor_transformers_saves(tmp_path, moe_type, q_lora_rank):
    """Device-free: ``DeepSeek.hf_spec`` and a ``save_pretrained`` checkpoint agree on every name and shape."""
    hf_deepseek(tmp_path, q_lora_rank=q_lora_rank)
    saved = {name: value.shape for name, value in read_safetensors_dir(tmp_path).items()}
    spec = DeepSeek.hf_spec(ttml_deepseek_config(moe_type=moe_type, q_lora_rank=q_lora_rank))
    held = {ref.name: ref.shape for rule in spec.rules for ref in rule.target.tensors}
    assert held == saved


def test_resolve_moe_layout_and_hf_spec_guards(tmp_path, monkeypatch, expect_error):
    """Device-free: offline EP/dense inference, mesh fallback, strict ``w_gate_<digits>`` matching, and config guards."""
    hf_deepseek(tmp_path, q_lora_rank=32)
    saved = {name: value.shape for name, value in read_safetensors_dir(tmp_path).items()}
    cfg = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32)
    assert_hf_spec_root_contract(DeepSeek, cfg, "norm/gamma", expect_error)

    # Untied-only DeepSeek does not set tied_embeddings; module-level _prepare_load is stable across calls.
    s1 = DeepSeek.hf_spec(cfg)
    s2 = DeepSeek.hf_spec(cfg)
    assert s1.tied_embeddings is None
    assert s1.prepare_load is s2.prepare_load

    # Offline EP=2 inferred from 2 local w_gate_{0,1} params (ignoring nested/non-digit w_gate_* siblings).
    ep2_param_names = [
        "DeepSeek/blocks/1/ffn/w_gate_0",
        "DeepSeek/blocks/1/ffn/w_gate_1",
        "DeepSeek/blocks/1/ffn/w_gate_0/lora_a",
        "DeepSeek/blocks/1/ffn/w_gate_extra",
    ]
    spec = DeepSeek.hf_spec(cfg, ep2_param_names)
    by_ttml = {r.ttml.tensors[0].name: r for r in spec.rules}
    gate0 = by_ttml["DeepSeek/blocks/1/ffn/w_gate_0"]
    gate1 = by_ttml["DeepSeek/blocks/1/ffn/w_gate_1"]
    assert gate0.target.combine == "stack_dim0"
    assert [t.name for t in gate0.target.tensors] == [
        "model.layers.1.mlp.experts.0.gate_proj.weight",
        "model.layers.1.mlp.experts.2.gate_proj.weight",
    ]
    assert [t.name for t in gate1.target.tensors] == [
        "model.layers.1.mlp.experts.1.gate_proj.weight",
        "model.layers.1.mlp.experts.3.gate_proj.weight",
    ]
    assert {ref.name: ref.shape for rule in spec.rules for ref in rule.target.tensors} == saved

    # Scans MoE layers beyond n_dense_layers when earlier layers are absent from parameter_names.
    cfg_3layer = DeepSeekConfig(**{**cfg.__dict__, "n_layers": 3})
    later_spec = DeepSeek.hf_spec(cfg_3layer, ["DeepSeek/blocks/2/ffn/w_gate_0", "DeepSeek/blocks/2/ffn/w_gate_1"])
    assert "DeepSeek/blocks/2/ffn/w_gate_2" not in later_spec.ttml_names

    # Dense MoE inferred directly from parameter names even if config.moe_type == "sparse_ep".
    dense_spec = DeepSeek.hf_spec(cfg, ["DeepSeek/blocks/1/ffn/experts/0/w1/weight"])
    assert "DeepSeek/blocks/1/ffn/experts/0/w1/weight" in dense_spec.ttml_names
    assert "DeepSeek/blocks/1/ffn/w_gate_0" not in dense_spec.ttml_names

    # n_shared_experts=0 omits shared_experts rules.
    assert not any("shared_experts" in n for n in DeepSeek.hf_spec(ttml_deepseek_config(n_shared_experts=0)).ttml_names)

    # Mesh-based EP resolution matches SparseMoEEP.
    class _FakeMesh:
        def __init__(self, axes: dict[str, int]) -> None:
            self._axes = axes

        def has_axis(self, axis: str) -> bool:
            return axis in self._axes

        def axis_size(self, axis: str) -> int:
            return self._axes[axis]

    monkeypatch.setattr(ttml, "maybe_mesh", lambda: _FakeMesh({"dp": 1, "tp": 2}))
    tp_default_spec = DeepSeek.hf_spec(ttml_deepseek_config(moe_type="sparse_ep", use_tp=False, moe_axis_name=None))
    tp_default_by_ttml = {r.ttml.tensors[0].name: r for r in tp_default_spec.rules}
    assert tp_default_by_ttml["DeepSeek/blocks/1/ffn/w_gate_0"].target.combine == "stack_dim0"
    assert "DeepSeek/blocks/1/ffn/w_gate_2" not in tp_default_by_ttml

    monkeypatch.setattr(ttml, "maybe_mesh", lambda: _FakeMesh({"dp": 1, "ep": 2}))
    ep_axis_spec = DeepSeek.hf_spec(ttml_deepseek_config(moe_type="sparse_ep", use_tp=False, moe_axis_name="ep"))
    assert "DeepSeek/blocks/1/ffn/w_gate_1" in ep_axis_spec.ttml_names
    assert "DeepSeek/blocks/1/ffn/w_gate_2" not in ep_axis_spec.ttml_names

    monkeypatch.setattr(ttml, "maybe_mesh", lambda: _FakeMesh({"dp": 1, "ep": 3}))
    with expect_error(ValueError, "must be divisible by EP axis size"):
        DeepSeek.hf_spec(ttml_deepseek_config(moe_type="sparse_ep", use_tp=False, moe_axis_name="ep"))
    monkeypatch.setattr(ttml, "maybe_mesh", lambda: None)

    # Offline (no open mesh) with use_tp=True and all-dense layers must not crash.
    tp_offline = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32, use_tp=True)
    assert "DeepSeek/blocks/1/ffn/w_gate_0" in DeepSeek.hf_spec(tp_offline).ttml_names
    all_dense_tp = DeepSeekConfig(**{**tp_offline.__dict__, "n_dense_layers": LAYERS})
    assert "DeepSeek/blocks/1/ffn/w1/weight" in DeepSeek.hf_spec(all_dense_tp, ["DeepSeek/norm/gamma"]).ttml_names

    # _resolve_moe_layout error guards.
    with expect_error(ValueError, "n_dense_layers must be a non-negative int"):
        DeepSeek.hf_spec(DeepSeekConfig(**{**cfg.__dict__, "n_dense_layers": -1}))
    with expect_error(ValueError, "n_routed_experts must be a positive int"):
        DeepSeek.hf_spec(DeepSeekConfig(**{**cfg.__dict__, "n_routed_experts": 0}))
    with expect_error(ValueError, "contiguous sparse_ep gate indices"):
        DeepSeek.hf_spec(cfg, ["DeepSeek/blocks/1/ffn/w_gate_0", "DeepSeek/blocks/1/ffn/w_gate_2"])
    with expect_error(ValueError, "not divisible by local sparse_ep expert count"):
        DeepSeek.hf_spec(
            cfg,
            ["DeepSeek/blocks/1/ffn/w_gate_0", "DeepSeek/blocks/1/ffn/w_gate_1", "DeepSeek/blocks/1/ffn/w_gate_2"],
        )
    with expect_error(ValueError, "moe_type must be 'dense' or 'sparse_ep'"):
        DeepSeek.hf_spec(DeepSeekConfig(**{**cfg.__dict__, "moe_type": "invalid"}))  # type: ignore[arg-type]

    # load_from_safetensors forwards ranks= and supports wrapper modules when config is passed.
    load_calls: list[tuple] = []
    monkeypatch.setattr(hf, "load", lambda m, p, **kw: load_calls.append((m, p, kw)) or "ok")
    fake_wrapper = SimpleNamespace()
    assert load_from_safetensors(fake_wrapper, tmp_path, ranks=[0]) == "ok"
    assert load_from_safetensors(fake_wrapper, tmp_path, cfg, ranks=[0]) == "ok"
    assert load_calls[0] == (fake_wrapper, tmp_path, {"ranks": [0]})
    assert load_calls[1][2]["ranks"] == [0]
    assert "Wrapper/norm/gamma" in load_calls[1][2]["spec"](["Wrapper/norm/gamma"]).ttml_names

    # prepare_load allows mapped _expert_bias (not in role=="param" parameter_names) and rejects uncovered params.
    param_only_names = frozenset(n for n in s1.ttml_names if not n.endswith("/_expert_bias"))
    with HfCheckpoint(tmp_path) as ckpt:
        assert s1.prepare_load(ckpt, param_only_names, s1) is None
        one_layer_spec = DeepSeek.hf_spec(DeepSeekConfig(**{**cfg.__dict__, "n_layers": 1}))
        assert one_layer_spec.prepare_load is not None
        with expect_error(RuntimeError, "no rule feeds.*DeepSeek/blocks/1/"):
            one_layer_spec.prepare_load(ckpt, param_only_names, one_layer_spec)


def test_patch_hf_config_syncs_deepseek_fields_and_clears_yarn(expect_error):
    cfg = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32)
    cfg_dict = {
        "tie_word_embeddings": True,
        "vocab_size": 999,
        "hidden_size": 999,
        "num_hidden_layers": 99,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "qk_head_dim": 32,
        "head_dim": 16,
        "max_position_embeddings": 163840,
        "rms_norm_eps": 1e-5,
        "norm_topk_prob": False,
        "rope_scaling": {
            "type": "yarn",
            "factor": 40,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
        },
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 40,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
        },
    }
    patch_hf_config(cfg, cfg_dict)
    assert cfg_dict["tie_word_embeddings"] is False
    assert cfg_dict["vocab_size"] == VOCAB
    assert cfg_dict["hidden_size"] == DIM
    assert cfg_dict["num_hidden_layers"] == LAYERS
    assert cfg_dict["n_routed_experts"] == ROUTED_EXPERTS
    assert cfg_dict["qk_head_dim"] == QK_NOPE_DIM + QK_ROPE_DIM
    assert cfg_dict["head_dim"] == QK_ROPE_DIM
    assert cfg_dict["max_position_embeddings"] == 163840
    assert cfg_dict["rms_norm_eps"] == 1e-6
    assert cfg_dict["norm_topk_prob"] is True
    assert cfg_dict["rope_scaling"] is None
    assert cfg_dict["rope_parameters"] == {"rope_type": "default", "rope_theta": ROPE_THETA}
    reloaded_cfg = transformers.DeepseekV3Config(**cfg_dict)
    assert reloaded_cfg.qk_head_dim == QK_NOPE_DIM + QK_ROPE_DIM
    assert reloaded_cfg.head_dim == QK_ROPE_DIM
    assert reloaded_cfg.rms_norm_eps == 1e-6
    assert reloaded_cfg.norm_topk_prob is True
    assert reloaded_cfg.max_position_embeddings == 163840
    assert (reloaded_cfg.rope_parameters or {}).get("rope_type", "default") == "default"

    with expect_error(ValueError, "rope_interleave=False"):
        patch_hf_config(cfg, {"rope_interleave": False})
    with expect_error(ValueError, "rope_interleave=None"):
        patch_hf_config(cfg, {"rope_interleave": None})
    with expect_error(ValueError, "sigmoid routing"):
        patch_hf_config(DeepSeekConfig(**{**cfg.__dict__, "score_func": "softmax"}), {})
    # check_export refuses non-sigmoid DeepSeek exports even when hf_source_dir=None.
    softmax_spec = DeepSeek.hf_spec(DeepSeekConfig(**{**cfg.__dict__, "score_func": "softmax"}))
    assert softmax_spec.check_export is not None
    with expect_error(ValueError, "sigmoid routing"):
        softmax_spec.check_export()
    with expect_error(ValueError, "attention_bias=True"):
        patch_hf_config(cfg, {"attention_bias": True})

    no_qlora_dict: dict = {}
    patch_hf_config(ttml_deepseek_config(q_lora_rank=0), no_qlora_dict)
    assert "q_lora_rank" in no_qlora_dict and no_qlora_dict["q_lora_rank"] is None
    assert "tie_word_embeddings" not in no_qlora_dict
    assert "rms_norm_eps" not in no_qlora_dict
    assert "norm_topk_prob" not in no_qlora_dict
    assert transformers.DeepseekV3Config(**no_qlora_dict).q_lora_rank is None


# ---------------------------------------------------------------------------
# Device tests
# ---------------------------------------------------------------------------


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "moe_type,q_lora_rank",
    [("dense", 32), ("sparse_ep", 32), ("sparse_ep", 0)],
    ids=["dense_qlora", "sparse_ep_qlora", "sparse_ep_no_qlora"],
)
def test_logits_match_transformers(tmp_path, moe_type, q_lora_rank):
    """Load a ``transformers`` DeepSeek-V3 checkpoint (including ``e_score_correction_bias``) and check logits."""
    ids, expected = hf_deepseek(tmp_path, q_lora_rank=q_lora_rank)
    cfg = ttml_deepseek_config(moe_type=moe_type, q_lora_rank=q_lora_rank)
    model = DeepSeek(cfg)

    # Verify rms_norm_eps reached every RMSNormLayer (not silently defaulting to 1e-5).
    assert model.norm.epsilon == cfg.rms_norm_eps
    for block in model.blocks:
        assert block.attn_norm.epsilon == cfg.rms_norm_eps
        assert block.ffn_norm.epsilon == cfg.rms_norm_eps
        assert block.attn.kv_norm.epsilon == cfg.rms_norm_eps
        if q_lora_rank > 0:
            assert block.attn.q_norm.epsilon == cfg.rms_norm_eps

    result = load_from_safetensors(model, tmp_path)
    assert result.left_at_init == ()
    assert result.unused == ()
    assert "DeepSeek/blocks/1/ffn/_expert_bias" in result.loaded

    # Verify tile-padding rows beyond vocab_size are zeros on both tok_emb and head.
    for key in ("DeepSeek/tok_emb/weight", "DeepSeek/head/weight"):
        arr = model.parameters()[key].to_numpy(ttnn.DataType.FLOAT32).reshape(-1, DIM)
        assert arr.shape[0] == 128, f"premise: {key} is tile-padded to 128 rows"
        assert not arr[VOCAB:].any(), f"{key}: padding rows must be zeros"

    # Verify _expert_bias buffer actually received HF's e_score_correction_bias bit-for-bit.
    saved = read_safetensors_dir(tmp_path)
    loaded_bias = model.blocks[1].ffn._expert_bias.tensor.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)
    expected_bias = saved["model.layers.1.mlp.gate.e_score_correction_bias"].astype(np.float32)
    np.testing.assert_array_equal(loaded_bias, expected_bias)

    actual = ttml_causal_logits(model, ids, SEQ, VOCAB, use_mask=False)
    assert_within_bf16_ulp(
        actual,
        expected,
        "logits vs HF",
        LOGITS_MAX_ULP,
        LOGITS_P99_ULP,
        p99_floor_binades=0,
    )


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "moe_type,q_lora_rank",
    [("dense", 32), ("sparse_ep", 32), ("sparse_ep", 0)],
    ids=["dense_qlora", "sparse_ep_qlora", "sparse_ep_no_qlora"],
)
def test_export_and_offline_export_from_checkpoint_round_trip(tmp_path, moe_type, q_lora_rank):
    """Live ``hf.export`` and offline ``hf.export_from_checkpoint`` reproduce HF weights and ``e_score_correction_bias``
    bit-for-bit, and reload cleanly in ``transformers.DeepseekV3ForCausalLM.from_pretrained``."""
    source = tmp_path / "source"
    hf_deepseek(source, q_lora_rank=q_lora_rank)
    cfg = ttml_deepseek_config(moe_type=moe_type, q_lora_rank=q_lora_rank)
    model = DeepSeek(cfg)
    load_from_safetensors(model, source, cfg if moe_type == "dense" else None)

    live_dir = tmp_path / "live_export"
    hf.export(model, live_dir, hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(live_dir), read_safetensors_dir(source))
    assert (live_dir / "config.json").read_bytes() == (source / "config.json").read_bytes()

    ckpt_dir = tmp_path / "dcp_ckpt"
    dcp.save(str(ckpt_dir), model=model)
    offline_dir = tmp_path / "offline_export"
    hf.export_from_checkpoint(ckpt_dir, (DeepSeek, cfg), offline_dir, hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(offline_dir), read_safetensors_dir(live_dir))
    assert (offline_dir / "config.json").read_bytes() == (source / "config.json").read_bytes()

    assert_hf_reloaded_matches(transformers.DeepseekV3ForCausalLM, offline_dir, source)


@pytest.mark.requires_device
def test_fp32_master_weights_with_bf16_expert_bias_exports_with_default_dtype(tmp_path):
    """DeepSeek trained with ``master_dtype: float32`` keeps ``_expert_bias`` in BF16; default ``dtype=None``
    widens the buffer losslessly into float32 on both live and offline export."""
    source = tmp_path / "source"
    hf_deepseek(source, q_lora_rank=32)
    cfg = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32)
    model = DeepSeek(cfg)
    store_as(model, ttnn.DataType.FLOAT32)
    load_from_safetensors(model, source)

    live_dir = tmp_path / "live_f32"
    hf.export(model, live_dir, hf_source_dir=source)
    expected_f32 = {k: v.astype(np.float32) for k, v in read_safetensors_dir(source).items()}
    assert_same_tensors(read_safetensors_dir(live_dir), expected_f32)

    ckpt_dir = tmp_path / "dcp_f32"
    dcp.save(str(ckpt_dir), model=model)
    offline_dir = tmp_path / "offline_f32"
    hf.export_from_checkpoint(ckpt_dir, (DeepSeek, cfg), offline_dir, hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(offline_dir), expected_f32)


@pytest.mark.requires_device
def test_logits_check_catches_swapped_routed_experts(tmp_path, expect_error):
    """Negative control: swapping two routed experts across routing groups trips the ULP bound."""
    ids, expected = hf_deepseek(tmp_path, q_lora_rank=32)
    tensors = read_safetensors_dir(tmp_path)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        e0 = f"model.layers.1.mlp.experts.0.{proj}.weight"
        e2 = f"model.layers.1.mlp.experts.2.{proj}.weight"
        tensors[e0], tensors[e2] = tensors[e2].copy(), tensors[e0].copy()
    corrupted = tmp_path / "corrupted"
    corrupted.mkdir()
    safetensors_numpy.save_file(tensors, str(corrupted / "model.safetensors"))

    cfg = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32)
    model = DeepSeek(cfg)
    load_from_safetensors(model, corrupted)
    actual = ttml_causal_logits(model, ids, SEQ, VOCAB, use_mask=False)
    with expect_error(AssertionError, "swapped experts"):
        assert_within_bf16_ulp(
            actual,
            expected,
            "swapped experts",
            LOGITS_MAX_ULP,
            LOGITS_P99_ULP,
            p99_floor_binades=0,
        )
