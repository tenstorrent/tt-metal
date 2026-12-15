# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek's HF table (``ttml.models.deepseek.hf_layout``), against ``transformers.DeepseekV3ForCausalLM``.

Covers:
  - ``HfTensors(stacked=True)`` (dim-0 stacked experts for ``SparseMoEEP`` at EP > 1),
  - ``_expert_bias`` buffer <-> ``mlp.gate.e_score_correction_bias`` (while ignoring internal ``_token_counts``),
  - MLA with and without Q-LoRA (``q_lora_rank > 0`` and ``q_lora_rank == 0``),
  - both ``moe_type="dense"`` and ``moe_type="sparse_ep"``,
  - non-tile-multiple ``vocab_size`` padding via ``checkpoint_layout``,
  - forward logit parity against ``transformers.DeepseekV3ForCausalLM``,
  - live ``hf.export`` and offline ``hf.export_from_checkpoint`` round-trips.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
from bf16_ulp import assert_within_bf16_ulp
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.formats import (
    TensorRef,
    WeightRule,
    apply_to_target,
    apply_to_ttml,
    check_canonical_shape,
)
from ttml.formats import hf
from ttml.formats.hf import HfSpec
from ttml.models.deepseek import (
    DeepSeek,
    DeepSeekConfig,
    load_from_safetensors,
    patch_hf_config,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

DIM = 64
INTER_DIM = 128
MOE_INTER_DIM = 64
LAYERS = 2
DENSE_LAYERS = 1
HEADS = 4
ROUTED_EXPERTS = 4
SHARED_EXPERTS = 1
ACTIVATED_EXPERTS = 2
EXPERT_GROUPS = 2
LIMITED_GROUPS = 1
KV_LORA_RANK = 32
QK_NOPE_DIM = 32
QK_ROPE_DIM = 32
V_HEAD_DIM = 32
VOCAB = 120  # not a multiple of 32: tok_emb and head are tile-padded to 128 rows
SEQ = 32
ROPE_THETA = 10000.0
ROUTE_SCALE = 2.5

# BF16 logit parity bounds against transformers float32 reference.
LOGITS_MAX_ULP = 64.0
LOGITS_P99_ULP = 16.0


def hf_deepseek(directory, *, q_lora_rank: int = 32):
    """Save a small random ``DeepseekV3ForCausalLM`` into *directory* in bf16; return a prompt and HF's fp32 logits."""
    config = transformers.DeepseekV3Config(
        vocab_size=VOCAB,
        hidden_size=DIM,
        intermediate_size=INTER_DIM,
        moe_intermediate_size=MOE_INTER_DIM,
        num_hidden_layers=LAYERS,
        first_k_dense_replace=DENSE_LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
        n_routed_experts=ROUTED_EXPERTS,
        n_shared_experts=SHARED_EXPERTS,
        num_experts_per_tok=ACTIVATED_EXPERTS,
        n_group=EXPERT_GROUPS,
        topk_group=LIMITED_GROUPS,
        routed_scaling_factor=ROUTE_SCALE,
        norm_topk_prob=True,
        q_lora_rank=q_lora_rank if q_lora_rank > 0 else None,
        kv_lora_rank=KV_LORA_RANK,
        qk_nope_head_dim=QK_NOPE_DIM,
        qk_rope_head_dim=QK_ROPE_DIM,
        v_head_dim=V_HEAD_DIM,
        max_position_embeddings=4096,
        rope_theta=ROPE_THETA,
        rope_interleave=True,
        rope_scaling=None,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = transformers.DeepseekV3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.rand_like(param) + 0.5)
            else:
                param.copy_(torch.randn_like(param) * DIM**-0.5)
        for name, buf in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                # Non-zero distinct biases large enough to flip top-k routing if omitted or misordered.
                buf.copy_(torch.linspace(0.15, -0.15, buf.numel()))
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()
    ids = np.random.default_rng(7).integers(0, VOCAB, (1, SEQ))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


def ttml_deepseek_config(
    *,
    moe_type: str = "sparse_ep",
    q_lora_rank: int = 32,
    use_tp: bool = False,
) -> DeepSeekConfig:
    return DeepSeekConfig(
        vocab_size=VOCAB,
        dim=DIM,
        inter_dim=INTER_DIM,
        moe_inter_dim=MOE_INTER_DIM,
        n_layers=LAYERS,
        n_dense_layers=DENSE_LAYERS,
        n_heads=HEADS,
        n_routed_experts=ROUTED_EXPERTS,
        n_shared_experts=SHARED_EXPERTS,
        n_activated_experts=ACTIVATED_EXPERTS,
        n_expert_groups=EXPERT_GROUPS,
        n_limited_groups=LIMITED_GROUPS,
        score_func="sigmoid",
        route_scale=ROUTE_SCALE,
        moe_type=moe_type,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=KV_LORA_RANK,
        qk_nope_head_dim=QK_NOPE_DIM,
        qk_rope_head_dim=QK_ROPE_DIM,
        v_head_dim=V_HEAD_DIM,
        max_seq_len=SEQ,
        rope_theta=ROPE_THETA,
        rms_norm_eps=1e-6,
        use_tp=use_tp,
    )


# ---------------------------------------------------------------------------
# Device-free unit tests
# ---------------------------------------------------------------------------


def test_stacked_weight_rule_round_trip_and_validation(expect_error):
    rule = WeightRule.fuse("p", (TensorRef("e0", (3, 4)), TensorRef("e1", (3, 4))), combine="stack_dim0")
    assert rule.ttml.tensors[0].shape == (2, 3, 4)
    check_canonical_shape("p", rule.ttml.tensors[0].shape, (2, 1, 3, 4))

    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = (np.arange(12, dtype=np.float32) + 100).reshape(3, 4)
    assembled = apply_to_ttml({"e0": a, "e1": b}, rule)["p"]
    assert assembled.shape == (2, 3, 4)
    split = apply_to_target({"p": assembled.reshape(2, 1, 3, 4)}, rule)
    assert np.array_equal(split["e0"], a)
    assert np.array_equal(split["e1"], b)

    # 1-D row-vector stacked round-trip.
    rule_1d = WeightRule.fuse("p1d", (TensorRef("b0", (4,)), TensorRef("b1", (4,))), combine="stack_dim0")
    assert rule_1d.ttml.tensors[0].shape == (2, 1, 4)
    check_canonical_shape("p1d", rule_1d.ttml.tensors[0].shape, (2, 1, 1, 4))
    v0 = np.arange(4, dtype=np.float32)
    v1 = np.arange(4, dtype=np.float32) + 10
    assembled_1d = apply_to_ttml({"b0": v0, "b1": v1}, rule_1d)["p1d"]
    assert assembled_1d.shape == (2, 1, 4)
    split_1d = apply_to_target({"p1d": assembled_1d.reshape(2, 1, 1, 4)}, rule_1d)
    assert np.array_equal(split_1d["b0"], v0)
    assert np.array_equal(split_1d["b1"], v1)

    with expect_error(ValueError, "share one block shape"):
        WeightRule.fuse("p", (TensorRef("e0", (3, 4)), TensorRef("e1", (5, 4))), combine="stack_dim0")
    with expect_error(RuntimeError, "expected stacked"):
        check_canonical_shape("p", (2, 3, 4), (1, 1, 3, 4))
    with expect_error(RuntimeError, "expected stacked"):
        check_canonical_shape("p", (2, 3, 4), (2, 2, 3, 4))
    with expect_error(ValueError, "allow_row_padding"):
        check_canonical_shape("p", (2, 3, 4), (2, 1, 3, 4), allow_row_padding=True)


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


def test_sparse_ep_spec_infers_ep_size_from_parameter_names(tmp_path, expect_error):
    """Device-free: offline export infers EP=2 from 2 local w_gate_{0,1} params for 4 routed experts."""
    hf_deepseek(tmp_path, q_lora_rank=32)
    saved = {name: value.shape for name, value in read_safetensors_dir(tmp_path).items()}
    cfg = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32)
    assert not hasattr(cfg, "hf_spec") and not hasattr(cfg, "hf_layout") and not hasattr(cfg, "patch_hf_config")
    # Simulate parameter names of an EP=2 model (e_local=2 for n_routed_experts=4).
    ep2_param_names = [
        "DeepSeek/blocks/1/ffn/w_gate_0",
        "DeepSeek/blocks/1/ffn/w_gate_1",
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
    held = {ref.name: ref.shape for rule in spec.rules for ref in rule.target.tensors}
    assert held == saved

    with expect_error(TypeError, "iterable of parameter names"):
        DeepSeek.hf_spec(cfg, "DeepSeek/tok_emb/weight")
    with expect_error(TypeError, "parameter_names elements must be str"):
        DeepSeek.hf_spec(cfg, [123])  # type: ignore[list-item]
    with expect_error(ValueError, "non-empty"):
        DeepSeek.hf_spec(cfg, [""])
    with expect_error(TypeError, "root must be str or None"):
        DeepSeek.hf_spec(cfg, root=42)  # type: ignore[arg-type]
    with expect_error(ValueError, "non-empty"):
        DeepSeek.hf_spec(cfg, root="")

    assert "Custom/norm/gamma" in DeepSeek.hf_spec(cfg, root="Custom").ttml_names
    assert (
        "Wrapper/backbone/norm/gamma"
        in DeepSeek.hf_spec(cfg, ["Wrapper/backbone/norm/gamma", "Adapter/lora_a"]).ttml_names
    )
    assert "Explicit/norm/gamma" in DeepSeek.hf_spec(cfg, ["DeepSeek/norm/gamma"], root="Explicit").ttml_names

    # Offline (no open mesh) with use_tp=True and with all-dense layers must not crash.
    tp_offline = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32, use_tp=True)
    assert "DeepSeek/blocks/1/ffn/w_gate_0" in DeepSeek.hf_spec(tp_offline).ttml_names
    all_dense_tp = DeepSeekConfig(
        **{**tp_offline.__dict__, "n_dense_layers": LAYERS},
    )
    assert "DeepSeek/blocks/1/ffn/w1/weight" in DeepSeek.hf_spec(all_dense_tp, ["DeepSeek/norm/gamma"]).ttml_names

    # _resolve_moe_layout error guards: non-divisible local expert count and invalid moe_type.
    with expect_error(ValueError, "not divisible by local sparse_ep expert count"):
        DeepSeek.hf_spec(
            cfg,
            [
                "DeepSeek/blocks/1/ffn/w_gate_0",
                "DeepSeek/blocks/1/ffn/w_gate_1",
                "DeepSeek/blocks/1/ffn/w_gate_2",
            ],
        )
    with expect_error(ValueError, "moe_type must be 'dense' or 'sparse_ep'"):
        DeepSeek.hf_spec(DeepSeekConfig(**{**cfg.__dict__, "moe_type": "invalid"}))  # type: ignore[arg-type]

    # patch_hf_config syncs derived qk_head_dim/head_dim, preserves max_position_embeddings,
    # respects config.rms_norm_eps, refuses rope_interleave=False, and writes q_lora_rank=None when 0.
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
    reloaded_cfg = transformers.DeepseekV3Config(**cfg_dict)
    assert reloaded_cfg.qk_head_dim == QK_NOPE_DIM + QK_ROPE_DIM
    assert reloaded_cfg.head_dim == QK_ROPE_DIM
    assert reloaded_cfg.rms_norm_eps == 1e-6
    assert reloaded_cfg.max_position_embeddings == 163840

    with expect_error(ValueError, "rope_interleave=False"):
        patch_hf_config(cfg, {"rope_interleave": False})
    with expect_error(ValueError, "rope_interleave=None"):
        patch_hf_config(cfg, {"rope_interleave": None})
    with expect_error(ValueError, "sigmoid routing"):
        patch_hf_config(DeepSeekConfig(**{**cfg.__dict__, "score_func": "softmax"}), {})
    with expect_error(ValueError, "attention_bias=True"):
        patch_hf_config(cfg, {"attention_bias": True})

    no_qlora_dict: dict = {}
    patch_hf_config(ttml_deepseek_config(q_lora_rank=0), no_qlora_dict)
    assert "q_lora_rank" in no_qlora_dict and no_qlora_dict["q_lora_rank"] is None
    assert "tie_word_embeddings" not in no_qlora_dict
    assert "rms_norm_eps" not in no_qlora_dict
    assert transformers.DeepseekV3Config(**no_qlora_dict).q_lora_rank is None
    assert callable(DeepSeek.hf_spec(cfg).patch_hf_config)


def test_hf_load_rejects_stacked_slice_and_row_padding_and_missing_buffer(tmp_path, monkeypatch, expect_error):
    """Device-free: hf.load refuses slice_rows/allow_row_padding on stacked params and missing/bad-shape mapped buffers."""
    from types import SimpleNamespace

    import safetensors.numpy as safetensors_numpy

    d = tmp_path / "stacked_ckpt"
    d.mkdir()
    safetensors_numpy.save_file(
        {
            "e0.weight": np.ones((4, 2), np.float32),
            "e1.weight": np.ones((4, 2), np.float32),
        },
        str(d / "model.safetensors"),
    )
    fake_model = SimpleNamespace(parameters=lambda: {"M/w": object()})
    stacked_spec = HfSpec(
        rules=(
            WeightRule.fuse(
                "M/w", (TensorRef("e0.weight", (4, 2)), TensorRef("e1.weight", (4, 2))), combine="stack_dim0"
            ),
        )
    )
    with expect_error(ValueError, "slice_rows supports only a 1-to-1 untransformed 2-D"):
        hf.load(fake_model, d, spec=stacked_spec, slice_rows=("M/w",))
    with expect_error(ValueError, "allow_row_padding supports only 2-D"):
        hf.load(fake_model, d, spec=stacked_spec, allow_row_padding=("M/w",))

    # Missing or mis-shaped mapped buffer fails upfront before FSDP reshard / device writes.
    monkeypatch.setattr(
        dcp,
        "model_parameter_aliases",
        lambda _m, include_buffers=False: (
            ("M/w",),
            {"M/w": "M/w", "M/ffn/_expert_bias": "M/ffn/_expert_bias"},
        ),
    )
    buf_spec = HfSpec(
        rules=(
            WeightRule.one_to_one("M/w", "e0.weight", (4, 2)),
            WeightRule.one_to_one("M/ffn/_expert_bias", "e_score_correction_bias", (4,)),
        )
    )
    with expect_error(RuntimeError, "e_score_correction_bias"):
        hf.load(fake_model, d, spec=buf_spec)

    d_bad_shape = tmp_path / "bad_buf_shape"
    d_bad_shape.mkdir()
    safetensors_numpy.save_file(
        {
            "e0.weight": np.ones((4, 2), np.float32),
            "e_score_correction_bias": np.ones((8,), np.float32),
        },
        str(d_bad_shape / "model.safetensors"),
    )
    with expect_error(RuntimeError, "e_score_correction_bias.*shape"):
        hf.load(fake_model, d_bad_shape, spec=buf_spec)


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

    tokens = ttml.autograd.Tensor.from_numpy(
        ids.astype(np.uint32).reshape(1, 1, 1, SEQ),
        ttnn.Layout.ROW_MAJOR,
        ttnn.DataType.UINT32,
    )
    actual = model(tokens, None).to_numpy(ttnn.DataType.FLOAT32).reshape(SEQ, VOCAB)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    assert_within_bf16_ulp(
        actual,
        expected,
        "logits vs HF",
        LOGITS_MAX_ULP,
        LOGITS_P99_ULP,
        p99_floor_binades=0,
    )


@pytest.mark.requires_device
def test_export_and_offline_export_from_checkpoint_round_trip(tmp_path):
    """Live ``hf.export`` and offline ``hf.export_from_checkpoint`` reproduce HF weights and ``e_score_correction_bias``
    bit-for-bit, and reload cleanly in ``transformers.DeepseekV3ForCausalLM.from_pretrained``."""
    source = tmp_path / "source"
    hf_deepseek(source, q_lora_rank=32)
    cfg = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32)
    model = DeepSeek(cfg)
    load_from_safetensors(model, source)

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

    reloaded = transformers.DeepseekV3ForCausalLM.from_pretrained(str(offline_dir))
    expected = transformers.DeepseekV3ForCausalLM.from_pretrained(str(source))
    assert reloaded.state_dict().keys() == expected.state_dict().keys()
    for name, ref_tensor in expected.state_dict().items():
        assert torch.equal(reloaded.state_dict()[name], ref_tensor), f"mismatch on {name}"


@pytest.mark.requires_device
def test_logits_check_catches_swapped_routed_experts(tmp_path, expect_error):
    """Negative control: swapping two routed experts across routing groups trips the ULP bound."""
    import safetensors.numpy as safetensors_numpy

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
    tokens = ttml.autograd.Tensor.from_numpy(
        ids.astype(np.uint32).reshape(1, 1, 1, SEQ),
        ttnn.Layout.ROW_MAJOR,
        ttnn.DataType.UINT32,
    )
    actual = model(tokens, None).to_numpy(ttnn.DataType.FLOAT32).reshape(SEQ, VOCAB)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    with expect_error(AssertionError, "swapped experts"):
        assert_within_bf16_ulp(
            actual,
            expected,
            "swapped experts",
            LOGITS_MAX_ULP,
            LOGITS_P99_ULP,
            p99_floor_binades=0,
        )
