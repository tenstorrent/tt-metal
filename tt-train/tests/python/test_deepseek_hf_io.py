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
  - live ``hf.export`` and offline ``hf.export_from_checkpoint`` round-trips.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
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
    hf_deepseek,
    ttml_deepseek_config,
)
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.formats import (
    TensorRef,
    WeightRule,
    apply_to_target,
    apply_to_ttml,
    check_canonical_shape,
)
from ttml.formats import hf
from ttml.formats.hf import HfCheckpoint, HfSpec, LoadResult
from ttml.models.deepseek import (
    DeepSeek,
    DeepSeekConfig,
    load_from_safetensors,
    patch_hf_config,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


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


def test_sparse_ep_spec_infers_ep_size_from_parameter_names(tmp_path, monkeypatch, expect_error):
    """Device-free: offline export infers EP=2 from 2 local w_gate_{0,1} params for 4 routed experts."""
    from types import SimpleNamespace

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

    # Dense MoE inferred directly from parameter names even if config.moe_type == "sparse_ep".
    dense_spec = DeepSeek.hf_spec(cfg, ["DeepSeek/blocks/1/ffn/experts/0/w1/weight"])
    assert "DeepSeek/blocks/1/ffn/experts/0/w1/weight" in dense_spec.ttml_names
    assert "DeepSeek/blocks/1/ffn/w_gate_0" not in dense_spec.ttml_names

    # n_shared_experts=0 omits shared_experts rules.
    no_shared_spec = DeepSeek.hf_spec(ttml_deepseek_config(n_shared_experts=0))
    assert not any("shared_experts" in n for n in no_shared_spec.ttml_names)

    # Mesh-based EP resolution matches SparseMoEEP: use_tp=False, moe_axis_name=None on a "tp" mesh uses EP=2,
    # explicit moe_axis_name="ep" uses that axis, and non-divisible EP axis size raises ValueError.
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
    # respects config.rms_norm_eps, syncs norm_topk_prob=True, clears YaRN rope_scaling/rope_parameters,
    # refuses rope_interleave=False, and writes q_lora_rank=None when 0.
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
    with expect_error(ValueError, "attention_bias=True"):
        patch_hf_config(cfg, {"attention_bias": True})

    no_qlora_dict: dict = {}
    patch_hf_config(ttml_deepseek_config(q_lora_rank=0), no_qlora_dict)
    assert "q_lora_rank" in no_qlora_dict and no_qlora_dict["q_lora_rank"] is None
    assert "tie_word_embeddings" not in no_qlora_dict
    assert "rms_norm_eps" not in no_qlora_dict
    assert "norm_topk_prob" not in no_qlora_dict
    assert transformers.DeepseekV3Config(**no_qlora_dict).q_lora_rank is None
    assert callable(DeepSeek.hf_spec(cfg).patch_hf_config)

    # PEP 562 __dir__ / LoadResult parity and ranks= forwarding on load_from_safetensors.
    import ttml.models.deepseek.hf_format as deepseek_hf_mod

    assert "LoadResult" in dir(deepseek_hf_mod) and deepseek_hf_mod.LoadResult is LoadResult
    load_calls: list[tuple] = []
    monkeypatch.setattr(hf, "load", lambda m, p, **kw: load_calls.append((m, p, kw)) or "ok")
    fake_model = SimpleNamespace()
    assert load_from_safetensors(fake_model, tmp_path, ranks=[0]) == "ok"
    assert load_from_safetensors(fake_model, tmp_path, cfg, ranks=[0]) == "ok"
    assert load_calls == [
        (fake_model, tmp_path, {"ranks": [0]}),
        (fake_model, tmp_path, {"spec": (type(fake_model), cfg), "ranks": [0]}),
    ]

    # prepare_load coverage check: allows mapped _expert_bias (not in role=="param" parameter_names) and rejects
    # uncovered role=="param" entries (e.g. a 1-layer config applied to a 2-layer model).
    full_spec = DeepSeek.hf_spec(cfg)
    assert full_spec.prepare_load is not None
    param_only_names = frozenset(n for n in full_spec.ttml_names if not n.endswith("/_expert_bias"))
    with HfCheckpoint(tmp_path) as ckpt:
        assert full_spec.prepare_load(ckpt, param_only_names, full_spec) is None
        one_layer_spec = DeepSeek.hf_spec(DeepSeekConfig(**{**cfg.__dict__, "n_layers": 1}))
        assert one_layer_spec.prepare_load is not None
        with expect_error(RuntimeError, "no rule feeds.*DeepSeek/blocks/1/"):
            one_layer_spec.prepare_load(ckpt, param_only_names, one_layer_spec)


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

    # Missing or mis-shaped mapped buffer fails upfront before FSDP reshard / device writes; mock gates buffer on include_buffers.
    monkeypatch.setattr(
        dcp,
        "model_parameter_aliases",
        lambda _m, include_buffers=False: (
            ("M/w",),
            {"M/w": "M/w", **({"M/ffn/_expert_bias": "M/ffn/_expert_bias"} if include_buffers else {})},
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


def test_hf_load_export_and_offline_export_mapped_buffers_device_free(tmp_path, monkeypatch, expect_error):
    """Device-free: positive & negative runtime coverage for mapped/unmapped buffers in hf.load, hf.export, and
    hf.export_from_checkpoint (including tied buffer aliases, optimizer entries, and float32 master weights + bf16 buffer).
    """
    from contextlib import ExitStack
    from types import SimpleNamespace

    import ml_dtypes
    import safetensors.numpy as safetensors_numpy

    label_2d = dcp.Label.normalized([dcp.Placement.replicate()], [1], [(0,)], rank=4)
    w_arr = np.arange(8, dtype=np.float32).reshape(4, 2)
    bias_arr = np.array([0.25, -0.5, 0.75, -1.0], dtype=np.float32)

    def _info(key: str, shape: tuple[int, ...], *, dtype: str = "F32", role: str = "param", live_keys=None):
        return dcp.TensorInfo(
            key=f"model/{key}",
            role=role,
            dtype=dtype,
            layout="TILE",
            label=label_2d,
            local_shape=shape,
            transform=dcp.Identity(),
            live_keys=live_keys or (f"model/{key}",),
            tp_split=(1,) * len(shape),
        )

    def _entry(key: str, shape: tuple[int, ...], *, dtype: str = "F32", role: str = "param", live_keys=None):
        return dcp.Entry(
            key=key,
            role=role,
            dtype=dtype,
            layout="TILE",
            global_shape=shape,
            canonical_shape=shape,
            transform=dcp.Identity(),
            label=label_2d,
            tp_split=(1,) * len(shape),
            chunks=[],
            live_keys=live_keys or (f"model/{key}",),
        )

    # --- 1. Positive hf.load with mapped buffer (via tied alias) + unmapped non-float buffer ---
    ckpt_dir = tmp_path / "buf_hf_ckpt"
    ckpt_dir.mkdir()
    safetensors_numpy.save_file({"w.weight": w_arr, "bias": bias_arr}, str(ckpt_dir / "model.safetensors"))

    fake_model = SimpleNamespace()
    load_infos = {
        "M/w": _info("M/w", (1, 1, 4, 2), dtype="F32", role="param"),
        "M/buf": _info(
            "M/buf", (1, 1, 1, 4), dtype="BF16", role="buffer", live_keys=("model/M/buf", "model/M/buf_alias")
        ),
        "M/_token_counts": _info("M/_token_counts", (1, 1, 1, 4), dtype="U32", role="buffer"),
    }
    alias_calls: list[bool] = []
    assign_roles: list[tuple[str, ...]] = []
    streamed: dict[str, np.ndarray] = {}

    def _fake_aliases(_m, *, include_buffers=False):
        alias_calls.append(include_buffers)
        mapping = {"M/w": "M/w"}
        if include_buffers:
            mapping.update({"M/buf": "M/buf", "M/buf_alias": "M/buf", "M/_token_counts": "M/_token_counts"})
        return ("M/w",), mapping

    def _fake_assign_stream(_m, prepare, *, roles=None, wording=None, ranks=None):
        assign_roles.append(tuple(roles or ()))
        with ExitStack() as stack:
            plan = prepare(stack)
            plan.validate_model(load_infos)
            for name, arr in plan.stream():
                streamed[name] = arr.copy()
        return tuple(plan.target_names)

    monkeypatch.setattr(dcp, "model_parameter_aliases", _fake_aliases)
    monkeypatch.setattr(dcp, "assign_canonical_stream", _fake_assign_stream)

    spec_alias_buf = HfSpec(
        rules=(
            WeightRule.one_to_one("M/w", "w.weight", (4, 2)),
            WeightRule.one_to_one("M/buf_alias", "bias", (4,)),
        )
    )
    res = hf.load(fake_model, ckpt_dir, spec=spec_alias_buf)
    assert alias_calls == [True]
    assert assign_roles == [("param", "buffer")]
    assert res.loaded == ("M/w", "M/buf")
    assert res.left_at_init == ()
    assert res.unused == ()
    np.testing.assert_array_equal(streamed["M/w"], w_arr)
    np.testing.assert_array_equal(streamed["M/buf"], bias_arr.reshape(1, 4))

    # Mapped non-float buffer is rejected by validate_model.
    load_infos["M/buf"] = _info(
        "M/buf", (1, 1, 1, 4), dtype="U32", role="buffer", live_keys=("model/M/buf", "model/M/buf_alias")
    )
    with expect_error(ValueError, "M/buf: hf.load supports"):
        hf.load(fake_model, ckpt_dir, spec=spec_alias_buf)

    # --- 2. hf.export with mapped buffer + unmapped non-float buffer + master_dtype float32 ---
    seen_spec_names: list[tuple[str, ...]] = []
    seen_export_roles: list[tuple[str, ...]] = []
    export_infos = {
        "M/w": _info("M/w", (1, 1, 4, 2), dtype="F32", role="param"),
        "M/buf": _info("M/buf", (1, 1, 1, 4), dtype="BF16", role="buffer"),
        "M/_token_counts": _info("M/_token_counts", (1, 1, 1, 4), dtype="U32", role="buffer"),
    }
    monkeypatch.setattr(
        dcp, "inspect_model", lambda _m, roles=None: (seen_export_roles.append(tuple(roles or ())) or export_infos)
    )

    def _fake_canon_params(_m, *, names=None, roles=None, preserve_order=False):
        seen_export_roles.append(tuple(roles or ()))
        data = {
            "M/w": w_arr.reshape(1, 1, 4, 2),
            "M/buf": bias_arr.astype(ml_dtypes.bfloat16).reshape(1, 1, 1, 4),
        }
        for k in names:
            yield k, data[k]

    monkeypatch.setattr(dcp, "canonical_parameters", _fake_canon_params)

    def _spec_fn(names):
        seen_spec_names.append(tuple(names))
        return HfSpec(
            rules=(
                WeightRule.one_to_one("M/w", "w.weight", (4, 2)),
                WeightRule.one_to_one("M/buf", "bias", (4,)),
            )
        )

    # master_dtype=float32 params + BF16 mapped buffer + unmapped U32 buffer exports cleanly as float32 with dtype=None.
    live_out = hf.export(fake_model, tmp_path / "live_f32_buf", spec=_spec_fn)
    assert seen_spec_names == [("M/w",)]
    assert seen_export_roles == [("param", "buffer"), ("param", "buffer")]
    written = read_safetensors_dir(live_out)
    assert written["w.weight"].dtype == np.float32 and written["bias"].dtype == np.float32
    np.testing.assert_array_equal(written["w.weight"], w_arr)
    np.testing.assert_array_equal(written["bias"], bias_arr.astype(ml_dtypes.bfloat16).astype(np.float32))

    # Narrowing a float32 mapped buffer into bfloat16 params must still refuse default dtype=None.
    export_infos["M/w"] = _info("M/w", (1, 1, 4, 2), dtype="BF16", role="param")
    export_infos["M/buf"] = _info("M/buf", (1, 1, 1, 4), dtype="F32", role="buffer")
    with expect_error(ValueError, "parameters and mapped buffers are stored as bfloat16, float32"):
        hf.export(fake_model, tmp_path / "live_narrow_err", spec=_spec_fn)

    # --- 3. hf.export_from_checkpoint with mapped buffer (via live_keys alias), unmapped buffer & optimizer entries ---
    dcp_dir = tmp_path / "dcp_buf_ckpt"
    dcp_dir.mkdir()
    entries = {
        "model/M/w": _entry("model/M/w", (1, 1, 4, 2), dtype="F32", role="param"),
        "model/M/buf": _entry(
            "model/M/buf",
            (1, 1, 1, 4),
            dtype="BF16",
            role="buffer",
            live_keys=("model/M/buf", "model/M/buf_alias"),
        ),
        "model/M/_token_counts": _entry("model/M/_token_counts", (1, 1, 1, 4), dtype="U32", role="buffer"),
        "optimizer/M/w/exp_avg": _entry("optimizer/M/w/exp_avg", (1, 1, 4, 2), dtype="F32", role="optimizer_state"),
    }
    (dcp_dir / "index.json").write_text(
        json.dumps(dcp.Index(checkpoint_id="t", world={}, files=[], entries=entries, scalars={}).to_json())
    )

    iter_calls: list[tuple[str | None, list[str]]] = []

    def _fake_iter_canonical(path, prefix="model/", role=None, names=None, preserve_order=False, index=None):
        iter_calls.append((role, list(names)))
        data = {
            "M/w": w_arr.reshape(1, 1, 4, 2),
            "M/buf_alias": bias_arr.astype(ml_dtypes.bfloat16).reshape(1, 1, 1, 4),
        }
        for k in names:
            yield k, data[k]

    monkeypatch.setattr(dcp, "iter_canonical", _fake_iter_canonical)

    # Mapped buffer (referenced by tied live_key alias) passes role=None and widens BF16 buffer into F32 params.
    off_buf_out = hf.export_from_checkpoint(dcp_dir, spec_alias_buf, tmp_path / "off_buf_out")
    assert iter_calls == [(None, ["M/buf_alias", "M/w"])]
    off_written = read_safetensors_dir(off_buf_out)
    assert off_written["w.weight"].dtype == np.float32 and off_written["bias"].dtype == np.float32
    np.testing.assert_array_equal(off_written["bias"], bias_arr.astype(ml_dtypes.bfloat16).astype(np.float32))

    # Param-only spec (with unmapped buffers & optimizer state in checkpoint) keeps role="param".
    iter_calls.clear()
    param_only_spec = HfSpec(rules=(WeightRule.one_to_one("M/w", "w.weight", (4, 2)),))
    hf.export_from_checkpoint(dcp_dir, param_only_spec, tmp_path / "off_param_only")
    assert iter_calls == [("param", ["M/w"])]

    # Non-float mapped buffer in checkpoint fails before creating out_dir.
    entries["model/M/buf"] = _entry(
        "model/M/buf", (1, 1, 1, 4), dtype="U32", role="buffer", live_keys=("model/M/buf", "model/M/buf_alias")
    )
    (dcp_dir / "index.json").write_text(
        json.dumps(dcp.Index(checkpoint_id="t", world={}, files=[], entries=entries, scalars={}).to_json())
    )
    bad_out = tmp_path / "off_bad_buf"
    with expect_error(ValueError, "saved as U32"):
        hf.export_from_checkpoint(dcp_dir, spec_alias_buf, bad_out)
    assert not bad_out.exists()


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
