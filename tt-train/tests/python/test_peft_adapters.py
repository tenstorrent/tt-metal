# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PEFT LoRA adapter export, spec/layer mapping, and target-module tests.

Device-free tests cover ``LoraLayer`` invariants, ``lora_to_peft`` (including host-only parity against real
``peft.PeftModel.from_pretrained(...).merge_and_unload()``), ``adapter_config``, ``lora_targets``, ``lora_layers``,
and ``export_peft`` validation/dtype/atomic-install guards. Device tests verify ``export_peft`` logit parity against
``transformers`` + ``peft`` on Llama, Qwen3 (attention + MLP), and TP=2 Llama.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from dcp_test_helpers import make_fake_tensor_info
from hf_io_test_helpers import hf_qwen3, ttml_causal_logits, ttml_qwen3_config
from llama_safetensors_helpers import (
    MODEL_HEAD_DIM,
    N_HEADS,
    N_KV_HEADS,
    e2e_config,
    hf_llama,
    hf_tensors,
    write_hf_checkpoint,
)
from lora_test_helpers import assert_same_adapter_dir, block_diagonal_mask, grad_to_numpy, randomize_adapters
from ttml.common.utils import build_causal_mask
from ttml.formats import CustomTransform, FormatSpec, RopePermute, TensorRef, WeightRule, apply_to_ttml
from ttml.formats.peft import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    LoraLayer,
    adapter_config,
    export_peft,
    lora_layers,
    lora_targets,
    lora_to_peft,
    peft_keys,
)
from ttml.formats.peft._spec import _lora_layers
from ttml.modules import LoraBlocks, LoraConfig, LoraModel

RANK = 4


def _qkv_layer(
    adapted: tuple[bool, ...] = (True, True, True),
    shared: bool = False,
    rank: int = RANK,
    scaling: float = 2.0,
) -> LoraLayer:
    # head_dim=8 so RopePermute is not self-inverse (catches forward vs. inverse bugs).
    rule = WeightRule.fuse(
        "x/weight",
        (
            TensorRef("m.q_proj.weight", (16, 6), (RopePermute(2),)),
            TensorRef("m.k_proj.weight", (8, 6), (RopePermute(1),)),
            TensorRef("m.v_proj.weight", (8, 6)),
        ),
    )
    return LoraLayer("x/lora_A", "x/lora_B", rule, adapted, shared, rank, scaling)


def _small_llama_spec(*, root: str | None = None, **overrides) -> FormatSpec:
    from ttml.models.llama import Llama, LlamaConfig

    cfg = {
        "hidden_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "vocab_size": 64,
        **overrides,
    }
    return Llama.hf_spec(LlamaConfig(**cfg), root=root)


def _fake_lora_module(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    w_shape: tuple[int, ...] = (1, 1, 64, 64),
    *,
    rank: int | None = RANK,
    scaling: float = 2.0,
    blocks: LoraBlocks | None = None,
    requires_grad: bool = True,
):
    a_t = SimpleNamespace(shape=lambda: list(a_shape), get_requires_grad=lambda: requires_grad)
    b_t = SimpleNamespace(shape=lambda: list(b_shape), get_requires_grad=lambda: requires_grad)
    w_t = SimpleNamespace(shape=lambda: list(w_shape), get_requires_grad=lambda: False)
    attrs = dict(
        lora_A=SimpleNamespace(tensor=a_t),
        lora_B=SimpleNamespace(tensor=b_t),
        weight=SimpleNamespace(tensor=w_t),
        scaling=scaling,
        blocks=blocks,
    )
    if rank is not None:
        attrs["rank"] = rank
    return SimpleNamespace(**attrs)


def test_lora_layer_invariants_and_normalization(expect_error):
    rule = _qkv_layer().rule
    with expect_error(ValueError, "rule target count"):
        LoraLayer("a", "b", rule, (True, False), False, RANK, 2.0)
    with expect_error(ValueError, "at least one projection"):
        LoraLayer("a", "b", rule, (False, False, False), False, RANK, 2.0)
    with expect_error(ValueError, "positive"):
        LoraLayer("a", "b", rule, (True, False, True), False, 0, 2.0)
    with expect_error(ValueError, "finite"):
        LoraLayer("a", "b", rule, (True, False, True), False, RANK, float("nan"))
    with expect_error(ValueError, "finite"):
        LoraLayer("a", "b", rule, (True, False, True), False, RANK, 10**400)
    with expect_error(TypeError, "must be a str"):
        LoraLayer(123, "b", rule, (True, False, True), False, RANK, 2.0)  # type: ignore[arg-type]
    with expect_error(ValueError, "more than row blocks"):
        LoraLayer("a", "b", WeightRule.one_to_one("x/weight", "m.norm.weight", (16,)), (True,), True, RANK, 2.0)
    with expect_error(ValueError, "more than row blocks"):
        LoraLayer("a", "b", WeightRule.one_to_one("x/weight", "m.w.weight", (2, 16, 8)), (True,), True, RANK, 2.0)

    # NumPy scalar rank/scaling normalize to JSON-serializable Python int/float.
    np_layer = LoraLayer("a", "b", rule, (True, False, True), False, np.int64(4), np.float32(2.0))
    assert type(np_layer.rank) is int and type(np_layer.scaling) is float
    assert json.loads(json.dumps(adapter_config([np_layer], "base")))["r"] == 4


def test_lora_to_peft_per_projection_and_shared_a():
    rng = np.random.default_rng(0)
    layer = _qkv_layer(adapted=(True, False, True))
    a = rng.standard_normal((2 * RANK, 6)).astype(np.float32)
    b = rng.standard_normal((32, RANK)).astype(np.float32)
    b[16:24] = 0.0  # k is not adapted
    tensors = lora_to_peft(a, b, layer)
    assert sorted(tensors) == sorted([*peft_keys("m.q_proj.weight"), *peft_keys("m.v_proj.weight")])
    q_a, q_b = peft_keys("m.q_proj.weight")
    v_a, v_b = peft_keys("m.v_proj.weight")
    np.testing.assert_array_equal(tensors[q_a], a[:RANK])
    np.testing.assert_array_equal(tensors[q_b], RopePermute(2).inverse_np(b[:16]))
    np.testing.assert_array_equal(tensors[v_a], a[RANK:])
    np.testing.assert_array_equal(tensors[v_b], b[24:])

    # Shared-A copies A to every adapted projection.
    shared = _qkv_layer(shared=True)
    a_shared = rng.standard_normal((RANK, 6)).astype(np.float32)
    b_shared = rng.standard_normal((32, RANK)).astype(np.float32)
    shared_tensors = lora_to_peft(a_shared, b_shared, shared)
    for name in ("m.q_proj.weight", "m.k_proj.weight", "m.v_proj.weight"):
        np.testing.assert_array_equal(shared_tensors[peft_keys(name)[0]], a_shared)


def test_lora_to_peft_matches_peft_merge_and_unload_on_host(tmp_path):
    """Host-only end-to-end check against real ``peft`` + ``transformers``: ``lora_to_peft`` + ``adapter_config`` ->
    ``PeftModel.from_pretrained(...).merge_and_unload()`` produces the exact same merged weights (including
    ``RopePermute`` and per-projection fused blocks) as ``W_ttml + scaling * B_bd @ A``."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft_lib = pytest.importorskip("peft")
    from safetensors.numpy import save_file

    torch.manual_seed(0)
    hf_cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    hf_model = transformers.LlamaForCausalLM(hf_cfg).eval()
    base_state = {k: v.detach().cpu().numpy().copy() for k, v in hf_model.state_dict().items()}
    base_dir = tmp_path / "base"
    hf_model.save_pretrained(base_dir)

    spec = _small_llama_spec()
    targets = ["q_proj", "v_proj", "o_proj", "gate_proj"]
    scaling = 8.0 / RANK
    rng = np.random.default_rng(42)

    layers: list[LoraLayer] = []
    peft_tensors: dict[str, np.ndarray] = {}
    expected_ttml: dict[str, np.ndarray] = {}
    for rule in spec.rules:
        if len(rule.ttml.tensors) != 1:
            continue
        adapted = tuple(ref.name.removesuffix(".weight").rsplit(".", 1)[-1] in targets for ref in rule.target.tensors)
        if not any(adapted):
            continue
        key = rule.ttml.tensors[0].name
        prefix = key[: -len("/weight")]
        shared = len(rule.target.tensors) == 1
        layer = LoraLayer(f"{prefix}/lora_A", f"{prefix}/lora_B", rule, adapted, shared, RANK, scaling)
        layers.append(layer)

        rows = tuple(ref.shape[0] for ref in rule.target.tensors)
        in_features = rule.target.tensors[0].shape[1]
        slots = 1 if shared else sum(adapted)
        a = rng.standard_normal((slots * RANK, in_features)).astype(np.float32) * 0.1
        b = rng.standard_normal((sum(rows), RANK)).astype(np.float32) * 0.1
        offset = 0
        for r, has in zip(rows, adapted, strict=True):
            if not has:
                b[offset : offset + r] = 0.0
            offset += r

        peft_tensors.update(lora_to_peft(a, b, layer))
        w_base = apply_to_ttml({ref.name: base_state[ref.name] for ref in rule.target.tensors}, rule)[key]
        if shared:
            expected_ttml[key] = w_base + scaling * (b @ a)
        else:
            b_bd = np.tile(b, (1, slots)) * block_diagonal_mask(rows, adapted, RANK)
            expected_ttml[key] = w_base + scaling * (b_bd @ a)

    assert len(layers) == 6  # 2 layers x (qkv_linear, out_linear, gate_up)
    adapter_dir = tmp_path / "exported_adapter"
    adapter_dir.mkdir()
    save_file(peft_tensors, str(adapter_dir / ADAPTER_WEIGHTS_NAME), metadata={"format": "pt"})
    cfg = adapter_config(layers, str(base_dir), spec=spec)
    (adapter_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    reloaded = transformers.LlamaForCausalLM.from_pretrained(base_dir, dtype=torch.float32).eval()
    merged = peft_lib.PeftModel.from_pretrained(reloaded, adapter_dir).merge_and_unload()
    merged_state = {k: v.detach().cpu().numpy() for k, v in merged.state_dict().items()}

    for layer in layers:
        key = layer.rule.ttml.tensors[0].name
        w_base = apply_to_ttml({ref.name: base_state[ref.name] for ref in layer.rule.target.tensors}, layer.rule)[key]
        w_merged = apply_to_ttml({ref.name: merged_state[ref.name] for ref in layer.rule.target.tensors}, layer.rule)[
            key
        ]
        assert np.linalg.norm(w_merged - w_base) > 1e-3, f"{key}: premise that adapter moves weights"
        np.testing.assert_allclose(expected_ttml[key], w_merged, rtol=1e-5, atol=1e-5, err_msg=key)


def test_shapes_and_unadapted_rows_are_checked(expect_error):
    layer = _qkv_layer()
    with expect_error(ValueError, "x/lora_B"):
        lora_to_peft(np.zeros((3 * RANK, 6)), np.zeros((31, RANK)), layer)
    with expect_error(ValueError, "x/lora_A"):
        lora_to_peft(np.zeros((2 * RANK, 6)), np.zeros((32, RANK)), layer)
    # Wrong in_features, 1-D tensor, and non-unit leading dims are refused.
    with expect_error(ValueError, "x/lora_A"):
        lora_to_peft(np.zeros((3 * RANK, 99)), np.zeros((32, RANK)), layer)
    with expect_error(ValueError, "2-D"):
        lora_to_peft(np.zeros((3 * RANK,)), np.zeros((32, RANK)), layer)
    with expect_error(ValueError, "2-D"):
        lora_to_peft(np.zeros((2, 3 * RANK, 6)), np.zeros((32, RANK)), layer)
    # Non-zero rows in an unadapted block indicate a target_modules mismatch and must not be silently dropped.
    partial = _qkv_layer(adapted=(True, False, True))
    b_bad = np.zeros((32, RANK), dtype=np.float32)
    b_bad[16, 0] = 1.0
    with expect_error(ValueError, "non-zero"):
        lora_to_peft(np.zeros((2 * RANK, 6), dtype=np.float32), b_bad, partial)


def test_the_adapter_config_is_what_peft_writes(expect_error):
    config = adapter_config([_qkv_layer()], "meta-llama/Llama-3.2-1B")
    assert config["peft_type"] == "LORA" and config["r"] == RANK and config["lora_alpha"] == 8
    assert config["base_model_name_or_path"] == "meta-llama/Llama-3.2-1B"
    assert config["target_modules"] == ["k_proj", "q_proj", "v_proj"]
    assert config["rank_pattern"] == {} and config["alpha_pattern"] == {}

    # Adapting a subset of layers in spec must emit full module paths, not short leaf names.
    spec = _small_llama_spec()
    o0_rule = next(r for r in spec.rules if r.ttml.tensors[0].name.endswith("blocks/0/attention/out_linear/weight"))
    o0_layer = LoraLayer("m/b0/lora_A", "m/b0/lora_B", o0_rule, (True,), True, RANK, 2.0)
    partial_cfg = adapter_config([o0_layer], "base", spec=spec)
    assert partial_cfg["target_modules"] == ["model.layers.0.self_attn.o_proj"]

    # Scaling comparison uses math.isclose rather than bucket rounding; use_rslora round-trips cleanly (including
    # non-square ranks where scaling * sqrt(r) has floating-point dust around an integer).
    noisy = [_qkv_layer(scaling=0.50000000049), _qkv_layer(scaling=0.50000000051)]
    assert adapter_config(noisy, "base")["r"] == RANK
    rslora_layer = _qkv_layer(scaling=16.0 / (RANK**0.5))
    rslora_cfg = adapter_config([rslora_layer], "base", use_rslora=True)
    assert rslora_cfg["use_rslora"] is True and rslora_cfg["lora_alpha"] == 16
    r5_layer = _qkv_layer(rank=5, scaling=10.0 / (5**0.5))
    r5_cfg = adapter_config([r5_layer], "base", use_rslora=True)
    assert r5_cfg["lora_alpha"] == 10 and isinstance(r5_cfg["lora_alpha"], int)
    with expect_error(ValueError, "not finite"):
        adapter_config([_qkv_layer(scaling=1e308)], "base")
    with expect_error(ValueError, "not finite"):
        adapter_config([_qkv_layer(rank=10**400, scaling=1.0)], "base")
    with expect_error(ValueError, "not finite"):
        adapter_config([_qkv_layer(rank=10**400, scaling=1.0)], "base", use_rslora=True)

    with expect_error(TypeError, "LoraLayer"):
        adapter_config(["not_a_layer"], "base")  # type: ignore[list-item]
    with expect_error(ValueError, "mix ranks"):
        adapter_config([_qkv_layer(rank=4), _qkv_layer(rank=8)], "base")
    with expect_error(ValueError, "mix ranks"):
        adapter_config([_qkv_layer(scaling=1.0), _qkv_layer(scaling=2.0)], "base")
    with expect_error(ValueError, "non-empty"):
        adapter_config([], "base")
    with expect_error(TypeError, "lora_dropout"):
        adapter_config([_qkv_layer()], "base", lora_dropout=True)  # type: ignore[arg-type]
    with expect_error(ValueError, "finite"):
        adapter_config([_qkv_layer()], "base", lora_dropout=float("nan"))
    with expect_error(ValueError, "finite"):
        adapter_config([_qkv_layer()], "base", lora_dropout=10**400)
    with expect_error(ValueError, "lora_dropout"):
        adapter_config([_qkv_layer()], "base", lora_dropout=1.0)
    with expect_error(TypeError, "use_rslora"):
        adapter_config([_qkv_layer()], "base", use_rslora=1)  # type: ignore[arg-type]


def test_lora_targets_give_fused_layers_an_adapter_per_projection(expect_error):
    from ttml.models import WeightTyingType
    from ttml.models.nanogpt import NanoGPT, NanoGPTConfig

    spec = _small_llama_spec()
    targets, blocks = lora_targets(spec, ["q_proj", "v_proj", "o_proj"])
    assert r"^blocks\.0\.attention\.qkv_linear$" in targets and r"^blocks\.1\.attention\.out_linear$" in targets
    assert blocks[r"^blocks\.0\.attention\.qkv_linear$"] == LoraBlocks((64, 32, 32), (True, False, True))
    with expect_error(ValueError, "name all of them or none"):
        lora_targets(spec, ["q_proj"], per_projection=False)
    with expect_error(ValueError, "no HF projections named"):
        lora_targets(spec, ["c_attn"])
    with expect_error(TypeError, "hf_modules"):
        lora_targets(spec, "q_proj")
    with expect_error(ValueError, "non-empty"):
        lora_targets(spec, [])

    # Embeddings (tied or untied) cannot use linear PEFT lora_A/lora_B adapters.
    for tying in (WeightTyingType.Enabled, WeightTyingType.Disabled):
        emb_spec = _small_llama_spec(num_hidden_layers=1, weight_tying=tying)
        with expect_error(ValueError, "embedding"):
            lora_targets(emb_spec, ["embed_tokens"])

    # Transposed Conv1D weights (GPT-2) and arbitrary CustomTransform rules cannot hold a PEFT adapter.
    gpt2_spec = NanoGPT.hf_spec(NanoGPTConfig(vocab_size=64, block_size=32, n_embd=64, n_layer=1, n_head=2))
    with expect_error(ValueError, "more than row blocks"):
        lora_targets(gpt2_spec, ["c_attn"])

    custom_spec = FormatSpec(
        (
            WeightRule.one_to_one(
                "M/fc/weight",
                "m.q_proj.weight",
                (4, 4),
                transforms=(CustomTransform(lambda x: x, lambda x: x),),
            ),
        )
    )
    with expect_error(ValueError, "more than row blocks"):
        lora_targets(custom_spec, ["q_proj"])

    # Stacked MoE raw routed-expert parameters (no /weight) are refused cleanly, while qualified HF names target
    # specific linear layers without touching raw stacked parameters.
    stacked_spec = FormatSpec(
        (
            WeightRule.one_to_one("M/blocks/0/ffn/w1/weight", "model.layers.0.mlp.gate_proj.weight", (64, 64)),
            WeightRule.one_to_one(
                "M/blocks/1/ffn/shared_experts/w3/weight",
                "model.layers.1.mlp.shared_experts.up_proj.weight",
                (32, 64),
            ),
            WeightRule.fuse(
                "M/blocks/1/ffn/w_gate_0",
                (
                    TensorRef("model.layers.1.mlp.experts.0.gate_proj.weight", (32, 64)),
                    TensorRef("model.layers.1.mlp.experts.1.gate_proj.weight", (32, 64)),
                ),
                combine="stack_dim0",
            ),
        )
    )
    with expect_error(ValueError, "more than row blocks"):
        lora_targets(stacked_spec, ["gate_proj"])
    q_targets, q_blocks = lora_targets(spec, ["model.layers.0.self_attn.q_proj", "model.layers.1.self_attn.v_proj"])
    assert q_targets == [r"^blocks\.0\.attention\.qkv_linear$", r"^blocks\.1\.attention\.qkv_linear$"]
    assert q_blocks[r"^blocks\.0\.attention\.qkv_linear$"] == LoraBlocks((64, 32, 32), (True, False, False))
    assert q_blocks[r"^blocks\.1\.attention\.qkv_linear$"] == LoraBlocks((64, 32, 32), (False, False, True))

    # Wrapped-root spec preserves wrapper child path cleanly and single-slash key without child module is refused.
    wrapped_spec = _small_llama_spec(root="Wrapper/backbone")
    w_targets, _ = lora_targets(wrapped_spec, ["o_proj"])
    assert r"^backbone\.blocks\.0\.attention\.out_linear$" in w_targets
    bare_spec = FormatSpec((WeightRule.one_to_one("x/weight", "m.q_proj.weight", (4, 4)),))
    with expect_error(ValueError, "child module path"):
        lora_targets(bare_spec, ["q_proj"])


def test_lora_layers_reads_canonical_rank_and_handles_empty_model(expect_error):
    spec = _small_llama_spec()
    empty_model = SimpleNamespace(parameters=lambda: {}, named_modules=lambda: [])
    with expect_error(ValueError, "no LoRA layers"):
        lora_layers(empty_model, spec)

    # Simulate an FSDP+TP LoraColumnParallelLinear whose local lora_B shard is halved on dim -1 (rank 8 -> local 4).
    a_name = "LoraModel/model/blocks/0/attention/qkv_linear/lora_A"
    b_name = "LoraModel/model/blocks/0/attention/qkv_linear/lora_B"
    no_rank_mod = _fake_lora_module(
        (1, 1, 16, 64),
        (1, 1, 64, 4),
        rank=None,
        blocks=LoraBlocks((64, 32, 32), (True, False, True)),
    )
    fake_model = SimpleNamespace(
        parameters=lambda: {a_name: no_rank_mod.lora_A.tensor, b_name: no_rank_mod.lora_B.tensor},
        named_modules=lambda: [("model.blocks.0.attention.qkv_linear", no_rank_mod)],
    )
    infos = {
        a_name: make_fake_tensor_info(a_name, (1, 1, 16, 64)),
        b_name: make_fake_tensor_info(b_name, (1, 1, 128, 8)),
    }
    assert _lora_layers(fake_model, spec, infos=infos)[0].rank == 8
    no_rank_mod.rank = 8
    assert lora_layers(fake_model, spec)[0].rank == 8

    # Non-empty model with no LoRA modules, unmapped layer, 2-segment key, ambiguous relative path, duplicate rule,
    # and LoraBlocks.rows mismatch are all refused cleanly.
    plain_model = SimpleNamespace(parameters=lambda: {"Llama/w": object()}, named_modules=lambda: [("w", object())])
    with expect_error(ValueError, "no LoRA layers"):
        lora_layers(plain_model, spec)

    unmapped_mod = _fake_lora_module((1, 1, RANK, 64), (1, 1, 64, RANK))
    unmapped_model = SimpleNamespace(
        parameters=lambda: {"LoraModel/model/extra/lora_A": unmapped_mod.lora_A.tensor},
        named_modules=lambda: [("model.extra", unmapped_mod)],
    )
    with expect_error(ValueError, "does not map"):
        lora_layers(unmapped_model, spec)

    two_seg_spec = FormatSpec((WeightRule.one_to_one("x/weight", "m.q_proj.weight", (64, 64)),))
    with expect_error(ValueError, "does not map"):
        lora_layers(unmapped_model, two_seg_spec)

    ambiguous_spec = FormatSpec(
        (
            WeightRule.one_to_one("A/sub/proj/weight", "m.a.weight", (64, 64)),
            WeightRule.one_to_one("B/sub/proj/weight", "m.b.weight", (64, 64)),
        )
    )
    ambig_model = SimpleNamespace(
        parameters=lambda: {"Wrap/sub/proj/lora_A": unmapped_mod.lora_A.tensor},
        named_modules=lambda: [("sub.proj", unmapped_mod)],
    )
    with expect_error(ValueError, "matches multiple rules"):
        lora_layers(ambig_model, ambiguous_spec)

    dup_model = SimpleNamespace(
        parameters=lambda: {a_name: no_rank_mod.lora_A.tensor, b_name: no_rank_mod.lora_B.tensor},
        named_modules=lambda: [
            ("model.blocks.0.attention.qkv_linear", no_rank_mod),
            ("model.blocks.0.attention.qkv_linear", no_rank_mod),
        ],
    )
    with expect_error(ValueError, "maps to the same spec rule"):
        lora_layers(dup_model, spec)

    bad_rows_mod = _fake_lora_module(
        (1, 1, 16, 64), (1, 1, 128, RANK), blocks=LoraBlocks((32, 64, 32), (True, False, True))
    )
    bad_rows_model = SimpleNamespace(
        parameters=lambda: {a_name: bad_rows_mod.lora_A.tensor, b_name: bad_rows_mod.lora_B.tensor},
        named_modules=lambda: [("model.blocks.0.attention.qkv_linear", bad_rows_mod)],
    )
    with expect_error(ValueError, "LoraBlocks rows"):
        lora_layers(bad_rows_model, spec)


def test_export_peft_guards_dtypes_overflow_and_atomic_overwrite(tmp_path, monkeypatch, expect_error):
    from safetensors.numpy import load_file

    spec = _small_llama_spec()
    # Non-rank-0 guard.
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
    monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: 2)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 1)
    with expect_error(RuntimeError, "rank 0 only"):
        export_peft(object(), spec, tmp_path / "out", "base")
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False)

    # Set up a single-layer fake model backed by monkeypatched DCP read hooks.
    a_name = "LoraModel/model/blocks/0/attention/out_linear/lora_A"
    b_name = "LoraModel/model/blocks/0/attention/out_linear/lora_B"
    mod = _fake_lora_module((1, 1, RANK, 64), (1, 1, 64, RANK))
    live_model = SimpleNamespace(
        parameters=lambda: {a_name: mod.lora_A.tensor, b_name: mod.lora_B.tensor},
        named_modules=lambda: [("model.blocks.0.attention.out_linear", mod)],
    )
    infos = {
        a_name: make_fake_tensor_info(a_name, (1, 1, RANK, 64)),
        b_name: make_fake_tensor_info(b_name, (1, 1, 64, RANK)),
    }
    arrays = {a_name: np.ones((RANK, 64), dtype=np.float32), b_name: np.full((64, RANK), 0.5, dtype=np.float32)}
    monkeypatch.setattr(dcp, "inspect_model", lambda _m, roles=("param",): infos)
    monkeypatch.setattr(dcp, "canonical_parameters", lambda _m, names: [(n, arrays[n]) for n in names])

    # Argument, spec.check_export(), dtype, out_dir collision, non-finite, and overflow guards fail before writing.
    with expect_error(ValueError, "lora_dropout"):
        export_peft(live_model, spec, tmp_path / "bad_drop", "base", lora_dropout=1.5)
    with expect_error(TypeError, "revision"):
        export_peft(live_model, spec, tmp_path / "bad_rev", "base", revision=123)  # type: ignore[arg-type]

    class _UnexportableSpec(FormatSpec):
        def check_export(self) -> None:
            raise ValueError("spec cannot be exported")

    with expect_error(ValueError, "spec cannot be exported"):
        export_peft(live_model, _UnexportableSpec(spec.rules), tmp_path / "bad_spec", "base")
    with expect_error(ValueError, "dtype"):
        export_peft(live_model, spec, tmp_path / "bad_none", "base", dtype=None)  # type: ignore[arg-type]
    with expect_error(ValueError, "dtype"):
        export_peft(live_model, spec, tmp_path / "bad_int", "base", dtype=np.int32)

    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("hi", encoding="utf-8")
    with expect_error(NotADirectoryError, "not a directory"):
        export_peft(live_model, spec, not_a_dir, "base")

    dir_collision = tmp_path / "dir_collision"
    (dir_collision / ADAPTER_CONFIG_NAME).mkdir(parents=True)
    with expect_error(IsADirectoryError, "cannot replace directory"):
        export_peft(live_model, spec, dir_collision, "base")

    for bad_val, label in ((np.nan, "nan"), (np.inf, "inf")):
        bad_a = arrays[a_name].copy()
        bad_a[0, 0] = bad_val
        monkeypatch.setattr(
            dcp, "canonical_parameters", lambda _m, names, ba=bad_a: [(a_name, ba), (b_name, arrays[b_name])]
        )
        with expect_error(ValueError, "non-finite"):
            export_peft(live_model, spec, tmp_path / label, "base")
        assert not (tmp_path / label).exists()

    ovf_a = np.full((RANK, 64), 1e5, dtype=np.float32)
    monkeypatch.setattr(dcp, "canonical_parameters", lambda _m, names: [(a_name, ovf_a), (b_name, arrays[b_name])])
    with expect_error(ValueError, "overflow"):
        export_peft(live_model, spec, tmp_path / "overflow", "base", dtype=np.float16)
    assert not (tmp_path / "overflow").exists()

    # Trainable non-LoRA parameter (e.g. bias or trainable_modules) is refused.
    bias_name = "LoraModel/model/blocks/0/attention/out_linear/bias"
    bias_t = SimpleNamespace(shape=lambda: [1, 1, 1, 64], get_requires_grad=lambda: True)
    biased_model = SimpleNamespace(
        parameters=lambda: {a_name: mod.lora_A.tensor, b_name: mod.lora_B.tensor, bias_name: bias_t},
        named_modules=lambda: [("model.blocks.0.attention.out_linear", mod)],
    )
    with expect_error(ValueError, "trainable non-LoRA"):
        export_peft(biased_model, spec, tmp_path / "live_bias", "base")

    # All three export dtypes write cleanly, and overwriting an existing directory replaces weights atomically.
    monkeypatch.setattr(dcp, "canonical_parameters", lambda _m, names: [(n, arrays[n]) for n in names])
    o_a_key = peft_keys("model.layers.0.self_attn.o_proj.weight")[0]
    for dt, tag in ((np.float32, "f32"), (np.float16, "f16"), (ml_dtypes.bfloat16, "bf16")):
        out = export_peft(live_model, spec, tmp_path / f"ok_{tag}", "base", dtype=dt)
        assert (out / ADAPTER_WEIGHTS_NAME).is_file() and (out / ADAPTER_CONFIG_NAME).is_file()
        assert load_file(str(out / ADAPTER_WEIGHTS_NAME))[o_a_key].dtype == np.dtype(dt)

    overwrite_dir = tmp_path / "overwrite"
    export_peft(live_model, spec, overwrite_dir, "base")
    arrays2 = {**arrays, a_name: np.full((RANK, 64), 2.0, dtype=np.float32)}
    monkeypatch.setattr(dcp, "canonical_parameters", lambda _m, names: [(n, arrays2[n]) for n in names])
    export_peft(live_model, spec, overwrite_dir, "base")
    np.testing.assert_array_equal(load_file(str(overwrite_dir / ADAPTER_WEIGHTS_NAME))[o_a_key], arrays2[a_name])


# ── Device: against transformers + peft ──


@pytest.fixture(autouse=True)
def _reset_graph_after_device_test(request):
    yield
    if request.node.get_closest_marker("requires_device") is not None:
        ttml.autograd.AutoContext.get_instance().reset_graph()


SEQ = 32
TARGETS = ["q_proj", "v_proj", "o_proj", "gate_proj"]

# Relative L2 tolerance on the BF16 adapter logit delta vs. float32 PEFT merge: passing BF16 runs sit around 1-3%,
# whereas skipping RopePermute or swapping fused blocks exceeds 50%.
MAX_DELTA_ERROR = 0.06


def _hf_logits(base_dir, auto_cls, ids, adapter_dir=None) -> np.ndarray:
    """HF's float32 logits for *ids*: the base model, or the base model with the adapter merged by ``peft``."""
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")

    model = auto_cls.from_pretrained(base_dir, dtype=torch.float32)
    if adapter_dir is not None:
        model = peft.PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    with torch.no_grad():
        return model.eval()(torch.from_numpy(ids)).logits[0].numpy()


def assert_adapter_matches_peft(model, lora, ids, base_dir, adapter_dir, auto_cls, base_logits) -> None:
    """``lora``'s logits move from the base model's (*base_logits*, ttml) as the ``peft`` merge moves HF's."""
    vocab = model.config.vocab_size
    moved = ttml_causal_logits(lora, ids, SEQ, vocab) - base_logits
    hf_base = _hf_logits(base_dir, auto_cls, ids)
    expected = _hf_logits(base_dir, auto_cls, ids, adapter_dir) - hf_base
    assert np.linalg.norm(expected) > 0.1 * np.linalg.norm(hf_base), "premise: the adapter moves the logits"
    error = np.linalg.norm(moved - expected) / np.linalg.norm(expected)
    assert error < MAX_DELTA_ERROR, f"the adapter's effect is {error:.1%} off the peft merge's"


def _base_logits(model, ids) -> np.ndarray:
    logits = ttml_causal_logits(model, ids, SEQ, model.config.vocab_size)
    model.train()
    return logits


def _llama(directory):
    from ttml.models.llama import Llama, LlamaConfig, load_from_safetensors

    hf_llama(directory, tied=False)
    model = Llama(LlamaConfig.from_hf(directory, max_position_embeddings=SEQ))
    load_from_safetensors(model, directory)
    return model, Llama.hf_spec(model.config, model.parameters())


@pytest.mark.requires_device
def test_a_llama_adapter_merged_by_peft_moves_the_logits_as_ttml_does(tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")

    base_dir, adapter_dir = tmp_path / "base", tmp_path / "adapter"
    model, spec = _llama(base_dir)
    ids = np.random.default_rng(7).integers(0, model.config.vocab_size, (1, SEQ))
    base_logits = _base_logits(model, ids)
    targets, blocks = lora_targets(spec, TARGETS)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=targets, target_blocks=blocks))
    randomize_adapters(lora, lora_layers(lora, spec), seed=3)
    export_peft(lora, spec, adapter_dir, base_model_name_or_path=str(base_dir))

    config = json.loads((adapter_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["target_modules"] == sorted(TARGETS)
    assert_adapter_matches_peft(model, lora, ids, base_dir, adapter_dir, transformers.LlamaForCausalLM, base_logits)


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "targets", [["q_proj", "k_proj", "v_proj", "down_proj"], ["gate_proj", "up_proj"]], ids=["attention", "mlp"]
)
def test_a_qwen3_adapter_merged_by_peft_moves_the_logits_as_ttml_does(tmp_path, targets):
    """The MLP case also pins that a wrapped projection is not skipped by the fused SwiGLU (forward and backward)."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from ttml.models.qwen3 import Qwen3, load_from_safetensors

    base_dir, adapter_dir = tmp_path / "base", tmp_path / "adapter"
    ids, _ = hf_qwen3(base_dir, tied=False)
    model = Qwen3(ttml_qwen3_config(tied=False))
    load_from_safetensors(model, base_dir, model.config)
    base_logits = _base_logits(model, ids)
    spec = Qwen3.hf_spec(model.config, model.parameters())
    target_modules, blocks = lora_targets(spec, targets)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=target_modules, target_blocks=blocks))
    layers = lora_layers(lora, spec)
    randomize_adapters(lora, layers, seed=5)
    export_peft(lora, spec, adapter_dir, base_model_name_or_path=str(base_dir))
    assert_adapter_matches_peft(model, lora, ids, base_dir, adapter_dir, transformers.Qwen3ForCausalLM, base_logits)

    # Verify backward reaches the wrapped LoRA projections (especially Qwen3MLP's SwiGLU fallback).
    lora.train()
    tokens = ttml.autograd.Tensor.from_numpy(
        ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
    )
    loss = ttml.ops.unary.mean(lora(tokens, build_causal_mask(SEQ, device=True)))
    loss.backward(False)
    params = lora.parameters()
    for layer in layers:
        for name in (layer.a, layer.b):
            grad = grad_to_numpy(params[name])
            assert np.all(np.isfinite(grad)) and np.any(grad != 0.0), f"{name}: non-finite or zero gradient"


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_a_tp_model_writes_the_adapter_a_single_device_one_does(tmp_path):
    """Shared-A adapters on the TP layers; the same canonical weights on a TP=2 and a replicated model."""
    from ttml.models import EmbeddingPlacement
    from ttml.models.llama import Llama, load_from_safetensors
    from ttml.parallel import TPStrategy

    source = tmp_path / "source"
    source.mkdir()
    write_hf_checkpoint(source, hf_tensors())
    adapters = {}
    arrays = None
    for strategy in (TPStrategy.TENSOR, TPStrategy.NONE):
        model = Llama(e2e_config(strategy, EmbeddingPlacement.Replicated))
        load_from_safetensors(model, source)
        spec = Llama.hf_spec(model.config, model.parameters())
        targets, blocks = lora_targets(spec, ["q_proj", "k_proj", "v_proj", "o_proj"], per_projection=False)
        lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=targets, target_blocks=blocks))
        layers = lora_layers(lora, spec)
        if arrays is None:
            arrays = randomize_adapters(lora, layers, seed=6)
        else:
            dcp.assign_canonical(lora, {name: np.asarray(a, dtype=np.float32) for name, a in arrays.items()})
        out = tmp_path / strategy.name
        export_peft(lora, spec, out, base_model_name_or_path="base")
        adapters[strategy] = out
    assert_same_adapter_dir(adapters[TPStrategy.NONE], adapters[TPStrategy.TENSOR])


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_a_b_whose_declared_rows_disagree_with_the_spec_is_refused(tmp_path, expect_error):
    """Under TP, B's rows are put back in order by the segments its layer declares, then cut by the spec's HF
    tensors. Declared as [k; q; v], the same row total, they would be cut wrong: export refuses."""
    from ttml.models import EmbeddingPlacement
    from ttml.models.llama import Llama, load_from_safetensors
    from ttml.parallel import TPStrategy

    source = tmp_path / "source"
    source.mkdir()
    write_hf_checkpoint(source, hf_tensors())
    model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.Replicated))
    load_from_safetensors(model, source)
    spec = Llama.hf_spec(model.config, model.parameters())
    target_modules, blocks = lora_targets(spec, ["q_proj", "k_proj", "v_proj"], per_projection=False)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=target_modules, target_blocks=blocks))

    q_rows, kv_rows = N_HEADS * MODEL_HEAD_DIM, N_KV_HEADS * MODEL_HEAD_DIM
    model.blocks[0].attention.qkv_linear.lora_B.checkpoint_layout = {"fused": (2, (kv_rows, q_rows, kv_rows))}

    with expect_error(ValueError, "disagree"):
        export_peft(lora, spec, tmp_path / "live", base_model_name_or_path="base")
    assert not (tmp_path / "live").exists()


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_a_tp_model_holds_an_adapter_per_projection(tmp_path):
    """Adapters per projection under TP (q and v of qkv, gate of gate/up), as PEFT has them."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from ttml.models.llama import Llama, LlamaConfig, load_from_safetensors
    from ttml.parallel import TPStrategy

    base_dir = tmp_path / "base"
    hf_llama(base_dir, tied=False)

    def build(strategy):
        model = Llama(LlamaConfig.from_hf(base_dir, max_position_embeddings=SEQ, tp_strategy=strategy))
        load_from_safetensors(model, base_dir)
        spec = Llama.hf_spec(model.config, model.parameters())
        target_modules, blocks = lora_targets(spec, TARGETS)
        lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=target_modules, target_blocks=blocks))
        return model, lora, spec

    device = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 3)

    arrays = None
    ids = None
    base_logits = None
    for strategy in (TPStrategy.NONE, TPStrategy.TENSOR):
        model, lora, spec = build(strategy)
        layers = lora_layers(lora, spec)
        assert not any(layer.shared_a for layer in layers if len(layer.rule.target.tensors) > 1), "premise"
        if ids is None:
            ids = np.random.default_rng(7).integers(0, model.config.vocab_size, (1, SEQ))
        if strategy is TPStrategy.TENSOR:
            base_logits = ttml_causal_logits(model, ids, SEQ, model.config.vocab_size, composer=composer)
        if arrays is None:
            arrays = randomize_adapters(lora, layers, seed=8)
        else:
            dcp.assign_canonical(lora, {name: np.asarray(a, dtype=np.float32) for name, a in arrays.items()})
        export_peft(lora, spec, tmp_path / strategy.name, base_model_name_or_path=str(base_dir))
    tp_dir = tmp_path / TPStrategy.TENSOR.name

    moved = ttml_causal_logits(model, ids, SEQ, model.config.vocab_size, composer=composer) - base_logits
    hf_base = _hf_logits(base_dir, transformers.LlamaForCausalLM, ids)
    expected = _hf_logits(base_dir, transformers.LlamaForCausalLM, ids, tp_dir) - hf_base
    assert np.linalg.norm(expected) > 0.1 * np.linalg.norm(hf_base), "premise: the adapter moves the logits"
    error = np.linalg.norm(moved - expected) / np.linalg.norm(expected)
    assert error < MAX_DELTA_ERROR, f"the TP adapters' effect is {error:.1%} off the peft merge's"
    assert_same_adapter_dir(tmp_path / TPStrategy.NONE.name, tp_dir)
