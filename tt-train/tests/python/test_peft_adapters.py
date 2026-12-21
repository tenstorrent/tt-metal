# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""LoRA adapters to and from HuggingFace PEFT (``ttml.formats.peft``).

The device-free tests pin the block math and validation contracts. The device tests merge an exported adapter with the
``peft`` library onto the ``transformers`` model, as the inference server does, and compare its logits with the ttml
LoRA model's: that is what pins the RoPE row maps of ``B`` and the per-projection split of fused layers.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
from dcp_test_helpers import make_fake_dcp_entry, make_fake_tensor_info
from hf_io_test_helpers import (
    hf_qwen3,
    ttml_causal_logits,
    ttml_qwen3_config,
)
from llama_safetensors_helpers import (
    MODEL_HEAD_DIM,
    N_HEADS,
    N_KV_HEADS,
    e2e_config,
    hf_llama,
    hf_tensors,
    write_hf_checkpoint,
)
from lora_test_helpers import block_diagonal_mask, lora_linear_reference_grads, swiglu_lora_reference
from ttml.common.utils import build_causal_mask
from ttml.formats import CustomTransform, FormatSpec, RopePermute, TensorRef, WeightRule, apply_to_ttml
from ttml.formats.peft import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    LoraLayer,
    _check_config,
    _lora_layers,
    _write_adapter,
    adapter_config,
    export_peft,
    export_peft_from_checkpoint,
    load_peft,
    lora_layers,
    lora_targets,
    lora_to_peft,
    peft_keys,
    peft_to_lora,
    with_peft_prefix,
)
from ttml.modules import LinearLayer, LoraBlocks, LoraConfig, LoraLinear, LoraModel

RANK = 4

# ── Device-free: the block math & validation contracts ──


def _qkv_layer(adapted=(True, True, True), shared=False, *, rank: int = RANK, scaling: float = 2.0) -> LoraLayer:
    rule = WeightRule.fuse(
        "x/weight",
        (
            TensorRef("m.q_proj.weight", (16, 6), transforms=(RopePermute(2),)),
            TensorRef("m.k_proj.weight", (8, 6), transforms=(RopePermute(1),)),
            TensorRef("m.v_proj.weight", (8, 6)),
        ),
    )
    return LoraLayer("x/lora_A", "x/lora_B", rule, adapted, shared, rank, scaling)


def _small_llama_spec(root: str | None = None):
    from ttml.models.llama import Llama, LlamaConfig

    return Llama.hf_spec(
        LlamaConfig(
            hidden_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            intermediate_size=64,
            vocab_size=64,
        ),
        root=root,
    )


def test_lora_blocks_validation(expect_error):
    assert LoraBlocks((32, 16), (True, False)).rows == (32, 16)
    with expect_error(ValueError, "positive"):
        LoraBlocks((-32, 96), (True, True))
    with expect_error(ValueError, "positive"):
        LoraBlocks((0, 64), (True, False))
    with expect_error(TypeError, "positive ints"):
        LoraBlocks((True, 32), (True, False))
    with expect_error(TypeError, "sequence of positive ints"):
        LoraBlocks({32, 16}, (True, False))  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of positive ints"):
        LoraBlocks(memoryview(b"ab"), (True, False))  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of bools"):
        LoraBlocks((32, 16), "TF")  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of bools"):
        LoraBlocks((32, 16), {True, False})  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of bools"):
        LoraBlocks((32, 16), bytearray(b"\x01\x00"))  # type: ignore[arg-type]
    with expect_error(TypeError, "bools"):
        LoraBlocks((32, 16), (True, "False"))  # type: ignore[arg-type]
    with expect_error(ValueError, "adapted flags"):
        LoraBlocks((32, 16), (True,))
    with expect_error(ValueError, "no block is adapted"):
        LoraBlocks((32, 16), (False, False))

    # LoraLayer validates its invariants up front.
    rule = _qkv_layer().rule
    with expect_error(ValueError, "rule target count"):
        LoraLayer("a", "b", rule, (True, False), False, RANK, 2.0)
    with expect_error(ValueError, "at least one projection"):
        LoraLayer("a", "b", rule, (False, False, False), False, RANK, 2.0)
    with expect_error(ValueError, "positive"):
        LoraLayer("a", "b", rule, (True, False, True), False, 0, 2.0)
    with expect_error(ValueError, "finite"):
        LoraLayer("a", "b", rule, (True, False, True), False, RANK, float("nan"))

    # LoraModel validates config before freezing model parameters.
    frozen = []

    class _FakeParam:
        def set_requires_grad(self, flag: bool) -> None:
            frozen.append(flag)

    class _FakeBase:
        def named_parameters(self):
            return [("w", _FakeParam())]

        def named_modules(self):
            return []

    with expect_error(TypeError, "target_modules"):
        LoraModel(_FakeBase(), LoraConfig(rank=4, target_modules="q_proj"))  # type: ignore[arg-type]
    with expect_error(TypeError, "target_blocks"):
        LoraModel(_FakeBase(), LoraConfig(rank=4, target_modules=["q_proj"], target_blocks={"q_proj": "bad"}))  # type: ignore[dict-item]
    assert not frozen, "invalid LoraConfig must fail before freezing base parameters"


def test_an_adapter_per_projection_round_trips():
    rng = np.random.default_rng(0)
    layer = _qkv_layer(adapted=(True, False, True))
    a = rng.standard_normal((2 * RANK, 6)).astype(np.float32)
    b = rng.standard_normal((32, RANK)).astype(np.float32)
    b[16:24] = 0.0  # k is not adapted
    tensors = lora_to_peft(a, b, layer)
    assert sorted(tensors) == sorted([*peft_keys("m.q_proj.weight"), *peft_keys("m.v_proj.weight")])
    q_a, q_b = peft_keys("m.q_proj.weight")
    np.testing.assert_array_equal(tensors[q_a], a[:RANK])
    np.testing.assert_array_equal(tensors[q_b], RopePermute(2).inverse_np(b[:16]))
    back_a, back_b = peft_to_lora(tensors, layer)
    np.testing.assert_array_equal(back_a, a)
    np.testing.assert_array_equal(back_b, b)


def test_peft_to_lora_matches_peft_merge_and_unload_on_host(tmp_path):
    """Host-only end-to-end check against real ``peft`` + ``transformers``: ``peft.get_peft_model`` ->
    ``save_pretrained`` -> ``peft_to_lora`` produces the exact same effective TTML weights (including ``RopePermute``
    and per-projection fused blocks) as ``merge_and_unload()`` mapped with ``apply_to_ttml``."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft_lib = pytest.importorskip("peft")
    from safetensors.numpy import load_file
    from ttml.models.llama import Llama, LlamaConfig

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

    targets = ["q_proj", "v_proj", "o_proj", "gate_proj"]
    peft_cfg = peft_lib.LoraConfig(
        r=RANK,
        lora_alpha=8,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = peft_lib.get_peft_model(hf_model, peft_cfg)
    rng = np.random.default_rng(42)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.from_numpy(rng.standard_normal(tuple(param.shape)).astype(np.float32) * 0.1))

    adapter_dir = tmp_path / "peft_adapter"
    peft_model.save_pretrained(adapter_dir)
    merged = peft_model.merge_and_unload()
    merged_state = {k: v.detach().cpu().numpy() for k, v in merged.state_dict().items()}

    ttml_cfg = LlamaConfig(
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        intermediate_size=64,
        vocab_size=64,
    )
    spec = Llama.hf_spec(ttml_cfg)
    raw_adapter = load_file(str(adapter_dir / ADAPTER_WEIGHTS_NAME))
    adapter_cfg = json.loads((adapter_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    peft_tensors = with_peft_prefix(raw_adapter)
    scaling = 8.0 / RANK

    checked = 0
    layers: list[LoraLayer] = []
    for rule in spec.rules:
        if len(rule.ttml.tensors) != 1:
            continue
        adapted = tuple(ref.name.removesuffix(".weight").rsplit(".", 1)[-1] in targets for ref in rule.target.tensors)
        if not any(adapted):
            continue
        key = rule.ttml.tensors[0].name
        prefix = key[: -len("/weight")]
        layer = LoraLayer(
            f"{prefix}/lora_A", f"{prefix}/lora_B", rule, adapted, len(rule.target.tensors) == 1, RANK, scaling
        )
        layers.append(layer)
        a, b = peft_to_lora(peft_tensors, layer)
        # Round-trip back through lora_to_peft matches the saved PEFT adapter bit-for-bit.
        re_exported = lora_to_peft(a, b, layer)
        for k, v in re_exported.items():
            np.testing.assert_array_equal(v, peft_tensors[k], err_msg=k)

        # Effective TTML weight W_ttml + scaling * B_bd @ A must equal apply_to_ttml(merged_hf_weights).
        w_base = apply_to_ttml({ref.name: base_state[ref.name] for ref in rule.target.tensors}, rule)[key]
        w_merged = apply_to_ttml({ref.name: merged_state[ref.name] for ref in rule.target.tensors}, rule)[key]
        if layer.shared_a:
            w_lora = w_base + scaling * (b @ a)
        else:
            rows = tuple(ref.shape[0] for ref in rule.target.tensors)
            slots = sum(adapted)
            b_bd = np.tile(b, (1, slots)) * block_diagonal_mask(rows, adapted, RANK)
            w_lora = w_base + scaling * (b_bd @ a)
        assert np.linalg.norm(w_merged - w_base) > 1e-3, f"{key}: premise that adapter moves weights"
        np.testing.assert_allclose(w_lora, w_merged, rtol=1e-5, atol=1e-5, err_msg=key)
        checked += 1

    assert checked == 6  # 2 layers x (qkv_linear, out_linear, gate_up)
    _check_config(adapter_cfg, layers, None)


def test_a_shared_a_is_copied_to_each_projection_and_must_come_back_equal(expect_error):
    rng = np.random.default_rng(1)
    layer = _qkv_layer(shared=True)
    a = rng.standard_normal((RANK, 6)).astype(np.float32)
    b = rng.standard_normal((32, RANK)).astype(np.float32)
    tensors = lora_to_peft(a, b, layer)
    for name in ("m.q_proj.weight", "m.k_proj.weight", "m.v_proj.weight"):
        np.testing.assert_array_equal(tensors[peft_keys(name)[0]], a)
    back_a, back_b = peft_to_lora(tensors, layer)
    np.testing.assert_array_equal(back_a, a)
    np.testing.assert_array_equal(back_b, b)
    tensors[peft_keys("m.v_proj.weight")[0]] = tensors[peft_keys("m.v_proj.weight")[0]] + 1.0
    with expect_error(ValueError, "a different A per projection"):
        peft_to_lora(tensors, layer)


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


def test_peft_to_lora_and_with_peft_prefix_validate_inputs(expect_error):
    layer = _qkv_layer(adapted=(True, False, False))
    key_a, key_b = peft_keys("m.q_proj.weight")
    for bad_dtype in (np.int32, np.bool_, np.float64):
        with expect_error(ValueError, "expected a"):
            peft_to_lora(
                {key_a: np.zeros((RANK, 6), dtype=bad_dtype), key_b: np.zeros((16, RANK), dtype=np.float32)},
                layer,
            )
    with expect_error(ValueError, "collides"):
        with_peft_prefix({"m.q_proj.lora_A.weight": np.zeros((1,)), key_a: np.zeros((1,))})
    with expect_error(ValueError, "non-empty"):
        with_peft_prefix({"": np.zeros((1,))})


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
    _check_config(rslora_cfg, [rslora_layer], "base")
    r5_layer = _qkv_layer(rank=5, scaling=10.0 / (5**0.5))
    r5_cfg = adapter_config([r5_layer], "base", use_rslora=True)
    assert r5_cfg["lora_alpha"] == 10 and isinstance(r5_cfg["lora_alpha"], int)
    _check_config(r5_cfg, [r5_layer], "base")
    with expect_error(ValueError, "not finite"):
        adapter_config([_qkv_layer(scaling=1e308)], "base")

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
    with expect_error(ValueError, "lora_dropout"):
        adapter_config([_qkv_layer()], "base", lora_dropout=1.0)
    with expect_error(TypeError, "use_rslora"):
        adapter_config([_qkv_layer()], "base", use_rslora=1)  # type: ignore[arg-type]


def test_check_config_rejects_malformed_and_unsupported_peft_configs(expect_error):
    layer = _qkv_layer()
    valid = adapter_config([layer], "base")
    _check_config(valid, [layer], "base")

    # Inert PEFT 0.19+ defaults and allowed init_lora_weights values are accepted.
    for init_val in (None, True, False, "gaussian", "orthogonal"):
        _check_config(
            {
                **valid,
                "init_lora_weights": init_val,
                "qalora_group_size": 16,
                "megatron_core": "megatron.core",
                "peft_version": "0.19.1",
                "exclude_modules": None,
                "auto_mapping": None,
            },
            [layer],
            "base",
        )

    with expect_error(ValueError, "JSON object"):
        _check_config([], [layer], None)
    with expect_error(ValueError, "peft_type"):
        _check_config({k: v for k, v in valid.items() if k != "peft_type"}, [layer], None)
    with expect_error(ValueError, "specify 'r' and 'lora_alpha'"):
        _check_config({"peft_type": "LORA"}, [layer], None)
    with expect_error(ValueError, "positive"):
        _check_config({**valid, "r": 0}, [layer], None)
    with expect_error(TypeError, "int"):
        _check_config({**valid, "r": True}, [layer], None)
    with expect_error(TypeError, "int"):
        _check_config({**valid, "r": 4.9}, [layer], None)
    for bad_init in ("pissa", "pissa_niter_4", "olora", "corda", "loftq", "eva", 1):
        with expect_error(ValueError, "init_lora_weights"):
            _check_config({**valid, "init_lora_weights": bad_init}, [layer], None)
    for bad_field in (
        {"alora_invocation_tokens": [1, 2]},
        {"alpha_pattern": {"q_proj": 16}},
        {"arrow_config": {"top_k": 2}},
        {"bias": "all"},
        {"corda_config": {"corda_method": "ipm"}},
        {"ensure_weight_tying": True},
        {"eva_config": {"rho": 2.0}},
        {"fan_in_fan_out": True},
        {"layer_replication": [[0, 1]]},
        {"loftq_config": {"loftq_bits": 4}},
        {"lora_bias": True},
        {"lora_ga_config": {"direction": "ArB2r"}},
        {"megatron_config": {"tp": 2}},
        {"modules_to_save": ["lm_head"]},
        {"rank_pattern": {"q_proj": 8}},
        {"target_parameters": ["w"]},
        {"trainable_token_indices": [0, 1]},
        {"use_bdlora": True},
        {"use_dora": True},
        {"use_qalora": True},
        {"future_peft_knob": True},
    ):
        with expect_error(ValueError, "support"):
            _check_config({**valid, **bad_field}, [layer], None)


def test_lora_targets_give_fused_layers_an_adapter_per_projection(expect_error):
    from ttml.models import WeightTyingType
    from ttml.models.llama import Llama, LlamaConfig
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
        emb_spec = Llama.hf_spec(
            LlamaConfig(
                hidden_size=64,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=1,
                intermediate_size=64,
                vocab_size=64,
                weight_tying=tying,
            )
        )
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

    # Stacked MoE raw routed-expert parameters (w_gate_0, no /weight) are refused cleanly, while qualified HF names
    # target specific dense/shared_experts linear layers without touching raw routed-expert parameters.
    ds_spec = FormatSpec(
        (
            WeightRule.one_to_one("DeepSeek/blocks/0/ffn/w1/weight", "model.layers.0.mlp.gate_proj.weight", (64, 64)),
            WeightRule.one_to_one(
                "DeepSeek/blocks/1/ffn/shared_experts/w3/weight",
                "model.layers.1.mlp.shared_experts.up_proj.weight",
                (32, 64),
            ),
            WeightRule.fuse(
                "DeepSeek/blocks/1/ffn/w_gate_0",
                (
                    TensorRef("model.layers.1.mlp.experts.0.gate_proj.weight", (32, 64)),
                    TensorRef("model.layers.1.mlp.experts.1.gate_proj.weight", (32, 64)),
                ),
                combine="stack_dim0",
            ),
        )
    )
    with expect_error(ValueError, "more than row blocks"):
        lora_targets(ds_spec, ["gate_proj"])
    ds_targets, ds_blocks = lora_targets(
        ds_spec, ["model.layers.0.mlp.gate_proj", "model.layers.1.mlp.shared_experts.up_proj"]
    )
    assert ds_targets == [r"^blocks\.0\.ffn\.w1$", r"^blocks\.1\.ffn\.shared_experts\.w3$"]
    assert not ds_blocks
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


def test_write_adapter_validates_dtype_overflow_and_out_dir(tmp_path, expect_error):
    import ml_dtypes
    from safetensors.numpy import load_file

    layer = _qkv_layer(adapted=(True, False, False))
    cfg = adapter_config([layer], "base")
    arrays = {
        layer.a: np.ones((RANK, 6), dtype=np.float32),
        layer.b: np.concatenate([np.ones((16, RANK), dtype=np.float32), np.zeros((16, RANK), dtype=np.float32)]),
    }
    with expect_error(ValueError, "dtype"):
        _write_adapter([layer], arrays, cfg, tmp_path / "bad_none", None)  # type: ignore[arg-type]
    with expect_error(ValueError, "dtype"):
        _write_adapter([layer], arrays, cfg, tmp_path / "bad_int", np.int32)
    for bad_val, label in ((np.nan, "nan"), (np.inf, "inf")):
        bad_arr = arrays[layer.a].copy()
        bad_arr[0, 0] = bad_val
        with expect_error(ValueError, "non-finite"):
            _write_adapter([layer], {**arrays, layer.a: bad_arr}, cfg, tmp_path / label, np.float32)
        assert not (tmp_path / label).exists()
    overflow_arrays = {**arrays, layer.a: np.full((RANK, 6), 1e5, dtype=np.float32)}
    with expect_error(ValueError, "overflow"):
        _write_adapter([layer], overflow_arrays, cfg, tmp_path / "overflow", np.float16)
    assert not (tmp_path / "overflow").exists()

    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("hi", encoding="utf-8")
    with expect_error(NotADirectoryError, "not a directory"):
        _write_adapter([layer], arrays, cfg, not_a_dir, np.float32)

    for dt, tag in ((np.float32, "f32"), (np.float16, "f16"), (ml_dtypes.bfloat16, "bf16")):
        out = _write_adapter([layer], arrays, cfg, tmp_path / f"ok_{tag}", dt)
        assert (out / ADAPTER_WEIGHTS_NAME).is_file() and (out / ADAPTER_CONFIG_NAME).is_file()
        loaded = load_file(str(out / ADAPTER_WEIGHTS_NAME))
        assert loaded[peft_keys("m.q_proj.weight")[0]].dtype == np.dtype(dt)


def test_lora_layers_reads_canonical_rank_and_handles_empty_model(expect_error):
    spec = _small_llama_spec()
    empty_model = SimpleNamespace(parameters=lambda: {}, named_modules=lambda: [])
    with expect_error(ValueError, "no LoRA layers"):
        lora_layers(empty_model, spec)

    # Simulate an FSDP+TP LoraColumnParallelLinear whose local lora_B shard is halved on dim -1 (rank 8 -> local 4).
    # First: module without `.rank` attribute relies on `infos[b_name].canonical_shape[-1]` to recover rank 8.
    a_name = "LoraModel/model/blocks/0/attention/qkv_linear/lora_A"
    b_name = "LoraModel/model/blocks/0/attention/qkv_linear/lora_B"
    fake_b_tensor = SimpleNamespace(shape=lambda: [1, 1, 64, 4])
    no_rank_mod = SimpleNamespace(
        lora_A=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, 16, 64])),
        lora_B=SimpleNamespace(tensor=fake_b_tensor),
        weight=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, 64, 64])),
        scaling=2.0,
        blocks=LoraBlocks((64, 32, 32), (True, False, True)),
    )
    fake_model = SimpleNamespace(
        parameters=lambda: {a_name: no_rank_mod.lora_A.tensor, b_name: fake_b_tensor},
        named_modules=lambda: [("model.blocks.0.attention.qkv_linear", no_rank_mod)],
    )
    infos = {
        a_name: make_fake_tensor_info(a_name, (1, 1, 16, 64)),
        b_name: make_fake_tensor_info(b_name, (1, 1, 128, 8)),
    }
    assert _lora_layers(fake_model, spec, infos=infos)[0].rank == 8
    # And with `.rank = 8`, public `lora_layers(model, spec)` also returns canonical rank 8.
    no_rank_mod.rank = 8
    assert lora_layers(fake_model, spec)[0].rank == 8


def test_export_peft_guards_rank_zero_orphan_b_and_extra_trainable(tmp_path, monkeypatch, expect_error):
    spec = _small_llama_spec()

    # Non-rank-0 guard.
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
    monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: 2)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 1)
    with expect_error(RuntimeError, "rank 0 only"):
        export_peft(object(), spec, tmp_path / "out", "base")
    with expect_error(RuntimeError, "rank 0 only"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "out", "base", ["q_proj"], 8.0)

    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False)

    # Orphan lora_B in checkpoint is refused.
    orphan_index = SimpleNamespace(
        trainable_only=True,
        entries={
            "model/Llama/blocks/0/attention/out_linear/lora_B": make_fake_dcp_entry(
                "model/Llama/blocks/0/attention/out_linear/lora_B", (1, 1, 64, RANK)
            )
        },
    )
    monkeypatch.setattr(dcp, "read_index", lambda _dir: orphan_index)
    with expect_error(ValueError, "no matching lora_A"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "out", "base", ["o_proj"], 8.0)

    # Trainable non-LoRA parameter in trainable_only checkpoint is refused instead of silently dropped.
    extra_index = SimpleNamespace(
        trainable_only=True,
        entries={
            "model/Llama/blocks/0/attention/out_linear/lora_A": make_fake_dcp_entry(
                "model/Llama/blocks/0/attention/out_linear/lora_A", (1, 1, RANK, 64)
            ),
            "model/Llama/blocks/0/attention/out_linear/lora_B": make_fake_dcp_entry(
                "model/Llama/blocks/0/attention/out_linear/lora_B", (1, 1, 64, RANK)
            ),
            "model/Llama/blocks/0/attention/out_linear/bias": make_fake_dcp_entry(
                "model/Llama/blocks/0/attention/out_linear/bias", (1, 1, 1, 64)
            ),
        },
    )
    monkeypatch.setattr(dcp, "read_index", lambda _dir: extra_index)
    with expect_error(ValueError, "trainable non-LoRA"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "out", "base", ["o_proj"], 8.0)


def test_load_peft_uses_assign_canonical_stream_and_checks_fused_layout(tmp_path, monkeypatch, expect_error):
    from safetensors.numpy import save_file

    spec = _small_llama_spec()
    qkv_rule = next(r for r in spec.rules if r.ttml.tensors[0].name.endswith("blocks/0/attention/qkv_linear/weight"))
    layer = LoraLayer(
        "LoraModel/model/blocks/0/attention/qkv_linear/lora_A",
        "LoraModel/model/blocks/0/attention/qkv_linear/lora_B",
        qkv_rule,
        (True, True, True),
        True,
        RANK,
        2.0,
    )
    adapter_dir = tmp_path / "adapter"
    a_arr = np.ones((RANK, 64), dtype=np.float32)
    b_arr = np.ones((128, RANK), dtype=np.float32)
    _write_adapter(
        [layer], {layer.a: a_arr, layer.b: b_arr}, adapter_config([layer], "base", spec=spec), adapter_dir, np.float32
    )

    fake_mod = SimpleNamespace(
        lora_A=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, RANK, 64])),
        lora_B=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, 128, RANK])),
        weight=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, 128, 64])),
        rank=RANK,
        scaling=2.0,
        blocks=None,
    )
    fake_model = SimpleNamespace(
        parameters=lambda: {layer.a: fake_mod.lora_A.tensor, layer.b: fake_mod.lora_B.tensor},
        named_modules=lambda: [("model.blocks.0.attention.qkv_linear", fake_mod)],
    )

    seen_ranks = []

    def fake_stream(model, prepare, *, roles, wording, ranks):
        seen_ranks.append(ranks)
        with ExitStack() as stack:
            plan = prepare(stack)
            # Supply a mismatched fused_segments transform on lora_B (TP=2, [k; q; v] instead of [q; k; v]).
            bad_b_info = make_fake_tensor_info(layer.b, (1, 1, 128, RANK))
            bad_b_info = dcp.TensorInfo(
                key=bad_b_info.key,
                role="param",
                dtype="BF16",
                layout="TILE",
                label=bad_b_info.label,
                local_shape=(1, 1, 64, RANK),
                transform=dcp.fused_segments(2, (32, 64, 32), 2),
                live_keys=bad_b_info.live_keys,
                tp_split=(1, 1, 2, 1),
            )
            a_info = make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="BF16")
            plan.validate_model({layer.a: a_info, layer.b: bad_b_info})
            return tuple(k for k, _ in plan.stream())

    monkeypatch.setattr(dcp, "assign_canonical_stream", fake_stream)
    with expect_error(ValueError, "disagree"):
        load_peft(fake_model, spec, adapter_dir, base_model_name_or_path="base", ranks=[0])
    assert seen_ranks == [[0]]

    # Non-float safetensors dtype is refused in prepare before validate_model.
    bad_dir = tmp_path / "bad_dtype"
    bad_dir.mkdir()
    (bad_dir / ADAPTER_CONFIG_NAME).write_text((adapter_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    peft_tensors = lora_to_peft(a_arr, b_arr, layer)
    bad_key = next(iter(peft_tensors))
    peft_tensors[bad_key] = np.zeros_like(peft_tensors[bad_key], dtype=np.int32)
    save_file(peft_tensors, str(bad_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, "stored as I32"):
        load_peft(fake_model, spec, bad_dir)

    # Shared-A mismatch is refused in prepare before streaming any parameter.
    diff_dir = tmp_path / "diff_a"
    diff_dir.mkdir()
    (diff_dir / ADAPTER_CONFIG_NAME).write_text((adapter_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    diff_tensors = lora_to_peft(a_arr, b_arr, layer)
    v_a_key = peft_keys("model.layers.0.self_attn.v_proj.weight")[0]
    diff_tensors[v_a_key] = diff_tensors[v_a_key] + 1.0
    save_file(diff_tensors, str(diff_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, "a different A per projection"):
        load_peft(fake_model, spec, diff_dir)

    # Non-standard JSON constant (NaN) in adapter_config.json blames adapter_config.json, not config.json.
    nan_dir = tmp_path / "nan_cfg"
    nan_dir.mkdir()
    (nan_dir / ADAPTER_CONFIG_NAME).write_text('{"peft_type": "LORA", "r": 4, "lora_alpha": NaN}\n', encoding="utf-8")
    save_file(lora_to_peft(a_arr, b_arr, layer), str(nan_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, ADAPTER_CONFIG_NAME):
        load_peft(fake_model, spec, nan_dir)

    # Unprefixed safetensors keys are normalized cleanly by with_peft_prefix and accepted by load_peft.
    unprefixed_dir = tmp_path / "unprefixed"
    unprefixed_dir.mkdir()
    (unprefixed_dir / ADAPTER_CONFIG_NAME).write_text((adapter_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    stripped = {k.removeprefix("base_model.model."): v for k, v in lora_to_peft(a_arr, b_arr, layer).items()}
    assert sorted(with_peft_prefix(stripped)) == sorted(lora_to_peft(a_arr, b_arr, layer))
    save_file(stripped, str(unprefixed_dir / ADAPTER_WEIGHTS_NAME))

    captured: dict[str, np.ndarray] = {}

    def ok_stream(model, prepare, *, roles, wording, ranks):
        with ExitStack() as stack:
            plan = prepare(stack)
            a_info = make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="BF16")
            b_info = make_fake_tensor_info(layer.b, (1, 1, 128, RANK), dtype="BF16")
            plan.validate_model({layer.a: a_info, layer.b: b_info})
            captured.clear()
            for k, arr in plan.stream():
                captured[k] = arr
            return tuple(captured)

    monkeypatch.setattr(dcp, "assign_canonical_stream", ok_stream)
    load_peft(fake_model, spec, unprefixed_dir, base_model_name_or_path="base")
    np.testing.assert_array_equal(captured[layer.a], a_arr)
    np.testing.assert_array_equal(captured[layer.b], b_arr)

    # bfloat16 and float16 PEFT adapters also load cleanly through load_peft.
    import ml_dtypes

    for dt, tag in ((ml_dtypes.bfloat16, "bf16"), (np.float16, "f16")):
        dt_dir = tmp_path / f"adapter_{tag}"
        _write_adapter(
            [layer], {layer.a: a_arr, layer.b: b_arr}, adapter_config([layer], "base", spec=spec), dt_dir, dt
        )
        load_peft(fake_model, spec, dt_dir, base_model_name_or_path="base")
        np.testing.assert_array_equal(captured[layer.a], a_arr)
        np.testing.assert_array_equal(captured[layer.b], b_arr)

    # Non-finite values (e.g. finite A + NaN B) and F32->BF16 overflow are refused before stream() yields anything.
    streamed: list[str] = []

    def tracking_stream(model, prepare, *, roles, wording, ranks):
        with ExitStack() as stack:
            plan = prepare(stack)
            a_info = make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="BF16")
            b_info = make_fake_tensor_info(layer.b, (1, 1, 128, RANK), dtype="BF16")
            plan.validate_model({layer.a: a_info, layer.b: b_info})
            for k, _ in plan.stream():
                streamed.append(k)
            return tuple(streamed)

    monkeypatch.setattr(dcp, "assign_canonical_stream", tracking_stream)

    nan_b_dir = tmp_path / "nan_b"
    nan_b_dir.mkdir()
    (nan_b_dir / ADAPTER_CONFIG_NAME).write_text((adapter_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    nan_tensors = lora_to_peft(a_arr, b_arr, layer)
    q_b_key = peft_keys("model.layers.0.self_attn.q_proj.weight")[1]
    nan_tensors[q_b_key] = nan_tensors[q_b_key].copy()
    nan_tensors[q_b_key][0, 0] = np.nan
    save_file(nan_tensors, str(nan_b_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, "non-finite"):
        load_peft(fake_model, spec, nan_b_dir, base_model_name_or_path="base")
    assert not streamed

    ovf_b_dir = tmp_path / "ovf_b"
    ovf_b_dir.mkdir()
    (ovf_b_dir / ADAPTER_CONFIG_NAME).write_text((adapter_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    ovf_tensors = lora_to_peft(a_arr, b_arr, layer)
    ovf_tensors[q_b_key] = np.full_like(ovf_tensors[q_b_key], 3.4e38, dtype=np.float32)
    save_file(ovf_tensors, str(ovf_b_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, "overflows"):
        load_peft(fake_model, spec, ovf_b_dir, base_model_name_or_path="base")
    assert not streamed


def test_adapted_weight_rejects_layer_mismatch_and_leaf_collisions(expect_error):
    from ttml.models.llama import Llama, LlamaConfig

    def _fake_mod():
        t = SimpleNamespace(shape=lambda: [1, 1, 64, RANK])
        return SimpleNamespace(
            lora_A=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, RANK, 64])),
            lora_B=SimpleNamespace(tensor=t),
            weight=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, 64, 64])),
            rank=RANK,
            scaling=2.0,
            blocks=None,
        )

    one_layer_spec = Llama.hf_spec(
        LlamaConfig(
            hidden_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            intermediate_size=64,
            vocab_size=64,
        )
    )
    wrapped_spec = _small_llama_spec(root="Wrapper/backbone")
    m0 = _fake_mod()
    wrapped_model = SimpleNamespace(
        parameters=lambda: {
            "LoraModel/model/tok_emb/weight": m0.weight.tensor,
            "LoraModel/model/blocks/0/attention/out_linear/lora_A": m0.lora_A.tensor,
            "LoraModel/model/blocks/0/attention/out_linear/lora_B": m0.lora_B.tensor,
        },
        named_modules=lambda: [("model.blocks.0.attention.out_linear", m0)],
    )
    assert len(lora_layers(wrapped_model, wrapped_spec)) == 1

    # Layer-count mismatch (blocks/1 against 1-layer spec) must NOT alias blocks/0.
    m1 = _fake_mod()
    extra_layer_model = SimpleNamespace(
        parameters=lambda: {
            "LoraModel/model/tok_emb/weight": m0.weight.tensor,
            "LoraModel/model/blocks/0/attention/out_linear/lora_A": m0.lora_A.tensor,
            "LoraModel/model/blocks/1/attention/out_linear/lora_A": m1.lora_A.tensor,
        },
        named_modules=lambda: [
            ("model.blocks.0.attention.out_linear", m0),
            ("model.blocks.1.attention.out_linear", m1),
        ],
    )
    with expect_error(ValueError, "does not map"):
        lora_layers(extra_layer_model, one_layer_spec)

    # Unmapped nested module whose leaf matches Llama/fc/weight must NOT alias lm_head (even on a 1-module model
    # whose only module directory holds weight + lora_A + lora_B).
    nested_fc_model = SimpleNamespace(
        parameters=lambda: {
            "LoraModel/model/classifier/fc/weight": m0.weight.tensor,
            "LoraModel/model/classifier/fc/lora_A": m0.lora_A.tensor,
            "LoraModel/model/classifier/fc/lora_B": m0.lora_B.tensor,
        },
        named_modules=lambda: [("model.classifier.fc", m0)],
    )
    with expect_error(ValueError, "does not map"):
        lora_layers(nested_fc_model, one_layer_spec)

    # 2-segment spec key ("fc/weight") must NOT match an unrelated nested module via bare "weight".
    two_seg_spec = FormatSpec((WeightRule.one_to_one("fc/weight", "lm_head.weight", (64, 64)),))
    unrelated = SimpleNamespace(
        parameters=lambda: {"LoraModel/model/other/lora_A": m0.lora_A.tensor},
        named_modules=lambda: [("model.other", m0)],
    )
    with expect_error(ValueError, "does not map"):
        lora_layers(unrelated, two_seg_spec)


def test_load_peft_multirank_loopback_catches_spec_disagreement_before_reshard(tmp_path, monkeypatch):
    import threading

    from thread_ranks import run_ranks
    from ttml.distributed_checkpointing import _canonical as canonical_mod
    from ttml.distributed_checkpointing._state_dict import LiveTensor
    from ttml.formats import RopePermute

    rule_a = WeightRule.fuse(
        "Llama/blocks/0/attention/qkv_linear/weight",
        (
            TensorRef("model.layers.0.self_attn.q_proj.weight", (64, 64), transforms=(RopePermute(2),)),
            TensorRef("model.layers.0.self_attn.k_proj.weight", (32, 64), transforms=(RopePermute(2),)),
            TensorRef("model.layers.0.self_attn.v_proj.weight", (32, 64)),
        ),
    )
    rule_b = WeightRule.fuse(
        "Llama/blocks/0/attention/qkv_linear/weight",
        (
            TensorRef("model.layers.0.self_attn.q_proj.weight", (64, 64), transforms=(RopePermute(4),)),
            TensorRef("model.layers.0.self_attn.k_proj.weight", (32, 64), transforms=(RopePermute(2),)),
            TensorRef("model.layers.0.self_attn.v_proj.weight", (32, 64)),
        ),
    )
    spec_a, spec_b = FormatSpec((rule_a,)), FormatSpec((rule_b,))
    layer = LoraLayer(
        "LoraModel/model/blocks/0/attention/qkv_linear/lora_A",
        "LoraModel/model/blocks/0/attention/qkv_linear/lora_B",
        rule_a,
        (True, True, True),
        True,
        RANK,
        2.0,
    )
    adapter_dir = tmp_path / "adapter"
    _write_adapter(
        [layer],
        {layer.a: np.ones((RANK, 64), dtype=np.float32), layer.b: np.ones((128, RANK), dtype=np.float32)},
        adapter_config([layer], "base", spec=spec_a),
        adapter_dir,
        np.float32,
    )

    fake_mod = SimpleNamespace(
        lora_A=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, RANK, 64])),
        lora_B=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, 128, RANK])),
        weight=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, 128, 64])),
        rank=RANK,
        scaling=2.0,
        blocks=None,
    )
    fake_model = SimpleNamespace(
        parameters=lambda: {layer.a: fake_mod.lora_A.tensor, layer.b: fake_mod.lora_B.tensor},
        named_modules=lambda: [("model.blocks.0.attention.qkv_linear", fake_mod)],
    )
    infos = {
        layer.a: make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="BF16"),
        layer.b: make_fake_tensor_info(layer.b, (1, 1, 128, RANK), dtype="BF16"),
    }
    live_tensors = [LiveTensor(key=info.key, tensor=None, info=info, fused_name=False) for info in infos.values()]
    monkeypatch.setattr(canonical_mod, "collect_model", lambda _m: live_tensors)
    monkeypatch.setattr(canonical_mod, "mesh_device", lambda: SimpleNamespace(shape=(1,)))
    monkeypatch.setattr(canonical_mod, "local_coords", lambda: [(0,)])
    monkeypatch.setattr(canonical_mod, "_place", lambda lt, shards, dev, loc: None)
    monkeypatch.setattr(canonical_mod, "check_label_unchanged", lambda *a, **k: None)

    from ttml.distributed_checkpointing._coordinator import Group, LoopbackTransport

    tls = threading.local()
    reshards = [0, 0]
    monkeypatch.setattr(
        canonical_mod,
        "current_group",
        lambda ranks=None: Group(LoopbackTransport(tls.rank), (tls.rank,), tls.group.size)
        if ranks == [tls.rank]
        else tls.group,
    )
    monkeypatch.setattr(canonical_mod, "mesh_holding", lambda: (0, 1, 1))
    monkeypatch.setattr(
        canonical_mod,
        "reshard_fsdp_modules",
        lambda _m: (reshards.__setitem__(tls.rank, reshards[tls.rank] + 1), [])[1],
    )

    # Matching specs succeed across both ranks.
    def _run(specs, dirs, *, ranks=None):
        def body(group, _fake):
            tls.rank = group.rank
            tls.group = group
            return load_peft(
                fake_model, specs[group.rank], dirs[group.rank], base_model_name_or_path="base", ranks=ranks
            )

        return run_ranks(2, body)

    _, ok_err = _run([spec_a, spec_a], [adapter_dir, adapter_dir])
    assert not ok_err and reshards == [1, 1]

    # Disagreeing RopePermute specs fail RankAgreement BEFORE any FSDP reshard.
    reshards[:] = [0, 0]
    _, dis_err = _run([spec_a, spec_b], [adapter_dir, adapter_dir])
    assert set(dis_err) == {0, 1} and all(isinstance(v, dcp.CheckpointError) for v in dis_err.values())
    assert reshards == [0, 0]

    # Divergent tensor bytes across ranks (identical path name, config, shapes, and dtypes) fail RankAgreement BEFORE
    # any FSDP reshard because per-tensor CRC32 is folded into the pre-reshard manifest.
    adapter_dir_alt = tmp_path / "adapter_alt"
    _write_adapter(
        [layer],
        {layer.a: np.full((RANK, 64), 2.0, dtype=np.float32), layer.b: np.ones((128, RANK), dtype=np.float32)},
        adapter_config([layer], "base", spec=spec_a),
        adapter_dir_alt,
        np.float32,
    )
    reshards[:] = [0, 0]
    _, bytes_err = _run([spec_a, spec_a], [adapter_dir, adapter_dir_alt])
    assert set(bytes_err) == {0, 1} and all(isinstance(v, dcp.CheckpointError) for v in bytes_err.values())
    assert reshards == [0, 0]

    # Single-rank missing adapter dir propagates CheckpointError to both ranks without hanging.
    reshards[:] = [0, 0]
    _, fail_err = _run([spec_a, spec_a], [adapter_dir, tmp_path / "missing"])
    assert set(fail_err) == {0, 1} and all(isinstance(v, dcp.CheckpointError) for v in fail_err.values())
    assert reshards == [0, 0]

    # ranks=[0] lets rank 0 load alone without waiting for rank 1.
    reshards[:] = [0, 0]

    def rank0_only(group, _fake):
        tls.rank = group.rank
        tls.group = group
        if group.rank == 0:
            load_peft(fake_model, spec_a, adapter_dir, base_model_name_or_path="base", ranks=[0])

    _, r0_err = run_ranks(2, rank0_only)
    assert not r0_err and reshards == [1, 0]


def test_export_peft_live_extra_trainable_and_checkpoint_edge_cases(tmp_path, monkeypatch, expect_error):
    spec = _small_llama_spec()
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False)

    # Live export_peft refuses trainable non-LoRA parameters (e.g. trained bias or trainable_modules).
    a_t = SimpleNamespace(shape=lambda: [1, 1, RANK, 64], get_requires_grad=lambda: True)
    b_t = SimpleNamespace(shape=lambda: [1, 1, 64, RANK], get_requires_grad=lambda: True)
    bias_t = SimpleNamespace(shape=lambda: [1, 1, 1, 64], get_requires_grad=lambda: True)
    mod = SimpleNamespace(
        lora_A=SimpleNamespace(tensor=a_t),
        lora_B=SimpleNamespace(tensor=b_t),
        weight=SimpleNamespace(tensor=SimpleNamespace(shape=lambda: [1, 1, 64, 64], get_requires_grad=lambda: False)),
        rank=RANK,
        scaling=2.0,
        blocks=None,
    )
    a_name = "LoraModel/model/blocks/0/attention/out_linear/lora_A"
    b_name = "LoraModel/model/blocks/0/attention/out_linear/lora_B"
    bias_name = "LoraModel/model/blocks/0/attention/out_linear/bias"
    live_model = SimpleNamespace(
        parameters=lambda: {a_name: a_t, b_name: b_t, bias_name: bias_t},
        named_modules=lambda: [("model.blocks.0.attention.out_linear", mod)],
    )
    monkeypatch.setattr(
        dcp,
        "inspect_model",
        lambda _m, roles=("param",): {
            a_name: make_fake_tensor_info(a_name, (1, 1, RANK, 64)),
            b_name: make_fake_tensor_info(b_name, (1, 1, 64, RANK)),
            bias_name: make_fake_tensor_info(bias_name, (1, 1, 1, 64)),
        },
    )
    with expect_error(ValueError, "trainable non-LoRA"):
        export_peft(live_model, spec, tmp_path / "live_bias", "base")

    # Checkpoint with orphan lora_A (no lora_B), empty checkpoint, and unknown target_modules.
    orphan_a = SimpleNamespace(
        trainable_only=True,
        entries={
            "model/Llama/blocks/0/attention/out_linear/lora_A": make_fake_dcp_entry(
                "model/Llama/blocks/0/attention/out_linear/lora_A", (1, 1, RANK, 64)
            )
        },
    )
    monkeypatch.setattr(dcp, "read_index", lambda _d: orphan_a)
    with expect_error(ValueError, "no lora_B"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "out", "base", ["o_proj"], 8.0)

    empty_idx = SimpleNamespace(trainable_only=True, entries={})
    monkeypatch.setattr(dcp, "read_index", lambda _d: empty_idx)
    with expect_error(ValueError, "no LoRA adapters"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "out", "base", ["o_proj"], 8.0)

    # spec.check_export() runs up front on both export_peft and export_peft_from_checkpoint.
    class _UnexportableSpec(FormatSpec):
        def check_export(self) -> None:
            raise ValueError("spec cannot be exported")

    bad_spec = _UnexportableSpec(spec.rules)
    with expect_error(ValueError, "spec cannot be exported"):
        export_peft(live_model, bad_spec, tmp_path / "bad_spec_live", "base")
    with expect_error(ValueError, "spec cannot be exported"):
        export_peft_from_checkpoint(tmp_path / "ckpt", bad_spec, tmp_path / "bad_spec_ckpt", "base", ["o_proj"], 8.0)

    # < 2-D canonical shape in checkpoint is refused cleanly before indexing [-2].
    bad_1d_idx = SimpleNamespace(
        trainable_only=True,
        entries={
            "model/Llama/blocks/0/attention/out_linear/lora_A": make_fake_dcp_entry(
                "model/Llama/blocks/0/attention/out_linear/lora_A", (64,)
            ),
            "model/Llama/blocks/0/attention/out_linear/lora_B": make_fake_dcp_entry(
                "model/Llama/blocks/0/attention/out_linear/lora_B", (1, 1, 64, RANK)
            ),
        },
    )
    monkeypatch.setattr(dcp, "read_index", lambda _d: bad_1d_idx)
    with expect_error(ValueError, "2-D canonical shape"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "out", "base", ["o_proj"], 8.0)

    # Qualified per-layer target_modules (q_proj only in layer 0, v_proj only in layer 1) export offline cleanly.
    l0_a = "LoraModel/model/blocks/0/attention/qkv_linear/lora_A"
    l0_b = "LoraModel/model/blocks/0/attention/qkv_linear/lora_B"
    l1_a = "LoraModel/model/blocks/1/attention/qkv_linear/lora_A"
    l1_b = "LoraModel/model/blocks/1/attention/qkv_linear/lora_B"
    per_layer_idx = SimpleNamespace(
        trainable_only=True,
        entries={
            f"model/{l0_a}": make_fake_dcp_entry(f"model/{l0_a}", (1, 1, RANK, 64)),
            f"model/{l0_b}": make_fake_dcp_entry(f"model/{l0_b}", (1, 1, 128, RANK)),
            f"model/{l1_a}": make_fake_dcp_entry(f"model/{l1_a}", (1, 1, RANK, 64)),
            f"model/{l1_b}": make_fake_dcp_entry(f"model/{l1_b}", (1, 1, 128, RANK)),
        },
    )
    b0 = np.zeros((128, RANK), dtype=np.float32)
    b0[:64] = np.arange(64 * RANK, dtype=np.float32).reshape(64, RANK)
    b1 = np.zeros((128, RANK), dtype=np.float32)
    b1[96:] = np.full((32, RANK), 2.0, dtype=np.float32)
    per_layer_arrays = {
        l0_a: np.ones((RANK, 64), dtype=np.float32),
        l0_b: b0,
        l1_a: np.full((RANK, 64), 3.0, dtype=np.float32),
        l1_b: b1,
    }
    monkeypatch.setattr(dcp, "read_index", lambda _d: per_layer_idx)
    monkeypatch.setattr(dcp, "iter_canonical", lambda _d, names, index: [(n, per_layer_arrays[n]) for n in names])
    qual_targets = ["model.layers.0.self_attn.q_proj", "model.layers.1.self_attn.v_proj"]
    # Unknown target_modules entry not adapted by any checkpoint layer is refused.
    with expect_error(ValueError, "which no adapter in the checkpoint adapts"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", spec, tmp_path / "unknown_out", "base", [*qual_targets, "o_proj"], 8.0
        )
    qual_out = export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "qual_out", "base", qual_targets, 8.0)
    qual_cfg = json.loads((qual_out / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    assert qual_cfg["target_modules"] == qual_targets
    from safetensors.numpy import load_file as _load_st

    qual_tensors = _load_st(str(qual_out / ADAPTER_WEIGHTS_NAME))
    q0_a_key, q0_b_key = peft_keys("model.layers.0.self_attn.q_proj.weight")
    v1_a_key, v1_b_key = peft_keys("model.layers.1.self_attn.v_proj.weight")
    assert sorted(qual_tensors) == sorted([q0_a_key, q0_b_key, v1_a_key, v1_b_key])
    np.testing.assert_array_equal(qual_tensors[q0_a_key], per_layer_arrays[l0_a])
    np.testing.assert_array_equal(qual_tensors[q0_b_key], RopePermute(2).inverse_np(b0[:64]))
    np.testing.assert_array_equal(qual_tensors[v1_a_key], per_layer_arrays[l1_a])
    np.testing.assert_array_equal(qual_tensors[v1_b_key], b1[96:])

    # Multi-level wrapped trainable_only checkpoint resolves via inferred consistent wrapper root (including against a
    # multi-segment spec_root like "Wrapper/backbone").
    deep_a = "Outer/Inner/LoraModel/model/backbone/blocks/0/attention/out_linear/lora_A"
    deep_b = "Outer/Inner/LoraModel/model/backbone/blocks/0/attention/out_linear/lora_B"
    deep_idx = SimpleNamespace(
        trainable_only=True,
        entries={
            f"model/{deep_a}": make_fake_dcp_entry(f"model/{deep_a}", (1, 1, RANK, 64)),
            f"model/{deep_b}": make_fake_dcp_entry(f"model/{deep_b}", (1, 1, 64, RANK)),
        },
    )
    deep_arrays = {
        deep_a: np.ones((RANK, 64), dtype=np.float32),
        deep_b: np.full((64, RANK), 0.5, dtype=np.float32),
    }
    monkeypatch.setattr(dcp, "read_index", lambda _d: deep_idx)
    monkeypatch.setattr(dcp, "iter_canonical", lambda _d, names, index: [(n, deep_arrays[n]) for n in names])
    wrapped_spec = _small_llama_spec(root="Wrapper/backbone")
    deep_out = export_peft_from_checkpoint(
        tmp_path / "ckpt", wrapped_spec, tmp_path / "deep_out", "base", ["o_proj"], 8.0
    )
    deep_tensors = _load_st(str(deep_out / ADAPTER_WEIGHTS_NAME))
    np.testing.assert_array_equal(
        deep_tensors[peft_keys("model.layers.0.self_attn.o_proj.weight")[1]], deep_arrays[deep_b]
    )

    # Invalid lora_dropout / revision fail up front before inspecting the model or reading a checkpoint index.
    with expect_error(ValueError, "lora_dropout"):
        export_peft(object(), spec, tmp_path / "bad_drop", "base", lora_dropout=1.5)
    with expect_error(TypeError, "revision"):
        export_peft_from_checkpoint(tmp_path / "missing_ckpt", spec, tmp_path / "bad_rev", "base", ["o_proj"], 8.0, revision=123)  # type: ignore[arg-type]

    # Single-slot lora_A on a fused multi-projection layer is refused under default per_projection=True, and exported
    # cleanly as shared-A when per_projection=False is passed explicitly.
    shared_idx = SimpleNamespace(
        trainable_only=True,
        entries={
            f"model/{l0_a}": make_fake_dcp_entry(f"model/{l0_a}", (1, 1, RANK, 64)),
            f"model/{l0_b}": make_fake_dcp_entry(f"model/{l0_b}", (1, 1, 128, RANK)),
        },
    )
    shared_arrays = {l0_a: np.ones((RANK, 64), dtype=np.float32), l0_b: np.ones((128, RANK), dtype=np.float32)}
    monkeypatch.setattr(dcp, "read_index", lambda _d: shared_idx)
    monkeypatch.setattr(dcp, "iter_canonical", lambda _d, names, index: [(n, shared_arrays[n]) for n in names])
    with expect_error(ValueError, "per_projection=False"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", spec, tmp_path / "shared_refused", "base", ["q_proj", "k_proj", "v_proj"], 8.0
        )
    shared_out = export_peft_from_checkpoint(
        tmp_path / "ckpt",
        spec,
        tmp_path / "shared_ok",
        "base",
        ["q_proj", "k_proj", "v_proj"],
        8.0,
        per_projection=False,
    )
    shared_tensors = _load_st(str(shared_out / ADAPTER_WEIGHTS_NAME))
    for proj in ("q_proj", "k_proj", "v_proj"):
        np.testing.assert_array_equal(
            shared_tensors[peft_keys(f"model.layers.0.self_attn.{proj}.weight")[0]], shared_arrays[l0_a]
        )

    # _write_adapter refuses when adapter_config.json is an existing directory, and overwrites existing files cleanly.
    layer = _qkv_layer(adapted=(True, False, False))
    cfg = adapter_config([layer], "base")
    arrays = {
        layer.a: np.ones((RANK, 6), dtype=np.float32),
        layer.b: np.concatenate([np.ones((16, RANK), dtype=np.float32), np.zeros((16, RANK), dtype=np.float32)]),
    }
    bad_out = tmp_path / "dir_collision"
    (bad_out / ADAPTER_CONFIG_NAME).mkdir(parents=True)
    with expect_error(IsADirectoryError, "cannot replace directory"):
        _write_adapter([layer], arrays, cfg, bad_out, np.float32)

    overwrite_dir = tmp_path / "overwrite"
    _write_adapter([layer], arrays, cfg, overwrite_dir, np.float32)
    arrays2 = {**arrays, layer.a: np.full((RANK, 6), 2.0, dtype=np.float32)}
    _write_adapter([layer], arrays2, cfg, overwrite_dir, np.float32)
    from safetensors.numpy import load_file

    reloaded = load_file(str(overwrite_dir / ADAPTER_WEIGHTS_NAME))
    np.testing.assert_array_equal(reloaded[peft_keys("m.q_proj.weight")[0]], arrays2[layer.a])


# ── Device: against transformers + peft ──


@pytest.fixture(autouse=True)
def _reset_graph_after_device_test(request):
    yield
    if request.node.get_closest_marker("requires_device") is not None:
        ttml.autograd.AutoContext.get_instance().reset_graph()


SEQ = 32
TARGETS = ["q_proj", "v_proj", "o_proj", "gate_proj"]


def _randomize(model, layers, seed: int) -> None:
    """Random LoRA weights, zero in the rows of the blocks that aren't adapted (as training keeps them)."""
    rng = np.random.default_rng(seed)
    arrays = {}
    current = dict(dcp.canonical_parameters(model, names=[n for layer in layers for n in (layer.a, layer.b)]))
    for layer in layers:
        a = current[layer.a]
        b = current[layer.b]
        arrays[layer.a] = rng.standard_normal(a.shape).astype(np.float32) * 0.1
        b_new = rng.standard_normal(b.shape).astype(np.float32) * 0.05
        start = 0
        for ref, has_adapter in zip(layer.rule.target.tensors, layer.adapted):
            if not has_adapter:
                b_new[..., start : start + ref.shape[0], :] = 0.0
            start += ref.shape[0]
        arrays[layer.b] = b_new
    dcp.assign_canonical(model, arrays)


def _hf_logits(base_dir, auto_cls, ids, adapter_dir=None) -> np.ndarray:
    """HF's float32 logits for *ids*: the base model, or the base model with the adapter merged by ``peft``."""
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")

    model = auto_cls.from_pretrained(base_dir, dtype=torch.float32)
    if adapter_dir is not None:
        model = peft.PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    with torch.no_grad():
        return model.eval()(torch.from_numpy(ids)).logits[0].numpy()


# Relative L2 tolerance on the BF16 adapter logit delta vs. float32 PEFT merge: passing BF16 runs sit around 1-3%,
# whereas skipping RopePermute or swapping fused blocks exceeds 50%.
MAX_DELTA_ERROR = 0.06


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
@pytest.mark.parametrize(
    ("rows", "adapted", "rank"),
    [
        ((32, 16, 16), (True, False, True), 8),
        ((32, 16, 16), (True, False, False), 8),
        ((64,), (True,), 8),
    ],
    ids=["two_slots_r8", "single_slot_partial_r8", "single_block_all_adapted_r8"],
)
def test_lora_linear_blocks_backward_matches_reference(rows, adapted, rank):
    """Single-device ``LoraLinear`` backward with ``LoraBlocks`` across all ``_BlockDiagonal`` paths."""
    dim = sum(rows)
    base = LinearLayer(dim, dim, has_bias=False)
    layer = LoraLinear(base, LoraConfig(rank=rank, alpha=2.0 * rank), LoraBlocks(rows, adapted))
    rng = np.random.default_rng(12)
    b_init = rng.uniform(-0.5, 0.5, (1, 1, dim, rank)).astype(np.float32)
    layer.lora_B.tensor.set_value(
        ttml.autograd.Tensor.from_numpy(b_init, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
    )
    x = ttml.autograd.Tensor.from_numpy(
        rng.standard_normal((1, 1, SEQ, dim)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    x.set_requires_grad(True)
    g = ttml.autograd.Tensor.from_numpy(
        rng.standard_normal((1, 1, SEQ, dim)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )

    loss = ttml.ops.unary.mean(layer(x) * g)
    loss.backward(False)

    slots = sum(adapted)
    mask = block_diagonal_mask(rows, adapted, rank)
    x_ref = x.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    g_ref = g.to_numpy(ttnn.DataType.FLOAT32)[0, 0] / (SEQ * dim)
    w_ref = layer.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    a_ref = layer.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    b_ref = layer.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    b_bd = np.tile(b_ref, (1, slots)) * mask
    ref_dA, ref_dB_bd, ref_dx = lora_linear_reference_grads(x_ref, w_ref, a_ref, b_bd, g_ref, layer.scaling)
    ref_dB = (ref_dB_bd * mask).reshape(dim, slots, rank).sum(axis=1)

    dA = ttml.autograd.Tensor(layer.lora_A.tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    dB = ttml.autograd.Tensor(layer.lora_B.tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    dx = ttml.autograd.Tensor(x.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    for got, ref, name in ((dA, ref_dA, "dA"), (dB, ref_dB, "dB"), (dx, ref_dx, "dx")):
        np.testing.assert_allclose(got, ref, rtol=5e-2, atol=2e-2 * np.abs(ref).max(), err_msg=name)
    if (~mask.any(axis=1)).any():
        assert not dB[~mask.any(axis=1)].any(), "unadapted rows get no grad"


@pytest.mark.requires_device
@pytest.mark.parametrize(
    ("rows", "adapted", "rank"),
    [
        ((32, 16, 16), (True, False, True), 8),
        ((32, 16, 16), (True, False, False), 8),
    ],
    ids=["two_slots_r8", "single_slot_partial_r8"],
)
def test_block_diagonal_forward_and_backward_are_bit_exact(rows, adapted, rank):
    """``_block_diagonal`` forward equals ``tile(B) * mask`` bit-for-bit in BF16 (HiFi4 + fp32_dest_acc), and its
    backward sums the masked slot gradients without LoFi truncation."""
    from ttml.modules.lora import _block_diagonal, _create_block_constants

    dim = sum(rows)
    slots = sum(adapted)
    rng = np.random.default_rng(77)
    b_np = rng.uniform(-1.0, 1.0, (1, 1, dim, rank)).astype(np.float32)
    b_tensor = ttml.autograd.Tensor.from_numpy(b_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    b_tensor.set_requires_grad(True)

    constants = _create_block_constants(LoraBlocks(rows, adapted), rank)
    out = _block_diagonal(b_tensor, constants)
    b_bf16 = b_tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    mask = block_diagonal_mask(rows, adapted, rank)
    expected_fwd = np.tile(b_bf16, (1, slots)) * mask
    np.testing.assert_array_equal(out.to_numpy(ttnn.DataType.FLOAT32)[0, 0], expected_fwd)

    g_np = rng.uniform(-1.0, 1.0, (1, 1, dim, slots * rank)).astype(np.float32)
    g_tensor = ttml.autograd.Tensor.from_numpy(g_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    loss = ttml.ops.unary.mean(out * g_tensor)
    loss.backward(False)

    g_bf16 = g_tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0] / (dim * slots * rank)
    expected_dB = (g_bf16 * mask).reshape(dim, slots, rank).sum(axis=1)
    dB = ttml.autograd.Tensor(b_tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    np.testing.assert_allclose(dB, expected_dB, rtol=1e-3, atol=1e-6)
    assert not dB[~mask.any(axis=1)].any(), "unadapted rows must stay strictly zero"


@pytest.mark.requires_device
def test_lora_linear_frozen_lora_b_skips_weight_grad():
    """When ``lora_B`` is frozen, ``_block_diagonal`` returns a non-grad tensor while ``lora_A`` and ``x`` still get
    their exact reference gradients."""
    rows, adapted, rank = (32, 16, 16), (True, False, True), 8
    dim = sum(rows)
    base = LinearLayer(dim, dim, has_bias=False)
    layer = LoraLinear(base, LoraConfig(rank=rank, alpha=2.0 * rank), LoraBlocks(rows, adapted))
    rng = np.random.default_rng(14)
    b_init = rng.uniform(-0.5, 0.5, (1, 1, dim, rank)).astype(np.float32)
    layer.lora_B.tensor.set_value(
        ttml.autograd.Tensor.from_numpy(b_init, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
    )
    layer.lora_B.tensor.set_requires_grad(False)
    assert not layer._lora_B().get_requires_grad()

    x = ttml.autograd.Tensor.from_numpy(
        rng.standard_normal((1, 1, SEQ, dim)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    x.set_requires_grad(True)
    g = ttml.autograd.Tensor.from_numpy(
        rng.standard_normal((1, 1, SEQ, dim)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    loss = ttml.ops.unary.mean(layer(x) * g)
    loss.backward(False)

    assert not layer.lora_B.tensor.is_grad_initialized()
    slots = sum(adapted)
    mask = block_diagonal_mask(rows, adapted, rank)
    x_ref = x.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    g_ref = g.to_numpy(ttnn.DataType.FLOAT32)[0, 0] / (SEQ * dim)
    w_ref = layer.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    a_ref = layer.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    b_ref = layer.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    b_bd = np.tile(b_ref, (1, slots)) * mask
    ref_dA, _, ref_dx = lora_linear_reference_grads(x_ref, w_ref, a_ref, b_bd, g_ref, layer.scaling)

    dA = ttml.autograd.Tensor(layer.lora_A.tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    dx = ttml.autograd.Tensor(x.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    np.testing.assert_allclose(dA, ref_dA, rtol=5e-2, atol=2e-2 * np.abs(ref_dA).max())
    np.testing.assert_allclose(dx, ref_dx, rtol=5e-2, atol=2e-2 * np.abs(ref_dx).max())


@pytest.mark.requires_device
def test_swiglu_lora_fallback_backward():
    """Wrapped projections in ``Qwen3MLP``, non-TP ``DeepSeekMLP`` (``forward`` and ``partial_forward``), and
    ``Expert`` match a float32 NumPy SwiGLU+LoRA reference in both forward and backward."""
    from ttml.models.deepseek.moe import Expert
    from ttml.models.deepseek.transformer import DeepSeekMLP
    from ttml.models.qwen3.transformer import Qwen3MLP

    rng = np.random.default_rng(21)
    dim, inter_dim, rank = 64, 128, 8

    cases = (
        (
            Qwen3MLP(dim, inter_dim),
            [r"gate_proj", r"up_proj", r"down_proj"],
            ("gate_proj", "up_proj", "down_proj"),
            False,
        ),
        (DeepSeekMLP(dim, inter_dim), [r"w1", r"w3", r"w2"], ("w1", "w3", "w2"), False),
        (DeepSeekMLP(dim, inter_dim), [r"w1", r"w3", r"w2"], ("w1", "w3", "w2"), True),
        (Expert(dim, inter_dim), [r"w1", r"w3", r"w2"], ("w1", "w3", "w2"), False),
    )
    for module, target, (n1, n3, n2), use_partial in cases:
        lora = LoraModel(module, LoraConfig(rank=rank, alpha=2.0 * rank, target_modules=target))
        for name, param in lora.parameters().items():
            if name.endswith("/lora_B"):
                b_init = rng.uniform(-0.3, 0.3, tuple(param.shape())).astype(np.float32)
                param.set_value(
                    ttml.autograd.Tensor.from_numpy(b_init, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
                )
        x = ttml.autograd.Tensor.from_numpy(
            rng.standard_normal((1, 1, SEQ, dim)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        x.set_requires_grad(True)
        g = ttml.autograd.Tensor.from_numpy(
            rng.standard_normal((1, 1, SEQ, dim)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        out = module.partial_forward(x) if use_partial else lora(x)
        loss = ttml.ops.unary.mean(out * g)
        loss.backward(False)

        p1, p3, p2 = getattr(module, n1), getattr(module, n3), getattr(module, n2)
        x_ref = x.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
        g_ref = g.to_numpy(ttnn.DataType.FLOAT32)[0, 0] / (SEQ * dim)
        w1, a1, b1 = (
            p1.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
            p1.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
            p1.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
        )
        w3, a3, b3 = (
            p3.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
            p3.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
            p3.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
        )
        w2, a2, b2 = (
            p2.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
            p2.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
            p2.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
        )
        ref_out, (ref_dA1, ref_dB1), (ref_dA3, ref_dB3), (ref_dA2, ref_dB2), ref_dx = swiglu_lora_reference(
            x_ref, w1, a1, b1, w3, a3, b3, w2, a2, b2, g_ref, p1.scaling
        )

        checks = (
            (out.to_numpy(ttnn.DataType.FLOAT32)[0, 0], ref_out, "output"),
            (
                ttml.autograd.Tensor(p1.lora_A.tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0],
                ref_dA1,
                f"{n1}.lora_A",
            ),
            (
                ttml.autograd.Tensor(p1.lora_B.tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0],
                ref_dB1,
                f"{n1}.lora_B",
            ),
            (
                ttml.autograd.Tensor(p3.lora_A.tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0],
                ref_dA3,
                f"{n3}.lora_A",
            ),
            (
                ttml.autograd.Tensor(p3.lora_B.tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0],
                ref_dB3,
                f"{n3}.lora_B",
            ),
            (
                ttml.autograd.Tensor(p2.lora_A.tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0],
                ref_dA2,
                f"{n2}.lora_A",
            ),
            (
                ttml.autograd.Tensor(p2.lora_B.tensor.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0],
                ref_dB2,
                f"{n2}.lora_B",
            ),
            (ttml.autograd.Tensor(x.get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)[0, 0], ref_dx, "dx"),
        )
        for got, ref, what in checks:
            assert np.all(np.isfinite(got)), f"{type(module).__name__} {what}: non-finite"
            rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            assert rel < 0.06, f"{type(module).__name__} {what}: relative L2 error {rel:.3f} exceeds 0.06"
        ttml.autograd.AutoContext.get_instance().reset_graph()


@pytest.mark.requires_device
def test_overlapping_target_blocks_patterns_are_refused(expect_error):
    from ttml.modules import AbstractModuleBase

    class _TwoLinears(AbstractModuleBase):
        def __init__(self):
            super().__init__()
            self.qkv_linear = LinearLayer(32, 64, has_bias=False)

    cfg = LoraConfig(
        rank=4,
        alpha=8.0,
        target_modules=[r"qkv_linear"],
        target_blocks={
            r"qkv": LoraBlocks((32, 32), (True, False)),
            r"linear": LoraBlocks((32, 32), (False, True)),
        },
    )
    with expect_error(ValueError, "multiple target_blocks"):
        LoraModel(_TwoLinears(), cfg)
    with expect_error(TypeError, "LoraBlocks"):
        LoraModel(
            _TwoLinears(),
            LoraConfig(rank=4, alpha=8.0, target_modules=[r"qkv_linear"], target_blocks={r"qkv_linear": None}),  # type: ignore[dict-item]
        )
    with expect_error(ValueError, "matched no layer"):
        LoraModel(
            _TwoLinears(),
            LoraConfig(
                rank=4,
                alpha=8.0,
                target_modules=[r"qkv_linear"],
                target_blocks={r"nonexistent": LoraBlocks((32, 32), (True, False))},
            ),
        )
    with expect_error(ValueError, "layer of 64"):
        LoraLinear(
            LinearLayer(32, 64, has_bias=False), LoraConfig(rank=4, alpha=8.0), LoraBlocks((16, 16), (True, False))
        )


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
    _randomize(lora, lora_layers(lora, spec), seed=3)
    export_peft(lora, spec, adapter_dir, base_model_name_or_path=str(base_dir))

    config = json.loads((adapter_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["target_modules"] == sorted(TARGETS)
    assert_adapter_matches_peft(model, lora, ids, base_dir, adapter_dir, transformers.LlamaForCausalLM, base_logits)


@pytest.mark.requires_device
def test_a_llama_adapter_loads_back_bit_for_bit(tmp_path, expect_error):
    base_dir, adapter_dir = tmp_path / "base", tmp_path / "adapter"
    model, spec = _llama(base_dir)
    targets, blocks = lora_targets(spec, TARGETS)
    config = LoraConfig(rank=RANK, alpha=8, target_modules=targets, target_blocks=blocks)
    lora = LoraModel(model, config)
    layers = lora_layers(lora, spec)
    _randomize(lora, layers, seed=4)
    export_peft(lora, spec, adapter_dir, base_model_name_or_path="base-model")
    saved = dict(dcp.canonical_parameters(lora, names=[n for layer in layers for n in (layer.a, layer.b)]))

    fresh, _ = _llama(tmp_path / "base2")
    fresh_lora = LoraModel(fresh, config)
    with expect_error(ValueError, "is for 'base-model'"):
        load_peft(fresh_lora, spec, adapter_dir, base_model_name_or_path="another-model")
    load_peft(fresh_lora, spec, adapter_dir, base_model_name_or_path="base-model")
    for name, array in dcp.canonical_parameters(fresh_lora, names=saved):
        assert array.view(np.uint16).tobytes() == saved[name].view(np.uint16).tobytes(), name


def _assert_same_adapter(expected_dir, got_dir) -> None:
    from safetensors.numpy import load_file

    expected = load_file(str(expected_dir / ADAPTER_WEIGHTS_NAME))
    got = load_file(str(got_dir / ADAPTER_WEIGHTS_NAME))
    assert sorted(got) == sorted(expected)
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key], err_msg=key)
    assert (got_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8") == (
        expected_dir / ADAPTER_CONFIG_NAME
    ).read_text(encoding="utf-8")


@pytest.mark.requires_device
def test_a_dcp_checkpoint_exports_the_adapter_the_live_model_does(tmp_path, expect_error):
    """Offline, from what a LoRA run saves with ``trainable_only``: an adapter per projection on the fused layers."""
    model, spec = _llama(tmp_path / "base")
    targets, blocks = lora_targets(spec, TARGETS)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=targets, target_blocks=blocks))
    _randomize(lora, lora_layers(lora, spec), seed=7)
    export_peft(lora, spec, tmp_path / "live", base_model_name_or_path="base")
    dcp.save(str(tmp_path / "ckpt"), model=lora, trainable_only=True)

    with expect_error(ValueError, "do not match"):  # k_proj had no adapter of its own
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "wrong", "base", [*TARGETS, "k_proj"], 8)
    with expect_error(ValueError, "do not match"):  # o_proj had one
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "wrong", "base", ["q_proj", "v_proj"], 8)
    # Same slot count on qkv_linear (k_proj instead of v_proj) is caught by non-zero unadapted rows.
    with expect_error(ValueError, "non-zero"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", spec, tmp_path / "wrong", "base", ["q_proj", "k_proj", "o_proj", "gate_proj"], 8
        )
    assert not (tmp_path / "wrong").exists()
    offline = export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "offline", "base", TARGETS, 8)
    _assert_same_adapter(tmp_path / "live", offline)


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
    _randomize(lora, layers, seed=5)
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
            grad = ttml.autograd.Tensor(params[name].get_grad(), False).to_numpy(ttnn.DataType.FLOAT32)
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
            _randomize(lora, layers, seed=6)
            arrays = dict(dcp.canonical_parameters(lora, names=[n for layer in layers for n in (layer.a, layer.b)]))
        else:
            dcp.assign_canonical(lora, {name: np.asarray(a, dtype=np.float32) for name, a in arrays.items()})
        out = tmp_path / strategy.name
        export_peft(lora, spec, out, base_model_name_or_path="base")
        adapters[strategy] = out
        ckpt = tmp_path / f"{strategy.name}_ckpt"
        dcp.save(str(ckpt), model=lora, trainable_only=True)
        hf_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
        offline = export_peft_from_checkpoint(
            ckpt, spec, tmp_path / f"{strategy.name}_offline", "base", hf_targets, 8, per_projection=False
        )
        _assert_same_adapter(out, offline)
    _assert_same_adapter(adapters[TPStrategy.NONE], adapters[TPStrategy.TENSOR])


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_a_b_whose_declared_rows_disagree_with_the_spec_is_refused(tmp_path, expect_error):
    """Under TP, B's rows are put back in order by the segments its layer declares, then cut by the spec's HF
    tensors. Declared as [k; q; v], the same row total, they would be cut wrong: export and load both refuse.
    """
    from ttml.models import EmbeddingPlacement
    from ttml.models.llama import Llama, load_from_safetensors
    from ttml.parallel import TPStrategy

    source = tmp_path / "source"
    source.mkdir()
    write_hf_checkpoint(source, hf_tensors())
    model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.Replicated))
    load_from_safetensors(model, source)
    spec = Llama.hf_spec(model.config, model.parameters())
    targets = ["q_proj", "k_proj", "v_proj"]
    target_modules, blocks = lora_targets(spec, targets, per_projection=False)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=target_modules, target_blocks=blocks))
    # Export a valid adapter before corrupting checkpoint_layout so we can also test load_peft refusal.
    valid_adapter = export_peft(lora, spec, tmp_path / "valid", base_model_name_or_path="base")

    q_rows, kv_rows = N_HEADS * MODEL_HEAD_DIM, N_KV_HEADS * MODEL_HEAD_DIM
    model.blocks[0].attention.qkv_linear.lora_B.checkpoint_layout = {"fused": (2, (kv_rows, q_rows, kv_rows))}

    with expect_error(ValueError, "disagree"):
        export_peft(lora, spec, tmp_path / "live", base_model_name_or_path="base")
    assert not (tmp_path / "live").exists()
    dcp.save(str(tmp_path / "ckpt"), model=lora, trainable_only=True)
    with expect_error(ValueError, "disagree"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", spec, tmp_path / "offline", "base", targets, 8, per_projection=False
        )
    assert not (tmp_path / "offline").exists()
    with expect_error(ValueError, "disagree"):
        load_peft(lora, spec, valid_adapter, base_model_name_or_path="base")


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

    def mesh_logits(model, ids) -> np.ndarray:
        model.eval()
        logits = model(
            ttml.autograd.Tensor.from_numpy(
                ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
            ),
            build_causal_mask(SEQ, device=True),
        )
        device = ttml.autograd.AutoContext.get_instance().get_device()
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 3)
        values = logits.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        return values.reshape(SEQ, -1)[:, : model.config.vocab_size]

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
            base_logits = mesh_logits(model, ids)
        if arrays is None:
            _randomize(lora, layers, seed=8)
            arrays = dict(dcp.canonical_parameters(lora, names=[n for layer in layers for n in (layer.a, layer.b)]))
        else:
            dcp.assign_canonical(lora, {name: np.asarray(a, dtype=np.float32) for name, a in arrays.items()})
        export_peft(lora, spec, tmp_path / strategy.name, base_model_name_or_path=str(base_dir))
    tp_dir = tmp_path / TPStrategy.TENSOR.name

    moved = mesh_logits(model, ids) - base_logits
    hf_base = _hf_logits(base_dir, transformers.LlamaForCausalLM, ids)
    expected = _hf_logits(base_dir, transformers.LlamaForCausalLM, ids, tp_dir) - hf_base
    assert np.linalg.norm(expected) > 0.1 * np.linalg.norm(hf_base), "premise: the adapter moves the logits"
    error = np.linalg.norm(moved - expected) / np.linalg.norm(expected)
    assert error < MAX_DELTA_ERROR, f"the TP adapters' effect is {error:.1%} off the peft merge's"
    _assert_same_adapter(tmp_path / TPStrategy.NONE.name, tp_dir)

    _, fresh, spec = build(TPStrategy.TENSOR)
    load_peft(fresh, spec, tmp_path / TPStrategy.NONE.name, base_model_name_or_path=str(base_dir))
    names = [n for layer in lora_layers(fresh, spec) for n in (layer.a, layer.b)]
    for name, array in dcp.canonical_parameters(fresh, names=names):
        assert array.view(np.uint16).tobytes() == arrays[name].view(np.uint16).tobytes(), name
