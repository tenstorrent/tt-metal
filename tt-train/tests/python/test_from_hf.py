# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.formats.hf.check``, ``ttml.models.check_hf`` / ``from_hf``, ``LlamaConfig.check_tensor_parallel``,
and ``sft_collate_fn``'s padding and mesh mapper options."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

import ttml
import ttnn
from bf16_ulp import assert_within_bf16_ulp
from hf_io_test_helpers import (
    GPT2_EMBD,
    GPT2_HEADS,
    GPT2_LAYERS,
    GPT2_VOCAB,
    LOGITS_MAX_ULP,
    LOGITS_P99_ULP,
    hf_gpt2,
    hf_qwen3,
    ttml_causal_logits,
)
from llama_safetensors_helpers import hf_llama, read_safetensors_dir
from ttml.datasets.hf_dataloader import sft_collate_fn
from ttml.models import EmbeddingPlacement, HfLora, LlamaConfig, check_hf, from_hf
from ttml.modules import LoraBlocks, LoraModel
from ttml.parallel import TPStrategy

safetensors_numpy = pytest.importorskip("safetensors.numpy")


def _llama(directory, tied=False):
    return hf_llama(directory, tied)


def _qwen3(directory, tied=False):
    return hf_qwen3(directory, tied)


def _pop_safetensors(directory) -> dict[str, np.ndarray]:
    """Read every tensor in *directory*'s safetensors shards and unlink those shards so the test can rewrite them."""
    tensors = read_safetensors_dir(directory)
    for path in sorted(directory.glob("*.safetensors")):
        path.unlink()
    return tensors


# ── Device-free: hf.check, check_hf, LlamaConfig.check_tensor_parallel, HfLora, sft_collate_fn guards ──


def test_models_import_stays_decoupled_from_formats_and_does_not_shadow():
    # Verify in a clean subprocess because this test module imports hf_io_test_helpers (which imports dcp).
    # Exit via os._exit so _ttml's atexit hook never tries to open the cluster while the parent holds a device.
    probe = (
        "import os, sys, traceback\n"
        "code = 0\n"
        "try:\n"
        "    import ttml, ttml.models\n"
        "    leaked = [m for m in sys.modules if m == 'ttml.formats' "
        "or m.startswith(('ttml.formats.', 'ttml.distributed_checkpointing'))]\n"
        "    assert not leaked, f'leaked modules: {leaked}'\n"
        "except BaseException:\n"
        "    traceback.print_exc()\n"
        "    code = 1\n"
        "finally:\n"
        "    sys.stdout.flush()\n"
        "    sys.stderr.flush()\n"
        "    os._exit(code)\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    import ttml.models.builder as builder_mod

    assert callable(ttml.models.from_hf) and builder_mod.from_hf is ttml.models.from_hf
    assert ttml.models.builder is builder_mod


def test_hf_check_supports_open_checkpoint_plans_aliases_slice_rows_and_guards(tmp_path, expect_error):
    from ttml.formats import TensorRef, Transpose, WeightRule, hf
    from ttml.formats.hf import HfCheckpoint, HfLoadPlan, HfSpec
    from ttml.models.nanogpt import NanoGPT, NanoGPTConfig

    with expect_error(TypeError, "HfSpec"):
        hf.check(tmp_path, object())  # type: ignore[arg-type]

    # NanoGPT exercises canonical_name, aliases, and prepare_load returning an HfLoadPlan with rules and slice_rows
    # when the checkpoint's wpe.weight has more rows than block_size.
    gpt2_dir = tmp_path / "gpt2"
    hf_gpt2(gpt2_dir, tied=True)
    cfg = NanoGPTConfig(
        vocab_size=GPT2_VOCAB,
        block_size=32,  # shorter than hf_gpt2's 64 positions -> wpe.weight uses slice_rows
        n_embd=GPT2_EMBD,
        n_layer=GPT2_LAYERS,
        n_head=GPT2_HEADS,
    )
    gpt2_spec = NanoGPT.hf_spec(cfg)
    hf.check(gpt2_dir, gpt2_spec)

    # Pre-opened HfCheckpoint stays open after hf.check (shape reads the live file handle).
    with HfCheckpoint(gpt2_dir, gpt2_spec.canonical_name) as ckpt:
        hf.check(ckpt, gpt2_spec)
        assert ckpt.shape("transformer.wte.weight") == (GPT2_VOCAB, GPT2_EMBD)

    # Too-few rows for a slice_rows target is rejected.
    short_dir = tmp_path / "gpt2_short"
    hf_gpt2(short_dir, tied=True)
    tensors = _pop_safetensors(short_dir)
    tensors["transformer.wpe.weight"] = tensors["transformer.wpe.weight"][:16]
    safetensors_numpy.save_file(tensors, str(short_dir / "model.safetensors"))
    with expect_error(RuntimeError, "wpe.weight has 16 positions"):
        hf.check(short_dir, gpt2_spec)

    # Synthetic checkpoint covering invalid prepare_load return, 1-D / unknown / transformed / fused slice_rows,
    # too-few rows on a valid 2-D slice_rows target, and unknown / 1-D allow_row_padding (ValueError, never IndexError).
    synth = tmp_path / "synth"
    synth.mkdir()
    safetensors_numpy.save_file(
        {
            "w1d": np.zeros((16,), dtype=np.float32),
            "w2d": np.zeros((8, 4), dtype=np.float32),
            "w2d_plain": np.zeros((8, 4), dtype=np.float32),
            "a": np.zeros((4, 4), dtype=np.float32),
            "b": np.zeros((4, 4), dtype=np.float32),
        },
        str(synth / "model.safetensors"),
    )
    rule_1d = WeightRule.one_to_one("p1d", "w1d", (16,))
    rule_tr = WeightRule.one_to_one("ptr", "w2d", (8, 4), transforms=Transpose())
    rule_plain = WeightRule.one_to_one("pplain", "w2d_plain", (8, 4))
    rule_fused = WeightRule.fuse("pfused", [TensorRef("a", (4, 4)), TensorRef("b", (4, 4))])
    base_spec = HfSpec(rules=(rule_1d, rule_tr, rule_plain, rule_fused))
    hf.check(synth, base_spec)

    tall_plain = WeightRule.one_to_one("pplain", "w2d_plain", (12, 4))
    hf.check(synth, replace(base_spec, prepare_load=lambda *_: HfLoadPlan(allow_row_padding=("pplain",))))
    hf.check(
        synth,
        HfSpec(
            rules=(WeightRule.one_to_one("pplain", "alias_plain", (8, 4)),),
            prepare_load=lambda *_: HfLoadPlan(aliases={"alias_plain": "w2d_plain"}),
        ),
    )
    with expect_error(RuntimeError, r"implies \[>= 12, 4\]"):
        hf.check(
            synth,
            HfSpec(
                rules=(tall_plain,),
                prepare_load=lambda *_: HfLoadPlan(slice_rows=("pplain",)),
            ),
        )

    with expect_error(TypeError, "HfLoadPlan or None"):
        hf.check(synth, replace(base_spec, prepare_load=lambda *_: "bad"))
    with expect_error(ValueError, "1-to-1 untransformed 2-D"):
        hf.check(synth, replace(base_spec, prepare_load=lambda *_: HfLoadPlan(slice_rows=("p1d",))))
    with expect_error(ValueError, "1-to-1 untransformed 2-D"):
        hf.check(synth, replace(base_spec, prepare_load=lambda *_: HfLoadPlan(slice_rows=("ptr",))))
    with expect_error(ValueError, "1-to-1 untransformed 2-D"):
        hf.check(synth, replace(base_spec, prepare_load=lambda *_: HfLoadPlan(slice_rows=("pfused",))))
    with expect_error(ValueError, "parameter not in spec"):
        hf.check(synth, replace(base_spec, prepare_load=lambda *_: HfLoadPlan(slice_rows=("missing",))))
    with expect_error(ValueError, "parameter not in spec"):
        hf.check(synth, replace(base_spec, prepare_load=lambda *_: HfLoadPlan(allow_row_padding=("missing",))))
    with expect_error(ValueError, "supports only 2-D"):
        hf.check(synth, replace(base_spec, prepare_load=lambda *_: HfLoadPlan(allow_row_padding=("p1d",))))


def test_check_hf_reads_a_llama_and_its_lora_targets(tmp_path, expect_error):
    _llama(tmp_path)
    spec = check_hf(
        tmp_path,
        max_sequence_length=64,
        lora=HfLora(("q_proj", "v_proj", "down_proj"), rank=4, alpha=8, use_rslora=True),
    )
    assert spec.model_type == "llama" and spec.config.hidden_size == 128
    lora = spec.lora_config
    assert lora.rank == 4 and lora.alpha == 8 and lora.use_rslora is True
    assert r"^blocks\.0\.mlp\.w2$" in lora.target_modules
    head_rows, kv_rows = 128, 2 * 32
    assert lora.target_blocks[r"^blocks\.0\.attention\.qkv_linear$"] == LoraBlocks(
        (head_rows, kv_rows, kv_rows), (True, False, True)
    )

    # Explicit model_type="llama" override works even when config.json carries a compatible alias like "mistral".
    cfg_path = tmp_path / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["model_type"] = "mistral"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    assert check_hf(tmp_path, max_sequence_length=64, model_type="llama").model_type == "llama"

    # attention_bias=True override, max_position_embeddings override, and unknown overrides (including private helper
    # kwarg names and tp_size on from_hf) are refused up front before a device opens.
    with expect_error(ValueError, "attention_bias=true is not supported"):
        check_hf(tmp_path, max_sequence_length=64, model_type="llama", attention_bias=True)
    with expect_error(ValueError, "max_sequence_length instead of max_position_embeddings"):
        check_hf(tmp_path, max_sequence_length=64, model_type="llama", max_position_embeddings=32)
    with expect_error(TypeError, "unexpected keyword argument 'resolve_live_tp'"):
        check_hf(tmp_path, max_sequence_length=64, model_type="llama", resolve_live_tp=True)
    with expect_error(TypeError, "unexpected keyword argument 'tp_size'"):
        from_hf(tmp_path, max_sequence_length=64, model_type="llama", tp_strategy=TPStrategy.TENSOR, tp_size=4)


def test_check_hf_reads_a_qwen3_and_defaults_optional_hf_keys(tmp_path, expect_error):
    _qwen3(tmp_path, tied=True)
    spec = check_hf(tmp_path, max_sequence_length=32, tp_strategy=TPStrategy.NONE, lora=HfLora(("k_proj", "v_proj")))
    assert spec.model_type == "qwen3" and spec.config.head_dim == 32
    assert spec.lora_config.target_blocks[r"^blocks\.1\.self_attn\.kv_proj$"].adapted == (True, True)

    # Optional HF keys default cleanly when omitted or JSON null in config.json.
    cfg_path = tmp_path / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.pop("rms_norm_eps", None)
    cfg.pop("attention_bias", None)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    defaulted = check_hf(tmp_path, max_sequence_length=32).config
    assert defaulted.rms_norm_eps == 1e-6 and defaulted.attention_bias is False

    cfg["rms_norm_eps"] = None
    cfg["attention_bias"] = None
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    null_defaulted = check_hf(tmp_path, max_sequence_length=32).config
    assert null_defaulted.rms_norm_eps == 1e-6 and null_defaulted.attention_bias is False

    # Explicit model_type="qwen3" override works even when config.json carries a custom model_type alias.
    alias_cfg = {**cfg, "model_type": "qwen3_custom"}
    cfg_path.write_text(json.dumps(alias_cfg), encoding="utf-8")
    assert check_hf(tmp_path, max_sequence_length=32, model_type="qwen3").model_type == "qwen3"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    # Omitted or null num_key_value_heads defaults to num_attention_heads.
    from ttml.models.qwen3 import Qwen3Config

    mha_cfg = {k: v for k, v in cfg.items() if k != "num_key_value_heads"}
    assert Qwen3Config.from_hf(mha_cfg, 32).num_key_value_heads == cfg["num_attention_heads"]
    assert (
        Qwen3Config.from_hf({**cfg, "num_key_value_heads": None}, 32).num_key_value_heads == cfg["num_attention_heads"]
    )

    # Invalid max_sequence_length and max_position_embeddings overrides are refused before opening a device.
    for bad_seq in (0, -32):
        with expect_error(ValueError, "max_sequence_length"):
            check_hf(tmp_path, max_sequence_length=bad_seq)
    with expect_error(ValueError, "max_sequence_length instead of max_position_embeddings"):
        check_hf(tmp_path, max_sequence_length=32, max_position_embeddings=-1)


def test_a_tensor_parallel_lora_gets_an_adapter_per_projection(tmp_path):
    """Under tensor parallel too a fused layer gets an adapter per projection, and ``spec.config.tp_strategy`` matches
    the requested TP strategy."""
    _llama(tmp_path)
    spec = check_hf(
        tmp_path, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR, tp_size=2, lora=HfLora(("q_proj",))
    )
    assert spec.tp_strategy == TPStrategy.TENSOR
    assert spec.config.tp_strategy == TPStrategy.TENSOR
    head_rows, kv_rows = 128, 2 * 32
    assert spec.lora_config.target_blocks[r"^blocks\.0\.attention\.qkv_linear$"] == LoraBlocks(
        (head_rows, kv_rows, kv_rows), (True, False, False)
    )


@pytest.mark.parametrize("model_type", ["deepseek_v3", "gpt2", "mamba", ""])
def test_unsupported_models_are_refused(tmp_path, expect_error, model_type):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    with expect_error(ValueError, "not supported"):
        check_hf(tmp_path, max_sequence_length=64)


def test_malformed_configs_and_bad_argument_types_are_refused(tmp_path, expect_error):
    # Explicit empty model_type="" does not silently fall back to config.json's model_type.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    with expect_error(ValueError, "not supported"):
        check_hf(tmp_path, max_sequence_length=64, model_type="")

    # Non-object config.json, NaN/Infinity constants, and missing config.json fail cleanly.
    (tmp_path / "config.json").write_text("[]", encoding="utf-8")
    with expect_error(ValueError, "JSON object"):
        check_hf(tmp_path, max_sequence_length=64)
    (tmp_path / "config.json").write_text('{"model_type": "llama", "rms_norm_eps": NaN}', encoding="utf-8")
    with expect_error(ValueError, "NaN"):
        check_hf(tmp_path, max_sequence_length=64)
    with expect_error(FileNotFoundError, "no config.json"):
        check_hf(tmp_path / "missing", max_sequence_length=64)

    # Bad argument types and tp_size without a tensor-parallel strategy are refused cleanly.
    with expect_error(TypeError, "tp_strategy must be a TPStrategy"):
        check_hf(tmp_path, max_sequence_length=64, tp_strategy="tensor")
    with expect_error(TypeError, "lora must be an HfLora"):
        check_hf(tmp_path, max_sequence_length=64, lora=("q_proj",))  # type: ignore[arg-type]
    with expect_error(ValueError, "tp_size requires a tensor-parallel tp_strategy"):
        check_hf(tmp_path, max_sequence_length=64, tp_size=2)
    with expect_error(ValueError, "tp_size requires a tensor-parallel tp_strategy"):
        check_hf(tmp_path, max_sequence_length=64, tp_strategy=TPStrategy.NONE, tp_size=2)


def test_missing_shape_mismatch_tied_mismatch_and_unknown_target_are_refused(tmp_path, expect_error):
    _llama(tmp_path)
    with expect_error(ValueError, "no HF projections named"):
        check_hf(tmp_path, max_sequence_length=64, lora=HfLora(("c_attn",)))

    tensors = _pop_safetensors(tmp_path)

    # Shape mismatch is refused by hf.check before opening a device.
    bad_shape = dict(tensors)
    bad_shape["model.layers.0.mlp.down_proj.weight"] = np.zeros((16, 16), dtype=np.float32)
    safetensors_numpy.save_file(bad_shape, str(tmp_path / "model.safetensors"))
    with expect_error(RuntimeError, "has shape"):
        check_hf(tmp_path, max_sequence_length=64)

    # Missing tensor is refused.
    del tensors["model.layers.1.mlp.up_proj.weight"]
    safetensors_numpy.save_file(tensors, str(tmp_path / "model.safetensors"))
    with expect_error(RuntimeError, "model.layers.1.mlp.up_proj.weight"):
        check_hf(tmp_path, max_sequence_length=64)

    # Tied Llama checkpoint shipping a distinct lm_head.weight is refused up front by hf.check.
    tied_dir = tmp_path / "tied_mismatch"
    _llama(tied_dir, tied=True)
    tied_tensors = _pop_safetensors(tied_dir)
    tied_tensors["lm_head.weight"] = tied_tensors["model.embed_tokens.weight"] + 1.0
    safetensors_numpy.save_file(tied_tensors, str(tied_dir / "model.safetensors"))
    with expect_error(RuntimeError, "differs from"):
        check_hf(tied_dir, max_sequence_length=64)


def test_qwen3_has_no_tensor_parallel(tmp_path, expect_error):
    _qwen3(tmp_path)
    with expect_error(ValueError, "no tensor parallel"):
        check_hf(tmp_path, max_sequence_length=32, tp_strategy=TPStrategy.TENSOR)
    # from_hf also reports the model's lack of TP before attempting to query ttml.mesh().axis_size("tp").
    with expect_error(ValueError, "no tensor parallel"):
        from_hf(tmp_path, max_sequence_length=32, tp_strategy=TPStrategy.TENSOR)


def test_tensor_parallel_checks_reject_invalid_splits_and_tied_replicated_without_device(tmp_path, expect_error):
    _llama(tmp_path)  # 4 attention heads, 2 key/value heads, 128 intermediate
    check_hf(tmp_path, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR, tp_size=2)
    with expect_error(ValueError, "key/value heads must be divisible by TP size"):
        check_hf(tmp_path, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR, tp_size=4)

    # Invalid tp_size values (0, negative, bool, float) raise ValueError (never ZeroDivisionError or silent pass).
    cfg = LlamaConfig(hidden_size=128, num_attention_heads=4, num_key_value_heads=2, intermediate_size=128)
    for bad_tp in (0, -2, True, 2.0):
        with expect_error(ValueError, "tp_size must be a positive int"):
            cfg.check_tensor_parallel(bad_tp)  # type: ignore[arg-type]

    # Non-TP LlamaConfig also validates intermediate_size positivity and 32-tile alignment.
    for bad_inter, err, msg in (
        (0, ValueError, "must be positive"),
        (-32, ValueError, "must be positive"),
        (64.0, TypeError, "must be int"),
        (True, TypeError, "must be int"),
        (100, ValueError, "multiple of 32"),
    ):
        with expect_error(err, msg):
            LlamaConfig(hidden_size=128, num_attention_heads=4, num_key_value_heads=2, intermediate_size=bad_inter)

    # Attention-head divisibility, intermediate_size divisibility (explicit & default), per-device 32-tile alignment,
    # and FeatureParallel embedding alignment are all checked without a device.
    with expect_error(ValueError, "attention heads must be divisible by TP size"):
        LlamaConfig(
            hidden_size=192, num_attention_heads=6, num_key_value_heads=6, intermediate_size=256
        ).check_tensor_parallel(4)
    with expect_error(ValueError, "Intermediate size must be divisible by TP size"):
        LlamaConfig(
            hidden_size=192, num_attention_heads=6, num_key_value_heads=6, intermediate_size=128
        ).check_tensor_parallel(3)
    with expect_error(ValueError, "intermediate_size per device .* must be a multiple of 32"):
        LlamaConfig(
            hidden_size=128, num_attention_heads=4, num_key_value_heads=4, intermediate_size=160
        ).check_tensor_parallel(2)
    with expect_error(ValueError, "Intermediate size must be divisible by TP size"):
        LlamaConfig(
            hidden_size=192, num_attention_heads=6, num_key_value_heads=6, intermediate_size=None
        ).check_tensor_parallel(3)
    with expect_error(ValueError, "hidden_size per device .* must be a multiple of 32"):
        LlamaConfig(
            hidden_size=160,
            num_attention_heads=4,
            num_key_value_heads=4,
            intermediate_size=256,
            embedding_placement=EmbeddingPlacement.FeatureParallel,
        ).check_tensor_parallel(2)

    # Sequence parallelism requires max_position_embeddings divisible by TILE_SIZE * tp_size.
    for bad_seq in (32, 96):
        with expect_error(ValueError, "sequence_parallel requires max_position_embeddings divisible by 32\\*tp_size"):
            check_hf(
                tmp_path,
                max_sequence_length=bad_seq,
                tp_strategy=TPStrategy.TENSOR_SEQUENCE,
                tp_size=2,
            )
    seq_spec = check_hf(
        tmp_path,
        max_sequence_length=64,
        tp_strategy=TPStrategy.TENSOR_SEQUENCE,
        tp_size=2,
    )
    assert seq_spec.config.tp_strategy == TPStrategy.TENSOR_SEQUENCE

    # Tied Llama without VocabParallel is refused under TP even when tp_size=None.
    tied_dir = tmp_path / "tied"
    _llama(tied_dir, tied=True)
    with expect_error(ValueError, "VocabParallel"):
        check_hf(tied_dir, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR)
    check_hf(
        tied_dir,
        max_sequence_length=64,
        tp_strategy=TPStrategy.TENSOR,
        tp_size=2,
        embedding_placement=EmbeddingPlacement.VocabParallel,
    )


def test_from_hf_forwards_ranks_to_hf_load_without_redundant_check(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ttml.formats import hf as hf_format
    from ttml.models.llama import Llama

    _llama(tmp_path)
    calls: dict[str, object] = {}

    class _StubModel:
        def __init__(self, config):
            self.config = config

        def parameters(self):
            return {}

    def _fail_check(*args, **kwargs):
        raise AssertionError("from_hf should delegate checkpoint validation to collective hf.load")

    def _fake_load(model, directory, *, spec, ranks=None):
        calls["ranks"] = ranks
        return SimpleNamespace(left_at_init=())

    monkeypatch.setattr(hf_format, "check", _fail_check)
    monkeypatch.setattr(hf_format, "load", _fake_load)
    monkeypatch.setattr(
        "ttml.models.builder._builtins",
        lambda: {
            "llama": SimpleNamespace(
                config=lambda hf_cfg, seq, overrides=None, **kw: LlamaConfig.from_hf(
                    hf_cfg, max_position_embeddings=seq, **(overrides or {})
                ),
                model=type(
                    "_StubLlama", (_StubModel,), {"hf_spec": staticmethod(lambda cfg, p=None: Llama.hf_spec(cfg))}
                ),
                check_tensor_parallel=LlamaConfig.check_tensor_parallel,
            )
        },
    )

    built = from_hf(tmp_path, max_sequence_length=64, ranks=[0, 2])
    assert calls["ranks"] == [0, 2] and built.loaded.left_at_init == ()


@pytest.mark.parametrize("kind", ["llama", "qwen3"])
def test_a_quantized_checkpoint_is_refused_without_a_device(tmp_path, expect_error, kind):
    seq = 64 if kind == "llama" else 32
    (_llama if kind == "llama" else _qwen3)(tmp_path)

    tensors = _pop_safetensors(tmp_path)
    name = "model.layers.0.mlp.down_proj.weight"
    tensors[name] = tensors[name].astype(np.int8)
    safetensors_numpy.save_file(tensors, str(tmp_path / "model.safetensors"))
    with expect_error(RuntimeError, f"{name}: stored as I8"):
        check_hf(tmp_path, max_sequence_length=seq)

    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "fp8"}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with expect_error(ValueError, r"quantized checkpoints \(fp8\) are not supported"):
        check_hf(tmp_path, max_sequence_length=seq)


@pytest.mark.parametrize(
    "args,error,message",
    [
        (("q_proj",), TypeError, "sequence of projection names"),
        (({"q_proj": 1},), TypeError, "sequence of projection names"),
        (((),), ValueError, "at least one target"),
        ((("",),), ValueError, "non-empty strings"),
        (((123,),), ValueError, "non-empty strings"),
        ((("q_proj",),), ValueError, "rank must be a positive int"),
    ],
)
def test_hf_lora_refuses_bad_targets_and_rank_types(expect_error, args, error, message):
    if args == (("q_proj",),):
        for bad_rank in (0, -1, True, 4.5, float("nan")):
            with expect_error(ValueError, message):
                HfLora(("q_proj",), rank=bad_rank)  # type: ignore[arg-type]
    else:
        with expect_error(error, message):
            HfLora(*args)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "settings,error,message",
    [
        ({"alpha": 0}, ValueError, "alpha must be a finite positive"),
        ({"alpha": float("inf")}, ValueError, "alpha must be a finite positive"),
        ({"alpha": float("nan")}, ValueError, "alpha must be a finite positive"),
        ({"alpha": True}, ValueError, "alpha must be a finite positive"),
        ({"dropout": -0.1}, ValueError, "dropout"),
        ({"dropout": 1.0}, ValueError, "dropout"),
        ({"dropout": float("nan")}, ValueError, "dropout"),
        ({"dropout": False}, ValueError, "dropout"),
        ({"use_rslora": 1}, TypeError, "use_rslora must be bool"),
    ],
)
def test_hf_lora_refuses_settings_no_adapter_has(expect_error, settings, error, message):
    with expect_error(error, message):
        HfLora(("q_proj",), **settings)


def test_sft_collate_option_guards_are_device_free(expect_error):
    examples = [{"input_ids": [1, 2, 3], "labels": [2, 3, 4]}]
    with expect_error(TypeError, "positional"):
        sft_collate_fn(examples, 32, 0, None)
    with expect_error(ValueError, "for a batch of"):
        sft_collate_fn(examples * 3, 32, 0, batch_size=2)
    with expect_error(TypeError, "batch_size must be int"):
        sft_collate_fn(examples, 32, 0, batch_size=True)
    with expect_error(ValueError, "batch_size must be positive"):
        sft_collate_fn(examples, 32, 0, batch_size=0)
    with expect_error(ValueError, "pad_to must be positive"):
        sft_collate_fn(examples, 32, 0, pad_to=0)
    with expect_error(TypeError, "pad_to must be int"):
        sft_collate_fn(examples, 32, 0, pad_to=True)
    with expect_error(ValueError, "shorter than"):
        sft_collate_fn([{"input_ids": list(range(40)), "labels": list(range(40))}], 64, 0, pad_to=32)
    with expect_error(ValueError, "longer than max_seq_len"):
        sft_collate_fn(examples, 32, 0, pad_to=64)


# ── Device ──


@pytest.fixture(autouse=True)
def _reset_graph_after_device_test(request):
    yield
    if request.node.get_closest_marker("requires_device") is not None:
        ttml.autograd.AutoContext.get_instance().reset_graph()


@pytest.mark.requires_device
def test_from_hf_builds_a_llama_with_lora_that_starts_as_the_base(tmp_path):
    from ttml.models.llama import Llama

    ids, expected = _llama(tmp_path)
    built = from_hf(tmp_path, max_sequence_length=64, lora=HfLora(("q_proj", "v_proj"), rank=4, alpha=8))
    assert isinstance(built.model, LoraModel) and isinstance(built.base, Llama)
    assert set(built.hf_spec.ttml_names) == {n for n in built.base.parameters() if not n.endswith(("lora_A", "lora_B"))}
    trainable = [n for n, t in built.model.parameters().items() if t.get_requires_grad()]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)
    plain = from_hf(tmp_path, max_sequence_length=64)
    plain_logits = ttml_causal_logits(plain.model, ids, 64, plain.base.config.vocab_size)
    lora_logits = ttml_causal_logits(built.model, ids, 64, built.base.config.vocab_size)
    assert_within_bf16_ulp(plain_logits, expected, "logits vs HF", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0)
    # lora_B starts at zero, so the adapted model computes the base model's logits.
    np.testing.assert_array_equal(lora_logits, plain_logits)


@pytest.mark.requires_device
def test_from_hf_builds_a_qwen3_with_lora_that_starts_as_the_base(tmp_path):
    from ttml.models.qwen3 import Qwen3

    ids, expected = _qwen3(tmp_path, tied=True)
    built = from_hf(tmp_path, max_sequence_length=32, lora=HfLora(("k_proj", "v_proj")))
    assert isinstance(built.model, LoraModel) and isinstance(built.base, Qwen3)
    assert built.loaded.left_at_init == ()
    trainable = [n for n, t in built.model.parameters().items() if t.get_requires_grad()]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)
    plain = from_hf(tmp_path, max_sequence_length=32)
    plain_logits = ttml_causal_logits(plain.model, ids, 32, plain.base.config.vocab_size)
    lora_logits = ttml_causal_logits(built.model, ids, 32, built.base.config.vocab_size)
    assert_within_bf16_ulp(plain_logits, expected, "logits vs HF", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0)
    np.testing.assert_array_equal(lora_logits, plain_logits)


@pytest.mark.requires_device
def test_a_load_that_leaves_a_parameter_at_its_initial_value_is_refused(tmp_path, monkeypatch, expect_error):
    """Defense-in-depth: even if a model's HfSpec omits ``prepare_load`` coverage checks and leaves a base parameter
    unmapped, ``from_hf`` refuses to return a model with weights left at random init."""
    from ttml.models.qwen3 import Qwen3

    _qwen3(tmp_path, tied=True)
    full = Qwen3.hf_spec

    @classmethod
    def short_one(cls, config, parameter_names=None, root=None):
        spec = full(config, parameter_names, root=root)
        # Drop prepare_load so hf.load returns LoadResult(left_at_init=(...,)) instead of failing in coverage check.
        return replace(spec, rules=spec.rules[1:], prepare_load=None)

    monkeypatch.setattr(Qwen3, "hf_spec", short_one)
    with expect_error(RuntimeError, "has no tensor for 1 parameters of the model"):
        from_hf(tmp_path, max_sequence_length=32)


@pytest.mark.requires_device
def test_a_short_batch_is_padded_with_masked_rows():
    examples = [{"input_ids": [1, 2, 3, 4], "labels": [-100, 3, 4, 5]} for _ in range(3)]
    batch = sft_collate_fn(examples, max_seq_len=32, pad_token_id=99, batch_size=4)
    ids = batch.input_ids.to_numpy(ttnn.DataType.UINT32)
    labels = batch.labels.to_numpy(ttnn.DataType.UINT32)
    mask = batch.loss_mask.to_numpy(ttnn.DataType.FLOAT32)
    assert ids.shape == (4, 1, 1, 4) and labels.shape == (4, 4) and mask.shape == (4, 1, 4, 1)
    assert (ids[3] == 99).all() and (labels[3] == 99).all()
    assert (
        not mask[3].any() and not mask[:3, 0, 0, 0].any() and mask[:3, 0, 1:, 0].all()
    ), "real tokens scored, ignored labels and padding row zero"
    # The normalised mask is bf16, so its sum is 4 * 4 to bf16 precision.
    assert mask.sum() == pytest.approx(4 * 4, rel=1e-2), "mean(loss * mask) is the mean over the real tokens"

    # batch_size and pad_to combine cleanly into one fixed [batch_size, pad_to] shape.
    combined = sft_collate_fn(examples, max_seq_len=32, pad_token_id=99, batch_size=4, pad_to=32)
    c_ids = combined.input_ids.to_numpy(ttnn.DataType.UINT32)
    c_mask = combined.loss_mask.to_numpy(ttnn.DataType.FLOAT32)
    assert c_ids.shape == (4, 1, 1, 32) and c_mask.shape == (4, 1, 32, 1)
    assert not c_mask[3].any() and not c_mask[:3, 0, 0, 0].any() and not c_mask[:3, 0, 4:, 0].any()
    assert c_mask[:3, 0, 1:4, 0].all() and c_mask.sum() == pytest.approx(4 * 32, rel=1e-2)


@pytest.mark.requires_device
def test_pad_to_gives_every_batch_one_tile_aligned_length():
    examples = [{"input_ids": [1, 2, 3], "labels": [2, 3, 4]}]
    batch = sft_collate_fn(examples, max_seq_len=64, pad_token_id=99, pad_to=64)
    ids = batch.input_ids.to_numpy(ttnn.DataType.UINT32)
    labels = batch.labels.to_numpy(ttnn.DataType.UINT32)
    mask = batch.loss_mask.to_numpy(ttnn.DataType.FLOAT32)
    assert ids.shape == (1, 1, 1, 64) and labels.shape == (1, 64) and mask.shape == (1, 1, 64, 1)
    assert (ids[0, 0, 0, 3:] == 99).all() and (labels[0, 3:] == 99).all()
    assert not mask[0, 0, 3:].any() and (mask[0, 0, :3] > 0).all()
    assert mask.sum() == pytest.approx(64, rel=1e-2)


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_from_hf_builds_tensor_parallel_llama_with_lora(tmp_path):
    """End-to-end ``from_hf`` with ``TPStrategy.TENSOR`` and ``LoraBlocks`` on a 2-device TP mesh."""
    ids, expected = _llama(tmp_path)
    built = from_hf(
        tmp_path,
        max_sequence_length=64,
        tp_strategy=TPStrategy.TENSOR,
        lora=HfLora(("q_proj", "down_proj"), rank=4, alpha=8),
    )
    assert isinstance(built.model, LoraModel)
    assert built.base.config.tp_strategy == TPStrategy.TENSOR
    assert built.loaded.left_at_init == ()
    head_rows, kv_rows = 128, 2 * 32
    assert built.spec.lora_config.target_blocks[r"^blocks\.0\.attention\.qkv_linear$"] == LoraBlocks(
        (head_rows, kv_rows, kv_rows), (True, False, False)
    )
    trainable = [n for n, t in built.model.parameters().items() if t.get_requires_grad()]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)

    device = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 3)
    tp_logits = ttml_causal_logits(built.model, ids, 64, built.base.config.vocab_size, composer=composer)
    assert_within_bf16_ulp(tp_logits, expected, "TP logits vs HF", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0)


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_the_mapper_splits_the_batch_over_the_mesh():
    """Any data axis: the [1, 2] fixture's second axis stands in for a data-parallel one."""
    examples = [{"input_ids": [i, i + 1, i + 2], "labels": [i + 1, i + 2, i + 3]} for i in range(3)]
    mapper = ttml.mesh().axis_mapper("tp", tdim=0)
    batch = sft_collate_fn(examples, max_seq_len=32, pad_token_id=99, batch_size=4, mapper=mapper)
    id_shards = ttnn.get_device_tensors(batch.input_ids.get_value())
    label_shards = ttnn.get_device_tensors(batch.labels.get_value())
    mask_shards = ttnn.get_device_tensors(batch.loss_mask.get_value())
    assert [tuple(s.shape) for s in id_shards] == [(2, 1, 1, 3), (2, 1, 1, 3)]
    assert [tuple(s.shape) for s in label_shards] == [(2, 3), (2, 3)]
    assert [tuple(s.shape) for s in mask_shards] == [(2, 1, 3, 1), (2, 1, 3, 1)]
    assert ttnn.to_torch(id_shards[0]).reshape(2, 3).tolist() == [[0, 1, 2], [1, 2, 3]]
    assert ttnn.to_torch(id_shards[1]).reshape(2, 3).tolist() == [[2, 3, 4], [99, 99, 99]]
    assert ttnn.to_torch(label_shards[0]).reshape(2, 3).tolist() == [[1, 2, 3], [2, 3, 4]]
    assert ttnn.to_torch(label_shards[1]).reshape(2, 3).tolist() == [[3, 4, 5], [99, 99, 99]]
    # Device 0 holds two real rows; device 1's second row is the masked padding row.
    mask0 = ttnn.to_torch(mask_shards[0]).float().reshape(2, 3)
    mask1 = ttnn.to_torch(mask_shards[1]).float().reshape(2, 3)
    assert (mask0 > 0).all()
    assert (mask1[0] > 0).all() and (mask1[1] == 0).all()
    assert (mask0.sum() + mask1.sum()).item() == pytest.approx(4 * 3, rel=1e-2)
