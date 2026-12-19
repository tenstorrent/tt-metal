# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Llama safetensors loader, and the HF export that inverts it."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ml_dtypes
import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
from bf16_ulp import assert_within_bf16_ulp
from llama_safetensors_helpers import (
    INTERMEDIATE,
    MODEL_HEAD_DIM,
    MODEL_HIDDEN,
    N_HEADS,
    N_KV_HEADS,
    N_LAYERS,
    SEQ_LEN,
    VOCAB,
    assert_live_and_offline_export,
    assert_same_tensors,
    coverage_config,
    e2e_config,
    hf_tensors,
    read_safetensors_dir,
    save_checkpoint,
    store_as,
    write_hf_checkpoint,
)
from ttml.common.utils import build_causal_mask, permute_proj_rows, unpermute_proj_rows
from ttml.formats import (
    AddOffset,
    CustomTransform,
    FormatSpec,
    GroupLayout,
    RopePermute,
    TensorRef,
    Transpose,
    WeightRule,
    apply_to_target,
    apply_to_ttml,
    check_canonical_shape,
    resolve_root,
)
from ttml.formats import hf as hf_format
from ttml.formats import _spec as formats_spec_mod
from ttml.formats.hf import (
    HfCheckpoint,
    HfLoadPlan,
    HfSpec,
    LoadResult,
    check_fused_layout,
)
from ttml.formats.hf._reader import _check_missing_sources, _check_tied_embeddings
from ttml.formats.hf._writer import _export_dtype, _order_rules
from ttml.models import EmbeddingPlacement, WeightTyingType
from ttml.models.llama import (
    Llama,
    LlamaConfig,
    LlamaRopeScalingConfig,
    load_from_safetensors,
    patch_hf_config,
)
from ttml.models.llama.hf_format import _TIED_SUFFIXES, _canonical, _check_coverage
from ttml.parallel import TPStrategy

ROW_DIM, COL_DIM = 2, 3
_TIED_NAMES = tuple(f"Llama/{s}" for s in _TIED_SUFFIXES)

HEAD_DIM = 8  # even: RoPE splits each head into two halves
HIDDEN = 16

# (num_heads, num_kv_heads, tp_size) -- GQA, then MHA (one group per head) and MQA (one group).
QKV_CASES = [
    (8, 4, 1),
    (8, 4, 2),
    (8, 4, 4),
    (16, 8, 8),
    (8, 8, 2),
    (8, 1, 1),
]


def _interleave_rows(blocks: list[np.ndarray], tp_size: int) -> np.ndarray:
    """Interleave canonical row blocks per TP shard: ``[b0_0, b1_0, ..., b0_1, b1_1, ...]``."""
    if tp_size == 1 or len(blocks) == 1:
        return np.concatenate(blocks, axis=0)
    splits = [np.split(b, tp_size, axis=0) for b in blocks]
    return np.concatenate([splits[i][r] for r in range(tp_size) for i in range(len(blocks))], axis=0)


def fuse_qkv(q, k, v, num_heads, num_kv_heads, tp_size):
    """What Llama's QKV fusion produces per TP shard, without the device."""
    blocks = [unpermute_proj_rows(q, num_heads), unpermute_proj_rows(k, num_kv_heads), v]
    return _interleave_rows(blocks, tp_size)


def fuse_gate_up(gate, up, tp_size):
    return _interleave_rows([gate, up], tp_size)


def hf_qkv(num_heads: int, num_kv_heads: int, seed: int):
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((num_heads * HEAD_DIM, HIDDEN)).astype(np.float32),
        rng.standard_normal((num_kv_heads * HEAD_DIM, HIDDEN)).astype(np.float32),
        rng.standard_normal((num_kv_heads * HEAD_DIM, HIDDEN)).astype(np.float32),
    )


def unfuse(fused: np.ndarray, block_rows: list[int], tp_size: int) -> list[np.ndarray]:
    """Inverse of the interleave."""
    per_rank = [rows // tp_size for rows in block_rows]
    shard_rows = sum(per_rank)
    assert fused.shape[0] == shard_rows * tp_size, "fused row count does not match the blocks"

    recovered: list[list[np.ndarray]] = [[] for _ in block_rows]
    for rank in range(tp_size):
        shard = fused[rank * shard_rows : (rank + 1) * shard_rows]
        offset = 0
        for i, rows in enumerate(per_rank):
            recovered[i].append(shard[offset : offset + rows])
            offset += rows
    return [np.concatenate(parts, axis=0) for parts in recovered]


class TestFuseQkv:
    @pytest.mark.parametrize("num_heads,num_kv_heads,tp_size", QKV_CASES)
    def test_every_shard_holds_matched_q_k_v(self, num_heads, num_kv_heads, tp_size):
        q, k, v = hf_qkv(num_heads, num_kv_heads, seed=1)
        fused = fuse_qkv(q, k, v, num_heads, num_kv_heads, tp_size)

        block_rows = [num_heads * HEAD_DIM, num_kv_heads * HEAD_DIM, num_kv_heads * HEAD_DIM]
        got_q, got_k, got_v = unfuse(fused, block_rows, tp_size)

        assert np.array_equal(got_q, unpermute_proj_rows(q, num_heads)), "Q rows scrambled"
        assert np.array_equal(got_k, unpermute_proj_rows(k, num_kv_heads)), "K rows scrambled"
        assert np.array_equal(got_v, v), "V rows scrambled"

    @pytest.mark.parametrize("num_heads,num_kv_heads,tp_size", QKV_CASES)
    def test_each_rank_holds_the_groups_its_heads_need(self, num_heads, num_kv_heads, tp_size):
        """GQA runs locally over ``num_groups // tp`` groups, so co-locating a head with its
        group is what makes local attention equal the global one."""
        q, k, v = hf_qkv(num_heads, num_kv_heads, seed=2)
        fused = fuse_qkv(q, k, v, num_heads, num_kv_heads, tp_size)

        heads_per_group = num_heads // num_kv_heads
        local_heads, local_groups = num_heads // tp_size, num_kv_heads // tp_size
        shard_rows = (local_heads + 2 * local_groups) * HEAD_DIM
        unpermuted_k = unpermute_proj_rows(k, num_kv_heads)
        assert fused.shape[0] == shard_rows * tp_size, "fused height disagrees with the local block sizes"

        for rank in range(tp_size):
            shard = fused[rank * shard_rows : (rank + 1) * shard_rows]
            local_k = shard[local_heads * HEAD_DIM :][: local_groups * HEAD_DIM]
            for local_head in range(local_heads):
                global_head = rank * local_heads + local_head
                local_group = local_head // heads_per_group
                global_group = global_head // heads_per_group
                assert np.array_equal(
                    local_k[local_group * HEAD_DIM : (local_group + 1) * HEAD_DIM],
                    unpermuted_k[global_group * HEAD_DIM : (global_group + 1) * HEAD_DIM],
                ), f"rank {rank} head {local_head} reads the wrong K group"


class TestFuseGateUp:
    @pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
    def test_every_shard_holds_matched_gate_up(self, tp_size):
        intermediate = 256
        rng = np.random.default_rng(5)
        gate = rng.standard_normal((intermediate, HIDDEN)).astype(np.float32)
        up = rng.standard_normal((intermediate, HIDDEN)).astype(np.float32)

        fused = fuse_gate_up(gate, up, tp_size)
        assert fused.shape == (2 * intermediate, HIDDEN)

        got_gate, got_up = unfuse(fused, [intermediate, intermediate], tp_size)
        assert np.array_equal(got_gate, gate), "gate rows scrambled"
        assert np.array_equal(got_up, up), "up rows scrambled"


class TestHelpers:
    @pytest.mark.parametrize(
        "raw,canonical",
        [
            ("model.embed_tokens.weight", "model.embed_tokens.weight"),
            ("model.wte.weight", "model.embed_tokens.weight"),
            ("transformer.wte.weight", "model.embed_tokens.weight"),
            ("lm_head.weight", "lm_head.weight"),
        ],
    )
    def test_canonical_collapses_checkpoint_spellings(self, raw, canonical):
        assert _canonical(raw) == canonical

    def test_unpermute_matches_the_explicit_definition(self):
        """out[2i] = w[i], out[2i+1] = w[half+i], per head."""
        n_heads, per_head, cols = 3, 6, 2
        w = np.arange(n_heads * per_head * cols, dtype=np.float32).reshape(n_heads * per_head, cols)
        got, half = unpermute_proj_rows(w, n_heads), per_head // 2
        for head in range(n_heads):
            base = head * per_head
            for i in range(half):
                assert np.array_equal(got[base + 2 * i], w[base + i])
                assert np.array_equal(got[base + 2 * i + 1], w[base + half + i])

    def test_unpermute_moves_a_bias_like_a_weight_row(self):
        """Qwen3 unpermutes its 1-D Q/K biases with the same helper."""
        w = np.arange(12, dtype=np.float32).reshape(12, 1)
        assert np.array_equal(unpermute_proj_rows(w[:, 0], 2), unpermute_proj_rows(w, 2)[:, 0])

    @pytest.mark.parametrize("shape", [(24, 3), (24,), (24, 2, 5)], ids=["2-D", "1-D", "3-D"])
    @pytest.mark.parametrize("n_heads", [1, 2, 3])
    def test_permute_inverts_unpermute(self, shape, n_heads):
        w = np.random.default_rng(0).standard_normal(shape)
        assert np.array_equal(permute_proj_rows(unpermute_proj_rows(w, n_heads), n_heads), w)
        assert np.array_equal(unpermute_proj_rows(permute_proj_rows(w, n_heads), n_heads), w)

    def test_permute_matches_the_explicit_definition(self):
        """out[i] = w[2i], out[half+i] = w[2i+1], per head: HF's halves back from TTML's pairs."""
        n_heads, per_head, cols = 3, 6, 2
        w = np.arange(n_heads * per_head * cols, dtype=np.float32).reshape(n_heads * per_head, cols)
        got, half = permute_proj_rows(w, n_heads), per_head // 2
        for head in range(n_heads):
            base = head * per_head
            for i in range(half):
                assert np.array_equal(got[base + i], w[base + 2 * i])
                assert np.array_equal(got[base + half + i], w[base + 2 * i + 1])

    def test_permute_rejects_rows_that_do_not_split_into_heads(self, expect_error):
        with expect_error(RuntimeError, "not divisible by n_heads"):
            permute_proj_rows(np.zeros((6, 2)), 4)

    def test_permute_rejects_heads_of_odd_rows(self, expect_error):
        with expect_error(RuntimeError, "must be even"):
            permute_proj_rows(np.zeros((6, 2)), 2)

    @pytest.mark.parametrize("n_heads", [0, -2], ids=["zero", "negative"])
    def test_permute_rejects_non_positive_heads(self, expect_error, n_heads):
        with expect_error(RuntimeError, "must be positive"):
            permute_proj_rows(np.zeros((8, 2)), n_heads)

    def test_permute_rejects_scalar_array(self, expect_error):
        with expect_error(RuntimeError, "at least a 1-D"):
            permute_proj_rows(np.array(1.0), 2)


class TestExportDtype:
    @pytest.mark.parametrize(
        "stored",
        [np.float32, ml_dtypes.bfloat16],
        ids=["f32 parameters", "bf16 parameters"],
    )
    def test_defaults_to_the_parameters_dtype(self, stored):
        assert _export_dtype(None, {np.dtype(stored)}) == np.dtype(stored)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16], ids=["f32", "f16", "bf16"])
    def test_an_explicit_dtype_overrides_the_parameters(self, dtype):
        assert _export_dtype(dtype, {np.dtype(np.float32)}) == np.dtype(dtype)

    @pytest.mark.parametrize("bad", [np.float64, "not_a_dtype", object()], ids=["float64", "bad_str", "object"])
    def test_rejects_a_dtype_the_loader_cannot_read(self, expect_error, bad):
        with expect_error(ValueError, "dtype must be one of"):
            _export_dtype(bad, {np.dtype(np.float32)})

    def test_rejects_parameters_that_disagree_or_are_empty(self, expect_error):
        with expect_error(ValueError, "pass dtype"):
            _export_dtype(None, {np.dtype(np.float32), np.dtype(ml_dtypes.bfloat16)})
        with expect_error(ValueError, "stored as none"):
            _export_dtype(None, set())


class TestReadCheckpoint:
    def test_rejects_a_directory_without_safetensors_files(self, tmp_path, expect_error):
        (tmp_path / "config.json").write_text("{}")
        with expect_error(FileNotFoundError, "No .safetensors files found"):
            HfCheckpoint(tmp_path, _canonical)

    def test_rejects_a_quantized_tensor_before_reading_it(self, tmp_path, expect_error):
        """An int8 weight would otherwise load as raw integers, and an FP8 one fail after earlier writes."""
        save_checkpoint(tmp_path, {"model.layers.0.mlp.down_proj.weight": np.zeros((3, 4), np.int8)})
        with HfCheckpoint(tmp_path, _canonical) as checkpoint, expect_error(RuntimeError, "stored as I8"):
            checkpoint.shape("model.layers.0.mlp.down_proj.weight")

    @pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16], ids=["f32", "bf16"])
    def test_reads_a_tensor_in_its_stored_dtype(self, tmp_path, dtype):
        """Real checkpoints are bf16; safetensors resolves it only through ml_dtypes."""
        w = np.arange(12, dtype=np.float32).reshape(3, 4).astype(dtype)
        save_checkpoint(tmp_path, {"model.layers.0.mlp.down_proj.weight": w})
        with HfCheckpoint(tmp_path, _canonical) as checkpoint:
            got = checkpoint["model.layers.0.mlp.down_proj.weight"]
        assert got.dtype == dtype and got.shape == (3, 4)
        assert np.array_equal(got.astype(np.float32), w.astype(np.float32))

    def test_reads_1d_norm_in_its_hf_shape(self, tmp_path):
        save_checkpoint(tmp_path, {"model.norm.weight": np.arange(4, dtype=np.float32)})
        with HfCheckpoint(tmp_path, _canonical) as checkpoint:
            assert checkpoint.shape("model.norm.weight") == (4,)
            assert checkpoint["model.norm.weight"].shape == (4,)

    def test_rejects_two_spellings_of_one_tensor(self, tmp_path, expect_error):
        zeros = np.zeros((2, 2), np.float32)
        save_checkpoint(tmp_path, {"model.wte.weight": zeros, "embed_tokens.weight": zeros})
        with expect_error(RuntimeError, "collides with another tensor"):
            HfCheckpoint(tmp_path, _canonical)

    def test_rejects_a_tensor_present_in_two_shards(self, tmp_path, expect_error):
        zeros = np.zeros((2, 2), np.float32)
        save_checkpoint(tmp_path, {"norm.weight": zeros}, {"norm.weight": zeros})
        with expect_error(RuntimeError, "collides with another tensor"):
            HfCheckpoint(tmp_path, _canonical)

    def test_rejects_missing_dir_file_path_subdir_and_bad_canonical_name(self, tmp_path, expect_error):
        with expect_error(FileNotFoundError, "does not exist"):
            HfCheckpoint(tmp_path / "missing")
        file_path = tmp_path / "file.safetensors"
        file_path.write_bytes(b"not a dir")
        with expect_error(NotADirectoryError, "not a directory"):
            HfCheckpoint(file_path)
        subdir = tmp_path / "dir_with_subdir_safetensors"
        (subdir / "fake.safetensors").mkdir(parents=True)
        with expect_error(FileNotFoundError, "No .safetensors files found"):
            HfCheckpoint(subdir)

        broken_dir = tmp_path / "broken_symlink"
        broken_dir.mkdir()
        (broken_dir / "model.safetensors").symlink_to(tmp_path / "nonexistent_blob.safetensors")
        with expect_error(FileNotFoundError, "Broken safetensors symlink"):
            HfCheckpoint(broken_dir)

        valid_dir = tmp_path / "valid"
        valid_dir.mkdir()
        save_checkpoint(valid_dir, {"w": np.zeros((2, 2), np.float32)})
        ckpt_manual = HfCheckpoint(valid_dir)
        assert "w" in ckpt_manual
        ckpt_manual.close()
        with expect_error(Exception, "closed"):
            _ = ckpt_manual["w"]
        with expect_error(TypeError, "canonical_name must be callable"):
            HfCheckpoint(valid_dir, canonical_name="not-callable")
        with expect_error(TypeError, "must return a non-empty str"):
            HfCheckpoint(valid_dir, canonical_name=lambda _: 42)
        with expect_error(ValueError, "must return a non-empty str"):
            HfCheckpoint(valid_dir, canonical_name=lambda _: "")
        with expect_error(ValueError, "non-empty or None"):
            HfCheckpoint(valid_dir, allowed_dtypes=())
        with expect_error(TypeError, "iterable of dtype names"):
            HfCheckpoint(valid_dir, allowed_dtypes="F32")
        with expect_error(TypeError, "iterable of dtype names"):
            HfCheckpoint(valid_dir, allowed_dtypes={"F32": False})

    @pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16], ids=["f32", "bf16"])
    def test_slice_reads_leading_rows_and_rejects_quantized(self, tmp_path, dtype, expect_error):
        w = np.arange(20, dtype=np.float32).reshape(5, 4).astype(dtype)
        q = np.zeros((5, 4), dtype=np.int8)
        save_checkpoint(tmp_path, {"w": w, "q": q})
        with HfCheckpoint(tmp_path) as ckpt:
            assert "w" in ckpt and "missing" not in ckpt
            assert ckpt.dtype("w") == ("F32" if dtype is np.float32 else "BF16")
            assert ckpt.dtype("q") == "I8"
            sliced = ckpt.slice("w", slice(0, 3))
            assert sliced.shape == (3, 4) and sliced.dtype == dtype
            assert np.array_equal(sliced.astype(np.float32), w[:3].astype(np.float32))
            with expect_error(RuntimeError, "stored as I8"):
                ckpt.slice("q", slice(0, 2))


# ── Coverage: does the rule set match the model? ──

_HF_TOP_LEVEL = {
    "Llama/tok_emb/weight": ("model.embed_tokens.weight",),
    "Llama/fc/weight": ("lm_head.weight",),
    "Llama/ln_fc/gamma": ("model.norm.weight",),
}
_HF_PER_LAYER = {
    "attention_norm/gamma": ("input_layernorm.weight",),
    "mlp_norm/gamma": ("post_attention_layernorm.weight",),
    "attention/qkv_linear/weight": ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
    "attention/out_linear/weight": ("self_attn.o_proj.weight",),
    "mlp/w_gate_up/weight": ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
    "mlp/w2/weight": ("mlp.down_proj.weight",),
}
_TOP_LEVEL = tuple(_HF_TOP_LEVEL)
_PER_LAYER_FUSED = tuple(_HF_PER_LAYER)
_PER_LAYER_PRE_FUSION = (
    "attention_norm/gamma",
    "mlp_norm/gamma",
    "attention/q_linear/weight",
    "attention/kv_linear/weight",
    "attention/out_linear/weight",
    "mlp/w1/weight",
    "mlp/w3/weight",
    "mlp/w2/weight",
)


def param_names(per_layer):
    return {*_TOP_LEVEL, *(f"Llama/blocks/{i}/{p}" for i in range(N_LAYERS) for p in per_layer)}


def hf_sources(param: str, tied: bool = False) -> tuple[str, ...]:
    """The HF tensors *param* holds."""
    if tied and param in _TIED_NAMES:
        return _HF_TOP_LEVEL["Llama/tok_emb/weight"]
    if param in _HF_TOP_LEVEL:
        return _HF_TOP_LEVEL[param]
    _, _, layer, suffix = param.split("/", 3)
    return tuple(f"model.layers.{layer}.{source}" for source in _HF_PER_LAYER[suffix])


class TestCoverage:
    """Device-free: ``Llama.hf_spec`` is pure and ``_check_coverage`` takes a set of names."""

    def test_accepts_the_current_model(self):
        config, names = coverage_config(), param_names(_PER_LAYER_FUSED)
        _check_coverage(names, Llama.hf_spec(config, names), frozenset())

    def test_spec_names_the_sources_each_parameter_holds(self):
        config, names = coverage_config(), param_names(_PER_LAYER_FUSED)
        spec = Llama.hf_spec(config, names)
        assert {rule.ttml.tensors[0].name: tuple(r.name for r in rule.target.tensors) for rule in spec.rules} == {
            n: hf_sources(n) for n in names
        }
        transformed = {
            rule.ttml.tensors[0].name for rule in spec.rules if any(ref.transforms for ref in rule.target.tensors)
        }
        assert transformed == {n for n in names if n.endswith("qkv_linear/weight")}, "only qkv is unpermuted"

    def test_rejects_the_pre_fusion_model_naming_both_directions(self, expect_error):
        """The break this loader was fixed for: the model fused q/k/v and gate/up while the
        rules still named q_linear/kv_linear/w1/w3."""
        config, names = coverage_config(), param_names(_PER_LAYER_PRE_FUSION)
        with expect_error(RuntimeError, "disagree about its parameters") as excinfo:
            _check_coverage(names, Llama.hf_spec(config, names), frozenset())
        message = str(excinfo.value)
        assert "no rule feeds       Llama/blocks/0/attention/q_linear/weight" in message
        assert "no such parameter   Llama/blocks/0/attention/qkv_linear/weight" in message

    def test_hf_spec_infers_custom_root_prefix_from_parameter_names(self):
        config = coverage_config()
        custom_names = {n.replace("Llama/", "MyModel/", 1) for n in param_names(_PER_LAYER_FUSED)}
        spec = Llama.hf_spec(config, custom_names)
        assert set(spec.ttml_names) == custom_names
        _check_coverage(custom_names, spec, frozenset())

        nested_names = {n.replace("Llama/", "Wrapper/backbone/", 1) for n in param_names(_PER_LAYER_FUSED)}
        nested_spec = Llama.hf_spec(config, nested_names | {"Adapter/lora_a"})
        assert set(nested_spec.ttml_names) == nested_names

        explicit = Llama.hf_spec(config, ["Wrapper/backbone/tok_emb/weight"], root="Wrapper/backbone")
        assert "Wrapper/backbone/ln_fc/gamma" in explicit.ttml_names
        assert "Llama/fc/weight" in Llama.hf_spec(config, ["bias"]).ttml_names

    def test_attention_biases_are_declared_init_only(self):
        """HF Llama ships no attention biases, so a biased model must still be loadable."""
        config = coverage_config(attention_bias=True)
        names = param_names(_PER_LAYER_FUSED) | {
            f"Llama/blocks/{i}/attention/{linear}/bias"
            for i in range(N_LAYERS)
            for linear in ("qkv_linear", "out_linear")
        }
        _check_coverage(names, Llama.hf_spec(config, names), frozenset())

    def test_rejects_a_checkpoint_that_ships_a_bias_the_model_has(self, expect_error):
        config = coverage_config(attention_bias=True)
        names = param_names(_PER_LAYER_FUSED) | {"Llama/blocks/0/attention/qkv_linear/bias"}
        with expect_error(RuntimeError, "bias shipped for    Llama/blocks/0/attention/qkv_linear/bias"):
            _check_coverage(names, Llama.hf_spec(config, names), frozenset({"model.layers.0.self_attn.q_proj.bias"}))

    def test_a_bias_for_another_linear_keeps_the_exemption(self):
        config = coverage_config(attention_bias=True)
        names = param_names(_PER_LAYER_FUSED) | {"Llama/blocks/0/attention/qkv_linear/bias"}
        _check_coverage(names, Llama.hf_spec(config, names), frozenset({"lm_head.bias"}))

    def test_canonical_preserves_lm_head_bias_so_coverage_rejects_it(self, expect_error):
        assert _canonical("lm_head.bias") == "lm_head.bias"
        config = coverage_config(attention_bias=True)
        names = param_names(_PER_LAYER_FUSED) | {"Llama/fc/bias"}
        with expect_error(RuntimeError, "bias shipped for    Llama/fc/bias"):
            _check_coverage(names, Llama.hf_spec(config, names), frozenset({_canonical("lm_head.bias")}))

    def test_deprecated_safetensors_loader_shim_and_runtime_load_result(self):
        import importlib
        import sys
        import ttml.models.llama.hf_format as llama_hf_format

        assert llama_hf_format.LoadResult is LoadResult
        assert "LoadResult" in dir(llama_hf_format)
        sys.modules.pop("ttml.models.llama.safetensors_loader", None)
        with pytest.warns(DeprecationWarning, match="ttml.models.llama.safetensors_loader is deprecated"):
            mod = importlib.import_module("ttml.models.llama.safetensors_loader")
        assert mod.load_from_safetensors is load_from_safetensors
        assert mod.patch_hf_config is patch_hf_config
        assert mod.LoadResult is LoadResult
        assert "LoadResult" in dir(mod)

    @pytest.mark.parametrize("survivor", ["Llama/fc/weight", "Llama/tok_emb/weight"])
    def test_tying_feeds_whichever_name_survived(self, survivor):
        """Which of the two names survives dedup is a module-traversal detail, not a contract."""
        config = coverage_config(weight_tying=WeightTyingType.Enabled)
        names = (param_names(_PER_LAYER_FUSED) - set(_TIED_NAMES)) | {survivor}
        spec = Llama.hf_spec(config, names)
        assert spec.ttml_names.count(survivor) == 1, "tied embedding must be written once"
        _check_coverage(names, spec, frozenset())

    def test_tying_rejects_two_separate_parameters(self, expect_error):
        """Both names present means unshared tensors: the rule feeds one, coverage flags the other."""
        config, names = coverage_config(weight_tying=WeightTyingType.Enabled), param_names(_PER_LAYER_FUSED)
        with expect_error(RuntimeError, "no rule feeds       Llama/tok_emb/weight"):
            _check_coverage(names, Llama.hf_spec(config, names), frozenset())


class TestSources:
    """Runs without a device. ``_check_tied_embeddings`` reads tensor data
    only to compare a tied checkpoint's ``lm_head.weight`` with its embedding."""

    @staticmethod
    def spec(tying: WeightTyingType) -> HfSpec:
        names = param_names(_PER_LAYER_FUSED)
        if tying == WeightTyingType.Enabled:
            names -= {"Llama/fc/weight"}
        return Llama.hf_spec(coverage_config(weight_tying=tying), names)

    def test_a_missing_source_names_its_parameter(self, expect_error):
        spec = self.spec(WeightTyingType.Disabled)
        present = frozenset(spec.target_names) - {"model.layers.0.mlp.up_proj.weight"}
        with expect_error(RuntimeError, r"blocks/0/mlp/w_gate_up/weight: the checkpoint has no .*up_proj.weight"):
            _check_missing_sources(
                spec.rules, lambda n: n if n in present else None, tied_embeddings=spec.tied_embeddings
            )

    def test_tied_checkpoint_on_an_untied_model_says_to_tie_and_alias_resolves_it(self, expect_error):
        spec = self.spec(WeightTyingType.Disabled)
        present = frozenset(spec.target_names) - {"lm_head.weight"}
        with expect_error(RuntimeError, "weight_tying=Enabled.*aliases"):
            _check_missing_sources(
                spec.rules, lambda n: n if n in present else None, tied_embeddings=spec.tied_embeddings
            )
        aliases = {"lm_head.weight": "model.embed_tokens.weight"}
        resolved = _check_missing_sources(
            spec.rules,
            lambda n: n if n in present else (aliases.get(n) if aliases.get(n) in present else None),
            tied_embeddings=spec.tied_embeddings,
        )
        assert resolved["lm_head.weight"] == "model.embed_tokens.weight"

    @staticmethod
    def write_tied(directory, spec: HfSpec, lm_head_offset: float) -> HfCheckpoint:
        """Write every source as zeros, a random embedding, and ``lm_head = embedding + lm_head_offset``."""
        tensors = {name: np.zeros((2, 2), np.float32) for name in spec.target_names}
        tensors["model.embed_tokens.weight"] = np.random.default_rng(3).standard_normal((4, 2)).astype(np.float32)
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"] + lm_head_offset
        save_checkpoint(directory, tensors)
        return HfCheckpoint(directory, _canonical)

    def test_untied_checkpoint_on_a_tied_model_says_to_untie(self, tmp_path, expect_error):
        spec = self.spec(WeightTyingType.Enabled)
        with (
            self.write_tied(tmp_path, spec, 1.0) as checkpoint,
            expect_error(RuntimeError, "weight_tying=Disabled"),
        ):
            _check_tied_embeddings(checkpoint, spec.rules, spec.tied_embeddings)

    def test_a_tied_checkpoint_may_keep_a_copy_of_its_embedding_as_lm_head(self, tmp_path):
        """Some tied exports include lm_head.weight as a copy of the embedding; HF ignores it, and so do we."""
        spec = self.spec(WeightTyingType.Enabled)
        with self.write_tied(tmp_path, spec, 0.0) as checkpoint:
            _check_tied_embeddings(checkpoint, spec.rules, spec.tied_embeddings)

    def test_tied_check_handles_chunked_comparison_shape_mismatch_nan_and_aliases(
        self, tmp_path, monkeypatch, expect_error
    ):
        from ttml.formats.hf import _reader as reader_mod

        monkeypatch.setattr(reader_mod, "_TIED_CHECK_CHUNK_ROWS", 2)
        rules = (WeightRule.one_to_one("p", "embed", (5, 2)),)
        emb = np.arange(10, dtype=np.float32).reshape(5, 2)

        d_eq = tmp_path / "eq"
        d_eq.mkdir()
        save_checkpoint(d_eq, {"embed": emb, "head": emb.copy()})
        with HfCheckpoint(d_eq) as ckpt:
            _check_tied_embeddings(ckpt, rules, ("embed", "head"))

        d_diff = tmp_path / "diff"
        d_diff.mkdir()
        head_diff = emb.copy()
        head_diff[4, 1] = 999.0
        save_checkpoint(d_diff, {"embed": emb, "head": head_diff})
        with HfCheckpoint(d_diff) as ckpt, expect_error(RuntimeError, "differs from embed"):
            _check_tied_embeddings(ckpt, rules, ("embed", "head"))

        # NaN in identical positions counts as equal (equal_nan=True), including mixed BF16/F32 (bypasses uint16 fast path).
        d_nan = tmp_path / "nan"
        d_nan.mkdir()
        emb_nan = emb.astype(ml_dtypes.bfloat16)
        emb_nan[3, 0] = ml_dtypes.bfloat16(np.nan)
        save_checkpoint(d_nan, {"embed": emb_nan, "head": emb_nan.astype(np.float32)})
        with HfCheckpoint(d_nan) as ckpt:
            _check_tied_embeddings(ckpt, rules, ("embed", "head"))
        d_nan_diff = tmp_path / "nan_diff"
        d_nan_diff.mkdir()
        head_nan_diff = emb_nan.astype(np.float32)
        head_nan_diff[0, 0] = 999.0
        save_checkpoint(d_nan_diff, {"embed": emb_nan, "head": head_nan_diff})
        with HfCheckpoint(d_nan_diff) as ckpt, expect_error(RuntimeError, "differs from embed"):
            _check_tied_embeddings(ckpt, rules, ("embed", "head"))

        # Shape mismatch between head and embed is refused without reading tensor data.
        d_shape = tmp_path / "shape_mismatch"
        d_shape.mkdir()
        save_checkpoint(d_shape, {"embed": emb, "head": np.zeros((4, 2), dtype=np.float32)})
        with HfCheckpoint(d_shape) as ckpt, expect_error(RuntimeError, "differs from embed"):
            _check_tied_embeddings(ckpt, rules, ("embed", "head"))

        # Aliased head key is resolved and checked just like direct head key.
        d_aliased = tmp_path / "aliased_head"
        d_aliased.mkdir()
        save_checkpoint(d_aliased, {"embed": emb, "renamed_head_diff": head_diff, "renamed_head_eq": emb.copy()})
        with HfCheckpoint(d_aliased) as ckpt:
            _check_tied_embeddings(
                ckpt, rules, ("embed", "head"), source=lambda n: "renamed_head_eq" if n == "head" else n
            )
            with expect_error(RuntimeError, "renamed_head_diff"):
                _check_tied_embeddings(
                    ckpt, rules, ("embed", "head"), source=lambda n: "renamed_head_diff" if n == "head" else n
                )


# ── End-to-end: a synthetic HF checkpoint through the real loader ──


def as_stored(param, array: np.ndarray) -> np.ndarray:
    """*array* as *param* stores it, so a read-back comparison can be exact: an fp32 parameter
    keeps the checkpoint's values, a bf16 one rounds them."""
    if param.dtype() == ttnn.DataType.FLOAT32:
        return array.astype(np.float32)
    return array.astype(ml_dtypes.bfloat16).astype(np.float32)


def gather(tensor, shard_dim: int | None) -> np.ndarray:
    """A mapper-placed *tensor* as one float32 host array. ``Sharding.gather`` follows whatever placement
    the tensor has, so the assert is what catches a weight sharded on the wrong dim."""
    sharding = ttml.Sharding.from_tensor(tensor)
    if shard_dim is None:
        assert sharding.is_fully_replicated, f"expected a replicated tensor, got {sharding.placements}"
    else:
        placement = sharding.placements[ttml.mesh().axis_index("tp")]
        assert (
            isinstance(placement, ttnn.PlacementShard) and placement.dim == shard_dim
        ), f"expected a shard on dim {shard_dim} over 'tp', got {sharding.placements}"
    return sharding.gather(tensor).astype(np.float32)


def read_param(params, name: str, shard_dim: int | None) -> np.ndarray:
    """A parameter as a 2-D ``[out_features, in_features]`` array."""
    full = gather(params[name], shard_dim)
    return full.reshape(full.shape[-2], full.shape[-1])


def tp_shard_dim(param: str, placement: EmbeddingPlacement) -> int | None:
    if param.endswith(("qkv_linear/weight", "w_gate_up/weight", "Llama/fc/weight")):
        return ROW_DIM
    if param.endswith(("out_linear/weight", "w2/weight")):
        return COL_DIM
    if param == "Llama/tok_emb/weight":
        return {
            EmbeddingPlacement.Replicated: None,
            EmbeddingPlacement.VocabParallel: ROW_DIM,
            EmbeddingPlacement.FeatureParallel: COL_DIM,
        }[placement]
    return None


def expected_value(param: str, hf: dict[str, np.ndarray], tp_size: int, tied: bool) -> np.ndarray:
    """*param*'s full ``[rows, cols]`` value, laid out for *tp_size* ranks."""
    sources = [hf[name] for name in hf_sources(param, tied)]
    if param.endswith("qkv_linear/weight"):
        q, k, v = sources
        return fuse_qkv(q, k, v, N_HEADS, N_KV_HEADS, tp_size)
    if param.endswith("w_gate_up/weight"):
        gate, up = sources
        return fuse_gate_up(gate, up, tp_size)
    (single,) = sources
    return single.reshape(1, -1) if single.ndim == 1 else single


def assert_every_parameter_loaded(model, hf, tp_size=1, placement=EmbeddingPlacement.Replicated):
    """Every parameter holds its HF sources bit-exactly, in the layout its placement demands. A
    tile-padded parameter holds them in its leading rows, zero-filled below."""
    params = model.parameters()
    tied = model.config.weight_tying == WeightTyingType.Enabled
    for name in params:
        expected = as_stored(params[name], expected_value(name, hf, tp_size, tied))
        got = read_param(params, name, tp_shard_dim(name, placement) if tp_size > 1 else None)
        rows = expected.shape[0]
        assert got.shape[0] >= rows and got.shape[1] == expected.shape[1], f"{name}: {got.shape} vs {expected.shape}"
        assert np.array_equal(got[:rows], expected), f"{name}: does not hold its checkpoint sources"
        if got.shape[0] > rows:
            assert not got[rows:].any(), f"{name}: padding rows should be zero-filled"


TYINGS = [WeightTyingType.Disabled, WeightTyingType.Enabled]


@pytest.mark.requires_device
class TestLoadIntoModel:
    @pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16], ids=["f32", "bf16"])
    def test_reports_a_clean_load(self, tmp_path, dtype):
        write_hf_checkpoint(tmp_path, hf_tensors(dtype=dtype))
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated))
        result = load_from_safetensors(model, tmp_path)

        assert sorted(result.loaded) == sorted(model.parameters())
        assert result.unused == () and result.left_at_init == (), result

    def test_leaves_biases_at_init_and_ignores_rotary_buffers(self, tmp_path):
        """HF Llama ships no biases, so a biased model keeps their init values; inv_freq is derived at runtime."""
        hf = hf_tensors()
        hf["model.layers.0.self_attn.rotary_emb.inv_freq"] = np.ones(MODEL_HEAD_DIM // 2, np.float32)
        write_hf_checkpoint(tmp_path, hf)
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated, attention_bias=True))
        biases = sorted(name for name in model.parameters() if name.endswith("/bias"))
        assert biases, "premise: the model has attention biases"
        before = {name: model.parameters()[name].to_numpy(ttnn.DataType.FLOAT32) for name in biases}

        result = load_from_safetensors(model, tmp_path)

        assert result.left_at_init == tuple(biases)
        assert result.unused == ()
        for name in biases:
            assert np.array_equal(model.parameters()[name].to_numpy(ttnn.DataType.FLOAT32), before[name]), name
        weights = {name: param for name, param in model.parameters().items() if not name.endswith("/bias")}
        assert sorted(result.loaded) == sorted(weights)

    def test_rejects_a_checkpoint_missing_a_fused_source(self, tmp_path, expect_error):
        """A fused parameter needs all of its sources; a partial group must not load silently."""
        save_checkpoint(tmp_path, {k: v for k, v in hf_tensors().items() if "v_proj" not in k})
        with expect_error(RuntimeError, "the checkpoint has no"):
            load_from_safetensors(Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated)), tmp_path)

    def test_a_failed_check_leaves_the_model_untouched(self, tmp_path, expect_error):
        """A bad tensor in the last layer must fail the load before any earlier layer is written."""
        hf = hf_tensors()
        hf[f"model.layers.{N_LAYERS - 1}.mlp.down_proj.weight"] = np.zeros(
            (MODEL_HIDDEN, INTERMEDIATE // 2), np.float32
        )
        write_hf_checkpoint(tmp_path, hf)
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated))
        before = {name: param.to_numpy(ttnn.DataType.FLOAT32) for name, param in model.parameters().items()}

        with expect_error(RuntimeError, "the model's config implies"):
            load_from_safetensors(model, tmp_path)
        for name, param in model.parameters().items():
            assert np.array_equal(param.to_numpy(ttnn.DataType.FLOAT32), before[name]), f"{name} was assigned"

    @pytest.mark.parametrize(
        "short,long",
        [("self_attn.q_proj", "self_attn.k_proj"), ("mlp.gate_proj", "mlp.up_proj")],
        ids=["q short, k long", "gate short, up long"],
    )
    def test_rejects_a_fused_block_of_the_wrong_size(self, tmp_path, short, long, expect_error):
        """One block is a head's width short and the next as much long, so together they still fill the fused parameter,
        and the RoPE unpermute still splits q and k into heads. Without a check on each block,
        the long block's first rows would load where the short one's last rows belong."""
        hf = hf_tensors()
        pfx = "model.layers.0"
        short_block, long_block = hf[f"{pfx}.{short}.weight"], hf[f"{pfx}.{long}.weight"]
        hf[f"{pfx}.{short}.weight"] = short_block[:-MODEL_HEAD_DIM]
        hf[f"{pfx}.{long}.weight"] = np.concatenate([long_block, short_block[-MODEL_HEAD_DIM:]])
        write_hf_checkpoint(tmp_path, hf)
        with expect_error(RuntimeError, "the model's config implies"):
            load_from_safetensors(Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated)), tmp_path)

    @pytest.mark.parametrize("tying", TYINGS, ids=lambda v: v.name)
    def test_every_parameter_holds_its_sources(self, tmp_path, tying):
        hf = write_hf_checkpoint(tmp_path, hf_tensors(tied=tying == WeightTyingType.Enabled))
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated, tying))
        load_from_safetensors(model, tmp_path)
        assert_every_parameter_loaded(model, hf)

    @pytest.mark.parametrize(
        "checkpoint_dtype", [np.float32, ml_dtypes.bfloat16, np.float16], ids=["f32 file", "bf16 file", "f16 file"]
    )
    @pytest.mark.parametrize("dtype", [ttnn.DataType.FLOAT32, ttnn.DataType.BFLOAT16], ids=["f32 model", "bf16 model"])
    def test_keeps_the_models_dtype(self, tmp_path, dtype, checkpoint_dtype):
        """The model decides the precision and the checkpoint supplies the values: an fp32 parameter
        holds the checkpoint's values exactly, a bf16 one their rounding."""
        hf = write_hf_checkpoint(tmp_path, hf_tensors(dtype=checkpoint_dtype))
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated))
        store_as(model, dtype)
        load_from_safetensors(model, tmp_path)
        for name, param in model.parameters().items():
            assert param.dtype() == dtype, f"{name}: stored as {param.dtype()}"
        assert_every_parameter_loaded(model, hf)

    def test_a_tied_checkpoint_may_keep_a_copy_of_its_embedding_as_lm_head(self, tmp_path):
        hf = hf_tensors()
        hf["lm_head.weight"] = hf["model.embed_tokens.weight"].copy()
        write_hf_checkpoint(tmp_path, hf)
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated, WeightTyingType.Enabled))
        assert load_from_safetensors(model, tmp_path).unused == ("lm_head.weight",)
        assert_every_parameter_loaded(model, hf)

    def test_pads_the_vocab_the_model_rounds_up_to_a_tile(self, tmp_path):
        vocab = VOCAB - 8
        hf = write_hf_checkpoint(tmp_path, hf_tensors(vocab=vocab))
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated, vocab_size=vocab))
        assert model.padded_vocab_size > vocab, "premise: the model rounds the vocab up"
        load_from_safetensors(model, tmp_path)
        assert_every_parameter_loaded(model, hf)

    @pytest.mark.parametrize("vocab", [VOCAB - 8, VOCAB + 8], ids=["shorter", "longer"])
    def test_rejects_a_checkpoint_whose_vocab_disagrees_with_the_config(self, tmp_path, vocab, expect_error):
        """A shorter vocab would leave noise for real tokens; main cropped a longer one."""
        write_hf_checkpoint(tmp_path, hf_tensors(vocab=vocab))
        with expect_error(RuntimeError, "the model's config implies"):
            load_from_safetensors(Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated)), tmp_path)


# ── Against HuggingFace ──

# Over six seeds, a correct load measured at most 13 ULP at the peak and 4 at the p99
# (5.5 with llama3 RoPE). A load that skips the RoPE unpermute, swaps gate and up, or misreads rope_theta
# measured at least 62 and 41; one that ignores llama3 scaling, at least 198 and 134.
HF_MAX_ULP = 32.0
HF_MAX_ULP_P99 = 8.0


# Llama 3's RoPE scaling, shrunk so the scaled bands rotate within SEQ_LEN positions: wavelengths
# past original_max_position_embeddings / low_freq_factor = 16 are stretched 8x, and 16 / high_freq_factor..16
# are blended.
LLAMA3_ROPE = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 16,
}


def hf_llama(directory, tied: bool, rope: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Save a small random ``LlamaForCausalLM`` into *directory* in bf16, as real checkpoints ship.
    Return a prompt and HF's float32 logits for it, computed from those same bf16 weights.
    *rope* adds a RoPE scaling, e.g. ``LLAMA3_ROPE``."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        hidden_size=MODEL_HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=N_HEADS,
        num_key_value_heads=N_KV_HEADS,
        vocab_size=VOCAB,
        max_position_embeddings=SEQ_LEN,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0, **(rope or {})},
        tie_word_embeddings=tied,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.rand_like(param) + 0.5)  # distinct gains, so swapping two norms shows
            else:
                # HF's 0.02 init leaves attention near uniform, where skipping the RoPE unpermute passes.
                param.copy_(torch.randn_like(param) * MODEL_HIDDEN**-0.5)
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()  # exact: every bf16 value is a float32

    ids = np.random.default_rng(7).integers(0, VOCAB, (1, SEQ_LEN))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


def ttml_logits(model: Llama, ids: np.ndarray) -> np.ndarray:
    """*model*'s ``[seq, vocab]`` logits for *ids*."""
    logits = model(
        ttml.autograd.Tensor.from_numpy(
            ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
        ),
        build_causal_mask(SEQ_LEN, device=True),
    )
    composer = None
    if model.config.tp_strategy.tensor_parallel:
        device = ttml.autograd.AutoContext.get_instance().get_device()
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, COL_DIM)
    values = logits.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return values.reshape(SEQ_LEN, -1)[:, :VOCAB]


def assert_logits_match_hf(directory, tied: bool, rope: dict | None = None, **config_overrides) -> None:
    """Build the model from HF's config.json and load its checkpoint, as the examples do, then compare logits."""
    ids, expected = hf_llama(directory, tied, rope)
    model = Llama(LlamaConfig.from_hf(directory, max_position_embeddings=SEQ_LEN, **config_overrides))
    load_from_safetensors(model, directory)
    model.eval()
    # Logits cross zero and their error is absolute, so every element is measured in ULP at the peak.
    assert_within_bf16_ulp(
        ttml_logits(model, ids), expected, "logits vs HF", HF_MAX_ULP, HF_MAX_ULP_P99, p99_floor_binades=0
    )


@pytest.mark.requires_device
class TestMatchesHuggingFace:
    @pytest.mark.parametrize("rope", [None, LLAMA3_ROPE], ids=["default rope", "llama3 rope"])
    @pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
    def test_logits(self, tmp_path, tied, rope):
        assert_logits_match_hf(tmp_path, tied, rope)

    def test_sees_llama3_scaling_ignored(self, tmp_path, expect_error):
        """The llama3 case above can tell scaled RoPE from plain RoPE."""
        with expect_error(AssertionError, "logits vs HF: ulp="):
            assert_logits_match_hf(tmp_path, tied=False, rope=LLAMA3_ROPE, rope_scaling=LlamaRopeScalingConfig())

    def test_sees_q_and_k_left_in_hf_row_order(self, tmp_path, monkeypatch, expect_error):
        """The end-to-end oracle shares this bug with the loader, so only HF can see it."""
        monkeypatch.setattr(formats_spec_mod, "unpermute_proj_rows", lambda rows, n_heads, rotary_dim=None: rows)
        with expect_error(AssertionError, "logits vs HF: ulp="):
            assert_logits_match_hf(tmp_path, tied=False)


# ── Export: the HF checkpoint back from a loaded model ──


class TestWeightRulesAndTransforms:
    """Device-free: declarative ``WeightRule`` / ``TensorTransform`` primitives and bidirectional NumPy execution."""

    def test_splits_and_assembles_a_fused_qkv_parameter(self):
        """q and k round-trip via declarative ``RopePermute``; ``skip_transforms`` skips RoPE for Meta consumers."""
        hf = hf_tensors()
        q_name = "model.layers.0.self_attn.q_proj.weight"
        k_name = "model.layers.0.self_attn.k_proj.weight"
        v_name = "model.layers.0.self_attn.v_proj.weight"
        rule = WeightRule.fuse(
            "qkv",
            (
                TensorRef(q_name, hf[q_name].shape, transforms=(RopePermute(N_HEADS),)),
                TensorRef(k_name, hf[k_name].shape, transforms=(RopePermute(N_KV_HEADS),)),
                TensorRef(v_name, hf[v_name].shape),
            ),
        )
        fused = fuse_qkv(hf[q_name], hf[k_name], hf[v_name], N_HEADS, N_KV_HEADS, tp_size=1)
        split = apply_to_target({"qkv": fused}, rule)
        assert list(split) == [q_name, k_name, v_name]
        for name in (q_name, k_name, v_name):
            assert np.array_equal(split[name], hf[name]), f"{name}: not the checkpoint's"

        assembled = apply_to_ttml({q_name: hf[q_name], k_name: hf[k_name], v_name: hf[v_name]}, rule)
        assert np.array_equal(assembled["qkv"], fused)

        # Skipping RopePermute keeps q/k in TTML interleaved order (e.g. tt-transformers hf_rope=False weight transfer).
        meta_split = apply_to_target({"qkv": fused}, rule, skip_transforms=(RopePermute,))
        assert np.array_equal(meta_split[q_name], unpermute_proj_rows(hf[q_name], N_HEADS))
        assert np.array_equal(meta_split[k_name], unpermute_proj_rows(hf[k_name], N_KV_HEADS))
        assert np.array_equal(meta_split[v_name], hf[v_name])

    def test_splits_a_fused_gate_up_parameter_into_its_tensors(self):
        hf = hf_tensors()
        gate_name = "model.layers.1.mlp.gate_proj.weight"
        up_name = "model.layers.1.mlp.up_proj.weight"
        rule = WeightRule.fuse(
            "gate_up",
            (TensorRef(gate_name, hf[gate_name].shape), TensorRef(up_name, hf[up_name].shape)),
        )
        fused = fuse_gate_up(hf[gate_name], hf[up_name], tp_size=1)
        split = apply_to_target({"gate_up": fused}, rule)
        assert list(split) == [gate_name, up_name]
        for name in (gate_name, up_name):
            assert np.array_equal(split[name], hf[name]), f"{name}: not the checkpoint's"

    def test_target_fused_to_separate_ttml_split_and_nm_repack_rules(self):
        """Symmetric ``WeightRule.split`` (N TTML <-> 1 target) and general N <-> M rules round-trip both ways."""
        rng = np.random.default_rng(7)
        q_hf = rng.standard_normal((16, 8)).astype(np.float32)
        k_hf = rng.standard_normal((8, 8)).astype(np.float32)
        v_hf = rng.standard_normal((8, 8)).astype(np.float32)
        fused_target = np.concatenate([q_hf, k_hf, v_hf], axis=0)

        # N TTML <-> 1 fused target (with RopePermute on TTML q/k pieces).
        split_rule = WeightRule.split(
            (
                TensorRef("ttml/q", (16, 8), transforms=(RopePermute(2),)),
                TensorRef("ttml/k", (8, 8), transforms=(RopePermute(1),)),
                TensorRef("ttml/v", (8, 8)),
            ),
            "hf.qkv_proj.weight",
        )
        ttml_vals = apply_to_ttml({"hf.qkv_proj.weight": fused_target}, split_rule)
        assert np.array_equal(ttml_vals["ttml/q"], unpermute_proj_rows(q_hf, 2))
        assert np.array_equal(ttml_vals["ttml/k"], unpermute_proj_rows(k_hf, 1))
        assert np.array_equal(ttml_vals["ttml/v"], v_hf)
        back = apply_to_target({k: v.reshape(1, 1, *v.shape) for k, v in ttml_vals.items()}, split_rule)
        assert np.array_equal(back["hf.qkv_proj.weight"], fused_target)

        # General N <-> M: [q; kv] in TTML <-> [q; k; v] in target.
        repack = WeightRule(
            ttml=GroupLayout((TensorRef("ttml/q", (16, 8)), TensorRef("ttml/kv", (16, 8))), "concat_rows"),
            target=GroupLayout(
                (TensorRef("hf.q", (16, 8)), TensorRef("hf.k", (8, 8)), TensorRef("hf.v", (8, 8))), "concat_rows"
            ),
        )
        repacked_ttml = apply_to_ttml({"hf.q": q_hf, "hf.k": k_hf, "hf.v": v_hf}, repack)
        assert np.array_equal(repacked_ttml["ttml/q"], q_hf)
        assert np.array_equal(repacked_ttml["ttml/kv"], np.concatenate([k_hf, v_hf], axis=0))
        repacked_hf = apply_to_target(repacked_ttml, repack)
        assert np.array_equal(repacked_hf["hf.q"], q_hf)
        assert np.array_equal(repacked_hf["hf.k"], k_hf)
        assert np.array_equal(repacked_hf["hf.v"], v_hf)

    def test_declarative_transforms_transpose_partial_rope_offset_and_custom(self, expect_error):
        rng = np.random.default_rng(11)
        # Transpose (Conv1D [in, out] <-> linear [out, in]).
        conv_w = rng.standard_normal((4, 12)).astype(np.float32)
        t_rule = WeightRule.one_to_one("p", "c_attn.weight", (4, 12), transforms=(Transpose(),))
        assert t_rule.ttml.tensors[0].shape == (12, 4)
        ttml_w = apply_to_ttml({"c_attn.weight": conv_w}, t_rule)["p"]
        assert np.array_equal(ttml_w, conv_w.T)
        assert np.array_equal(apply_to_target({"p": ttml_w}, t_rule)["c_attn.weight"], conv_w)

        # Partial RoPE (rotary_dim < head_dim).
        w_part = rng.standard_normal((16, 4)).astype(np.float32)  # 2 heads x head_dim 8, rotary_dim 4
        r_rule = WeightRule.one_to_one("p", "q.weight", (16, 4), transforms=(RopePermute(2, rotary_dim=4),))
        ttml_r = apply_to_ttml({"q.weight": w_part}, r_rule)["p"]
        assert np.array_equal(ttml_r, unpermute_proj_rows(w_part, 2, rotary_dim=4))
        assert np.array_equal(apply_to_target({"p": ttml_r}, r_rule)["q.weight"], w_part)
        # Unrotated tail rows [4:8] and [12:16] are untouched.
        assert np.array_equal(ttml_r[4:8], w_part[4:8]) and np.array_equal(ttml_r[12:16], w_part[12:16])

        # AddOffset (e.g. RMSNorm +1 / -1) in float32 and bfloat16.
        for dt in (np.float32, ml_dtypes.bfloat16):
            g = np.array([0.5, -0.25, 1.0, 2.0], dtype=dt)
            o_rule = WeightRule.one_to_one("n", "norm.weight", (4,), transforms=(AddOffset(1.0),))
            shifted = apply_to_ttml({"norm.weight": g}, o_rule)["n"]
            assert shifted.dtype == dt and shifted.shape == (1, 4)
            np.testing.assert_array_equal(shifted.reshape(-1).astype(np.float32), g.astype(np.float32) + 1.0)
            back = apply_to_target({"n": shifted}, o_rule)["norm.weight"]
            assert back.dtype == dt and np.array_equal(back, g)

        # CustomTransform escape hatch.
        c_rule = WeightRule.one_to_one(
            "p", "w", (4, 2), transforms=(CustomTransform(lambda x: x[::-1], lambda x: x[::-1]),)
        )
        w = np.arange(8, dtype=np.float32).reshape(4, 2)
        assert np.array_equal(apply_to_ttml({"w": w}, c_rule)["p"], w[::-1])
        assert np.array_equal(apply_to_target({"p": w[::-1]}, c_rule)["w"], w)

        # Transform constructor validation.
        with expect_error(ValueError, "2-D tensors"):
            WeightRule.one_to_one("b", "b", (4,), transforms=(Transpose(),))
        with expect_error(ValueError, "even"):
            RopePermute(2, rotary_dim=3)
        with expect_error(ValueError, "exceeds rows per head"):
            WeightRule.one_to_one("p", "w", (8, 2), transforms=(RopePermute(2, rotary_dim=6),))
        with expect_error(ValueError, "1-D or 2-D tensors"):
            WeightRule.one_to_one("p", "w", (2, 4, 2), transforms=(RopePermute(2),))
        from ttml.common.utils import has_rope_scaling, validate_rope_shape

        with expect_error(ValueError, "1-D tensors"):
            validate_rope_shape((4, 2), 2, max_ndim=1)
        with expect_error(ValueError, "1-D..3-D tensors"):
            validate_rope_shape((1, 2, 4, 2), 2, max_ndim=3)
        assert has_rope_scaling(None) is False
        assert has_rope_scaling(SimpleNamespace(scaling_factor=8.0, original_context_length=0)) is False
        assert has_rope_scaling(SimpleNamespace(scaling_factor=0.0, original_context_length=8192)) is False
        assert has_rope_scaling(SimpleNamespace(scaling_factor=8.0, original_context_length=8192)) is True
        with expect_error(ValueError, "finite"):
            AddOffset(float("nan"))
        with expect_error(TypeError, "must be a finite float"):
            AddOffset(True)
        with expect_error(TypeError, "must be callable"):
            CustomTransform("bad", lambda x: x)

    def test_refuses_rows_past_its_tensors(self, expect_error):
        """A canonical parameter carries no vocab padding: extra rows mean the array is not canonical."""
        vocab = VOCAB - 8
        hf = hf_tensors(vocab=vocab)
        rule = WeightRule.one_to_one("emb", "model.embed_tokens.weight", (vocab, MODEL_HIDDEN))
        padded = np.concatenate([hf["model.embed_tokens.weight"], np.ones((8, MODEL_HIDDEN), np.float32)])
        with expect_error(RuntimeError, f"does not match expected 2-D \\({vocab}, {MODEL_HIDDEN}\\)"):
            apply_to_target({"emb": padded}, rule)

    def test_splits_1d_tensors_laid_side_by_side_in_one_row(self, expect_error):
        """A fused bias holds its 1-D tensors as columns of its one row; transforms run on the 1-D blocks."""
        k, v = np.arange(4, dtype=np.float32), np.arange(4, 10, dtype=np.float32)
        rev = CustomTransform(lambda x: x[::-1], lambda x: x[::-1])
        rule = WeightRule.fuse("kv_b", (TensorRef("k.bias", (4,), transforms=(rev,)), TensorRef("v.bias", (6,))))
        split = apply_to_target({"kv_b": np.concatenate([k[::-1], v]).reshape(1, 1, 1, -1)}, rule)
        assert np.array_equal(split["k.bias"], k) and np.array_equal(split["v.bias"], v)
        with expect_error(RuntimeError, r"does not match expected 2-D \(1, 10\)"):
            apply_to_target({"kv_b": np.zeros((2, 10), np.float32)}, rule)

    def test_tensor_ref_group_layout_weight_rule_and_hf_spec_validation(self, expect_error):
        from_list = TensorRef("w", [4, 2])
        assert from_list.shape == (4, 2) and isinstance(from_list.shape, tuple)
        assert hash(from_list) == hash(TensorRef("w", (4, 2)))
        rule = WeightRule.one_to_one("p", "w", [4, 2])
        assert apply_to_target({"p": np.arange(8, dtype=np.float32).reshape(4, 2)}, rule)["w"].shape == (4, 2)

        with expect_error(TypeError, "TensorRef.name must be str"):
            TensorRef(123, (4, 2))
        with expect_error(ValueError, "TensorRef.name must be non-empty"):
            TensorRef("", (4, 2))
        with expect_error(TypeError, "must be int, not bool"):
            TensorRef("x", (True, 2))
        with expect_error(TypeError, "must be int, not bool"):
            TensorRef("x", (np.bool_(True), 2))
        with expect_error(TypeError, "must be int, got float"):
            TensorRef("x", (4.9, 2))
        with expect_error(ValueError, "1-D, 2-D, or 3-D"):
            TensorRef("x", (1, 2, 3, 4))
        with expect_error(ValueError, "must be positive"):
            TensorRef("x", (4, 0))
        with expect_error(ValueError, "at least one TensorRef"):
            GroupLayout(())
        with expect_error(TypeError, "GroupLayout elements must be TensorRef"):
            GroupLayout(("not-a-tensor",))
        with expect_error(ValueError, "duplicate tensor names"):
            GroupLayout((TensorRef("dup", (4, 2)), TensorRef("dup", (4, 2))), "concat_rows")
        with expect_error(ValueError, "share one rank"):
            WeightRule.fuse("p", (TensorRef("w", (4, 2)), TensorRef("b", (4,))))
        with expect_error(ValueError, "share one column count"):
            WeightRule.fuse("p", (TensorRef("a", (4, 2)), TensorRef("b", (4, 3))))
        with expect_error(ValueError, "intermediate shapes disagree"):
            WeightRule(GroupLayout((TensorRef("p", (4, 2)),)), GroupLayout((TensorRef("w", (4, 3)),)))
        with expect_error(TypeError, "must be an iterable of WeightRule"):
            HfSpec(rules="not-rules")
        with expect_error(ValueError, "at least one WeightRule"):
            HfSpec(rules=())
        with expect_error(TypeError, "elements must be WeightRule"):
            HfSpec(rules=("not-a-rule",))
        with expect_error(ValueError, "duplicate target tensor name"):
            HfSpec(
                rules=(
                    WeightRule.one_to_one("a", "same.weight", (4, 2)),
                    WeightRule.one_to_one("b", "same.weight", (4, 2)),
                )
            )
        with expect_error(ValueError, "duplicate TTML tensor name"):
            HfSpec(
                rules=(
                    WeightRule.one_to_one("same", "a.weight", (4, 2)),
                    WeightRule.one_to_one("same", "b.weight", (4, 2)),
                )
            )
        with expect_error(TypeError, "HfSpec.patch_hf_config must be callable or None"):
            HfSpec(rules=(WeightRule.one_to_one("a", "a.weight", (4, 2)),), patch_hf_config="not-callable")

    def test_check_canonical_shape_validation(self, expect_error):
        check_canonical_shape("w", (4, 2), (4, 2))
        check_canonical_shape("w", (4, 2), (1, 1, 4, 2))
        check_canonical_shape("b", (10,), (1, 1, 1, 10))
        check_canonical_shape("s", (2, 4, 2), (2, 1, 4, 2))
        with expect_error(RuntimeError, "leading dims"):
            check_canonical_shape("w", (4, 2), (2, 1, 4, 2))
        with expect_error(RuntimeError, "does not match expected 2-D"):
            check_canonical_shape("w", (4, 2), (4,))
        with expect_error(RuntimeError, "does not match expected 2-D"):
            check_canonical_shape("b", (10,), (1, 1, 1, 8))
        with expect_error(RuntimeError, "does not match expected stacked"):
            check_canonical_shape("s", (2, 4, 2), (3, 1, 4, 2))
        # allow_row_padding=True accepts padded 2-D rows, rejects under-sized rows, mismatched cols, and 3-D shapes.
        check_canonical_shape("emb", (10, 4), (1, 1, 16, 4), allow_row_padding=True)
        with expect_error(RuntimeError, "cannot hold expected 2-D"):
            check_canonical_shape("emb", (10, 4), (1, 1, 8, 4), allow_row_padding=True)
        with expect_error(RuntimeError, "cannot hold expected 2-D"):
            check_canonical_shape("emb", (10, 4), (1, 1, 16, 6), allow_row_padding=True)
        with expect_error(ValueError, "allow_row_padding is not supported for 3-D"):
            check_canonical_shape("s", (2, 4, 2), (2, 1, 4, 2), allow_row_padding=True)

    def test_stack_dim0_concat_cols_2d_resolve_root_and_edge_cases(self, expect_error):
        # 1-D and 2-D stack_dim0 round-trip + mismatch rejection.
        a1 = np.arange(4, dtype=np.float32)
        b1 = np.arange(4, 8, dtype=np.float32)
        rule_stack_1d = WeightRule.fuse(
            "stacked_1d", (TensorRef("a", (4,)), TensorRef("b", (4,))), combine="stack_dim0"
        )
        ttml_1d = apply_to_ttml({"a": a1, "b": b1}, rule_stack_1d)["stacked_1d"]
        assert ttml_1d.shape == (2, 1, 4)
        back_1d = apply_to_target({"stacked_1d": ttml_1d}, rule_stack_1d)
        assert_same_tensors(back_1d, {"a": a1, "b": b1})

        a2 = np.arange(6, dtype=np.float32).reshape(2, 3)
        b2 = np.arange(6, 12, dtype=np.float32).reshape(2, 3)
        rule_stack_2d = WeightRule.fuse(
            "stacked_2d", (TensorRef("a", (2, 3)), TensorRef("b", (2, 3))), combine="stack_dim0"
        )
        ttml_2d = apply_to_ttml({"a": a2, "b": b2}, rule_stack_2d)["stacked_2d"]
        assert ttml_2d.shape == (2, 2, 3)
        back_2d = apply_to_target({"stacked_2d": ttml_2d}, rule_stack_2d)
        assert_same_tensors(back_2d, {"a": a2, "b": b2})
        with expect_error(ValueError, "share one block shape"):
            WeightRule.fuse("bad", (TensorRef("a", (2, 3)), TensorRef("b", (2, 4))), combine="stack_dim0")

        # 2-D concat_cols round-trip + row-mismatch rejection.
        c1 = np.arange(6, dtype=np.float32).reshape(3, 2)
        c2 = np.arange(6, 18, dtype=np.float32).reshape(3, 4)
        rule_cols = WeightRule.fuse(
            "cols_2d", (TensorRef("c1", (3, 2)), TensorRef("c2", (3, 4))), combine="concat_cols"
        )
        ttml_cols = apply_to_ttml({"c1": c1, "c2": c2}, rule_cols)["cols_2d"]
        assert ttml_cols.shape == (3, 6)
        assert_same_tensors(apply_to_target({"cols_2d": ttml_cols}, rule_cols), {"c1": c1, "c2": c2})
        with expect_error(ValueError, "share one row count"):
            WeightRule.fuse("bad_cols", (TensorRef("c1", (3, 2)), TensorRef("c2", (4, 2))), combine="concat_cols")

        # resolve_root branches: explicit root, nested anchor prefix, slash-boundary, leading-slash, slash fallback, None.
        assert resolve_root(None, "Custom", anchor="ln_fc/gamma", default="Llama") == ("Custom", None)
        assert (
            resolve_root(
                ["wrapper/Llama/ln_fc/gamma", "wrapper/Llama/fc/weight"], None, anchor="ln_fc/gamma", default="Llama"
            )[0]
            == "wrapper/Llama"
        )
        assert (
            resolve_root(["CustomModel/my_ln_fc/gamma"], None, anchor="ln_fc/gamma", default="Llama")[0]
            == "CustomModel"
        )
        assert resolve_root(["/ln_fc/gamma"], None, anchor="/ln_fc/gamma", default="Llama")[0] == "Llama"
        assert resolve_root(["/foo/bar"], None, anchor="/ln_fc/gamma", default="Llama")[0] == "Llama"
        assert (
            resolve_root(["CustomModel/tok_emb/weight"], None, anchor="ln_fc/gamma", default="Llama")[0]
            == "CustomModel"
        )
        assert resolve_root(["flat_param"], None, anchor="ln_fc/gamma", default="Llama")[0] == "Llama"
        assert resolve_root(None, None, anchor="ln_fc/gamma", default="Llama") == ("Llama", None)
        with expect_error(ValueError, "anchor must be a non-empty string"):
            resolve_root(["a/b"], None, anchor="", default="Llama")
        with expect_error(ValueError, "anchor must be a non-empty string"):
            resolve_root(["a/b"], None, anchor="/", default="Llama")

        # AddOffset accepts np.integer and ml_dtypes.bfloat16, handles big-endian bf16, and rejects non-floats/overflow.
        off = AddOffset(np.int64(1))
        assert off.delta == 1.0
        assert AddOffset(ml_dtypes.bfloat16(1.0)).delta == 1.0
        bf = np.array([1.0, 2.0, 3.0], dtype=ml_dtypes.bfloat16)
        np.testing.assert_array_equal(off.inverse_np(off.forward_np(bf)), bf)
        be_bf = bf.astype(np.dtype(ml_dtypes.bfloat16).newbyteorder(">"))
        np.testing.assert_array_equal(off.forward_np(be_bf).astype(np.float32), np.array([2.0, 3.0, 4.0], np.float32))
        np.testing.assert_array_equal(off.inverse_np(off.forward_np(be_bf)).astype(np.float32), bf.astype(np.float32))
        scalar_f32 = np.array(2.5, dtype=">f4")
        scalar_fwd = off.forward_np(scalar_f32)
        assert isinstance(scalar_fwd, np.ndarray) and scalar_fwd.dtype == scalar_f32.dtype
        assert off.inverse_np(scalar_fwd).item() == 2.5
        with expect_error(ValueError, "floating-point"):
            off.forward_np(np.array([1, 2], dtype=np.int32))
        with expect_error(ValueError, "finite"):
            AddOffset(10**400)

        # per_head == 2 returns an owned non-aliasing copy; odd rotary_dim == per_head is rejected.
        w_ph2 = np.arange(16, dtype=np.float32).reshape(4, 4)
        u_ph2 = unpermute_proj_rows(w_ph2, 2)
        assert u_ph2.flags.owndata and not np.shares_memory(u_ph2, w_ph2)
        p_ph2 = permute_proj_rows(w_ph2, 2)
        assert p_ph2.flags.owndata and not np.shares_memory(p_ph2, w_ph2)
        with expect_error(RuntimeError, "rotary_dim"):
            unpermute_proj_rows(np.zeros((6, 4), np.float32), 2, rotary_dim=3)
        with expect_error(TypeError, "rotary_dim must be int"):
            unpermute_proj_rows(w_ph2, 2, rotary_dim=2.0)

        # apply_to_target does not scan unrelated entries in values; invalid shape/rank/skip_transforms raise cleanly.
        rule_off = WeightRule.one_to_one("t", "h", (4, 4), transforms=AddOffset(1.0))
        out_off = apply_to_target({"t": np.ones((1, 1, 4, 4), np.float32), "unrelated": [[1, 2], [3]]}, rule_off)
        assert out_off["h"].shape == (4, 4)
        with expect_error(TypeError, "TensorRef.shape"):
            WeightRule.one_to_one("t", "h", b"\x02\x04")
        with expect_error(ValueError, "2-D tensors"):
            Transpose().forward_np(np.arange(4))
        with expect_error(TypeError, "skip_transforms"):
            apply_to_ttml(
                {"q_hf": np.zeros((8, 4), np.float32)}, WeightRule.one_to_one("q", "q_hf", (8, 4)), skip_transforms=None
            )
        # Non-commuting multi-transform chains exercise reversed(transforms) in both shape and NumPy paths.
        scale2 = CustomTransform(to_ttml=lambda x: x * 2.0, to_target=lambda x: x / 2.0)
        rule_chain = WeightRule.one_to_one("c_t", "c_h", (4, 6), transforms=(AddOffset(1.0), scale2))
        x_chain = np.arange(24, dtype=np.float32).reshape(4, 6)
        ttml_chain = apply_to_ttml({"c_h": x_chain}, rule_chain)["c_t"]
        np.testing.assert_array_equal(ttml_chain, (x_chain + 1.0) * 2.0)
        np.testing.assert_array_equal(apply_to_target({"c_t": ttml_chain}, rule_chain)["c_h"], x_chain)

        rule_tr_rope = WeightRule.one_to_one("tr_t", "tr_h", (6, 8), transforms=(Transpose(), RopePermute(2)))
        assert rule_tr_rope.ttml.tensors[0].shape == (8, 6)
        x_tr_rope = np.arange(48, dtype=np.float32).reshape(6, 8)
        ttml_tr_rope = apply_to_ttml({"tr_h": x_tr_rope}, rule_tr_rope)["tr_t"]
        np.testing.assert_array_equal(ttml_tr_rope, unpermute_proj_rows(x_tr_rope.T, 2))
        np.testing.assert_array_equal(apply_to_target({"tr_t": ttml_tr_rope}, rule_tr_rope)["tr_h"], x_tr_rope)

        rule_split_chain = WeightRule.split(
            (TensorRef("sa", (4, 6)), TensorRef("sb", (4, 6))),
            "s_h",
            target_transforms=(Transpose(), RopePermute(2)),
        )
        assert rule_split_chain.target.tensors[0].shape == (6, 8)
        x_sc = np.arange(48, dtype=np.float32).reshape(6, 8)
        ttml_sc = apply_to_ttml({"s_h": x_sc}, rule_split_chain)
        np.testing.assert_array_equal(apply_to_target(ttml_sc, rule_split_chain)["s_h"], x_sc)
        # Mixed bfloat16 + int32 promotes cleanly via float64.
        rule_mix = WeightRule.fuse("m", (TensorRef("a", (2, 2)), TensorRef("b", (2, 2))))
        assert (
            apply_to_ttml({"a": np.ones((2, 2), ml_dtypes.bfloat16), "b": np.ones((2, 2), np.int32)}, rule_mix)[
                "m"
            ].dtype
            == np.float64
        )

        # WeightRule.split with valid target_transforms and invalid target_transforms -> TypeError (not AttributeError).
        rule_split_tr = WeightRule.split(
            (TensorRef("a", (2, 4)), TensorRef("b", (2, 4))),
            "ab_t",
            target_transforms=(Transpose(),),
        )
        assert rule_split_tr.target.tensors[0].shape == (4, 4)
        ab_t = np.arange(16, dtype=np.float32).reshape(4, 4)
        ttml_split = apply_to_ttml({"ab_t": ab_t}, rule_split_tr)
        assert_same_tensors(apply_to_target(ttml_split, rule_split_tr), {"ab_t": ab_t})
        with expect_error(TypeError, "TensorTransform"):
            WeightRule.split((TensorRef("a", (2, 4)),), "ab", target_transforms=["not_a_transform"])
        with expect_error(TypeError, "TensorTransform"):
            WeightRule.split((TensorRef("a", (2, 4)),), "ab", target_transforms="bad")

        # FormatSpec.target_names, CustomTransform shape hooks, mixed f16+bf16 promotion, skip_transforms, copy=False.
        fs = FormatSpec(rules=(rule_cols,))
        assert fs.target_names == ("c1", "c2")
        ct = CustomTransform(
            to_ttml=lambda x: x.T,
            to_target=lambda x: x.T,
            shape_to_ttml=lambda s: (s[1], s[0]),
            shape_to_target=lambda s: (s[1], s[0]),
        )
        rule_ct = WeightRule.one_to_one("w_t", "w", (3, 5), transforms=(ct,))
        assert rule_ct.ttml.tensors[0].shape == (5, 3)
        w = np.arange(15, dtype=np.float32).reshape(3, 5)
        assert np.array_equal(apply_to_target(apply_to_ttml({"w": w}, rule_ct), rule_ct)["w"], w)

        mixed_f16 = np.ones((3, 2), dtype=np.float16)
        mixed_bf16 = np.ones((3, 4), dtype=ml_dtypes.bfloat16)
        assert apply_to_ttml({"c1": mixed_f16, "c2": mixed_bf16}, rule_cols)["cols_2d"].dtype == np.float32

        rule_rope = WeightRule.one_to_one("q", "q_hf", (8, 4), transforms=(RopePermute(2, rotary_dim=2),))
        q_in = np.arange(32, dtype=np.float32).reshape(8, 4)
        assert np.array_equal(apply_to_ttml({"q_hf": q_in}, rule_rope, skip_transforms=(RopePermute,))["q"], q_in)
        with expect_error(TypeError, "TensorTransform subclasses"):
            apply_to_ttml({"q_hf": q_in}, rule_rope, skip_transforms=(int,))

        # apply_to_target(..., copy=False) returns a view for 1->1 no-transform, while copy=True owns its data;
        # RopePermute (full and partial) returns an owned buffer directly so copy=True/False avoids redundant copies.
        plain = WeightRule.one_to_one("p", "p_hf", (2, 2))
        src = np.arange(4, dtype=np.float32).reshape(2, 2)
        assert np.shares_memory(apply_to_target({"p": src}, plain, copy=False)["p_hf"], src)
        assert not np.shares_memory(apply_to_target({"p": src}, plain, copy=True)["p_hf"], src)

        for rot_dim in (None, 4):
            rule_rp = WeightRule.one_to_one("q", "q_hf", (12, 4), transforms=(RopePermute(2, rotary_dim=rot_dim),))
            q_src = np.arange(48, dtype=np.float32).reshape(12, 4)
            q_out = apply_to_target({"q": q_src}, rule_rp, copy=False)["q_hf"]
            assert q_out.flags.owndata and not np.shares_memory(q_out, q_src)
            q_copy = apply_to_target({"q": q_src}, rule_rp, copy=True)["q_hf"]
            assert q_copy.flags.owndata and not np.shares_memory(q_copy, q_src)

        # permute_proj_rows / unpermute_proj_rows partial rotary_dim: independent index reference + edge cases.
        w_rot = np.arange(48, dtype=np.float32).reshape(12, 4)
        expected_unpermuted = w_rot[[0, 2, 1, 3, 4, 5, 6, 8, 7, 9, 10, 11]]
        unpermuted = unpermute_proj_rows(w_rot, 2, rotary_dim=4)
        assert unpermuted.flags.owndata
        np.testing.assert_array_equal(unpermuted, expected_unpermuted)
        repermuted = permute_proj_rows(unpermuted, 2, rotary_dim=4)
        assert repermuted.flags.owndata
        np.testing.assert_array_equal(repermuted, w_rot)
        assert np.array_equal(
            unpermute_proj_rows(w_rot, 2, rotary_dim=6),
            unpermute_proj_rows(w_rot, 2, rotary_dim=None),
        )
        with expect_error(RuntimeError, "rotary_dim"):
            unpermute_proj_rows(w_rot, 2, rotary_dim=3)
        with expect_error(RuntimeError, "rotary_dim"):
            permute_proj_rows(w_rot, 2, rotary_dim=0)
        with expect_error(RuntimeError, "rotary_dim"):
            permute_proj_rows(w_rot, 2, rotary_dim=8)

    def test_takes_the_parameters_4d_shape(self):
        hf = hf_tensors()
        name = "model.layers.0.mlp.down_proj.weight"
        rule = WeightRule.one_to_one("down", name, hf[name].shape)
        split = apply_to_target({"down": hf[name].reshape(1, 1, *hf[name].shape)}, rule)
        assert np.array_equal(split[name], hf[name])

    def test_rejects_non_unit_leading_dims(self, expect_error):
        rule = WeightRule.one_to_one("w", "w", (4, 2))
        with expect_error(RuntimeError, "leading dims"):
            apply_to_target({"w": np.zeros((2, 1, 4, 2), np.float32)}, rule)

    def test_rejects_column_mismatch_and_bad_custom_transform_output(self, expect_error):
        rule = WeightRule.fuse("ab", (TensorRef("a", (4, 2)), TensorRef("b", (4, 2))))
        with expect_error(RuntimeError, r"does not match expected 2-D \(8, 2\)"):
            apply_to_target({"ab": np.zeros((8, 3), np.float32)}, rule)

        bad_tr = WeightRule.one_to_one("w", "w", (4, 2), transforms=(CustomTransform(lambda w: w, lambda w: w.T),))
        with expect_error(RuntimeError, r"transformed tensor has shape \(2, 4\), expected \(4, 2\)"):
            apply_to_target({"w": np.zeros((4, 2), np.float32)}, bad_tr)

    def test_gives_a_norm_back_as_1d(self):
        hf = hf_tensors()
        rule = WeightRule.one_to_one("norm", "model.norm.weight", (MODEL_HIDDEN,))
        split = apply_to_target({"norm": hf["model.norm.weight"].reshape(1, -1)}, rule)
        assert split["model.norm.weight"].shape == (MODEL_HIDDEN,)
        assert np.array_equal(split["model.norm.weight"], hf["model.norm.weight"])

    def test_copies_out_of_the_parameter(self):
        hf = hf_tensors()
        name = "model.layers.0.mlp.down_proj.weight"
        rule = WeightRule.one_to_one("down", name, hf[name].shape)
        values = hf[name].copy()
        split = apply_to_target({"down": values}, rule)
        values[:] = 0.0
        assert np.array_equal(split[name], hf[name]), "the split tensor is a view of the parameter's values"

    def test_needs_the_rows_of_every_tensor(self, expect_error):
        rule = WeightRule.fuse("qk", (TensorRef("q", (128, MODEL_HIDDEN)), TensorRef("k", (64, MODEL_HIDDEN))))
        with expect_error(RuntimeError, r"does not match expected 2-D \(192, 128\)"):
            apply_to_target({"qk": np.zeros((191, MODEL_HIDDEN), np.float32)}, rule)


class TestCheckFusedLayout:
    """Device-free: dcp's row order for a fused parameter must be the one the HF tensors an export cuts it into imply,
    or the export would cut q, k and v in the wrong places while the row total still adds up."""

    QKV = WeightRule.fuse("qkv", (TensorRef("q", (128, 32)), TensorRef("k", (64, 32)), TensorRef("v", (64, 32))))
    TP2_ROWS = (1, 1, 2, 1)  # the tp_split of a column-parallel weight over two shards

    def test_the_declared_segments_pass(self):
        check_fused_layout(self.QKV, dcp.fused_segments(2, (128, 64, 64), 2), self.TP2_ROWS)

    def test_a_weight_not_split_over_tp_has_nothing_to_reorder(self):
        check_fused_layout(self.QKV, dcp.Identity(), (1, 1, 1, 1))

    def test_segments_that_disagree_with_the_hf_tensors_are_refused(self, expect_error):
        # The same 256 rows declared as [k; q; v]: the total agrees, the blocks do not.
        with expect_error(ValueError, "disagree"):
            check_fused_layout(self.QKV, dcp.fused_segments(2, (64, 128, 64), 2), self.TP2_ROWS)

    def test_a_fused_weight_split_over_tp_without_a_declaration_is_refused(self, expect_error):
        with expect_error(ValueError, "disagree"):
            check_fused_layout(self.QKV, dcp.Identity(), self.TP2_ROWS)

    def test_hf_tensors_that_do_not_split_over_the_shards_are_refused(self, expect_error):
        with expect_error(ValueError, "cannot split over 3 TP shards"):
            check_fused_layout(self.QKV, dcp.Identity(), (1, 1, 3, 1))

    def test_1d_tensors_are_checked_along_the_one_row(self, expect_error):
        kv_bias = WeightRule.fuse("kv_bias", (TensorRef("k", (64,)), TensorRef("v", (64,))))
        check_fused_layout(kv_bias, dcp.fused_segments(3, (64, 64), 2), (1, 1, 1, 2))
        with expect_error(ValueError, "disagree"):
            check_fused_layout(kv_bias, dcp.Identity(), (1, 1, 1, 2))

    def test_a_parameter_of_one_tensor_is_not_checked(self):
        check_fused_layout(WeightRule.one_to_one("o", "o", (32, 32)), dcp.Identity(), self.TP2_ROWS)

    @pytest.mark.parametrize("tp_split", [(), (2,)], ids=["0d", "1d"])
    def test_rejects_tp_split_with_too_few_dims(self, expect_error, tp_split):
        with expect_error(ValueError, "at least 2-D tp_split"):
            check_fused_layout(self.QKV, dcp.Identity(), tp_split)

    def test_2d_concat_cols_and_transposed_ttml_fused_layout(self, expect_error):
        cols_2d = WeightRule.fuse("w_cols", (TensorRef("a", (8, 16)), TensorRef("b", (8, 32))), combine="concat_cols")
        check_fused_layout(cols_2d, dcp.fused_segments(3, (16, 32), 2), (1, 1, 1, 2))
        with expect_error(ValueError, "fused_segments and the model's HF spec disagree"):
            check_fused_layout(cols_2d, dcp.Identity(), (1, 1, 1, 2))

        # Transpose on the TTML side flips concat_rows (intermediate) onto columns (dim 3) in TTML space.
        transposed_fused = WeightRule(
            ttml=GroupLayout((TensorRef("w_t", (8, 12), transforms=(Transpose(),)),), "single"),
            target=GroupLayout((TensorRef("q", (4, 8)), TensorRef("k", (8, 8))), "concat_rows"),
        )
        check_fused_layout(transposed_fused, dcp.fused_segments(3, (4, 8), 2), (1, 1, 1, 2))
        with expect_error(ValueError, "fused_segments and the model's HF spec disagree"):
            check_fused_layout(transposed_fused, dcp.Identity(), (1, 1, 1, 2))

        # AddOffset on the TTML side is elementwise and allowed; RopePermute and CustomTransform are refused.
        offset_fused = WeightRule(
            ttml=GroupLayout((TensorRef("w_o", (12, 8), transforms=(AddOffset(1.0),)),), "single"),
            target=GroupLayout((TensorRef("q", (4, 8)), TensorRef("k", (8, 8))), "concat_rows"),
        )
        check_fused_layout(offset_fused, dcp.fused_segments(2, (4, 8), 2), (1, 1, 2, 1))

        rope_fused = WeightRule(
            ttml=GroupLayout((TensorRef("w_r", (12, 8), transforms=(RopePermute(2),)),), "single"),
            target=GroupLayout((TensorRef("q", (4, 8)), TensorRef("k", (8, 8))), "concat_rows"),
        )
        with expect_error(ValueError, "cannot verify fused_segments layout through RopePermute"):
            check_fused_layout(rope_fused, dcp.fused_segments(2, (4, 8), 2), (1, 1, 2, 1))

        opaque_fused = WeightRule(
            ttml=GroupLayout(
                (TensorRef("w_c", (12, 8), transforms=(CustomTransform(lambda x: x, lambda x: x),)),), "single"
            ),
            target=GroupLayout((TensorRef("q", (4, 8)), TensorRef("k", (8, 8))), "concat_rows"),
        )
        with expect_error(ValueError, "cannot verify fused_segments layout through CustomTransform"):
            check_fused_layout(opaque_fused, dcp.Identity(), (1, 1, 2, 1))

        # stack_dim0 is skipped by check_fused_layout; invalid rule/transform/tp_split raise TypeError.
        stacked = WeightRule.fuse("s", (TensorRef("e0", (4, 8)), TensorRef("e1", (4, 8))), combine="stack_dim0")
        check_fused_layout(stacked, dcp.Identity(), (1, 1, 2, 1))
        with expect_error(TypeError, "WeightRule"):
            check_fused_layout(None, dcp.Identity(), (1, 1, 2, 1))
        with expect_error(TypeError, "DCP Transform"):
            check_fused_layout(cols_2d, None, (1, 1, 1, 2))
        with expect_error(TypeError, "tp_split"):
            check_fused_layout(cols_2d, dcp.Identity(), "1112")


class TestHfSpec:
    """Device-free: ``Llama.hf_spec(config, ...)`` is bound on the model class (not ``LlamaConfig``)."""

    @staticmethod
    def _by_ttml(spec: HfSpec) -> dict[str, WeightRule]:
        return {rule.ttml.tensors[0].name: rule for rule in spec.rules}

    @pytest.mark.parametrize("tying", TYINGS, ids=lambda v: v.name)
    def test_names_every_tensor_of_the_checkpoint_once(self, tying):
        hf = hf_tensors(tied=tying == WeightTyingType.Enabled)
        spec = Llama.hf_spec(coverage_config(weight_tying=tying), param_names(_PER_LAYER_FUSED))
        tensors = [ref for rule in spec.rules for ref in rule.target.tensors]
        assert sorted(ref.name for ref in tensors) == sorted(hf)
        assert {ref.name: ref.shape for ref in tensors} == {name: value.shape for name, value in hf.items()}

    def test_holds_the_vocab_without_its_padding(self):
        vocab = VOCAB - 8
        by_ttml = self._by_ttml(Llama.hf_spec(coverage_config(vocab_size=vocab), param_names(_PER_LAYER_FUSED)))
        for param in ("Llama/tok_emb/weight", "Llama/fc/weight"):
            (ref,) = by_ttml[param].target.tensors
            assert ref.shape == (vocab, MODEL_HIDDEN), param

    def test_only_qkv_has_rope_transforms(self):
        by_ttml = self._by_ttml(Llama.hf_spec(coverage_config()))
        reordered = {param for param, rule in by_ttml.items() if any(ref.transforms for ref in rule.target.tensors)}
        assert reordered == {f"Llama/blocks/{i}/attention/qkv_linear/weight" for i in range(N_LAYERS)}
        for param in reordered:
            q_ref, k_ref, v_ref = by_ttml[param].target.tensors
            assert q_ref.transforms == (RopePermute(N_HEADS),)
            assert k_ref.transforms == (RopePermute(N_KV_HEADS),)
            assert v_ref.transforms == ()

    @pytest.mark.parametrize("tied", _TIED_NAMES)
    def test_a_tied_embedding_goes_by_the_models_name(self, tied):
        names = (param_names(_PER_LAYER_FUSED) - set(_TIED_NAMES)) | {tied}
        by_ttml = self._by_ttml(Llama.hf_spec(coverage_config(weight_tying=WeightTyingType.Enabled), names))
        assert set(_TIED_NAMES) & set(by_ttml) == {tied}
        (ref,) = by_ttml[tied].target.tensors
        assert ref.name == "model.embed_tokens.weight"

    def test_config_has_no_format_methods_and_rejects_bad_names(self, expect_error):
        cfg = coverage_config(weight_tying=WeightTyingType.Enabled)
        assert not hasattr(cfg, "hf_spec")
        assert not hasattr(cfg, "hf_layout")
        assert not hasattr(cfg, "patch_hf_config")
        assert not hasattr(Llama, "hf_layout")
        with expect_error(TypeError, "iterable of parameter names"):
            Llama.hf_spec(cfg, "Llama/tok_emb/weight")
        with expect_error(TypeError, "root must be str"):
            Llama.hf_spec(cfg, root=42)
        with expect_error(ValueError, "non-empty"):
            Llama.hf_spec(cfg, root="")
        assert "Custom/ln_fc/gamma" in Llama.hf_spec(cfg, root="Custom").ttml_names


class TestLoad:
    """Device-free tests for ``ttml.formats.hf.load`` on top of DCP's public streaming canonical assign API."""

    @staticmethod
    def _stub_model(
        monkeypatch,
        param_shapes: dict[str, tuple[int, ...]],
        *,
        dtypes: dict[str, str] | None = None,
        tied_aliases: dict[str, tuple[str, ...]] | None = None,
        tp_splits: dict[str, tuple[int, ...]] | None = None,
        transforms: dict[str, Any] | None = None,
        spec_fn=None,
        has_hf_spec: bool = True,
    ):
        from ttml.distributed_checkpointing import _canonical as canonical_mod
        from ttml.distributed_checkpointing._state_dict import LiveTensor

        label = dcp.Label.normalized([dcp.Placement.replicate()], [1], [(0,)], rank=4)
        placed: dict[str, np.ndarray] = {}
        reshard_calls = [0]
        cached_shards = {"dummy": object()}
        fsdp_state = SimpleNamespace(_cached_shards=cached_shards)

        live_tensors = []
        alias_entries = []
        for name, shape in param_shapes.items():
            dt = (dtypes or {}).get(name, "F32")
            aliases = (tied_aliases or {}).get(name, ())
            live_keys = tuple(sorted({f"model/{name}", *(f"model/{a}" for a in aliases)}))
            tinfo = dcp.TensorInfo(
                key=f"model/{name}",
                role="param",
                dtype=dt,
                layout="TILE",
                label=label,
                local_shape=shape,
                transform=(transforms or {}).get(name, dcp.Identity()),
                tp_split=(tp_splits or {}).get(name, (1,) * len(shape)),
                live_keys=live_keys,
            )
            live_tensors.append(LiveTensor(key=f"model/{name}", tensor=None, info=tinfo, fused_name=False))
            alias_entries.append((f"model/{name}", live_keys, name))

        name_to_primary = dcp.alias_map(alias_entries, "model/")
        param_names_tuple = tuple(param_shapes)

        def fake_reshard(_m):
            reshard_calls[0] += 1
            return [fsdp_state]

        def fake_place(lt, shards, _dev, _loc):
            carrier_arr = next(iter(shards.values()))
            logical = ml_dtypes.bfloat16 if lt.info.dtype == "BF16" else np.float32
            placed[lt.key[len("model/") :]] = carrier_arr.view(logical).copy()

        monkeypatch.setattr(
            canonical_mod, "collect_model_names", lambda _m, include_buffers=False: (param_names_tuple, name_to_primary)
        )
        monkeypatch.setattr(canonical_mod, "reshard_fsdp_modules", fake_reshard)
        monkeypatch.setattr(canonical_mod, "collect_model", lambda _m: live_tensors)
        monkeypatch.setattr(canonical_mod, "mesh_device", lambda: SimpleNamespace(shape=(1,)))
        monkeypatch.setattr(canonical_mod, "local_coords", lambda: [(0,)])
        monkeypatch.setattr(canonical_mod, "_place", fake_place)
        monkeypatch.setattr(canonical_mod, "check_label_unchanged", lambda lt, when: None)

        if has_hf_spec:

            class StubModel:
                def __init__(self):
                    self.config = SimpleNamespace()

                @classmethod
                def hf_spec(cls, _cfg, names=None):
                    return spec_fn(names)

            model = StubModel()
        else:

            class NoSpecModel:
                def __init__(self):
                    self.config = SimpleNamespace()

            model = NoSpecModel()

        return model, placed, reshard_calls, cached_shards

    def test_hf_spec_and_load_plan_validate_and_freeze_all_fields(self, expect_error):
        r = WeightRule.one_to_one("p", "w", (4, 2))
        spec = HfSpec(
            rules=(r,),
            patch_hf_config=lambda c: None,
            canonical_name=lambda n: n,
            aliases={"a": "b"},
            ignored_key_suffixes=(".inv_freq",),
            tied_embeddings=("embed", "head"),
            prepare_load=lambda ckpt, names, sp: None,
        )

        # Positional HfSpec(rules, patch_hf_config) keeps patch_hf_config as the second field; both types remain hashable.
        def patcher(c):
            return None

        assert HfSpec((r,), patcher).patch_hf_config is patcher
        assert isinstance(hash(spec), int) and isinstance(hash(Llama.hf_spec(coverage_config())), int)
        with expect_error(TypeError, "does not support item assignment"):
            spec.aliases["x"] = "y"  # type: ignore[index]

        plan = HfLoadPlan(rules=(r,), aliases={"h": "e"}, allow_row_padding=["p"], slice_rows=["p"])
        assert plan.allow_row_padding == ("p",) and plan.slice_rows == ("p",)
        assert isinstance(hash(plan), int)
        with expect_error(TypeError, "does not support item assignment"):
            plan.aliases["x"] = "y"  # type: ignore[index]

        with expect_error(TypeError, "canonical_name must be callable"):
            HfSpec(rules=(r,), canonical_name="bad")
        with expect_error(TypeError, "aliases must be a mapping"):
            HfSpec(rules=(r,), aliases=["a"])
        with expect_error(ValueError, "must be non-empty"):
            HfSpec(rules=(r,), aliases={"a": ""})
        for bad_suffixes in (".inv_freq", {".inv_freq": False}, memoryview(b"")):
            with expect_error(TypeError, "ignored_key_suffixes must be an iterable"):
                HfSpec(rules=(r,), ignored_key_suffixes=bad_suffixes)
        with expect_error(TypeError, "tied_embeddings must be a"):
            HfSpec(rules=(r,), tied_embeddings=memoryview(b"ab"))
        with expect_error(ValueError, "length 2"):
            HfSpec(rules=(r,), tied_embeddings=("only_one",))
        with expect_error(ValueError, "must differ"):
            HfSpec(rules=(r,), tied_embeddings=("embed", "embed"))
        with expect_error(TypeError, "prepare_load must be callable"):
            HfSpec(rules=(r,), prepare_load="bad")
        for bad_pad in ({"p": False}, memoryview(b"")):
            with expect_error(TypeError, "iterable of parameter names"):
                HfLoadPlan(allow_row_padding=bad_pad)
        for bad_slice in ({"p": 4}, "p", memoryview(b"")):
            with expect_error(TypeError, "iterable of parameter names"):
                HfLoadPlan(slice_rows=bad_slice)

    def test_fail_closed_spec_forms_open_checkpoint_and_load_result_str(self, tmp_path, monkeypatch, expect_error):
        w = np.arange(8, dtype=np.float32).reshape(4, 2)
        save_checkpoint(tmp_path, {"raw_w": w, "extra.weight": w, "layer.rotary_emb.inv_freq": w})

        no_spec_model, _, reshard_calls, _ = self._stub_model(monkeypatch, {"p1": (1, 1, 4, 2)}, has_hf_spec=False)
        with expect_error(TypeError, "does not define hf_spec"):
            hf_format.load(no_spec_model, tmp_path)
        assert reshard_calls[0] == 0

        spec = HfSpec(
            rules=(WeightRule.one_to_one("p1", "w", (4, 2)),),
            canonical_name=lambda n: n.removeprefix("raw_"),
            ignored_key_suffixes=("rotary_emb.inv_freq",),
        )
        model, placed, _, _ = self._stub_model(
            monkeypatch, {"p1": (1, 1, 4, 2), "p_unused": (1, 1, 4, 2)}, spec_fn=lambda _n: spec
        )
        res = hf_format.load(model, tmp_path)
        assert res.loaded == ("p1",)
        assert res.left_at_init == ("p_unused",)
        assert res.unused == ("extra.weight",)
        assert "Loaded 1 parameters." in str(res)
        assert "parameters the spec does not map (kept as they were):" in str(res)
        assert "p_unused" in str(res) and "extra.weight" in str(res)
        assert np.array_equal(placed["p1"].reshape(4, 2), w)

        # Reusing an already-open HfCheckpoint works, and rejects canonical_name alongside it.
        with HfCheckpoint(tmp_path, canonical_name=lambda n: n.removeprefix("raw_")) as ckpt:
            with expect_error(ValueError, "canonical_name cannot be passed"):
                hf_format.load(model, ckpt, canonical_name=lambda n: n)
            res2 = hf_format.load(model, ckpt)
            assert res2.loaded == ("p1",)
            # Caller-owned HfCheckpoint must stay open after hf.load returns.
            assert np.array_equal(ckpt["w"], w)
        with expect_error(TypeError, "allowed_dtypes must be an iterable"):
            HfCheckpoint(tmp_path, allowed_dtypes=memoryview(b""))

        # Explicit spec forms: (ModelClass, cfg), callable, bare class refusal, canonical_name override,
        # prepare_load rules override & invalid return type, slice_rows/allow_row_padding guards, and fused layout check.
        assert hf_format.load(no_spec_model, tmp_path, spec=(type(model), model.config)).loaded == ("p1",)
        assert hf_format.load(no_spec_model, tmp_path, spec=lambda _names: spec).loaded == ("p1",)
        assert hf_format.load(
            no_spec_model,
            tmp_path,
            spec=HfSpec(rules=(WeightRule.one_to_one("p1", "w", (4, 2)),)),
            canonical_name=lambda n: n.removeprefix("raw_"),
        ).loaded == ("p1",)
        with expect_error(TypeError, "pass \\(StubModel, config\\)"):
            hf_format.load(no_spec_model, tmp_path, spec=type(model))
        with expect_error(TypeError, "canonical_name must be callable"):
            hf_format.load(model, tmp_path, canonical_name="bad")
        bad_plan_spec = HfSpec(rules=(WeightRule.one_to_one("p1", "w", (4, 2)),), prepare_load=lambda *_: "bad")
        with expect_error(TypeError, "must return an HfLoadPlan or None"):
            hf_format.load(no_spec_model, tmp_path, spec=bad_plan_spec)
        override_rules_spec = HfSpec(
            rules=(WeightRule.one_to_one("p_unused", "raw_w", (4, 2)),),
            prepare_load=lambda *_: HfLoadPlan(rules=(WeightRule.one_to_one("p1", "raw_w", (4, 2)),)),
        )
        assert hf_format.load(model, tmp_path, spec=override_rules_spec).loaded == ("p1",)

        # slice_rows rejects non-1-to-1 / stack_dim0 / transformed / 1-D / short / col-mismatch; allow_row_padding rejects 1-D.
        d_guards = tmp_path / "guards"
        d_guards.mkdir()
        save_checkpoint(
            d_guards,
            {
                "v1d": np.ones(4, np.float32),
                "short2d": np.ones((2, 2), np.float32),
                "badcol2d": np.ones((6, 3), np.float32),
                "tr2d": np.ones((2, 4), np.float32),
                "s3d": np.ones((1, 4, 2), np.float32),
                "f0": np.ones((2, 2), np.float32),
                "f1": np.ones((2, 2), np.float32),
            },
        )
        m_g, _, _, _ = self._stub_model(
            monkeypatch,
            {
                "p1d": (1, 1, 1, 4),
                "p2d": (1, 1, 4, 2),
                "ptr": (1, 1, 4, 2),
                "pcol": (1, 1, 4, 2),
                "pfused": (1, 1, 4, 2),
            },
            has_hf_spec=False,
        )
        g_spec = HfSpec(
            rules=(
                WeightRule.one_to_one("p1d", "v1d", (4,)),
                WeightRule.one_to_one("p2d", "short2d", (4, 2)),
                WeightRule.one_to_one("ptr", "tr2d", (2, 4), transforms=(Transpose(),)),
                WeightRule.one_to_one("pcol", "badcol2d", (4, 2)),
                WeightRule.fuse("pfused", (TensorRef("f0", (2, 2)), TensorRef("f1", (2, 2)))),
            )
        )
        with expect_error(ValueError, "1-to-1 untransformed 2-D"):
            hf_format.load(m_g, d_guards, spec=g_spec, slice_rows=("p1d",))
        with expect_error(ValueError, "1-to-1 untransformed 2-D"):
            hf_format.load(m_g, d_guards, spec=g_spec, slice_rows=("ptr",))
        with expect_error(ValueError, "1-to-1 untransformed 2-D"):
            hf_format.load(m_g, d_guards, spec=g_spec, slice_rows=("pfused",))
        with expect_error(RuntimeError, r"implies \[>= 4, 2\]"):
            hf_format.load(m_g, d_guards, spec=g_spec, slice_rows=("p2d",))
        with expect_error(RuntimeError, r"badcol2d: has shape \[6, 3\]; the model's config implies \[>= 4, 2\]"):
            hf_format.load(
                m_g,
                d_guards,
                spec=HfSpec(rules=(WeightRule.one_to_one("pcol", "badcol2d", (4, 2)),)),
                slice_rows=("pcol",),
            )
        with expect_error(ValueError, "supports only 2-D"):
            hf_format.load(m_g, d_guards, spec=g_spec, allow_row_padding=("p1d",))

        # stack_dim0 single-ref rule changes rank (2-D <-> 3-D) and must be refused by slice_rows before placement.
        m_stack, _, reshard_stack, _ = self._stub_model(monkeypatch, {"p2d": (1, 1, 4, 2)}, has_hf_spec=False)
        stack_rule = WeightRule(
            ttml=GroupLayout((TensorRef("p2d", (4, 2)),), "stack_dim0"),
            target=GroupLayout((TensorRef("s3d", (1, 4, 2)),), "single"),
        )
        with expect_error(ValueError, "1-to-1 untransformed 2-D"):
            hf_format.load(m_stack, d_guards, spec=HfSpec(rules=(stack_rule,)), slice_rows=("p2d",))
        assert reshard_stack[0] == 0

        # check_fused_layout refusal inside hf.load runs after reshard and BEFORE clearing _cached_shards or writing.
        m_fused, placed_fused, reshard_fused, cached_fused = self._stub_model(
            monkeypatch,
            {"pfused": (1, 1, 4, 2)},
            tp_splits={"pfused": (1, 1, 2, 1)},
            transforms={"pfused": dcp.Identity()},
            has_hf_spec=False,
        )
        fused_spec = HfSpec(rules=(WeightRule.fuse("pfused", (TensorRef("f0", (2, 2)), TensorRef("f1", (2, 2)))),))
        with expect_error(ValueError, "fused_segments and the model's HF spec disagree"):
            hf_format.load(m_fused, d_guards, spec=fused_spec)
        assert reshard_fused[0] == 1 and cached_fused and not placed_fused

    def test_loads_n_to_1_split_rule_and_nm_repack_through_hf_load(self, tmp_path, monkeypatch):
        """``hf.load`` streams target-fused (N TTML <-> 1 HF) and N <-> M rules directly through DCP."""
        rng = np.random.default_rng(13)
        q_hf = rng.standard_normal((8, 4)).astype(np.float32)
        k_hf = rng.standard_normal((4, 4)).astype(np.float32)
        v_hf = rng.standard_normal((4, 4)).astype(np.float32)
        fused_qkv = np.concatenate([q_hf, k_hf, v_hf], axis=0)
        save_checkpoint(tmp_path, {"model.qkv.weight": fused_qkv})

        split_spec = HfSpec(
            rules=(
                WeightRule.split(
                    (
                        TensorRef("tt/q", (8, 4), transforms=(RopePermute(2),)),
                        TensorRef("tt/k", (4, 4), transforms=(RopePermute(1),)),
                        TensorRef("tt/v", (4, 4)),
                    ),
                    "model.qkv.weight",
                ),
            )
        )
        model, placed, _, _ = self._stub_model(
            monkeypatch,
            {"tt/q": (1, 1, 8, 4), "tt/k": (1, 1, 4, 4), "tt/v": (1, 1, 4, 4)},
            spec_fn=lambda _n: split_spec,
        )
        res = hf_format.load(model, tmp_path)
        assert res.loaded == ("tt/q", "tt/k", "tt/v") and res.left_at_init == () and res.unused == ()
        assert np.array_equal(placed["tt/q"].reshape(8, 4), unpermute_proj_rows(q_hf, 2))
        assert np.array_equal(placed["tt/k"].reshape(4, 4), unpermute_proj_rows(k_hf, 1))
        assert np.array_equal(placed["tt/v"].reshape(4, 4), v_hf)

        # N <-> M repack (2 TTML [q; kv] <-> 3 HF [q; k; v]) through hf.load.
        nm_dir = tmp_path / "nm"
        nm_dir.mkdir()
        save_checkpoint(nm_dir, {"q.w": q_hf, "k.w": k_hf, "v.w": v_hf})
        nm_spec = HfSpec(
            rules=(
                WeightRule(
                    ttml=GroupLayout((TensorRef("tt/q", (8, 4)), TensorRef("tt/kv", (8, 4))), "concat_rows"),
                    target=GroupLayout(
                        (
                            TensorRef("q.w", (8, 4), transforms=(RopePermute(2),)),
                            TensorRef("k.w", (4, 4), transforms=(RopePermute(1),)),
                            TensorRef("v.w", (4, 4)),
                        ),
                        "concat_rows",
                    ),
                ),
            )
        )
        nm_model, nm_placed, _, _ = self._stub_model(
            monkeypatch,
            {"tt/q": (1, 1, 8, 4), "tt/kv": (1, 1, 8, 4)},
            spec_fn=lambda _n: nm_spec,
        )
        nm_res = hf_format.load(nm_model, nm_dir)
        assert nm_res.loaded == ("tt/q", "tt/kv") and nm_res.unused == ()
        assert np.array_equal(nm_placed["tt/q"].reshape(8, 4), unpermute_proj_rows(q_hf, 2))
        assert np.array_equal(
            nm_placed["tt/kv"].reshape(8, 4), np.concatenate([unpermute_proj_rows(k_hf, 1), v_hf], axis=0)
        )

    def test_aliases_allow_row_padding_slice_rows_and_prepare_load_precedence(
        self, tmp_path, monkeypatch, expect_error
    ):
        w_emb = np.arange(12, dtype=np.float32).reshape(6, 2)
        w_pos = np.arange(20, dtype=np.float32).reshape(10, 2)
        save_checkpoint(tmp_path, {"embed": w_emb, "wpe": w_pos})

        # Verify plan.aliases overrides spec.aliases without caller override.
        plan_wins_spec = HfSpec(
            rules=(
                WeightRule.one_to_one("emb", "embed", (6, 2)),
                WeightRule.one_to_one("head", "lm_head", (6, 2)),
                WeightRule.one_to_one("pos", "wpe", (4, 2)),
            ),
            aliases={"lm_head": "nonexistent_spec_alias"},
            prepare_load=lambda ckpt, names, sp: HfLoadPlan(
                aliases={"lm_head": "embed"},
                allow_row_padding=("emb", "head"),
                slice_rows=("pos",),
            ),
        )
        model, placed, _, _ = self._stub_model(
            monkeypatch,
            {"emb": (1, 1, 8, 2), "head": (1, 1, 8, 2), "pos": (1, 1, 4, 2)},
            spec_fn=lambda _n: plan_wins_spec,
        )
        res = hf_format.load(model, tmp_path)
        assert set(res.loaded) == {"emb", "head", "pos"}
        assert np.array_equal(placed["emb"].reshape(8, 2)[:6], w_emb)
        assert np.all(placed["emb"].reshape(8, 2)[6:] == 0.0)
        assert np.array_equal(placed["head"].reshape(8, 2)[:6], w_emb)
        assert np.all(placed["head"].reshape(8, 2)[6:] == 0.0)
        assert np.array_equal(placed["pos"].reshape(4, 2), w_pos[:4])

        # Caller aliases override plan.aliases, and explicit allow_row_padding=() / slice_rows=() withdraw plan entries.
        base_spec = HfSpec(
            rules=plan_wins_spec.rules,
            aliases={"lm_head": "nonexistent_spec_alias"},
            prepare_load=lambda ckpt, names, sp: HfLoadPlan(
                aliases={"lm_head": "nonexistent_plan_alias"},
                allow_row_padding=("emb", "head"),
                slice_rows=("pos",),
            ),
        )
        model2, placed2, reshard_calls, _ = self._stub_model(
            monkeypatch, {"emb": (1, 1, 8, 2), "head": (1, 1, 8, 2), "pos": (1, 1, 4, 2)}, spec_fn=lambda _n: base_spec
        )
        res2 = hf_format.load(model2, tmp_path, aliases={"lm_head": "embed"})
        assert set(res2.loaded) == {"emb", "head", "pos"} and np.array_equal(placed2["head"].reshape(8, 2)[:6], w_emb)

        # Withdrawing plan's slice_rows via slice_rows=() rejects the 10-row checkpoint before resharding.
        reshard_calls[0] = 0
        with expect_error(RuntimeError, "the model's config implies"):
            hf_format.load(model2, tmp_path, aliases={"lm_head": "embed"}, slice_rows=())
        assert reshard_calls[0] == 0

        # Withdrawing plan's allow_row_padding via allow_row_padding=() fails canonical shape check for 6-row emb -> 8.
        with expect_error(RuntimeError, "canonical shape"):
            hf_format.load(model2, tmp_path, aliases={"lm_head": "embed"}, allow_row_padding=())

        # Invalid slice_rows and allow_row_padding fail before resharding.
        reshard_calls[0] = 0
        with expect_error(ValueError, "slice_rows names a parameter not in spec"):
            hf_format.load(model2, tmp_path, aliases={"lm_head": "embed"}, slice_rows=("no_such_param",))
        with expect_error(ValueError, "allow_row_padding names a parameter not in spec"):
            hf_format.load(model2, tmp_path, aliases={"lm_head": "embed"}, allow_row_padding=("no_such_param",))
        assert reshard_calls[0] == 0

    def test_tied_parameter_aliases_and_duplicate_tied_refusal(self, tmp_path, monkeypatch, expect_error):
        emb = np.arange(8, dtype=np.float32).reshape(4, 2)
        save_checkpoint(tmp_path, {"model.embed_tokens.weight": emb, "lm_head.weight": emb})

        alias_spec = HfSpec(rules=(WeightRule.one_to_one("fc/weight", "model.embed_tokens.weight", (4, 2)),))
        model, placed, _, _ = self._stub_model(
            monkeypatch,
            {"tok_emb/weight": (1, 1, 4, 2)},
            tied_aliases={"tok_emb/weight": ("fc/weight",)},
            spec_fn=lambda _n: alias_spec,
        )
        res = hf_format.load(model, tmp_path)
        assert res.loaded == ("tok_emb/weight",)
        assert np.array_equal(placed["tok_emb/weight"].reshape(4, 2), emb)

        dup_spec = HfSpec(
            rules=(
                WeightRule.one_to_one("tok_emb/weight", "model.embed_tokens.weight", (4, 2)),
                WeightRule.one_to_one("fc/weight", "lm_head.weight", (4, 2)),
            )
        )
        with expect_error(ValueError, "map the same tied parameter"):
            hf_format.load(model, tmp_path, spec=dup_spec)

    def test_validation_errors_reshard_ordering_and_write_nothing(self, tmp_path, monkeypatch, expect_error):
        # Non-float tensor via HfCheckpoint(..., allowed_dtypes=None) is still refused before reshard (both mapped and tied head).
        save_checkpoint(tmp_path, {"a": np.zeros((4, 2), np.int8)})
        spec = HfSpec(rules=(WeightRule.one_to_one("p1", "a", (4, 2)),))
        model, placed, reshard_calls, cached_shards = self._stub_model(
            monkeypatch, {"p1": (1, 1, 4, 2)}, spec_fn=lambda _n: spec
        )
        with HfCheckpoint(tmp_path, allowed_dtypes=None) as ckpt:
            with expect_error(RuntimeError, "stored as I8"):
                hf_format.load(model, ckpt)
        assert reshard_calls[0] == 0 and cached_shards and not placed

        d_tied_i8 = tmp_path / "tied_i8"
        d_tied_i8.mkdir()
        save_checkpoint(d_tied_i8, {"embed": np.ones((4, 2), np.float32), "head": np.zeros((4, 2), np.int8)})
        tied_i8_spec = HfSpec(rules=(WeightRule.one_to_one("p1", "embed", (4, 2)),), tied_embeddings=("embed", "head"))
        with HfCheckpoint(d_tied_i8, allowed_dtypes=None) as ckpt:
            with expect_error(RuntimeError, "stored as I8"):
                hf_format.load(model, ckpt, spec=tied_i8_spec)
        assert reshard_calls[0] == 0 and cached_shards and not placed

        d_fused_i8 = tmp_path / "fused_i8"
        d_fused_i8.mkdir()
        save_checkpoint(d_fused_i8, {"f0": np.ones((2, 2), np.float32), "f1": np.zeros((2, 2), np.int8)})
        fused_i8_spec = HfSpec(rules=(WeightRule.fuse("p1", (TensorRef("f0", (2, 2)), TensorRef("f1", (2, 2)))),))
        with HfCheckpoint(d_fused_i8, allowed_dtypes=None) as ckpt:
            with expect_error(RuntimeError, "stored as I8"):
                hf_format.load(model, ckpt, spec=fused_i8_spec)
        assert reshard_calls[0] == 0 and cached_shards and not placed

        # Spec mapping a parameter absent from the model fails before FSDP reshard.
        unknown_param_spec = HfSpec(rules=(WeightRule.one_to_one("no_such_param", "a", (4, 2)),))
        with expect_error(RuntimeError, "the spec maps parameters the model does not have"):
            hf_format.load(model, tmp_path, spec=unknown_param_spec)
        assert reshard_calls[0] == 0 and cached_shards and not placed

        # Direct checkpoint hit wins over aliases, and tied aliases work in allow_row_padding / slice_rows.
        d_alias_prio = tmp_path / "alias_prio"
        d_alias_prio.mkdir()
        w_direct = np.full((6, 2), 7.0, np.float32)
        w_fallback = np.full((6, 2), 9.0, np.float32)
        save_checkpoint(d_alias_prio, {"direct": w_direct, "fallback": w_fallback})
        m_ap, placed_ap, _, _ = self._stub_model(
            monkeypatch,
            {"emb": (1, 1, 8, 2)},
            tied_aliases={"emb": ("head_alias",)},
            has_hf_spec=False,
        )
        ap_spec = HfSpec(rules=(WeightRule.one_to_one("emb", "direct", (4, 2)),), aliases={"direct": "fallback"})
        hf_format.load(m_ap, d_alias_prio, spec=ap_spec, allow_row_padding=("head_alias",), slice_rows=("head_alias",))
        assert np.all(placed_ap["emb"].reshape(8, 2)[:4] == 7.0) and np.all(placed_ap["emb"].reshape(8, 2)[4:] == 0.0)

        # Unsupported live parameter dtype (I32) fails after reshard and BEFORE clearing _cached_shards.
        d_f32 = tmp_path / "f32"
        d_f32.mkdir()
        save_checkpoint(d_f32, {"a": np.ones((4, 2), np.float32)})
        model_i32, placed_i32, reshard_i32, cached_i32 = self._stub_model(
            monkeypatch, {"p1": (1, 1, 4, 2)}, dtypes={"p1": "I32"}, spec_fn=lambda _n: spec
        )
        with expect_error(ValueError, "supports BF16, F32 parameters, not I32"):
            hf_format.load(model_i32, d_f32)
        assert reshard_i32[0] == 1 and cached_i32 and not placed_i32

    def test_numerics_overflow_nonfinite_and_partial_failure_advice(self, tmp_path, monkeypatch, expect_error):
        d_ovf = tmp_path / "ovf"
        d_ovf.mkdir()
        save_checkpoint(d_ovf, {"w": np.full((4, 2), 3.4e38, dtype=np.float32)})
        spec = HfSpec(rules=(WeightRule.one_to_one("p1", "w", (4, 2)),))
        model, _, _, _ = self._stub_model(
            monkeypatch, {"p1": (1, 1, 4, 2)}, dtypes={"p1": "BF16"}, spec_fn=lambda _n: spec
        )
        with expect_error(dcp.DtypeMismatchError, "overflows"):
            hf_format.load(model, d_ovf)

        # Partial failure after 1 of 2 parameters reports partial load advice.
        d_part = tmp_path / "part"
        d_part.mkdir()
        save_checkpoint(d_part, {"a": np.ones((4, 2), np.float32), "b": np.full((4, 2), np.nan, np.float32)})
        spec2 = HfSpec(
            rules=(
                WeightRule.one_to_one("p1", "a", (4, 2)),
                WeightRule.one_to_one("p2", "b", (4, 2)),
            )
        )
        model2, placed2, _, _ = self._stub_model(
            monkeypatch, {"p1": (1, 1, 4, 2), "p2": (1, 1, 4, 2)}, spec_fn=lambda _n: spec2
        )
        with expect_error(dcp.CheckpointError, "hf.load failed at p2 after 1 of 2 parameters were loaded"):
            hf_format.load(model2, d_part)
        assert set(placed2) == {"p1"}

    def test_multirank_loopback_happy_path_and_disagreement(self, tmp_path, monkeypatch):
        """Two-rank in-process Group exercises multi-rank agreement, content CRC, symlinks, CustomTransform,
        coordinated phase failures, partial-load notes, and single-rank ``ranks=[0]`` loading (GRPO remote rollout)."""
        import dataclasses
        import functools
        import threading
        from thread_ranks import run_ranks
        from ttml.distributed_checkpointing import _canonical as canonical_mod
        from ttml.formats import TensorTransform
        from ttml.formats.hf import _reader as reader_mod

        d1 = tmp_path / "d1"
        d2 = tmp_path / "d2"
        d1.mkdir()
        d2.mkdir()
        a = np.ones((4, 2), np.float32)
        b = np.full((4, 2), 2.0, np.float32)
        save_checkpoint(d1, {"a": a, "b": b})
        save_checkpoint(d2, {"a": a, "b": b * 3.0})

        spec = HfSpec(
            rules=(
                WeightRule.one_to_one("p1", "a", (4, 2)),
                WeightRule.one_to_one("p2", "b", (4, 2)),
            )
        )
        model, _, _, _ = self._stub_model(
            monkeypatch, {"p1": (1, 1, 4, 2), "p2": (1, 1, 4, 2)}, spec_fn=lambda _n: spec
        )
        tls = threading.local()
        reshards = [0, 0]

        from ttml.distributed_checkpointing._coordinator import Group, LoopbackTransport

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
        monkeypatch.setattr(canonical_mod, "_place", lambda lt, shards, dev, loc: None)

        def run_two(dirs):
            def body(group, _fake):
                tls.rank = group.rank
                tls.group = group
                return hf_format.load(model, dirs[group.rank])

            return run_ranks(2, body)

        ok_res, ok_err = run_two([d1, d1])
        assert not ok_err and all(val.loaded == ("p1", "p2") for val in ok_res.values()), (ok_res, ok_err)

        # Ranks disagreeing on checkpoint directory stop BEFORE FSDP reshard.
        reshards[:] = [0, 0]
        _, dis_err = run_two([d1, d2])
        assert set(dis_err) == {0, 1} and all(
            isinstance(v, dcp.CheckpointError) and "the HF checkpoint and load options" in str(v)
            for v in dis_err.values()
        ), dis_err
        assert reshards == [0, 0]

        # Same logical path with different tensor bytes (stale local copy on rank 1) is caught by post-place CRC.
        def same_path_diff_bytes(group, _fake):
            tls.rank = group.rank
            tls.group = group
            with HfCheckpoint(d1 if group.rank == 0 else d2) as ckpt:
                ckpt._directory = "/shared/logical/ckpt"
                return hf_format.load(model, ckpt)

        _, crc_err = run_ranks(2, same_path_diff_bytes)
        assert set(crc_err) == {0, 1} and all(
            isinstance(v, dcp.CheckpointError) and "streamed tensor contents" in str(v) for v in crc_err.values()
        ), crc_err

        # Per-host symlinks resolving to different physical directories with identical contents agree cleanly.
        d1_copy = tmp_path / "d1_copy"
        d1_copy.mkdir()
        save_checkpoint(d1_copy, {"a": a, "b": b})
        link_dir = tmp_path / "host_link"
        link_dir.symlink_to(d1)
        with HfCheckpoint(link_dir) as c_link:
            assert c_link._directory == str(link_dir)

        def symlink_same_logical(group, _fake):
            tls.rank = group.rank
            tls.group = group
            with HfCheckpoint(d1 if group.rank == 0 else d1_copy) as ckpt:
                ckpt._directory = str(link_dir)
                return hf_format.load(model, ckpt)

        sym_res, sym_err = run_ranks(2, symlink_same_logical)
        assert not sym_err and all(val.loaded == ("p1", "p2") for val in sym_res.values()), (sym_res, sym_err)

        # Process-stable transform & arg signatures: CustomTransform (with partial, Mapping, circular list, big ndarray),
        # dataclass transform holding a callable, plain non-dataclass TensorTransform, and 2-rank hf.load with CustomTransform.
        def make_ct():
            def helper(x):
                return x

            def fwd(fn, bag, x, *, opts, mapping):
                return fn(x)

            def inv(x):
                return x

            return CustomTransform(
                functools.partial(fwd, helper, [helper], opts={1, "a", helper}, mapping={"k": helper, 1: 2}), inv
            )

        r_a = WeightRule.one_to_one("p1", "a", (4, 2), transforms=(make_ct(),))
        r_b = WeightRule.one_to_one("p1", "a", (4, 2), transforms=(make_ct(),))
        assert reader_mod._rule_agreement_sig(r_a) == reader_mod._rule_agreement_sig(r_b)
        assert "0x" not in str(reader_mod._rule_agreement_sig(r_a))

        @dataclasses.dataclass(frozen=True)
        class _DcTransform(TensorTransform):
            fn: Any

            def forward_np(self, x):
                return self.fn(x)

            def inverse_np(self, x):
                return self.fn(x)

        class _PlainTransform(TensorTransform):
            def forward_np(self, x):
                return x

            def inverse_np(self, x):
                return x

        assert "0x" not in str(reader_mod._transform_sig(_DcTransform(make_ct().to_target)))
        assert reader_mod._transform_sig(_PlainTransform()) == reader_mod._transform_sig(_PlainTransform())
        cyc: list[Any] = []
        cyc.append(cyc)
        assert "cycle" in str(reader_mod._arg_sig(cyc))
        big1 = np.zeros(2000, dtype=np.float32)
        big2 = big1.copy()
        big2[1000] = 999.0
        assert reader_mod._arg_sig(big1) != reader_mod._arg_sig(big2)

        @dataclasses.dataclass(frozen=True)
        class _CallableScale:
            factor: float

            def __call__(self, x):
                return x * self.factor

            def inv(self, x):
                return x / self.factor

        assert reader_mod._callable_sig(_CallableScale(2.0)) != reader_mod._callable_sig(_CallableScale(3.0))
        assert reader_mod._callable_sig(_CallableScale(2.0).inv) != reader_mod._callable_sig(_CallableScale(3.0).inv)

        reshards[:] = [0, 0]

        def run_two_divergent_callable_dc(group, _fake):
            tls.rank = group.rank
            tls.group = group
            sc = _CallableScale(2.0 if group.rank == 0 else 3.0)
            ct_spec = HfSpec(
                rules=(
                    WeightRule.one_to_one("p1", "a", (4, 2), transforms=(CustomTransform(sc, sc.inv),)),
                    WeightRule.one_to_one("p2", "b", (4, 2)),
                )
            )
            return hf_format.load(model, d1, spec=ct_spec)

        _, dc_dis_err = run_ranks(2, run_two_divergent_callable_dc)
        assert set(dc_dis_err) == {0, 1} and all(
            isinstance(v, dcp.CheckpointError) and "the HF checkpoint and load options" in str(v)
            for v in dc_dis_err.values()
        ), dc_dis_err
        assert reshards == [0, 0], "divergent callable dataclass must fail BEFORE FSDP reshard"

        # SimpleNamespace containing callables, sets, and self-cycles hashes process-stably without ASLR addresses.
        from ttml.formats.hf import _reader as reader_mod

        def _ns_helper(x):
            return x

        ns_a = SimpleNamespace(cb=_ns_helper, keys={"alpha", "beta", "gamma"})
        ns_b = SimpleNamespace(keys={"gamma", "alpha", "beta"}, cb=_ns_helper)
        sig_a = reader_mod._arg_sig(ns_a)
        sig_b = reader_mod._arg_sig(ns_b)
        assert sig_a == sig_b and "0x" not in str(sig_a)
        ns_cyc = SimpleNamespace()
        ns_cyc.self_ref = ns_cyc
        assert "cycle" in str(reader_mod._arg_sig(ns_cyc))

        # operator.itemgetter / attrgetter / methodcaller distinguish distinct arguments without ASLR addresses.
        import operator

        assert reader_mod._callable_sig(operator.itemgetter(0)) != reader_mod._callable_sig(operator.itemgetter(1))
        assert reader_mod._callable_sig(operator.itemgetter(0)) == reader_mod._callable_sig(operator.itemgetter(0))
        assert reader_mod._callable_sig(operator.attrgetter("a")) != reader_mod._callable_sig(operator.attrgetter("b"))
        mc_sig = reader_mod._callable_sig(operator.methodcaller("m", _ns_helper, k=1))
        assert mc_sig != reader_mod._callable_sig(operator.methodcaller("m", _ns_helper, k=2))
        assert "0x" not in str(mc_sig)

        def run_two_custom(group, _fake):
            tls.rank = group.rank
            tls.group = group
            ct_spec = HfSpec(
                rules=(
                    WeightRule.one_to_one("p1", "a", (4, 2), transforms=(make_ct(),)),
                    WeightRule.one_to_one("p2", "b", (4, 2)),
                )
            )
            return hf_format.load(model, d1, spec=ct_spec)

        ct_res, ct_err = run_ranks(2, run_two_custom)
        assert not ct_err and all(val.loaded == ("p1", "p2") for val in ct_res.values()), (ct_res, ct_err)

        # Coordinated phase failure: rank 1 failing in prepare stops rank 0 too as CheckpointError.
        reshards[:] = [0, 0]
        _, phase_err = run_two([d1, tmp_path / "missing_rank1"])
        assert set(phase_err) == {0, 1} and all(
            isinstance(v, dcp.CheckpointError) and "FileNotFoundError" in str(v) for v in phase_err.values()
        ), phase_err
        assert reshards == [0, 0]

        # Multi-rank mid-placement failure reports hf.load wording in placed_note on every rank.
        def fail_rank1_p2(lt, shards, dev, loc):
            if tls.rank == 1 and lt.key == "model/p2":
                raise RuntimeError("rank1 device fault")

        monkeypatch.setattr(canonical_mod, "_place", fail_rank1_p2)
        _, part_err = run_two([d1, d1])
        assert set(part_err) == {0, 1} and all(
            isinstance(v, dcp.CheckpointError)
            and "hf.load failed at p2 after 1 of 2 parameters were loaded" in str(v)
            and "rank 0 had loaded 2 of 2 parameters" in str(v)
            for v in part_err.values()
        ), part_err
        monkeypatch.setattr(canonical_mod, "_place", lambda lt, shards, dev, loc: None)

        # GRPO remote-rollout regression: 2-rank world where only rank 0 loads via load_from_safetensors(..., ranks=[0])
        # then sends handshake, while rank 1 blocks on recv_bytes without calling load.
        def grpo_remote_rollout(group, _fake):
            tls.rank = group.rank
            tls.group = group
            if group.rank == 0:
                res = load_from_safetensors(model, d1, ranks=[0])
                group.transport.send_bytes(b"ready", 1)
                return res.loaded
            return group.transport.recv_bytes(5, 0)

        grpo_res, grpo_err = run_ranks(2, grpo_remote_rollout)
        assert not grpo_err and grpo_res == {0: ("p1", "p2"), 1: b"ready"}, (grpo_res, grpo_err)

        # Verify grpo_ttml_model._build_llama passes ranks=[TTML_RANK] to load_from_safetensors.
        import sys
        import ttml.trainers.grpo_trainer.grpo_ttml_model as grpo_model_mod
        from ttml.trainers.grpo_trainer.remote_rollout.weight_bridge import TTML_RANK

        seen_ranks: list[object] = []
        fake_src = tmp_path / "grpo_hf"
        fake_src.mkdir()
        monkeypatch.setattr(
            grpo_model_mod, "LlamaConfig", SimpleNamespace(from_hf=lambda *a, **kw: SimpleNamespace(vocab_size=128))
        )
        monkeypatch.setattr(grpo_model_mod, "Llama", lambda cfg: SimpleNamespace(parameters=lambda: {}))
        monkeypatch.setattr(grpo_model_mod, "apply_precision", lambda m, p: None)
        monkeypatch.setattr(
            grpo_model_mod,
            "load_from_safetensors",
            lambda m, p, *, ranks=None: seen_ranks.append(ranks) or "ok",
        )
        monkeypatch.setitem(
            sys.modules,
            "transformers",
            SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda src: [0] * 16)),
        )
        grpo_model_mod._build_llama(
            SimpleNamespace(max_sequence_length=64, dropout_prob=0.0, runner_type="default"),
            SimpleNamespace(enable_ddp=False),
            str(fake_src),
            None,
        )
        assert seen_ranks == [[TTML_RANK]]


class TestWrite:
    """Device-free: validation, error paths, and per-file replacement rolled back on error in ``hf.write``."""

    SPEC = HfSpec(
        rules=(
            WeightRule.one_to_one("a", "a.weight", (4, 2)),
            WeightRule.one_to_one("b", "b.weight", (4, 2)),
        )
    )

    def test_rejects_unmapped_duplicate_and_missing_parameters(self, tmp_path, expect_error):
        w = np.zeros((4, 2), np.float32)
        with expect_error(NotImplementedError, "extra"):
            hf_format.write([("extra", w)], self.SPEC, tmp_path / "u", dtype=np.float32)
        assert not (tmp_path / "u").exists()

        with expect_error(RuntimeError, "given twice"):
            hf_format.write([("a", w), ("a", w)], self.SPEC, tmp_path / "d", dtype=np.float32)
        assert not (tmp_path / "d").exists()

        with expect_error(RuntimeError, "no values were given"):
            hf_format.write([("a", w)], self.SPEC, tmp_path / "m", dtype=np.float32)
        assert not (tmp_path / "m").exists()

    def test_writes_n_to_1_split_rule_in_and_out_of_order(self, tmp_path):
        """``hf.write`` buffers only the TTML tensors of an N->1 rule and fuses them into one target tensor."""
        g = np.arange(8, dtype=np.float32).reshape(4, 2)
        u = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        spec = HfSpec(
            rules=(
                WeightRule.split((TensorRef("gate", (4, 2)), TensorRef("up", (4, 2))), "mlp.gate_up.weight"),
                WeightRule.one_to_one("norm", "norm.weight", (2,)),
            )
        )
        n = np.array([[1.0, 2.0]], dtype=np.float32)
        out = hf_format.write([("up", u), ("norm", n), ("gate", g)], spec, tmp_path / "n_to_1", dtype=np.float32)
        got = read_safetensors_dir(out)
        assert_same_tensors(got, {"mlp.gate_up.weight": np.concatenate([g, u], axis=0), "norm.weight": n.reshape(-1)})

    def test_rejects_bad_spec_and_bad_dtype(self, tmp_path, expect_error):
        with expect_error(TypeError, "spec must be an HfSpec"):
            hf_format.write([], "not-a-spec", tmp_path / "bad_spec", dtype=np.float32)
        with expect_error(ValueError, "float64"):
            hf_format.write([], self.SPEC, tmp_path / "f64", dtype=np.float64)
        with expect_error(ValueError, "explicit dtype"):
            hf_format.write([], self.SPEC, tmp_path / "none_dtype", dtype=None)
        file_out = tmp_path / "not_a_dir"
        file_out.write_bytes(b"file")
        with expect_error(NotADirectoryError, "not a directory"):
            hf_format.write([], self.SPEC, file_out, dtype=np.float32)
        dangling = tmp_path / "dangling_link"
        dangling.symlink_to(tmp_path / "nonexistent_target")
        with expect_error(NotADirectoryError, "not a directory"):
            hf_format.write([], self.SPEC, dangling, dtype=np.float32)

    def test_rejects_directory_collision_up_front_and_handles_out_of_order_shards(
        self, tmp_path, monkeypatch, expect_error
    ):
        a = np.arange(8, dtype=np.float32).reshape(4, 2)
        b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        # Directory with same name as target file must fail before reading any parameter.
        collide_dir = tmp_path / "collide"
        (collide_dir / "model.safetensors").mkdir(parents=True)
        (collide_dir / "model.safetensors" / "sentinel").write_bytes(b"keep")
        consumed = False

        def unread_stream():
            nonlocal consumed
            consumed = True
            yield "a", a
            yield "b", b

        with expect_error(IsADirectoryError, "cannot replace directory"):
            hf_format.write(unread_stream(), self.SPEC, collide_dir, dtype=np.float32)
        assert not consumed
        assert (collide_dir / "model.safetensors" / "sentinel").read_bytes() == b"keep"

        # Reverse parameter order flushes shard 2 immediately when it completes, before "a" is yielded.
        from ttml.formats.hf import _writer as hf_writer

        saved: list[str] = []
        real_save_file = hf_writer._save_safetensors_streaming

        def spy_save_file(tensors, path, metadata=None):
            saved.append(Path(path).name)
            return real_save_file(tensors, path, metadata=metadata)

        monkeypatch.setattr(hf_writer, "_save_safetensors_streaming", spy_save_file)

        def reverse_stream():
            yield "b", b
            assert saved == ["model-00002-of-00002.safetensors"], f"expected eager flush of shard 2, got {saved}"
            yield "a", a

        out = tmp_path / "reverse"
        hf_format.write(reverse_stream(), self.SPEC, out, dtype=np.float32, max_shard_size=40)
        assert saved == ["model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors"]
        assert_same_tensors(read_safetensors_dir(out), {"a.weight": a, "b.weight": b})

    def test_writes_unhashable_custom_transform_n_to_m_and_f16_to_bf16(self, tmp_path):
        class UnhashableScale:
            __hash__ = None

            def __init__(self, factor: float):
                self.factor = factor

            def __call__(self, arr: np.ndarray) -> np.ndarray:
                return arr * self.factor

        # Unhashable CustomTransform inside a multi-TTML-input rule must not crash rule_buffers.
        tr = CustomTransform(UnhashableScale(0.5), UnhashableScale(2.0))
        rule_unhash = WeightRule.split(
            (TensorRef("g", (2, 2)), TensorRef("u", (2, 2))),
            "mlp.gu.weight",
            target_transforms=(tr,),
        )
        # N <-> M (2 <-> 2) rule + transposed view written via streaming safetensors.
        rule_nm = WeightRule(
            ttml=GroupLayout((TensorRef("p0", (2, 2)), TensorRef("p1", (2, 2))), "concat_rows"),
            target=GroupLayout((TensorRef("t0.weight", (1, 2)), TensorRef("t1.weight", (3, 2))), "concat_rows"),
        )
        rule_t = WeightRule.one_to_one("w_t", "w.weight", (2, 3), transforms=(Transpose(),))
        spec = HfSpec(rules=(rule_unhash, rule_nm, rule_t))

        g = np.arange(4, dtype=np.float16).reshape(2, 2)
        u = np.arange(4, 8, dtype=np.float16).reshape(2, 2)
        p0 = np.array([[1.0, np.nan], [np.inf, -np.inf]], dtype=np.float16)
        p1 = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float16)
        w_t = np.arange(6, dtype=np.float16).reshape(3, 2)

        out = hf_format.write(
            [("u", u), ("p1", p1), ("w_t", w_t), ("g", g), ("p0", p0)],
            spec,
            tmp_path / "nm_bf16",
            dtype=ml_dtypes.bfloat16,
        )
        got = read_safetensors_dir(out)
        assert got["mlp.gu.weight"].dtype == ml_dtypes.bfloat16
        np.testing.assert_array_equal(
            got["mlp.gu.weight"],
            (np.concatenate([g, u], axis=0) * 2.0).astype(ml_dtypes.bfloat16),
        )
        expected_nm = np.concatenate([p0, p1], axis=0).astype(ml_dtypes.bfloat16)
        assert got["t0.weight"].dtype == ml_dtypes.bfloat16 and got["t0.weight"].shape == (1, 2)
        assert got["t1.weight"].dtype == ml_dtypes.bfloat16 and got["t1.weight"].shape == (3, 2)
        assert np.array_equal(got["t0.weight"], expected_nm[:1], equal_nan=True)
        assert np.array_equal(got["t1.weight"], expected_nm[1:], equal_nan=True)
        np.testing.assert_array_equal(got["w.weight"], w_t.T.astype(ml_dtypes.bfloat16))

        # Cross-shard multi-target split detaches the parent buffer while up.weight still sits in pending for shard 2.
        import gc
        import weakref

        fused_same = WeightRule.fuse("gu", (TensorRef("gate.weight", (4, 2)), TensorRef("up.weight", (2, 2))))
        extra_rule = WeightRule.one_to_one("tail", "tail.weight", (2, 2))
        gu_expected = np.arange(12, dtype=np.float32).reshape(6, 2).astype(ml_dtypes.bfloat16)
        tail_val = np.arange(12, 16, dtype=np.float32).reshape(2, 2).astype(ml_dtypes.bfloat16)
        parent_ref: list[weakref.ReferenceType[np.ndarray]] = []

        def cross_shard_stream():
            gu_local = gu_expected.copy()
            parent_ref.append(weakref.ref(gu_local))
            yield "gu", gu_local
            del gu_local
            gc.collect()
            # Shard 1 (16 B = gate.weight) has flushed; shard 2 (16 B = up.weight + tail.weight) still holds up.weight.
            assert parent_ref[0]() is None, "cross-shard multi-target views must detach from parent buffer"
            yield "tail", tail_val

        out_same = hf_format.write(
            cross_shard_stream(),
            HfSpec(rules=(fused_same, extra_rule)),
            tmp_path / "same_dtype",
            dtype=ml_dtypes.bfloat16,
            max_shard_size=16,
        )
        assert_same_tensors(
            read_safetensors_dir(out_same),
            {"gate.weight": gu_expected[:4], "up.weight": gu_expected[4:], "tail.weight": tail_val},
        )

        # N->1 split rule releases all N source arrays immediately after combining (buf must not pin them).
        split_rule = WeightRule.split((TensorRef("pa", (2, 2)), TensorRef("pb", (2, 2))), "ab.weight")
        split_refs: list[weakref.ReferenceType[np.ndarray]] = []
        pa_val = np.arange(4, dtype=np.float32).reshape(2, 2)
        pb_val = np.arange(4, 8, dtype=np.float32).reshape(2, 2)

        def split_stream():
            a_loc = pa_val.copy()
            b_loc = pb_val.copy()
            split_refs.extend((weakref.ref(a_loc), weakref.ref(b_loc)))
            yield "pa", a_loc
            del a_loc
            yield "pb", b_loc
            del b_loc
            gc.collect()
            assert split_refs[0]() is None and split_refs[1]() is None, "N->1 rule_buffers must release source arrays"
            yield "tail", tail_val.astype(np.float32)

        out_split = hf_format.write(
            split_stream(),
            HfSpec(rules=(split_rule, extra_rule)),
            tmp_path / "split_release",
            dtype=np.float32,
            max_shard_size=32,
        )
        assert_same_tensors(
            read_safetensors_dir(out_split),
            {"ab.weight": np.concatenate([pa_val, pb_val], axis=0), "tail.weight": tail_val.astype(np.float32)},
        )

        # _detach_views_if_needed detaches 1->1 foreign/sliced views and ttml-side CustomTransform, keeping owned 1->1 zero-copy.
        from ttml.formats.hf._writer import _detach_views_if_needed

        raw_1 = np.arange(16, dtype=np.float32).reshape(4, 4)
        view_t = raw_1.T
        rule_1 = WeightRule.one_to_one("a", "a.w", (4, 4))
        cm_1 = {"a.w": view_t}
        _detach_views_if_needed(cm_1, rule_1, {"a.w": "model.safetensors"})
        assert cm_1["a.w"] is view_t

        big_buf = np.arange(64, dtype=np.float32).reshape(8, 8)
        cm_slice = {"a.w": big_buf[:4, :4]}
        _detach_views_if_needed(cm_slice, rule_1, {"a.w": "model.safetensors"})
        assert cm_slice["a.w"].flags.owndata

        cm_foreign = {"a.w": np.frombuffer(bytearray(64), dtype=np.float32).reshape(4, 4)}
        _detach_views_if_needed(cm_foreign, rule_1, {"a.w": "model.safetensors"})
        assert cm_foreign["a.w"].flags.owndata

        rule_ttml_ct = WeightRule(
            ttml=GroupLayout(
                (TensorRef("x", (8, 4), transforms=(CustomTransform(lambda x: x, lambda x: x),)),), "single"
            ),
            target=GroupLayout((TensorRef("a", (4, 4)), TensorRef("b", (4, 4))), "concat_rows"),
        )
        cm_ct = {"a": raw_1[:], "b": raw_1[:]}
        _detach_views_if_needed(cm_ct, rule_ttml_ct, {"a": "model.safetensors", "b": "model.safetensors"})
        assert cm_ct["a"].flags.owndata and cm_ct["b"].flags.owndata

    def test_save_safetensors_streaming_dtypes_metadata_endianness_and_edge_cases(self, tmp_path, expect_error):
        from safetensors import safe_open
        from safetensors.numpy import load_file
        from ttml.formats.hf import _writer as hf_writer

        f32 = np.arange(6, dtype=np.float32).reshape(2, 3)
        f16 = np.array([[1.5, -2.25], [0.0, 65504.0]], dtype=np.float16)
        bf16 = np.array([[1.0, -3.5], [2.0, 4.0]], dtype=ml_dtypes.bfloat16)
        be_f32 = f32.astype(">f4")
        be_f16 = f16.astype(">f2")
        be_bf16 = bf16.astype(np.dtype(ml_dtypes.bfloat16).newbyteorder(">"))
        non_contig = f32.T
        empty = np.empty((0, 3), dtype=np.float32)
        scalar = np.array(3.25, dtype=np.float32)

        shard = tmp_path / "stream.safetensors"
        hf_writer._save_safetensors_streaming(
            {
                "f32": f32,
                "f16": f16,
                "bf16": bf16,
                "be_f32": be_f32,
                "be_f16": be_f16,
                "be_bf16": be_bf16,
                "non_contig": non_contig,
                "empty": empty,
                "scalar": scalar,
            },
            shard,
            metadata={"format": "pt"},
        )
        with safe_open(str(shard), framework="np") as handle:
            assert handle.metadata() == {"format": "pt"}
            assert handle.get_tensor("scalar").shape == ()
        loaded = load_file(str(shard))
        np.testing.assert_array_equal(loaded["f32"], f32)
        np.testing.assert_array_equal(loaded["f16"], f16)
        np.testing.assert_array_equal(loaded["bf16"], bf16)
        np.testing.assert_array_equal(loaded["be_f32"], f32)
        np.testing.assert_array_equal(loaded["be_f16"], f16)
        np.testing.assert_array_equal(loaded["be_bf16"], bf16)
        np.testing.assert_array_equal(loaded["non_contig"], non_contig)
        assert loaded["empty"].shape == (0, 3) and loaded["empty"].dtype == np.float32
        assert loaded["scalar"].shape == () and loaded["scalar"].item() == 3.25

        with expect_error(ValueError, "unsupported safetensors dtype"):
            hf_writer._save_safetensors_streaming({"bad": np.zeros(4, dtype=np.int32)}, tmp_path / "bad.safetensors")
        with expect_error(ValueError, "metadata must map str -> str"):
            hf_writer._save_safetensors_streaming(
                {"w": np.zeros((2, 2), dtype=np.float32)}, tmp_path / "bad_meta.safetensors", metadata={"n": 1}
            )
        with expect_error(ValueError, "'__metadata__' is reserved"):
            hf_format.write(
                [],
                HfSpec(rules=(WeightRule.one_to_one("a", "__metadata__", (2, 2)),)),
                tmp_path / "meta_out",
                dtype=np.float32,
            )

    def test_hardened_validation_symlinks_config_json_and_shard_size(self, tmp_path, expect_error):
        from ttml.formats.hf import sync_rope_config

        # max_shard_size validation rejects bool, <= 0, non-finite/overflowing scaled values, and invalid units/strings.
        for bad in (0, -5, "-5GB", "0GB", "nanGB", "infGB", "1e308KB", "1e300GB", "5XB"):
            with expect_error(ValueError, "max_shard_size"):
                hf_format.write([], self.SPEC, tmp_path / "ms", dtype=np.float32, max_shard_size=bad)
        for bad_t in (False, True, float("nan"), 1.5):
            with expect_error(TypeError, "max_shard_size"):
                hf_format.write([], self.SPEC, tmp_path / "ms", dtype=np.float32, max_shard_size=bad_t)

        # Symlinked directory + '..' traversal must resolve symlinks before walking '..'.
        dir_a = tmp_path / "dir_a"
        sub = dir_a / "sub"
        sub.mkdir(parents=True)
        (dir_a / "regfile").write_bytes(b"x")
        (dir_a / "dangling").symlink_to(dir_a / "nonexistent_target")
        link_to_sub = tmp_path / "link_to_sub"
        link_to_sub.symlink_to(sub)
        with expect_error(NotADirectoryError, "not a directory"):
            hf_format.write([], self.SPEC, link_to_sub / ".." / "dangling" / "child", dtype=np.float32)
        assert not (dir_a / "nonexistent_target").exists()
        with expect_error(NotADirectoryError, "not a directory"):
            hf_format.write([], self.SPEC, link_to_sub / ".." / "regfile" / "..", dtype=np.float32)

        # Broken symlinks and directories inside hf_source_dir fail fast instead of silently deleting out_dir files.
        bad_src = tmp_path / "broken_src"
        bad_src.mkdir()
        (bad_src / "config.json").symlink_to(bad_src / "missing_blob")
        with expect_error(FileNotFoundError, "broken symlink in hf_source_dir"):
            hf_format.write([], self.SPEC, tmp_path / "out_bs", dtype=np.float32, hf_source_dir=bad_src)
        dir_src = tmp_path / "dir_src"
        (dir_src / "config.json").mkdir(parents=True)
        with expect_error(IsADirectoryError, "expected file in hf_source_dir"):
            hf_format.write([], self.SPEC, tmp_path / "out_ds", dtype=np.float32, hf_source_dir=dir_src)

        # _prepare_config_json rejects NaN/Infinity in both source JSON and patcher output, and distinguishes True from 1.
        src_nan = tmp_path / "src_nan"
        src_nan.mkdir()
        (src_nan / "config.json").write_text('{"model_type": "llama", "rms_norm_eps": NaN, "torch_dtype": "float32"}\n')
        with expect_error(ValueError, "non-standard JSON constant"):
            hf_format.write([], self.SPEC, tmp_path / "nan_src_out", dtype=np.float32, hf_source_dir=src_nan)

        src_cfg = tmp_path / "src_cfg"
        src_cfg.mkdir()
        (src_cfg / "config.json").write_text(
            '{"model_type": "llama", "tie_word_embeddings": 1, "torch_dtype": "float32"}\n'
        )
        a = np.zeros((4, 2), dtype=np.float32)
        b = np.zeros((4, 2), dtype=np.float32)
        with expect_error(ValueError, "Out of range float values"):
            hf_format.write(
                [("a", a), ("b", b)],
                self.SPEC,
                tmp_path / "nan_cfg",
                dtype=np.float32,
                hf_source_dir=src_cfg,
                patch_hf_config=lambda cfg: cfg.__setitem__("rms_norm_eps", float("nan")),
            )
        out_bool = hf_format.write(
            [("a", a), ("b", b)],
            self.SPEC,
            tmp_path / "bool_cfg",
            dtype=np.float32,
            hf_source_dir=src_cfg,
            patch_hf_config=lambda cfg: cfg.__setitem__("tie_word_embeddings", True),
        )
        assert '"tie_word_embeddings": true' in (out_bool / "config.json").read_text(encoding="utf-8")

        # sync_rope_config handles configs with no rope_scaling attribute (rs is None): updates rope_theta, preserves scaling.
        v4_cfg = {"rope_theta": 10000.0, "rope_scaling": {"rope_type": "yarn"}}
        sync_rope_config(SimpleNamespace(rope_theta=500000.0), v4_cfg)
        assert v4_cfg == {"rope_theta": 500000.0, "rope_scaling": {"rope_type": "yarn"}}
        v5_cfg = {"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0}}
        sync_rope_config(SimpleNamespace(rope_theta=500000.0), v5_cfg)
        assert v5_cfg == {"rope_parameters": {"rope_type": "yarn", "rope_theta": 500000.0, "factor": 4.0}}

        # Passing a bare class (Llama) or .config-less model or bad-return hf_spec fails fast with TypeError.
        with expect_error(TypeError, r"pass \(Llama, config\)"):
            hf_format.export_from_checkpoint(tmp_path / "unused", Llama, tmp_path / "cls_out")

        class NoConfigModel:
            @classmethod
            def hf_spec(cls, config, parameter_names=None):
                return self.SPEC

        with expect_error(TypeError, "has no .config attribute"):
            hf_format.export(NoConfigModel(), tmp_path / "no_cfg")

        class BadReturnModel:
            config = object()

            @classmethod
            def hf_spec(cls, config, parameter_names=None):
                return "not-an-hf-spec"

        with expect_error(TypeError, "must return an HfSpec"):
            from ttml.formats.hf._spec import resolve_spec

            resolve_spec((BadReturnModel, object()), ("a",))

        # _natural_key handles Unicode superscript and non-ASCII decimal digits without crashing or splitting.
        from ttml.formats.hf._writer import _natural_key

        assert _natural_key("²") == ((1, "²"),)
        assert _natural_key("layer0²") == ((1, "layer"), (0, 0), (1, "²"))
        assert _natural_key("layer²") == ((1, "layer²"),)
        assert _natural_key("layer٢") == ((1, "layer٢"),)

    def test_f32_to_bf16_rounds_nearest_even_and_failed_nested_out_dir_cleans_parents(self, tmp_path, expect_error):
        # Half-ULP tie-to-even values: 0x3f808000 -> 0x3f80 (even), 0x3f818000 -> 0x3f82 (even), 0x3f808001 -> 0x3f81.
        bits = np.array([0x3F808000, 0x3F818000, 0x3F808001, 0x3F800000], dtype=np.uint32)
        f32 = bits.view(np.float32).reshape(2, 2)
        spec = HfSpec(rules=(WeightRule.one_to_one("a", "a.weight", (2, 2)),))
        out = tmp_path / "bf16"
        hf_format.write([("a", f32)], spec, out, dtype=ml_dtypes.bfloat16)
        reloaded = read_safetensors_dir(out)["a.weight"]
        assert reloaded.dtype == ml_dtypes.bfloat16
        np.testing.assert_array_equal(
            reloaded.view(np.uint16).reshape(-1),
            np.array([0x3F80, 0x3F82, 0x3F81, 0x3F80], dtype=np.uint16),
        )

        nested = tmp_path / "missing_a" / "missing_b" / "out"
        with expect_error(RuntimeError, "no values were given"):
            hf_format.write([], self.SPEC, nested, dtype=np.float32)
        assert not (tmp_path / "missing_a").exists()

    def test_export_fails_closed_when_model_lacks_hf_spec_or_bare_config_passed(self, tmp_path, expect_error):
        with expect_error(TypeError, "does not define hf_spec"):
            hf_format.export(object(), tmp_path / "out")
        with expect_error(TypeError, "spec must be an HfSpec"):
            hf_format.export(object(), tmp_path / "out", spec="not-a-spec")
        with expect_error(TypeError, "spec must be an HfSpec"):
            hf_format.export_from_checkpoint(tmp_path / "ckpt", coverage_config(), tmp_path / "out")
        with expect_error(TypeError, "does not define hf_spec"):
            hf_format.export_from_checkpoint(tmp_path / "ckpt", (object, coverage_config()), tmp_path / "out")
        assert not (tmp_path / "out").exists()

    @staticmethod
    def _inject_replace_failure(
        monkeypatch,
        out_dir: Path | None,
        *,
        fail_on: int = 2,
        install_exc: BaseException | None = None,
        restore_exc: BaseException | None = None,
    ):
        real_replace = os.replace
        resolved_out = out_dir.resolve() if out_dir is not None else None
        err = OSError("injected replace failure") if install_exc is None else install_exc
        installs = 0

        def wrapped(src, dst):
            nonlocal installs
            if resolved_out is None or (
                Path(dst).parent == resolved_out and Path(src).parent.name.startswith(".hf_export_")
            ):
                installs += 1
                if installs == fail_on:
                    raise err
            if restore_exc is not None and Path(src).parent.name == ".backup":
                raise restore_exc
            return real_replace(src, dst)

        monkeypatch.setattr("ttml.formats.hf._writer.os.replace", wrapped)
        return real_replace

    def test_failed_install_on_new_nested_out_dir_cleans_up_out_and_parents(self, tmp_path, monkeypatch, expect_error):
        a = np.arange(8, dtype=np.float32).reshape(4, 2)
        b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        nested = tmp_path / "fresh_a" / "fresh_b" / "out"
        self._inject_replace_failure(monkeypatch, None, install_exc=OSError("simulated install failure"))
        with expect_error(OSError, "simulated install failure"):
            hf_format.write([("a", a), ("b", b)], self.SPEC, nested, dtype=np.float32, max_shard_size=40)
        assert not (tmp_path / "fresh_a").exists()

    def test_validates_hf_source_dir_and_preserves_prior_export_on_error(self, tmp_path, expect_error):
        src = tmp_path / "src"
        src.mkdir()
        (src / "config.json").write_text("{}")
        earlier = src / "model.safetensors"
        earlier.write_bytes(b"keep me")

        with expect_error(FileNotFoundError, "hf_source_dir"):
            hf_format.write([], self.SPEC, tmp_path / "out", dtype=np.float32, hf_source_dir=tmp_path / "missing")
        with expect_error(ValueError, "different directories"):
            hf_format.write([], self.SPEC, src, dtype=np.float32, hf_source_dir=src)
        assert earlier.read_bytes() == b"keep me"

        # Mid-stream failure leaves an existing export untouched.
        out = tmp_path / "existing"
        out.mkdir()
        prev = out / "model.safetensors"
        prev.write_bytes(b"prior export")

        def failing_stream():
            yield "a", np.zeros((4, 2), np.float32)
            raise RuntimeError("boom")

        with expect_error(RuntimeError, "boom"):
            hf_format.write(failing_stream(), self.SPEC, out, dtype=np.float32)
        assert sorted(p.name for p in out.iterdir()) == ["model.safetensors"]
        assert prev.read_bytes() == b"prior export"

    def test_sharded_then_single_file_removes_stale_shards_and_index(self, tmp_path):
        a = np.arange(8, dtype=np.float32).reshape(4, 2)
        b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        out = tmp_path / "out"
        hf_format.write([("a", a), ("b", b)], self.SPEC, out, dtype=np.float32, max_shard_size=40)
        assert (out / "model.safetensors.index.json").is_file()
        assert len(list(out.glob("model-*-of-*.safetensors"))) == 2

        hf_format.write([("a", a), ("b", b)], self.SPEC, out, dtype=np.float32)
        assert sorted(p.name for p in out.iterdir()) == ["model.safetensors"]
        assert_same_tensors(read_safetensors_dir(out), {"a.weight": a, "b.weight": b})

    def test_failed_second_replacement_rolls_back_to_previous_export(self, tmp_path, monkeypatch, expect_error):
        old_a = np.arange(8, dtype=np.float32).reshape(4, 2)
        old_b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        new_a = old_a + 100.0
        new_b = old_b + 100.0

        # 1. Sharded -> sharded: failing on the second staged replacement restores every prior shard.
        out = tmp_path / "sharded"
        hf_format.write([("a", old_a), ("b", old_b)], self.SPEC, out, dtype=np.float32, max_shard_size=40)
        before_files = sorted(p.name for p in out.iterdir())
        real_replace = self._inject_replace_failure(monkeypatch, out)
        with expect_error(OSError, "injected replace failure"):
            hf_format.write([("a", new_a), ("b", new_b)], self.SPEC, out, dtype=np.float32, max_shard_size=40)
        assert sorted(p.name for p in out.iterdir()) == before_files
        assert_same_tensors(read_safetensors_dir(out), {"a.weight": old_a, "b.weight": old_b})

        # 2. Single-file -> sharded: failing on the second staged replacement removes new shards and keeps the prior file.
        monkeypatch.setattr("ttml.formats.hf._writer.os.replace", real_replace)
        single_out = tmp_path / "single"
        hf_format.write([("a", old_a), ("b", old_b)], self.SPEC, single_out, dtype=np.float32)
        self._inject_replace_failure(monkeypatch, single_out)
        with expect_error(OSError, "injected replace failure"):
            hf_format.write([("a", new_a), ("b", new_b)], self.SPEC, single_out, dtype=np.float32, max_shard_size=40)
        assert sorted(p.name for p in single_out.iterdir()) == ["model.safetensors"]
        assert_same_tensors(read_safetensors_dir(single_out), {"a.weight": old_a, "b.weight": old_b})

    def test_syncs_config_json_dtype_and_llama_fields_and_removes_stale_config_files(self, tmp_path):
        src1 = tmp_path / "src1"
        src1.mkdir()
        (src1 / "config.json").write_text(
            json.dumps(
                {
                    "torch_dtype": "bfloat16",
                    "dtype": "bfloat16",
                    "tie_word_embeddings": False,
                    "vocab_size": 256,
                    "hidden_size": MODEL_HIDDEN * 2,
                    "num_hidden_layers": 4,
                    "num_attention_heads": N_HEADS * 2,
                    "num_key_value_heads": N_KV_HEADS * 2,
                    "intermediate_size": INTERMEDIATE * 2,
                    "head_dim": MODEL_HEAD_DIM * 2,
                    "rope_parameters": {"rope_theta": 10000.0},
                }
            ),
            encoding="utf-8",
        )
        # Read-only 0444 source config.json (as in shared read-only HF caches) must still sync cleanly.
        (src1 / "config.json").chmod(0o444)
        (src1 / "chat_template.jinja").write_text("old template", encoding="utf-8")
        (src1 / "generation_config.json").write_text('{"eos_token_id": 1}', encoding="utf-8")

        a = np.zeros((4, 2), np.float32)
        b = np.zeros((4, 2), np.float32)
        out = tmp_path / "out"
        cfg = coverage_config(weight_tying=WeightTyingType.Enabled)
        spec = Llama.hf_spec(cfg)
        assert callable(spec.patch_hf_config)
        assert not hasattr(dcp, "formats")

        def patch_with_nested_mutation(hf_cfg):
            patch_hf_config(cfg, hf_cfg)
            hf_cfg["rope_parameters"]["rope_theta"] = 500000.0

        hf_format.write(
            [("a", a), ("b", b)],
            self.SPEC,
            out,
            dtype=np.float32,
            hf_source_dir=src1,
            patch_hf_config=patch_with_nested_mutation,
        )
        synced = json.loads((out / "config.json").read_text(encoding="utf-8"))
        assert synced["torch_dtype"] == "float32"
        assert synced["dtype"] == "float32"
        assert synced["tie_word_embeddings"] is True
        assert synced["vocab_size"] == cfg.vocab_size
        assert synced["hidden_size"] == cfg.hidden_size
        assert synced["num_hidden_layers"] == cfg.num_hidden_layers
        assert synced["num_attention_heads"] == cfg.num_attention_heads
        assert synced["num_key_value_heads"] == cfg.num_key_value_heads
        assert synced["intermediate_size"] == cfg.intermediate_size
        assert synced["head_dim"] == MODEL_HEAD_DIM
        assert synced["rope_parameters"]["rope_theta"] == 500000.0
        assert (out / "chat_template.jinja").is_file()
        assert (out / "generation_config.json").is_file()

        # Untying flips tie_word_embeddings from True -> False, and re-exporting without optional files drops them.
        src2 = tmp_path / "src2"
        src2.mkdir()
        (src2 / "config.json").write_text(
            json.dumps({"torch_dtype": "float32", "tie_word_embeddings": True}), encoding="utf-8"
        )
        untied_cfg = coverage_config(weight_tying=WeightTyingType.Disabled)
        hf_format.write(
            [("a", a), ("b", b)],
            self.SPEC,
            out,
            dtype=np.float32,
            hf_source_dir=src2,
            patch_hf_config=lambda c: patch_hf_config(untied_cfg, c),
        )
        assert json.loads((out / "config.json").read_text(encoding="utf-8"))["tie_word_embeddings"] is False
        assert not (out / "chat_template.jinja").exists()
        assert not (out / "generation_config.json").exists()

    def test_llama_patch_hf_config_syncs_rope_and_rms_norm_eps(self):
        # v5 rope_parameters style: syncs rope_theta, llama3 scaling, and rms_norm_eps.
        scaled = LlamaRopeScalingConfig(
            scaling_factor=8.0, high_freq_factor=4.0, low_freq_factor=1.0, original_context_length=8192
        )
        cfg_v5 = coverage_config(rope_theta=500000.0, rms_norm_eps=1e-5, rope_scaling=scaled)
        hf_v5 = {
            "model_type": "llama",
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        }
        patch_hf_config(cfg_v5, hf_v5)
        assert hf_v5["rms_norm_eps"] == 1e-5
        assert hf_v5["rope_parameters"] == {
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
        }

        # Switching back to default RoPE resets rope_parameters to default.
        cfg_default = coverage_config(rope_theta=10000.0, rms_norm_eps=1e-6)
        patch_hf_config(cfg_default, hf_v5)
        assert hf_v5["rms_norm_eps"] == 1e-6
        assert hf_v5["rope_parameters"] == {"rope_type": "default", "rope_theta": 10000.0}

        # v4 rope_theta / rope_scaling style: syncs both and clears stale llama3 scaling.
        hf_v4 = {"model_type": "llama", "rope_theta": 10000.0, "rms_norm_eps": 1e-6}
        patch_hf_config(cfg_v5, hf_v4)
        assert hf_v4["rope_theta"] == 500000.0
        assert hf_v4["rms_norm_eps"] == 1e-5
        assert hf_v4["rope_scaling"] == {
            "rope_type": "llama3",
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
        }
        patch_hf_config(cfg_default, hf_v4)
        assert hf_v4["rope_theta"] == 10000.0
        assert hf_v4["rope_scaling"] is None

        # Dual-key config (both rope_parameters and rope_scaling): both stay in sync and stale rope_scaling is cleared.
        hf_both = {
            "model_type": "llama",
            "rope_theta": 10000.0,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 4.0,
                "high_freq_factor": 2.0,
                "low_freq_factor": 1.0,
                "original_max_position_embeddings": 4096,
            },
        }
        patch_hf_config(cfg_v5, hf_both)
        assert hf_both["rope_parameters"]["factor"] == 8.0
        assert hf_both["rope_scaling"] == {
            "rope_type": "llama3",
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
        }
        patch_hf_config(cfg_default, hf_both)
        assert hf_both["rope_parameters"] == {"rope_type": "default", "rope_theta": 10000.0}
        assert hf_both["rope_scaling"] is None

        # v5 config with explicit rope_scaling=None must NOT be populated with a v4 rope_scaling dict.
        hf_v5_null = {
            "model_type": "llama",
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "rope_scaling": None,
        }
        patch_hf_config(cfg_v5, hf_v5_null)
        assert hf_v5_null["rope_parameters"]["factor"] == 8.0
        assert hf_v5_null["rope_scaling"] is None

    def test_refuses_narrowing_cast_overflow_to_non_finite(self, tmp_path, expect_error, monkeypatch):
        spec = HfSpec(rules=(WeightRule.one_to_one("a", "a.weight", (2, 2)),))
        be_bf16 = np.array([[1e5, -7e4], [1.0, 2.0]], dtype=ml_dtypes.bfloat16).astype(
            np.dtype(ml_dtypes.bfloat16).newbyteorder(">")
        )
        cases = [
            np.array([[1e5, -7e4], [1.0, 2.0]], dtype=ml_dtypes.bfloat16),
            np.array([[1e5, np.nan], [1.0, 2.0]], dtype=np.float32),
            np.array([[1e5, -np.inf], [1.0, 2.0]], dtype=np.float32),
            np.array([[100000, 0], [1, 2]], dtype=np.int32),
            np.array([[100000, 0], [1, 2]], dtype=np.uint32),
            be_bf16,
        ]
        for idx, arr in enumerate(cases):
            out = tmp_path / f"f16_ovf_{idx}"
            with expect_error(ValueError, "a.weight.*overflows to non-finite"):
                hf_format.write([("a", arr)], spec, out, dtype=np.float16)
            assert not out.exists()

        # Non-real dtypes are refused rather than silently dropping imaginary parts or overflowing.
        for idx, bad in enumerate(
            [
                np.array([[1e5 + 2j, 0.0], [1.0, 2.0]], dtype=np.complex64),
                np.array([[1e5, 0.0], [1.0, 2.0]], dtype=object),
                np.array([[10**6, 0], [1, 2]], dtype="timedelta64[s]"),
            ]
        ):
            out = tmp_path / f"non_real_{idx}"
            with expect_error(ValueError, "cannot export"):
                hf_format.write([("a", bad)], spec, out, dtype=np.float16)
            assert not out.exists()

        # Safe widening (bf16 -> f32) skips range scanning; bf16 -> f16 blocked range handles NaN/Inf, -0.0, boundaries.
        from ttml.common import utils as common_utils
        from ttml.formats.hf import _writer as writer_mod

        bf16_vals = np.array([-0.0, np.nan, np.inf, -np.inf, 65280.0, -65280.0], dtype=ml_dtypes.bfloat16)
        real_range = writer_mod.finite_range
        monkeypatch.setattr(
            writer_mod,
            "finite_range",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("safe widening must not scan range")),
        )
        cast_f32 = writer_mod._cast_for_export("w", bf16_vals, np.dtype(np.float32))
        assert cast_f32.dtype == np.float32
        assert np.signbit(cast_f32[0]) and cast_f32[0] == 0.0
        assert np.isnan(cast_f32[1]) and np.isposinf(cast_f32[2]) and np.isneginf(cast_f32[3])
        assert cast_f32[4] == 65280.0 and cast_f32[5] == -65280.0

        monkeypatch.setattr(writer_mod, "finite_range", real_range)
        cast_f16 = writer_mod._cast_for_export("w", bf16_vals, np.dtype(np.float16))
        assert cast_f16.dtype == np.float16
        assert np.signbit(cast_f16[0]) and cast_f16[0] == 0.0
        assert np.isnan(cast_f16[1]) and np.isposinf(cast_f16[2]) and np.isneginf(cast_f16[3])
        assert cast_f16[4] == 65280.0 and cast_f16[5] == -65280.0

        # Non-contiguous 1-D, 2-D, and 3-D strided bf16 views exercise chunked contiguous range scanning (multi-block).
        monkeypatch.setattr(common_utils, "FINITE_RANGE_BLOCK", 4)
        strided_1d = np.array([np.nan, np.inf, -np.inf, 1.0, 2.0, -3.0, 4.0, 5.0, -6.0, 7.0], dtype=ml_dtypes.bfloat16)[
            ::-2
        ]
        assert strided_1d.size > 4 and not strided_1d.flags.c_contiguous and not strided_1d.flags.f_contiguous
        cast_1d = writer_mod._cast_for_export("w", strided_1d, np.dtype(np.float16))
        assert np.array_equal(cast_1d, strided_1d.astype(np.float16), equal_nan=True)

        strided_2d = np.broadcast_to(bf16_vals[:, None], (6, 3))[::1, ::-2]
        assert not strided_2d.flags.c_contiguous and not strided_2d.flags.f_contiguous
        cast_2d = writer_mod._cast_for_export("w", strided_2d, np.dtype(np.float16))
        assert np.array_equal(cast_2d, strided_2d.astype(np.float16), equal_nan=True)

        strided_3d = np.broadcast_to(bf16_vals[:, None, None], (6, 2, 3))[::1, :, ::-2]
        assert not strided_3d.flags.c_contiguous and not strided_3d.flags.f_contiguous
        cast_3d = writer_mod._cast_for_export("w", strided_3d, np.dtype(np.float16))
        assert np.array_equal(cast_3d, strided_3d.astype(np.float16), equal_nan=True)

        # Late-block overflow after an all-NaN/Inf leading block is still caught (for both bf16 and float32).
        late_ovf = np.array(
            [[np.nan, np.inf], [-np.inf, np.nan], [1.0, 2.0], [3.0, 65504.0]], dtype=ml_dtypes.bfloat16
        )[:, ::-1]
        with expect_error(ValueError, "w: converting bfloat16 tensor to float16 overflows"):
            writer_mod._cast_for_export("w", late_ovf, np.dtype(np.float16))
        late_f32 = np.array([[np.nan, np.inf], [-np.inf, np.nan], [1.0, 2.0], [3.0, 65520.0]], dtype=np.float32)
        with expect_error(ValueError, "w: converting float32 tensor to float16 overflows"):
            writer_mod._cast_for_export("w", late_f32, np.dtype(np.float16))
        all_nan_f32 = np.array([np.nan, np.inf, -np.inf, np.nan, np.nan], dtype=np.float32)
        cast_all_nan = writer_mod._cast_for_export("w", all_nan_f32, np.dtype(np.float16))
        assert np.array_equal(cast_all_nan, all_nan_f32.astype(np.float16), equal_nan=True)
        # bf16 rounds 65504 up to 65536, which overflows float16.
        with expect_error(ValueError, "w: converting bfloat16 tensor to float16 overflows"):
            writer_mod._cast_for_export(
                "w", np.array([np.nan, 65504.0], dtype=ml_dtypes.bfloat16), np.dtype(np.float16)
            )
        # float32 boundary: 65519 fits in float16, 65520 overflows to inf.
        assert np.isfinite(
            writer_mod._cast_for_export("w", np.array([65519.0], dtype=np.float32), np.dtype(np.float16))
        ).all()
        with expect_error(ValueError, "w: converting float32 tensor to float16 overflows"):
            writer_mod._cast_for_export("w", np.array([65520.0], dtype=np.float32), np.dtype(np.float16))

    def test_sync_config_json_validates_types_and_dotdot_out_dir_does_not_leak(self, tmp_path, expect_error):
        a = np.zeros((4, 2), np.float32)
        b = np.zeros((4, 2), np.float32)

        # Invalid config.json and a non-JSON-serializable patch both fail BEFORE reading parameters.
        def unread_params():
            raise AssertionError("parameters must not be read when config.json preparation fails")
            yield  # pragma: no cover

        bad_json_src = tmp_path / "bad_json_src"
        bad_json_src.mkdir()
        (bad_json_src / "config.json").write_text("[1, 2, 3]", encoding="utf-8")
        with expect_error(ValueError, "JSON object"):
            hf_format.write(
                unread_params(), self.SPEC, tmp_path / "o_bad_json", dtype=np.float32, hf_source_dir=bad_json_src
            )

        good_src = tmp_path / "good_src"
        good_src.mkdir()
        (good_src / "config.json").write_text(
            json.dumps({"model_type": "llama", "torch_dtype": "float32", "rope_scaling": {"type": "llama3"}}),
            encoding="utf-8",
        )
        with expect_error(TypeError, "not JSON serializable"):
            hf_format.write(
                unread_params(),
                self.SPEC,
                tmp_path / "o_bad_serial",
                dtype=np.float32,
                hf_source_dir=good_src,
                patch_hf_config=lambda cfg: cfg.__setitem__("bad", np.int64(1)),
            )

        # In-place patcher whose expression returns a mapping (e.g. dict.pop) does NOT clobber config.json.
        pop_out = hf_format.write(
            [("a", a), ("b", b)],
            self.SPEC,
            tmp_path / "o_pop_ret",
            dtype=np.float32,
            hf_source_dir=good_src,
            patch_hf_config=lambda cfg: cfg.pop("rope_scaling", None),
        )
        popped_cfg = json.loads((pop_out / "config.json").read_text(encoding="utf-8"))
        assert popped_cfg["model_type"] == "llama"
        assert "rope_scaling" not in popped_cfg

        # A ".." segment whose parent does not exist must not be created or leaked, and the returned path is readable.
        dotdot_out = tmp_path / "ghost_sub" / ".." / "dotdot_target"
        ret = hf_format.write([("a", a), ("b", b)], self.SPEC, dotdot_out, dtype=np.float32)
        assert not (tmp_path / "ghost_sub").exists()
        assert (ret / "model.safetensors").is_file()
        assert (tmp_path / "dotdot_target" / "model.safetensors").is_file()

        # Non-directory and dangling-symlink targets reached via a nonexistent ".." parent fail up front.
        existing_file = tmp_path / "existing_file"
        existing_file.write_bytes(b"file")
        consumed = False

        def unread():
            nonlocal consumed
            consumed = True
            yield "a", a

        with expect_error(NotADirectoryError, "not a directory"):
            hf_format.write(unread(), self.SPEC, tmp_path / "ghost" / ".." / "existing_file", dtype=np.float32)
        assert not consumed

        dangling_target = tmp_path / "missing_dangling_target"
        dangling_link = tmp_path / "dangling_dotdot"
        dangling_link.symlink_to(dangling_target)
        for bad_out in (
            tmp_path / "ghost" / ".." / "dangling_dotdot",
            dangling_link / "child",
            dangling_link / "sub" / "..",
            existing_file / "..",
        ):
            with expect_error(NotADirectoryError, "not a directory"):
                hf_format.write(unread(), self.SPEC, bad_out, dtype=np.float32)
        assert not consumed and not dangling_target.exists()

        # Transformers v5 "dtype"-only config updates "dtype" without inserting "torch_dtype"; dtype-less adds it.
        v5_src = tmp_path / "v5_src"
        v5_src.mkdir()
        (v5_src / "config.json").write_text(json.dumps({"dtype": "bfloat16"}), encoding="utf-8")
        with pytest.warns(UserWarning, match="no patch_hf_config was provided") as w_v5:
            v5_out = hf_format.write(
                [("a", a), ("b", b)], self.SPEC, tmp_path / "v5_out", dtype=np.float32, hf_source_dir=v5_src
            )
        assert Path(w_v5[0].filename).name == Path(__file__).name
        v5_cfg = json.loads((v5_out / "config.json").read_text(encoding="utf-8"))
        assert v5_cfg == {"dtype": "float32"}

        nodtype_src = tmp_path / "nodtype_src"
        nodtype_src.mkdir()
        (nodtype_src / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
        with pytest.warns(UserWarning, match="no patch_hf_config was provided"):
            nodtype_out = hf_format.write(
                [("a", a), ("b", b)],
                self.SPEC,
                tmp_path / "nodtype_out",
                dtype=ml_dtypes.bfloat16,
                hf_source_dir=nodtype_src,
            )
        assert json.loads((nodtype_out / "config.json").read_text(encoding="utf-8")) == {
            "model_type": "llama",
            "torch_dtype": "bfloat16",
        }

    def test_write_rejects_non_callable_patch_hf_config_before_reading_parameters(self, tmp_path, expect_error):
        consumed = False

        def unread():
            nonlocal consumed
            consumed = True
            yield "a", np.zeros((4, 2), np.float32)

        with expect_error(TypeError, "patch_hf_config must be callable or None"):
            hf_format.write(unread(), self.SPEC, tmp_path / "bad_patch", dtype=np.float32, patch_hf_config={})
        assert not consumed

    def test_preserves_backup_when_rollback_restore_fails(self, tmp_path, monkeypatch, expect_error):
        old_a = np.arange(8, dtype=np.float32).reshape(4, 2)
        old_b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        new_a = old_a + 10.0
        new_b = old_b + 10.0
        out = tmp_path / "out"
        resolved_out = out.resolve()
        hf_format.write([("a", old_a), ("b", old_b)], self.SPEC, out, dtype=np.float32, max_shard_size=40)
        before = {p.name: p.read_bytes() for p in out.iterdir()}

        real_replace = self._inject_replace_failure(
            monkeypatch, out, install_exc=OSError("install failed"), restore_exc=OSError("restore failed")
        )
        with expect_error(RuntimeError, r"prior files are preserved in .*\.backup") as exc_info:
            hf_format.write([("a", new_a), ("b", new_b)], self.SPEC, out, dtype=np.float32, max_shard_size=40)
        # Staging dir was kept beside out_dir (not inside it) with the backed-up files byte-identical to originals.
        kept = list(resolved_out.parent.glob(f".hf_export_{resolved_out.name}_*"))
        assert len(kept) == 1
        backup_dir = kept[0] / ".backup"
        assert backup_dir.is_dir()
        backed_up = {p.name: p.read_bytes() for p in backup_dir.iterdir()}
        assert len(backed_up) == 2
        for name, data in backed_up.items():
            assert data == before[name]
        assert str(backup_dir) in str(exc_info.value)

        # Ctrl-C during rollback warns with reprs + backup path and re-raises KeyboardInterrupt (not RuntimeError).
        out_kb = tmp_path / "out_kb"
        resolved_out_kb = out_kb.resolve()
        monkeypatch.setattr("ttml.formats.hf._writer.os.replace", real_replace)
        hf_format.write([("a", old_a), ("b", old_b)], self.SPEC, out_kb, dtype=np.float32, max_shard_size=40)
        self._inject_replace_failure(
            monkeypatch, out_kb, install_exc=KeyboardInterrupt(), restore_exc=KeyboardInterrupt()
        )
        with pytest.warns(RuntimeWarning, match=r"KeyboardInterrupt\(\).*KeyboardInterrupt\(\).*\.backup"):
            with expect_error(KeyboardInterrupt, r"^$"):
                hf_format.write([("a", new_a), ("b", new_b)], self.SPEC, out_kb, dtype=np.float32, max_shard_size=40)
        kept_kb = list(resolved_out_kb.parent.glob(f".hf_export_{resolved_out_kb.name}_*"))
        assert len(kept_kb) == 1 and (kept_kb[0] / ".backup").is_dir()

    def test_nfs_post_commit_cleanup_error_warns_instead_of_failing(self, tmp_path, monkeypatch):
        a = np.arange(8, dtype=np.float32).reshape(4, 2)
        b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        out = tmp_path / "out"

        def fail_rmtree(path, *args, **kwargs):
            raise OSError(39, "Directory not empty", str(path))

        monkeypatch.setattr("ttml.formats.hf._writer.shutil.rmtree", fail_rmtree)
        with pytest.warns(RuntimeWarning, match="could not remove staging directory"):
            hf_format.write([("a", a), ("b", b)], self.SPEC, out, dtype=np.float32)
        assert_same_tensors(read_safetensors_dir(out), {"a.weight": a, "b.weight": b})
        # Staging happened in a sibling directory, never inside out_dir itself.
        assert not list(out.glob(".hf_export_*"))

    def test_mountpoint_out_dir_falls_back_to_staging_inside_out_dir(self, tmp_path, monkeypatch):
        from ttml.formats.hf._writer import _choose_staging_parent

        out = tmp_path / "mnt_out"
        out.mkdir()
        resolved_out = out.resolve()
        real_stat = os.stat

        def fake_stat(p, *args, **kwargs):
            st = real_stat(p, *args, **kwargs)
            if Path(p) == resolved_out:
                return SimpleNamespace(st_dev=st.st_dev + 1, st_mode=st.st_mode)
            return st

        monkeypatch.setattr("ttml.formats.hf._writer.os.stat", fake_stat)
        assert _choose_staging_parent(resolved_out) == resolved_out
        monkeypatch.setattr("ttml.formats.hf._writer.os.stat", real_stat)
        assert _choose_staging_parent(resolved_out) == resolved_out.parent

    def test_multi_rank_guard_refuses_non_zero_and_allows_rank_zero(self, tmp_path, monkeypatch, expect_error):
        monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
        monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: 4)
        monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 1)
        with expect_error(RuntimeError, "rank 0 only"):
            hf_format.write([], self.SPEC, tmp_path / "o0", dtype=np.float32)
        with expect_error(RuntimeError, "rank 0 only"):
            hf_format.export(object(), tmp_path / "o1")
        with expect_error(RuntimeError, "rank 0 only"):
            hf_format.export_from_checkpoint(tmp_path / "ckpt", self.SPEC, tmp_path / "o2")

        monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 0)
        # Rank 0 passes the multi-rank guard and reaches normal argument validation.
        with expect_error(TypeError, "does not define hf_spec"):
            hf_format.export(object(), tmp_path / "o3")

    def test_order_rules_puts_layers_in_numeric_order_between_embed_and_head(self):
        llama_rules = (
            WeightRule.one_to_one("p_head", "lm_head.weight", (4, 2)),
            WeightRule.one_to_one("p_l10", "model.layers.10.mlp.down_proj.weight", (4, 2)),
            WeightRule.one_to_one("p_norm", "model.norm.weight", (2,)),
            WeightRule.one_to_one("p_l2", "model.layers.2.mlp.down_proj.weight", (4, 2)),
            WeightRule.one_to_one("p_emb", "model.embed_tokens.weight", (4, 2)),
        )
        assert [r.ttml.tensors[0].name for r in _order_rules(llama_rules)] == [
            "p_emb",
            "p_l2",
            "p_l10",
            "p_norm",
            "p_head",
        ]

        # GPT-2 naming (wte/wpe/h.N/ln_f/lm_head) and substring non-match ("newtest" contains "wte").
        gpt2_rules = (
            WeightRule.one_to_one("p_head", "lm_head.weight", (4, 2)),
            WeightRule.one_to_one("p_h10", "transformer.h.10.attn.c_attn.weight", (4, 2)),
            WeightRule.one_to_one("p_lnf", "transformer.ln_f.weight", (2,)),
            WeightRule.one_to_one("p_h2", "transformer.h.2.attn.c_attn.weight", (4, 2)),
            WeightRule.one_to_one("p_sub", "transformer.h.0.mlp.newtest.weight", (4, 2)),
            WeightRule.one_to_one("p_wpe", "transformer.wpe.weight", (4, 2)),
            WeightRule.one_to_one("p_wte", "transformer.wte.weight", (4, 2)),
        )
        assert [r.ttml.tensors[0].name for r in _order_rules(gpt2_rules)] == [
            "p_wpe",
            "p_wte",
            "p_sub",
            "p_h2",
            "p_h10",
            "p_lnf",
            "p_head",
        ]

    def test_patch_hf_config_precedence(self, tmp_path, monkeypatch):
        """Test ``patch_hf_config`` chaining and unpatched-config warnings across live ``export`` and offline
        ``export_from_checkpoint`` with ``hf_source_dir``."""
        src = tmp_path / "src"
        src.mkdir()
        (src / "config.json").write_text(
            json.dumps({"model_type": "llama", "torch_dtype": "float32", "tie_word_embeddings": False, "tag": []}),
            encoding="utf-8",
        )
        rule = WeightRule.one_to_one("a", "a.weight", (4, 2))
        label = dcp.Label.normalized([dcp.Placement.replicate()], [1], [(0,)], rank=4)
        live_info = dcp.TensorInfo(
            key="model/a",
            role="param",
            dtype="F32",
            layout="TILE",
            label=label,
            local_shape=(1, 1, 4, 2),
            transform=dcp.Identity(),
            tp_split=(1, 1, 1, 1),
            live_keys=("model/a",),
        )

        class StubModel:
            def __init__(self, cfg):
                self.config = cfg

            @classmethod
            def hf_spec(cls, cfg, names=None):
                def _patch(hf_cfg):
                    hf_cfg.setdefault("tag", []).append("model")
                    patch_hf_config(cfg, hf_cfg)

                return HfSpec(rules=(rule,), patch_hf_config=_patch)

        cfg = coverage_config(weight_tying=WeightTyingType.Enabled)
        model = StubModel(cfg)
        monkeypatch.setattr(dcp, "inspect_model", lambda m, roles=("param",): {"a": live_info})
        monkeypatch.setattr(
            dcp,
            "canonical_parameters",
            lambda m, names=None, roles=("param",), preserve_order=False: [
                ("a", np.zeros((1, 1, 4, 2), dtype=np.float32))
            ],
        )

        # Live export: Model.hf_spec's patch runs first, and explicit kwarg chains after it.
        out_live = hf_format.export(
            model,
            tmp_path / "live_chain",
            hf_source_dir=src,
            patch_hf_config=lambda c: c.setdefault("tag", []).append("kwarg"),
        )
        got_live = json.loads((out_live / "config.json").read_text(encoding="utf-8"))
        assert got_live["tie_word_embeddings"] is True
        assert got_live["tag"] == ["model", "kwarg"]

        # Live export with explicit HfSpec(patch_hf_config=None) warns rather than silently skipping.
        with pytest.warns(UserWarning, match="no patch_hf_config was provided") as w_live:
            hf_format.export(model, tmp_path / "live_warn", hf_source_dir=src, spec=HfSpec(rules=(rule,)))
        assert Path(w_live[0].filename).name == Path(__file__).name

        # Offline export_from_checkpoint with hf_source_dir and no patcher warns rather than silently skipping.
        ckpt = tmp_path / "ckpt"
        TestExportFromCheckpointValidation._write_fake_index(
            ckpt, {"model/a": TestExportFromCheckpointValidation._entry("model/a", (1, 1, 4, 2), dtype="F32")}
        )
        monkeypatch.setattr(
            dcp,
            "iter_canonical",
            lambda p, prefix="model/", role=None, names=None, preserve_order=False, index=None: [
                ("a", np.zeros((1, 1, 4, 2), dtype=np.float32))
            ],
        )
        with pytest.warns(UserWarning, match="no patch_hf_config was provided") as w_off:
            hf_format.export_from_checkpoint(ckpt, HfSpec(rules=(rule,)), tmp_path / "offline_warn", hf_source_dir=src)
        assert Path(w_off[0].filename).name == Path(__file__).name

        # Offline export_from_checkpoint with (ModelClass, config) + kwarg chains both patchers in order.
        out_off = hf_format.export_from_checkpoint(
            ckpt,
            (StubModel, cfg),
            tmp_path / "offline_chain",
            hf_source_dir=src,
            patch_hf_config=lambda c: c.setdefault("tag", []).append("kwarg"),
        )
        got_off = json.loads((out_off / "config.json").read_text(encoding="utf-8"))
        assert got_off["tie_word_embeddings"] is True
        assert got_off["tag"] == ["model", "kwarg"]

    def test_ctrl_c_after_replace_restores_all_files_and_preserves_interrupt_on_restore_failure(
        self, tmp_path, monkeypatch, expect_error
    ):
        """A KeyboardInterrupt right after any os.replace must roll back cleanly, and an OSError during rollback
        after KeyboardInterrupt must still re-raise KeyboardInterrupt (not RuntimeError)."""
        spec = HfSpec(
            rules=(
                WeightRule.one_to_one("a", "w1.weight", (4, 4)),
                WeightRule.one_to_one("b", "w2.weight", (4, 4)),
            )
        )
        src = tmp_path / "src"
        src.mkdir()
        (src / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")

        out = tmp_path / "out"
        orig_a = np.ones((4, 4), np.float32)
        orig_b = np.full((4, 4), 2.0, np.float32)
        hf_format.write(
            [("a", orig_a), ("b", orig_b)],
            spec,
            out,
            dtype=np.float32,
            hf_source_dir=src,
            max_shard_size=80,
            patch_hf_config=lambda _c: None,
        )
        snapshot = {p.name: p.read_bytes() for p in sorted(out.iterdir())}
        assert "model.safetensors.index.json" in snapshot

        new_a = np.full((4, 4), 9.0, np.float32)
        new_b = np.full((4, 4), 8.0, np.float32)
        real_replace = os.replace

        # Count how many os.replace calls a single-file export over the sharded export makes.
        probe_out = tmp_path / "probe_out"
        probe_out.mkdir()
        for name, data in snapshot.items():
            (probe_out / name).write_bytes(data)
        total_replaces = 0

        def counting_replace(src_p, dst_p):
            nonlocal total_replaces
            total_replaces += 1
            return real_replace(src_p, dst_p)

        monkeypatch.setattr(os, "replace", counting_replace)
        hf_format.write(
            [("a", new_a), ("b", new_b)],
            spec,
            probe_out,
            dtype=np.float32,
            hf_source_dir=src,
            patch_hf_config=lambda _c: None,
        )
        assert total_replaces >= 5

        # Interrupt immediately AFTER each os.replace returns (before the next Python statement): rollback must
        # restore every single file byte-for-byte with no leftovers.
        for fail_at in range(1, total_replaces + 1):
            seen = 0
            raised = False

            def interrupt_after(src_p, dst_p, *, _target=fail_at):
                nonlocal seen, raised
                res = real_replace(src_p, dst_p)
                if not raised:
                    seen += 1
                    if seen == _target:
                        raised = True
                        raise KeyboardInterrupt("ctrl-c right after rename")
                return res

            monkeypatch.setattr(os, "replace", interrupt_after)
            with expect_error(KeyboardInterrupt, "ctrl-c right after rename"):
                hf_format.write(
                    [("a", new_a), ("b", new_b)],
                    spec,
                    out,
                    dtype=np.float32,
                    hf_source_dir=src,
                    patch_hf_config=lambda _c: None,
                )
            monkeypatch.setattr(os, "replace", real_replace)
            after = {p.name: p.read_bytes() for p in sorted(out.iterdir())}
            assert after == snapshot, f"broken out_dir after interrupt at replace #{fail_at}"

        # KeyboardInterrupt during install + OSError during restore must re-raise KeyboardInterrupt (not RuntimeError),
        # warn, and keep the .backup staging directory intact regardless of iterdir() order.
        backed_up_once = False
        interrupted = False

        def interrupt_then_restore_oserror(src_p, dst_p):
            nonlocal backed_up_once, interrupted
            if interrupted and ".backup" in str(src_p):
                raise OSError("restore failed")
            if backed_up_once and not interrupted:
                interrupted = True
                raise KeyboardInterrupt("ctrl-c during install")
            res = real_replace(src_p, dst_p)
            if ".backup" in str(dst_p):
                backed_up_once = True
            return res

        monkeypatch.setattr(os, "replace", interrupt_then_restore_oserror)
        with pytest.warns(RuntimeWarning, match="prior files are preserved"):
            with expect_error(KeyboardInterrupt, "ctrl-c during install"):
                hf_format.write(
                    [("a", new_a), ("b", new_b)],
                    spec,
                    out,
                    dtype=np.float32,
                    hf_source_dir=src,
                    patch_hf_config=lambda _c: None,
                )
        monkeypatch.setattr(os, "replace", real_replace)
        kept = list(tmp_path.glob(f".hf_export_{out.name}_*"))
        assert len(kept) == 1 and any((kept[0] / ".backup").iterdir())

    def test_write_rejects_mapping_and_patch_hf_config_round_trips_through_from_hf(self, tmp_path, expect_error):
        from ttml.models.llama import LlamaConfig, LlamaRopeScalingConfig, patch_hf_config

        spec = HfSpec(rules=(WeightRule.one_to_one("a", "w.weight", (4, 2)),))
        with expect_error(TypeError, "not a Mapping"):
            hf_format.write({"a": np.zeros((4, 2), np.float32)}, spec, tmp_path / "out", dtype=np.float32)  # type: ignore[arg-type]

        # Stale config.json patched by patch_hf_config must round-trip cleanly back through LlamaConfig.from_hf.
        for label, rope_scaling, expect_factor in (
            (
                "llama3",
                LlamaRopeScalingConfig(
                    scaling_factor=8.0, high_freq_factor=4.0, low_freq_factor=1.0, original_context_length=8192
                ),
                8.0,
            ),
            ("unscaled", LlamaRopeScalingConfig(), 0.0),
        ):
            cfg = LlamaConfig(
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=128,
                max_position_embeddings=64,
                rope_theta=500000.0,
                rms_norm_eps=1e-5,
                rope_scaling=rope_scaling,
                weight_tying=WeightTyingType.Enabled,
            )
            stale = {
                "model_type": "llama",
                "hidden_size": 512,
                "intermediate_size": 1024,
                "num_hidden_layers": 8,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "vocab_size": 512,
                "rope_theta": 10000.0,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": False,
                "rope_scaling": {
                    "rope_type": "llama3",
                    "factor": 32.0,
                    "high_freq_factor": 4.0,
                    "low_freq_factor": 1.0,
                    "original_max_position_embeddings": 8192,
                },
            }
            patch_hf_config(cfg, stale)
            cfg_dir = tmp_path / f"rt_{label}"
            cfg_dir.mkdir()
            (cfg_dir / "config.json").write_text(json.dumps(stale), encoding="utf-8")
            reloaded = LlamaConfig.from_hf(cfg_dir, max_position_embeddings=64)
            assert reloaded.hidden_size == 128
            assert reloaded.intermediate_size == 256
            assert reloaded.num_hidden_layers == 2
            assert reloaded.num_attention_heads == 4
            assert reloaded.num_key_value_heads == 2
            assert reloaded.vocab_size == 128
            assert reloaded.rope_theta == 500000.0
            assert reloaded.rms_norm_eps == 1e-5
            assert reloaded.weight_tying == WeightTyingType.Enabled
            assert reloaded.rope_scaling.scaling_factor == expect_factor


class TestExportFromCheckpointValidation:
    """Device-free: ``hf.export_from_checkpoint`` validates keys, shapes, and dtypes before touching out_dir."""

    @staticmethod
    def _write_fake_index(ckpt_dir, entries: dict) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        index = dcp.Index(checkpoint_id="test", world={"group_size": 1}, files=[], entries=entries, scalars={})
        (ckpt_dir / "index.json").write_text(json.dumps(index.to_json()))

    @staticmethod
    def _entry(
        key: str,
        shape: tuple[int, ...],
        dtype: str = "BF16",
        role: str = "param",
        live_keys: tuple[str, ...] | None = None,
    ):
        label = dcp.Label.normalized([dcp.Placement.replicate()], [1], [(0,)], rank=len(shape))
        return dcp.Entry(
            key=key,
            role=role,
            dtype=dtype,
            layout="TILE",
            global_shape=shape,
            canonical_shape=shape,
            transform=dcp.Identity(),
            label=label,
            tp_split=(1,) * len(shape),
            chunks=[],
            live_keys=(key,) if live_keys is None else live_keys,
        )

    def test_refuses_unmapped_missing_shape_mismatch_and_unsupported_dtype(self, tmp_path, expect_error):
        spec = HfSpec(rules=(WeightRule.one_to_one("a", "a.weight", (4, 2)),))

        ckpt_unmapped = tmp_path / "unmapped"
        self._write_fake_index(
            ckpt_unmapped,
            {"model/a": self._entry("model/a", (1, 1, 4, 2)), "model/b": self._entry("model/b", (1, 1, 4, 2))},
        )
        with expect_error(NotImplementedError, "would drop them:\n  b"):
            hf_format.export_from_checkpoint(ckpt_unmapped, spec, tmp_path / "o1")
        assert not (tmp_path / "o1").exists()

        ckpt_missing = tmp_path / "missing"
        self._write_fake_index(ckpt_missing, {})
        with expect_error(RuntimeError, "has no parameters"):
            hf_format.export_from_checkpoint(ckpt_missing, spec, tmp_path / "o2")
        assert not (tmp_path / "o2").exists()

        ckpt_shape = tmp_path / "shape"
        self._write_fake_index(ckpt_shape, {"model/a": self._entry("model/a", (1, 1, 4, 3))})
        with expect_error(RuntimeError, "canonical shape"):
            hf_format.export_from_checkpoint(ckpt_shape, spec, tmp_path / "o3")
        assert not (tmp_path / "o3").exists()

        ckpt_dtype = tmp_path / "dtype"
        self._write_fake_index(ckpt_dtype, {"model/a": self._entry("model/a", (1, 1, 4, 2), dtype="I32")})
        with expect_error(ValueError, "saved as I32"):
            hf_format.export_from_checkpoint(ckpt_dtype, spec, tmp_path / "o4")
        assert not (tmp_path / "o4").exists()

    def test_callable_and_model_config_pair_receive_only_model_param_names(self, tmp_path, expect_error):
        ckpt = tmp_path / "mixed_roles"
        self._write_fake_index(
            ckpt,
            {
                "model/a": self._entry("model/a", (1, 1, 4, 2), dtype="I32", role="param"),
                "model/buf": self._entry("model/buf", (1, 1, 4, 2), role="buffer"),
                "optimizer/m/a": self._entry("optimizer/m/a", (1, 1, 4, 2), role="optimizer_state"),
            },
        )
        seen: list[str] = []

        def build_spec(names):
            seen.extend(sorted(names))
            return HfSpec(rules=(WeightRule.one_to_one("a", "a.weight", (4, 2)),))

        with expect_error(ValueError, "saved as I32"):
            hf_format.export_from_checkpoint(ckpt, build_spec, tmp_path / "out")
        assert seen == ["a"]

        seen.clear()

        class ModelWithSpec:
            @classmethod
            def hf_spec(cls, cfg, names=None):
                seen.extend(sorted(names))
                return HfSpec(rules=(WeightRule.one_to_one("a", "a.weight", (4, 2)),))

        with expect_error(ValueError, "saved as I32"):
            hf_format.export_from_checkpoint(ckpt, (ModelWithSpec, object()), tmp_path / "out")
        assert seen == ["a"]

        with expect_error(TypeError, "spec is required when no live model is provided"):
            hf_format.export_from_checkpoint(ckpt, None, tmp_path / "out")
        with expect_error(TypeError, "spec must be an HfSpec"):
            hf_format.export_from_checkpoint(ckpt, "not-a-spec", tmp_path / "out")
        with expect_error(TypeError, "must return an HfSpec"):
            hf_format.export_from_checkpoint(ckpt, lambda names: ["a"], tmp_path / "out")

    def test_tied_alias_and_duplicate_tied_keys_in_export_from_checkpoint(self, tmp_path, monkeypatch, expect_error):
        tied_entry = self._entry(
            "model/Llama/tok_emb/weight",
            (1, 1, 4, 2),
            dtype="F32",
            live_keys=("model/Llama/tok_emb/weight", "model/Llama/fc/weight"),
        )
        ckpt = tmp_path / "tied_ckpt"
        self._write_fake_index(ckpt, {"model/Llama/tok_emb/weight": tied_entry})

        # Duplicate tied keys in rules are rejected.
        dup_spec = HfSpec(
            rules=(
                WeightRule.one_to_one("Llama/tok_emb/weight", "model.embed_tokens.weight", (4, 2)),
                WeightRule.one_to_one("Llama/fc/weight", "lm_head.weight", (4, 2)),
            )
        )
        with expect_error(ValueError, "map the same tied parameter"):
            hf_format.export_from_checkpoint(ckpt, dup_spec, tmp_path / "dup_out")

        # Pre-built HfSpec using the alias name ("Llama/fc/weight") succeeds and passes ordered names.
        expected_arr = np.arange(8, dtype=np.float32).reshape(1, 1, 4, 2)
        seen_calls: list[tuple[str | None, list[str], bool]] = []

        def fake_iter_canonical(path, prefix="model/", role=None, names=None, preserve_order=False, index=None):
            seen_calls.append((role, list(names), preserve_order))
            yield "Llama/fc/weight", expected_arr

        monkeypatch.setattr(dcp, "iter_canonical", fake_iter_canonical)
        alias_spec = HfSpec(rules=(WeightRule.one_to_one("Llama/fc/weight", "model.embed_tokens.weight", (4, 2)),))
        out = hf_format.export_from_checkpoint(ckpt, alias_spec, tmp_path / "ok_out")
        assert seen_calls == [("param", ["Llama/fc/weight"], True)]
        assert_same_tensors(read_safetensors_dir(out), {"model.embed_tokens.weight": expected_arr.reshape(4, 2)})

    def test_hf_spec_patch_precedence_and_ordered_streaming(self, tmp_path, monkeypatch):
        ckpt = tmp_path / "ordered_ckpt"
        self._write_fake_index(
            ckpt,
            {
                "model/Llama/blocks/10/w": self._entry("model/Llama/blocks/10/w", (1, 1, 4, 2), dtype="F32"),
                "model/Llama/blocks/2/w": self._entry("model/Llama/blocks/2/w", (1, 1, 4, 2), dtype="F32"),
                "model/Llama/tok_emb/weight": self._entry("model/Llama/tok_emb/weight", (1, 1, 4, 2), dtype="F32"),
            },
        )
        src = tmp_path / "src"
        src.mkdir()
        (src / "config.json").write_text(json.dumps({"torch_dtype": "float32", "custom": "orig"}), encoding="utf-8")

        class ModelWithNoPatchSpec:
            @classmethod
            def hf_spec(cls, cfg, names=None):
                return HfSpec(
                    rules=(
                        WeightRule.one_to_one("Llama/blocks/10/w", "model.layers.10.weight", (4, 2)),
                        WeightRule.one_to_one("Llama/blocks/2/w", "model.layers.2.weight", (4, 2)),
                        WeightRule.one_to_one("Llama/tok_emb/weight", "model.embed_tokens.weight", (4, 2)),
                    ),
                    patch_hf_config=None,
                )

        yielded_order: list[str] = []

        def fake_iter_canonical(path, prefix="model/", role=None, names=None, preserve_order=False, index=None):
            assert preserve_order is True
            for name in names:
                yielded_order.append(name)
                yield name, np.zeros((1, 1, 4, 2), dtype=np.float32)

        monkeypatch.setattr(dcp, "iter_canonical", fake_iter_canonical)
        with pytest.warns(UserWarning, match="no patch_hf_config was provided"):
            out = hf_format.export_from_checkpoint(
                ckpt, (ModelWithNoPatchSpec, object()), tmp_path / "out_none", hf_source_dir=src
            )
        assert json.loads((out / "config.json").read_text(encoding="utf-8"))["custom"] == "orig"
        # Streaming order matches _order_rules: embed_tokens, layers.2, layers.10.
        assert yielded_order == ["Llama/tok_emb/weight", "Llama/blocks/2/w", "Llama/blocks/10/w"]

        # Explicit patch_hf_config kwarg runs when HfSpec.patch_hf_config is None.
        out_kw = hf_format.export_from_checkpoint(
            ckpt,
            (ModelWithNoPatchSpec, object()),
            tmp_path / "out_kw",
            hf_source_dir=src,
            patch_hf_config=lambda c: c.update(custom="from_kwarg"),
        )
        assert json.loads((out_kw / "config.json").read_text(encoding="utf-8"))["custom"] == "from_kwarg"


def loaded_model(directory, dtype=ml_dtypes.bfloat16, stored=None, **config_overrides):
    """A model, its parameters stored as *stored* (the model's default if None), loaded from a synthetic checkpoint of
    *dtype* written to *directory*; and that checkpoint's tensors."""
    directory.mkdir()
    vocab = config_overrides.get("vocab_size", VOCAB)
    tied = config_overrides.get("weight_tying") == WeightTyingType.Enabled
    hf = write_hf_checkpoint(directory, hf_tensors(vocab=vocab, dtype=dtype, tied=tied))
    model = Llama(coverage_config(**config_overrides))
    if stored is not None:
        store_as(model, stored)
    load_from_safetensors(model, directory)
    return model, hf


# A few tensors of the synthetic checkpoint each: it is about 450 kB of bf16.
SHARD_BYTES = 100_000


@pytest.mark.requires_device
class TestExportHfModel:
    """Single-device export tests (placed before ``tp_mesh`` classes so they run on a single device)."""

    @pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
    def test_reproduces_a_save_pretrained_checkpoint(self, tmp_path, tied):
        """bf16 in, bf16 out: the export of a loaded model is its checkpoint bit for bit, a tied embedding written once
        as HF writes it, with the config and tokenizer files copied alongside."""
        source = tmp_path / "source"
        hf_llama(source, tied)
        (source / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
        (source / "training_args.bin").write_bytes(b"not an HF config file")
        model = Llama(LlamaConfig.from_hf(source, max_position_embeddings=SEQ_LEN))
        load_from_safetensors(model, source)

        export = hf_format.export(model, tmp_path / "export", hf_source_dir=source)

        exported = read_safetensors_dir(export)
        assert_same_tensors(exported, read_safetensors_dir(source))
        assert ("lm_head.weight" in exported) != tied
        assert (export / "config.json").read_bytes() == (source / "config.json").read_bytes()
        assert (export / "tokenizer.json").read_bytes() == (source / "tokenizer.json").read_bytes()
        assert not (export / "training_args.bin").exists()

    def test_sharded_export_reloads_with_transformers_from_pretrained(self, tmp_path):
        """A sharded export with config files reloads via HuggingFace's AutoModelForCausalLM.from_pretrained."""
        transformers = pytest.importorskip("transformers")
        torch = pytest.importorskip("torch")
        source = tmp_path / "source"
        ids, _ = hf_llama(source, tied=False)
        model = Llama(LlamaConfig.from_hf(source, max_position_embeddings=SEQ_LEN))
        load_from_safetensors(model, source)

        export = hf_format.export(model, tmp_path / "export", hf_source_dir=source, max_shard_size=SHARD_BYTES)
        assert (export / "model.safetensors.index.json").is_file()

        reference = transformers.AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32)
        reloaded = transformers.AutoModelForCausalLM.from_pretrained(export, dtype=torch.float32)
        reference.eval()
        reloaded.eval()
        with torch.no_grad():
            ref_logits = reference(torch.from_numpy(ids)).logits[0].numpy()
            got_logits = reloaded(torch.from_numpy(ids)).logits[0].numpy()
        assert np.array_equal(got_logits, ref_logits)

        # Exporting a BF16 source as FP32 rewrites config.json so from_pretrained(dtype="auto") loads float32.
        export_f32 = hf_format.export(model, tmp_path / "export_f32", hf_source_dir=source, dtype=np.float32)
        reloaded_auto = transformers.AutoModelForCausalLM.from_pretrained(export_f32, dtype="auto")
        assert next(reloaded_auto.parameters()).dtype == torch.float32

    def test_drops_the_vocab_padding(self, tmp_path):
        model, hf = loaded_model(tmp_path / "source", vocab_size=VOCAB - 8)
        assert model.padded_vocab_size > VOCAB - 8, "premise: the model rounds the vocab up"
        assert_same_tensors(read_safetensors_dir(hf_format.export(model, tmp_path / "export")), hf)

    def test_writes_an_fp32_model_as_fp32(self, tmp_path):
        model, hf = loaded_model(tmp_path / "source", dtype=np.float32, stored=ttnn.DataType.FLOAT32)
        assert_same_tensors(read_safetensors_dir(hf_format.export(model, tmp_path / "export")), hf)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16], ids=["f32", "f16"])
    def test_writes_the_dtype_it_is_asked_for(self, tmp_path, dtype):
        model, hf = loaded_model(tmp_path / "source")
        exported = read_safetensors_dir(hf_format.export(model, tmp_path / "export", dtype=dtype))
        assert_same_tensors(exported, {name: value.astype(dtype) for name, value in hf.items()})

    def test_writes_shards_that_load_back(self, tmp_path):
        """Shards, an index naming every tensor's, and nothing left of an earlier export into the directory, which
        the loader would read too. Loading them gives back the model's values."""
        model, hf = loaded_model(tmp_path / "source")
        export = tmp_path / "export"
        hf_format.export(model, export)
        assert (export / "model.safetensors").is_file(), "premise: the first export is one file"

        hf_format.export(model, export, max_shard_size=SHARD_BYTES)

        shards = sorted(path.name for path in export.glob("*.safetensors"))
        assert len(shards) > 1 and "model.safetensors" not in shards, shards
        index = json.loads((export / "model.safetensors.index.json").read_text())
        assert sorted(index["weight_map"]) == sorted(hf)
        assert sorted(set(index["weight_map"].values())) == shards
        assert index["metadata"]["total_parameters"] == sum(v.size for v in hf.values())
        assert_same_tensors(read_safetensors_dir(export), hf)

        reloaded = Llama(coverage_config())
        load_from_safetensors(reloaded, export)
        for name, param in model.parameters().items():
            assert np.array_equal(
                reloaded.parameters()[name].to_numpy(ttnn.DataType.FLOAT32),
                param.to_numpy(ttnn.DataType.FLOAT32),
            ), name

    def test_rejects_a_model_with_parameters_it_cannot_write(self, tmp_path, expect_error):
        """Attention biases have no HF tensor in the export, so it refuses rather than drop them, before touching the
        directory: an earlier export there survives."""
        model, _ = loaded_model(tmp_path / "source", attention_bias=True)
        biases = sorted(name for name in model.parameters() if name.endswith("/bias"))
        assert biases, "premise: the model has attention biases"
        export = tmp_path / "export"
        export.mkdir()
        earlier = export / "model.safetensors"
        earlier.write_bytes(b"an earlier export")

        with expect_error(NotImplementedError, biases[0]):
            hf_format.export(model, export)

        assert sorted(path.name for path in export.iterdir()) == ["model.safetensors"]
        assert earlier.read_bytes() == b"an earlier export"

    @pytest.mark.parametrize("dtype", [None, ml_dtypes.bfloat16], ids=["default_dtype", "explicit_dtype"])
    def test_rejects_spec_with_parameters_missing_from_model(self, tmp_path, expect_error, dtype):
        model, _ = loaded_model(tmp_path / "source", weight_tying=WeightTyingType.Enabled)
        untied_spec = Llama.hf_spec(coverage_config(weight_tying=WeightTyingType.Disabled))
        with expect_error(ValueError, "map the same tied parameter"):
            hf_format.export(model, tmp_path / "export_dup", dtype=dtype, spec=untied_spec)
        assert not (tmp_path / "export_dup").exists()

        extra_layer_spec = Llama.hf_spec(
            coverage_config(weight_tying=WeightTyingType.Enabled, num_hidden_layers=N_LAYERS + 1)
        )
        with expect_error(RuntimeError, "has no parameters"):
            hf_format.export(model, tmp_path / "export_missing", dtype=dtype, spec=extra_layer_spec)
        assert not (tmp_path / "export_missing").exists()

    @pytest.mark.parametrize("tying", TYINGS, ids=lambda v: v.name)
    def test_a_dcp_checkpoint_exports_offline_as_the_live_model_does(self, tmp_path, tying):
        """The checkpoint is read on the host: identical shard files and weight_map as exporting the live model."""
        model, hf = loaded_model(tmp_path / "source", weight_tying=tying)
        live, offline = assert_live_and_offline_export(
            model, hf, tmp_path, export_dir="live", max_shard_size=SHARD_BYTES
        )
        assert sorted(p.name for p in offline.iterdir()) == sorted(p.name for p in live.iterdir())
        assert (offline / "model.safetensors.index.json").read_text(encoding="utf-8") == (
            live / "model.safetensors.index.json"
        ).read_text(encoding="utf-8")


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
class TestLoadIntoTensorParallelModel:
    @pytest.mark.parametrize(
        "placement,tying",
        [
            (EmbeddingPlacement.Replicated, WeightTyingType.Disabled),
            (EmbeddingPlacement.VocabParallel, WeightTyingType.Disabled),
            (EmbeddingPlacement.VocabParallel, WeightTyingType.Enabled),
            (EmbeddingPlacement.FeatureParallel, WeightTyingType.Disabled),
        ],
        ids=lambda v: v.name,
    )
    def test_tensor_parallel_layout(self, tmp_path, placement, tying):
        hf = write_hf_checkpoint(tmp_path, hf_tensors(tied=tying == WeightTyingType.Enabled))
        model = Llama(e2e_config(TPStrategy.TENSOR, placement, tying))
        load_from_safetensors(model, tmp_path)
        assert_every_parameter_loaded(model, hf, ttml.mesh().axis_size("tp"), placement)

    def test_pads_the_vocab_the_model_rounds_up_to_a_tile(self, tmp_path):
        """The one end-to-end vocab that is not tile-aligned: 120 rounds up to 128, and the pad rows shard too."""
        vocab = VOCAB - 8
        hf = write_hf_checkpoint(tmp_path, hf_tensors(vocab=vocab))
        model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.VocabParallel, vocab_size=vocab))
        assert model.padded_vocab_size > vocab, "premise: the model rounds the vocab up"
        load_from_safetensors(model, tmp_path)
        assert_every_parameter_loaded(model, hf, ttml.mesh().axis_size("tp"), EmbeddingPlacement.VocabParallel)

    def test_keeps_an_fp32_models_values(self, tmp_path):
        """The fused blocks are interleaved and sharded in the parameter's dtype, not rounded to bf16 on the way."""
        hf = write_hf_checkpoint(tmp_path, hf_tensors())
        model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.VocabParallel))
        store_as(model, ttnn.DataType.FLOAT32)
        load_from_safetensors(model, tmp_path)
        for name, param in model.parameters().items():
            assert param.dtype() == ttnn.DataType.FLOAT32, f"{name}: stored as {param.dtype()}"
        assert_every_parameter_loaded(model, hf, ttml.mesh().axis_size("tp"), EmbeddingPlacement.VocabParallel)

    def test_logits_match_hugging_face(self, tmp_path):
        """Tied and vocab-parallel, as LoRA loads Llama 3.2 1B, with the fused blocks interleaved per device."""
        assert_logits_match_hf(
            tmp_path, tied=True, tp_strategy=TPStrategy.TENSOR, embedding_placement=EmbeddingPlacement.VocabParallel
        )


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
class TestExportTensorParallelModel:
    """A TP model exports the files a single-device one does: the fused blocks are taken out of every shard in segment
    order, and the vocab padding is cut, whichever way the embedding is placed."""

    @pytest.mark.parametrize(
        "placement,tying,vocab",
        [
            (EmbeddingPlacement.Replicated, WeightTyingType.Disabled, VOCAB),
            (EmbeddingPlacement.VocabParallel, WeightTyingType.Enabled, VOCAB),
            (EmbeddingPlacement.FeatureParallel, WeightTyingType.Disabled, VOCAB),
            (EmbeddingPlacement.VocabParallel, WeightTyingType.Disabled, VOCAB - 8),
        ],
        ids=["replicated", "vocab_parallel_tied", "feature_parallel", "vocab_parallel_padded"],
    )
    def test_reproduces_the_checkpoint_it_was_loaded_from(self, tmp_path, placement, tying, vocab):
        tied = tying == WeightTyingType.Enabled
        source = tmp_path / "source"
        source.mkdir()
        hf = write_hf_checkpoint(source, hf_tensors(vocab=vocab, dtype=ml_dtypes.bfloat16, tied=tied))
        model = Llama(e2e_config(TPStrategy.TENSOR, placement, tying, vocab_size=vocab))
        load_from_safetensors(model, source)
        assert_same_tensors(read_safetensors_dir(hf_format.export(model, tmp_path / "export")), hf)

    def test_a_tp_dcp_checkpoint_exports_offline(self, tmp_path):
        source = tmp_path / "source"
        source.mkdir()
        hf = write_hf_checkpoint(source, hf_tensors(dtype=ml_dtypes.bfloat16))
        model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.VocabParallel))
        load_from_safetensors(model, source)
        dcp.save(str(tmp_path / "ckpt"), model=model)
        export = hf_format.export_from_checkpoint(tmp_path / "ckpt", (Llama, model.config), tmp_path / "export")
        assert_same_tensors(read_safetensors_dir(export), hf)

    def test_segments_the_layer_declares_wrong_are_refused_before_anything_is_written(self, tmp_path, expect_error):
        source = tmp_path / "source"
        source.mkdir()
        write_hf_checkpoint(source, hf_tensors(dtype=ml_dtypes.bfloat16))
        model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.Replicated))
        load_from_safetensors(model, source)
        q_rows, kv_rows = N_HEADS * MODEL_HEAD_DIM, N_KV_HEADS * MODEL_HEAD_DIM
        # The fused rows declared as [k; q; v]: dcp would reorder them that way, and the export would then cut q, k
        # and v out of the wrong rows.
        model.blocks[0].attention.qkv_linear.weight.checkpoint_layout = {"fused": (2, (kv_rows, q_rows, kv_rows))}
        with expect_error(ValueError, "disagree"):
            hf_format.export(model, tmp_path / "export")
        assert not (tmp_path / "export").exists()
        dcp.save(str(tmp_path / "ckpt"), model=model)  # the checkpoint records the declaration as well
        with expect_error(ValueError, "disagree"):
            hf_format.export_from_checkpoint(tmp_path / "ckpt", (Llama, model.config), tmp_path / "offline")
        assert not (tmp_path / "offline").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
