# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host reader for the Mistral Large 4 consolidated checkpoint.

The checkpoint ships ``consolidated-*.safetensors`` shards with Mistral-native tensor names and
``consolidated.safetensors.index.json`` mapping each name to its shard. This reader:

* reads one tensor at a time by byte range, so a caller pays only for the layer (or the experts)
  it asks for;
* dequantizes fp8 (e4m3) weights with their per-block scale ``<module>.qscale_weight``, an fp32
  ``[ceil(out / 128), ceil(in / 128)]`` multiplier (HF loads it as ``weight_scale_inv``);
* hands tensors out under HF ``mistral_large4`` names relative to their layer (authority:
  transformers ``conversion_mapping.py``, ``mistral_large4_text``), with Mistral's ``w1 / w3 / w2``
  as ``gate_proj / up_proj / down_proj``.

It imports nothing from the oracle and nothing from ``tt/``; the oracle and the device weight
preparation both read the checkpoint through it.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections.abc import Sequence
from pathlib import Path

import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4.config import ML4Dims

INDEX_FILE = "consolidated.safetensors.index.json"
QUANT_BLOCK = 128  # config.json quantization_config.weight_block_size, both axes

# Mistral-native name -> HF name, relative to ``layers.<N>.attention.``. A KV-sharing layer has no
# ``wkv_a_with_mqa`` / ``kv_a_norm``; a layer that reuses an earlier top-k has no ``indexer.*``.
NATIVE_TO_HF_ATTENTION = {
    "wq.weight": "q_proj.weight",
    "wkv_a_with_mqa.weight": "kv_a_proj_with_mqa.weight",
    "kv_a_norm.weight": "kv_a_layernorm.weight",
    "wkv_b.weight": "kv_b_proj.weight",
    "wo.weight": "o_proj.weight",
    "ssmax_scaling.s": "softmax_scaling.scale",
    "ssmax_scaling.b": "softmax_scaling.bias",
    "indexer.q_input_norm.weight": "indexer.q_input_norm.weight",
    "indexer.q_input_norm.bias": "indexer.q_input_norm.bias",
    "indexer.wq_b.weight": "indexer.wq_b.weight",
    "indexer.ssmax_scaling.s": "indexer.softmax_scaling.scale",
    "indexer.ssmax_scaling.b": "indexer.softmax_scaling.bias",
    "indexer.wk.weight": "indexer.wk.weight",
    "indexer.k_norm.weight": "indexer.k_norm.weight",
    "indexer.k_norm.bias": "indexer.k_norm.bias",
    "indexer.weights_proj.weight": "indexer.weights_proj.weight",
}

# Mistral's gated FFN is ``w2(silu(w1(x)) * w3(x))``.
NATIVE_TO_HF_FFN = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}

_SAFETENSORS_DTYPES = {
    "F8_E4M3": torch.float8_e4m3fn,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
}


def dequantize_fp8_blocks(weight: torch.Tensor, block_scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``weight * block_scale`` with each scale entry covering one ``QUANT_BLOCK`` square of ``weight``."""
    rows, cols = weight.shape
    expected = (-(-rows // QUANT_BLOCK), -(-cols // QUANT_BLOCK))
    if tuple(block_scale.shape) != expected:
        raise ValueError(f"block scale shape {tuple(block_scale.shape)} != {expected} for weight {(rows, cols)}")
    scale = block_scale.repeat_interleave(QUANT_BLOCK, 0)[:rows].repeat_interleave(QUANT_BLOCK, 1)[:, :cols]
    return (weight.to(torch.float32) * scale).to(dtype)


class _RoutedExperts(Sequence):
    """One layer's routed experts; each is read from the checkpoint when it is indexed."""

    def __init__(self, checkpoint: "ML4Checkpoint", layer: int) -> None:
        self._checkpoint = checkpoint
        self._layer = layer

    def __len__(self) -> int:
        return self._checkpoint.dims.n_routed_experts

    def __getitem__(self, expert: int) -> dict[str, torch.Tensor]:
        if not 0 <= expert < len(self):
            raise IndexError(expert)
        return self._checkpoint._ffn(f"layers.{self._layer}.experts.{expert}")


class ML4Checkpoint:
    """Read-only view of a Mistral Large 4 checkpoint directory.

    ``dtype`` is the dtype of every tensor handed out. bfloat16 (the default) is the checkpoint's own
    dtype for unquantized tensors and represents every dequantized fp8 weight exactly, because the
    block scales are powers of two; float32 holds the same values.
    """

    def __init__(self, checkpoint_dir: str | Path, dtype: torch.dtype = torch.bfloat16) -> None:
        self.directory = Path(checkpoint_dir)
        index_bytes = (self.directory / INDEX_FILE).read_bytes()
        self._shard_of: dict[str, str] = json.loads(index_bytes)["weight_map"]
        # Identifies the checkpoint content for caches of derived results: the index pins every
        # tensor name to its shard, and the shard headers checked on read pin dtype and shape.
        self.identity = hashlib.sha256(index_bytes).hexdigest()[:16]
        self.dims = ML4Dims.from_checkpoint(self.directory)
        self.dtype = dtype
        self._headers: dict[str, tuple[dict, int]] = {}

    def native_names(self, prefix: str = "") -> list[str]:
        """Mistral-native tensor names starting with ``prefix``, sorted."""
        return sorted(name for name in self._shard_of if name.startswith(prefix))

    def tensor(self, native_name: str) -> torch.Tensor:
        """One tensor by its Mistral-native name, dequantized when it is stored as fp8."""
        raw = self._read(native_name)
        if raw.dtype != torch.float8_e4m3fn:
            return raw.to(self.dtype)
        if not native_name.endswith(".weight"):
            raise ValueError(f"fp8 tensor {native_name!r} has no block-scale naming rule")
        scale = self._read(native_name[: -len("weight")] + "qscale_weight")
        return dequantize_fp8_blocks(raw, scale, self.dtype)

    def embedding(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Rows of the token embedding table for ``token_ids`` (any shape), without reading the table."""
        entry, data_start, path = self._entry("tok_embeddings.weight")
        if entry["dtype"] != "BF16":
            raise ValueError(f"unexpected embedding dtype {entry['dtype']}")
        vocab, hidden = entry["shape"]
        row_bytes = 2 * hidden
        flat = token_ids.reshape(-1).tolist()
        rows = torch.empty(len(flat), hidden, dtype=torch.bfloat16)
        fd = os.open(path, os.O_RDONLY)
        try:
            for i, token in enumerate(flat):
                if not 0 <= token < vocab:
                    raise IndexError(f"token id {token} outside vocabulary of {vocab}")
                offset = data_start + entry["data_offsets"][0] + token * row_bytes
                rows[i] = torch.frombuffer(_pread_exact(fd, row_bytes, offset), dtype=torch.bfloat16)
        finally:
            os.close(fd)
        return rows.reshape(*token_ids.shape, hidden).to(self.dtype)

    def lerope_alpha(self) -> torch.Tensor:
        """Learned log-scale of the RoPE inverse frequencies, ``[qk_rope_head_dim / 2]``, shared by all layers."""
        return self.tensor("lerope.alpha")

    def final_norm(self) -> torch.Tensor:
        return self.tensor("norm.weight")

    def lm_head(self) -> torch.Tensor:
        return self.tensor("output.weight")

    def layer(self, layer: int) -> dict:
        """Everything one decoder layer needs: both norm gains, ``attention`` and ``ffn`` or ``moe``.

        A MoE layer's routed experts are read lazily, one expert per index.
        """
        weights = {
            "input_layernorm": self.tensor(f"layers.{layer}.attention_norm.weight"),
            "post_attention_layernorm": self.tensor(f"layers.{layer}.ffn_norm.weight"),
            "attention": self.attention(layer),
        }
        if self.dims.is_moe[layer]:
            weights["moe"] = self.moe(layer)
        else:
            weights["ffn"] = self.dense_ffn(layer)
        return weights

    def attention(self, layer: int) -> dict[str, torch.Tensor]:
        """The layer's attention and indexer tensors under HF names relative to ``self_attn``."""
        prefix = f"layers.{layer}.attention."
        weights = {}
        for native in self.native_names(prefix):
            leaf = native[len(prefix) :]
            if leaf.endswith(".qscale_weight"):
                continue
            weights[NATIVE_TO_HF_ATTENTION[leaf]] = self.tensor(native)
        expected = set(NATIVE_TO_HF_ATTENTION.values())
        if self.dims.shares_kv(layer):
            expected -= {"kv_a_proj_with_mqa.weight", "kv_a_layernorm.weight"}
        if not self.dims.runs_indexer[layer]:
            expected = {name for name in expected if not name.startswith("indexer.")}
        if set(weights) != expected:
            raise ValueError(
                f"layer {layer} attention tensors differ from its schedule: "
                f"missing {sorted(expected - set(weights))}, unexpected {sorted(set(weights) - expected)}"
            )
        return weights

    def dense_ffn(self, layer: int) -> dict[str, torch.Tensor]:
        return self._ffn(f"layers.{layer}.feed_forward")

    def moe(self, layer: int) -> dict:
        """Router, shared expert and lazily read routed experts of a MoE layer."""
        return {
            "gate_weights": {"weight": self.tensor(f"layers.{layer}.gate.weight")},
            "routed_expert_weights": _RoutedExperts(self, layer),
            "shared_expert_weights": self._ffn(f"layers.{layer}.shared_experts"),
        }

    def _ffn(self, native_prefix: str) -> dict[str, torch.Tensor]:
        return {hf: self.tensor(f"{native_prefix}.{native}.weight") for native, hf in NATIVE_TO_HF_FFN.items()}

    def _entry(self, native_name: str) -> tuple[dict, int, Path]:
        """Header entry, start of the shard's data section, and shard path of one tensor."""
        shard = self._shard_of.get(native_name)
        if shard is None:
            raise KeyError(f"{native_name!r} is not in {INDEX_FILE}")
        path = self.directory / shard
        if shard not in self._headers:
            with open(path, "rb") as handle:
                (header_len,) = struct.unpack("<Q", handle.read(8))
                self._headers[shard] = (json.loads(handle.read(header_len)), 8 + header_len)
        header, data_start = self._headers[shard]
        return header[native_name], data_start, path

    def _read(self, native_name: str) -> torch.Tensor:
        """The stored tensor, in its stored dtype."""
        entry, data_start, path = self._entry(native_name)
        dtype = _SAFETENSORS_DTYPES[entry["dtype"]]
        begin, end = entry["data_offsets"]
        fd = os.open(path, os.O_RDONLY)
        try:
            buffer = _pread_exact(fd, end - begin, data_start + begin)
        finally:
            os.close(fd)
        return torch.frombuffer(buffer, dtype=dtype).reshape(entry["shape"])


def _pread_exact(fd: int, length: int, offset: int) -> bytearray:
    buffer = bytearray(length)
    view = memoryview(buffer)
    done = 0
    while done < length:
        count = os.preadv(fd, [view[done:]], offset + done)
        if count == 0:
            raise OSError("unexpected end of checkpoint shard")
        done += count
    return buffer
