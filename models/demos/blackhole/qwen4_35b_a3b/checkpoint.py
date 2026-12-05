# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Lazy safetensors access to a Qwen4-35B-A3B checkpoint, plus the config-derived tensor-name/shape inventory.

* Headers only until a tensor is asked for: ``metadata`` reads the 8-byte length + JSON header of one shard;
  ``tensor`` / ``tensor_slice`` / ``tensor_rows`` read exactly the bytes requested (never a whole expert stack unless
  asked). No SHA/count pins: ``verify_inventory`` compares the real headers with the names and shapes derived from the
  config (``expected_shapes``), so a sibling checkpoint of the family passes and a wrong one fails with a diff.
* ``ckpt_id`` follows ``$PROGRAM/ckpt_id.json``: first 16 hex of
  ``sha256(sha256sum config.json model.safetensors.index.json)`` (the text of those two ``sha256sum`` lines).
* ``DictSource`` is the in-memory twin (``tensor`` / ``tensor_slice``) used for synthetic-weight oracle tests; every
  oracle weight loader takes any such "source".
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from models.demos.blackhole.qwen4_35b_a3b.config import FULL, Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.reference import build_ngram_hash_spec

LM = "model.language_model"
EMBEDDING_NAME = f"{LM}.embed_tokens.weight"
LM_HEAD_NAME = "lm_head.weight"
FINAL_MIXER_PREFIX = f"{LM}.hyper_connection_mixer"
MTP_PREFIX = "mtp"
PLE_METADATA = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
_DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "F64": 8}
_TORCH_DTYPE = {"BF16": torch.bfloat16, "I64": torch.int64, "F32": torch.float32}


# ---------------------------------------------------------------------------------------------- ckpt_id
def compute_ckpt_id(config_bytes: bytes, index_bytes: bytes) -> str:
    lines = (
        f"{hashlib.sha256(config_bytes).hexdigest()}  config.json\n"
        f"{hashlib.sha256(index_bytes).hexdigest()}  model.safetensors.index.json\n"
    )
    return hashlib.sha256(lines.encode()).hexdigest()[:16]


def read_stamp(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------------------------- name/shape inventory
def _hc(prefix: str, cfg: Qwen4Config, *, inject: bool = True) -> dict[str, tuple[int, ...]]:
    width, rank = cfg.residual_width, cfg.residual_rank
    shapes = {
        f"{prefix}.hc_norm.weight": (width,),
        f"{prefix}.input_mix_weight_down.weight": (rank, width),
        f"{prefix}.input_mix_weight_up.weight": (width, rank),
    }
    if inject:
        shapes[f"{prefix}.block_inject_weight.weight"] = (cfg.residual_branches, width)
    return shapes


def _gdn(prefix: str, cfg: Qwen4Config) -> dict[str, tuple[int, ...]]:
    h = cfg.hidden_size
    return {
        f"{prefix}.linear_attn.in_proj_qkv.weight": (cfg.gdn_qkv_width, h),
        f"{prefix}.linear_attn.in_proj_z.weight": (cfg.gdn_value_width, h),
        f"{prefix}.linear_attn.in_proj_a.weight": (cfg.gdn_value_heads, h),
        f"{prefix}.linear_attn.in_proj_b.weight": (cfg.gdn_value_heads, h),
        f"{prefix}.linear_attn.conv1d.weight": (cfg.gdn_qkv_width, 1, cfg.gdn_conv_kernel),
        f"{prefix}.linear_attn.A_log": (cfg.gdn_value_heads,),
        f"{prefix}.linear_attn.dt_bias": (cfg.gdn_value_heads,),
        f"{prefix}.linear_attn.norm.weight": (cfg.gdn_value_head_dim,),
        f"{prefix}.linear_attn.out_proj.weight": (h, cfg.gdn_value_width),
    }


def _qsa(prefix: str, cfg: Qwen4Config) -> dict[str, tuple[int, ...]]:
    h, d = cfg.hidden_size, cfg.qsa_head_dim
    return {
        f"{prefix}.self_attn.q_proj.weight": (2 * cfg.qsa_query_width, h),
        f"{prefix}.self_attn.k_proj.weight": (cfg.qsa_kv_width, h),
        f"{prefix}.self_attn.v_proj.weight": (cfg.qsa_kv_width, h),
        f"{prefix}.self_attn.o_proj.weight": (h, cfg.qsa_query_width),
        f"{prefix}.self_attn.q_norm.weight": (d,),
        f"{prefix}.self_attn.k_norm.weight": (d,),
        f"{prefix}.self_attn.indexer.index_qk_proj.weight": (cfg.index_qk_width, h),
        f"{prefix}.self_attn.indexer.q_layernorm.weight": (cfg.index_head_dim,),
        f"{prefix}.self_attn.indexer.k_layernorm.weight": (cfg.index_head_dim,),
    }


def _moe(prefix: str, cfg: Qwen4Config) -> dict[str, tuple[int, ...]]:
    h, e = cfg.hidden_size, cfg.num_experts
    i, s = cfg.expert_intermediate_size, cfg.shared_expert_intermediate_size
    return {
        f"{prefix}.mlp.gate.weight": (e, h),
        f"{prefix}.mlp.experts.gate_up_proj": (e, 2 * i, h),
        f"{prefix}.mlp.experts.down_proj": (e, h, i),
        f"{prefix}.mlp.shared_expert.gate_proj.weight": (s, h),
        f"{prefix}.mlp.shared_expert.up_proj.weight": (s, h),
        f"{prefix}.mlp.shared_expert.down_proj.weight": (h, s),
        f"{prefix}.mlp.shared_expert_gate.weight": (1, h),
    }


def ngram_table_rows(cfg: Qwen4Config, ple_index: int = 0) -> tuple[int, int]:
    """(rows per shard, padded rows) of the host n-gram table, derived from the hash spec."""

    spec = build_ngram_hash_spec(
        cfg.vocab_size,
        cfg.ngram_size,
        cfg.heads_per_ngram,
        cfg.ngram_vocab_size_base,
        ple_index,
        cfg.ple_seed,
        cfg.ngram_divisible_by,
    )
    if spec.padded_vocab_size % cfg.ngram_shards:
        raise ValueError(f"padded n-gram rows {spec.padded_vocab_size} do not split over {cfg.ngram_shards} shards")
    return spec.padded_vocab_size // cfg.ngram_shards, spec.padded_vocab_size


def _ple(prefix: str, cfg: Qwen4Config, ple_index: int) -> dict[str, tuple[int, ...]]:
    h, width = cfg.hidden_size, cfg.residual_width
    p = f"{prefix}.ple"
    shapes = {
        f"{p}.key_proj.weight": (width, cfg.ple_embedding_width),
        f"{p}.value_proj.weight": (h, cfg.ple_embedding_width),
        f"{p}.norm_key.weight": (width,),
        f"{p}.norm_query.weight": (width,),
        f"{p}.norm_conv.weight": (width,),
        f"{p}.conv1d.weight": (width, 1, cfg.ple_conv_kernel),
        f"{p}.ple_embedding.layer_multipliers": (cfg.ngram_size,),
        f"{p}.ple_embedding.ngram_heads_vocab_sizes": (cfg.ple_heads,),
        f"{p}.ple_embedding.ngram_heads_offsets": (cfg.ple_heads,),
    }
    rows, _ = ngram_table_rows(cfg, ple_index)
    for shard in range(cfg.ngram_shards):
        shapes[f"{p}.ple_embedding.ngram_embedding.shard_{shard}.weight"] = (rows, cfg.ple_head_dim)
    return shapes


def layer_shapes(cfg: Qwen4Config, layer: int) -> dict[str, tuple[int, ...]]:
    """Every tensor of backbone decoder layer ``layer`` (including the PLE tensors when it carries one)."""

    prefix = f"{LM}.layers.{layer}"
    kind = _qsa if cfg.layer_types[layer] == FULL else _gdn
    shapes = {
        **kind(prefix, cfg),
        **_hc(f"{prefix}.attn_hyper_connection", cfg),
        **_hc(f"{prefix}.mlp_hyper_connection", cfg),
        **_moe(prefix, cfg),
    }
    if layer in cfg.ple_layers:
        shapes.update(_ple(prefix, cfg, cfg.ple_layers.index(layer)))
    return shapes


def global_shapes(cfg: Qwen4Config) -> dict[str, tuple[int, ...]]:
    return {
        EMBEDDING_NAME: (cfg.vocab_size, cfg.hidden_size),
        LM_HEAD_NAME: (cfg.vocab_size, cfg.hidden_size),
        **_hc(FINAL_MIXER_PREFIX, cfg, inject=False),
    }


def mtp_shapes(cfg: Qwen4Config) -> dict[str, tuple[int, ...]]:
    """Every ``mtp.*`` tensor: input fusion (2 norms, 2 projections), terminal mixer, and ``mtp_layers`` decoder layers."""

    if not cfg.mtp_layers:
        return {}
    h = cfg.hidden_size
    shapes = {
        f"{MTP_PREFIX}.pre_fc_norm_embedding.weight": (h,),
        f"{MTP_PREFIX}.pre_fc_norm_hidden.weight": (cfg.residual_width,),
        f"{MTP_PREFIX}.fc_embedding.weight": (h, h),
        f"{MTP_PREFIX}.fc_hidden.weight": (h, h),
        **_hc(f"{MTP_PREFIX}.hyper_connection_mixer", cfg, inject=False),
    }
    for j, layer_type in enumerate(cfg.mtp_layer_types):
        prefix = f"{MTP_PREFIX}.layers.{j}"
        kind = _qsa if layer_type == FULL else _gdn
        shapes.update(kind(prefix, cfg))
        shapes.update(_hc(f"{prefix}.attn_hyper_connection", cfg))
        shapes.update(_hc(f"{prefix}.mlp_hyper_connection", cfg))
        shapes.update(_moe(prefix, cfg))
    return shapes


def vision_names(depth: int) -> tuple[str, ...]:
    """``model.visual.*`` names (shapes depend on the vision config and are not modelled here)."""

    pairs = ("weight", "bias")
    names = [
        f"model.visual.{n}.{k}"
        for n in ("patch_embed.proj", "merger.norm", "merger.linear_fc1", "merger.linear_fc2")
        for k in pairs
    ]
    names.append("model.visual.pos_embed.weight")
    for b in range(depth):
        for n in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2", "norm1", "norm2"):
            names += [f"model.visual.blocks.{b}.{n}.{k}" for k in pairs]
    return tuple(names)


def expected_shapes(cfg: Qwen4Config) -> dict[str, tuple[int, ...]]:
    """Text backbone + MTP tensors (no vision): name -> shape."""

    shapes = global_shapes(cfg)
    for layer in range(cfg.num_hidden_layers):
        shapes.update(layer_shapes(cfg, layer))
    shapes.update(mtp_shapes(cfg))
    return shapes


def expected_dtype(name: str) -> str:
    return "I64" if name.rsplit(".", 1)[-1] in PLE_METADATA else "BF16"


# ---------------------------------------------------------------------------------------------- sources
class DictSource:
    """In-memory tensor source with the ``tensor`` / ``tensor_slice`` interface of :class:`Qwen4Checkpoint`."""

    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.tensors = tensors

    def tensor(self, name: str) -> torch.Tensor:
        try:
            return self.tensors[name]
        except KeyError as error:
            raise KeyError(f"tensor is absent from the source: {name}") from error

    def tensor_slice(self, name: str, selection) -> torch.Tensor:
        return self.tensor(name)[selection]

    def tensor_rows(self, name: str, indices: torch.Tensor) -> torch.Tensor:
        return self.tensor(name)[indices]


@dataclass(frozen=True)
class TensorMetadata:
    name: str
    shard: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]

    @property
    def elements(self) -> int:
        return math.prod(self.shape)

    @property
    def data_bytes(self) -> int:
        return self.data_offsets[1] - self.data_offsets[0]


class Qwen4Checkpoint:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        config_bytes = (self.root / "config.json").read_bytes()
        index_bytes = (self.root / "model.safetensors.index.json").read_bytes()
        self.config = Qwen4Config.from_dict(
            json.loads(config_bytes), config_sha256=hashlib.sha256(config_bytes).hexdigest()
        )
        self.ckpt_id = compute_ckpt_id(config_bytes, index_bytes)
        self.revision = self.root.name if re.fullmatch(r"[0-9a-f]{40}", self.root.name) else None
        weight_map = json.loads(index_bytes).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("model.safetensors.index.json has no weight_map")
        if any(Path(shard).name != shard or not shard.endswith(".safetensors") for shard in weight_map.values()):
            raise ValueError("weight_map contains a non-local or non-safetensors shard path")
        self.weight_map: dict[str, str] = weight_map
        self.shards = tuple(sorted(set(weight_map.values())))

    def matches_stamp(self, stamp_path: str | Path) -> bool:
        """True when ``ckpt_id`` (and the snapshot revision, if both are known) equal the program's stamp."""

        stamp = read_stamp(stamp_path)
        return stamp["ckpt_id"] == self.ckpt_id and (self.revision is None or stamp.get("revision") == self.revision)

    # -- headers
    def _path(self, shard: str) -> Path:
        if shard not in self.shards:
            raise KeyError(f"unknown checkpoint shard: {shard}")
        return (self.root / shard).resolve(strict=True)

    @lru_cache(maxsize=None)
    def _header(self, shard: str) -> tuple[int, dict[str, Any]]:
        with self._path(shard).open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            if not 2 <= length <= 16 * 1024 * 1024:
                raise ValueError(f"invalid safetensors header length {length} in {shard}")
            return length, json.loads(stream.read(length))

    def metadata(self, name: str) -> TensorMetadata:
        try:
            shard = self.weight_map[name]
        except KeyError as error:
            raise KeyError(f"tensor is absent from the checkpoint index: {name}") from error
        entry = self._header(shard)[1].get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"index maps {name} to {shard}, but its header does not")
        meta = TensorMetadata(name, shard, entry["dtype"], tuple(entry["shape"]), tuple(entry["data_offsets"]))
        if meta.dtype not in _DTYPE_BYTES or meta.data_bytes != meta.elements * _DTYPE_BYTES[meta.dtype]:
            raise ValueError(f"header of {name} is inconsistent: {meta}")
        return meta

    def names_with_prefix(self, prefix: str) -> tuple[str, ...]:
        return tuple(sorted(n for n in self.weight_map if n.startswith(prefix)))

    def verify_inventory(self, *, vision: bool = True) -> list[str]:
        """Diff of the real tensor set against the config-derived inventory. Empty list = exact match.

        Compares names (text + MTP + vision), dtype and shape of every text/MTP tensor from the shard headers.
        """

        expected = expected_shapes(self.config)
        if vision:
            expected = {**expected, **dict.fromkeys(vision_names(self.config.vision_depth))}
        problems = [f"missing from checkpoint: {n}" for n in sorted(set(expected) - set(self.weight_map))]
        problems += [f"unexpected in checkpoint: {n}" for n in sorted(set(self.weight_map) - set(expected))]
        for name, shape in expected.items():
            if shape is None or name not in self.weight_map:
                continue
            meta = self.metadata(name)
            if meta.shape != shape or meta.dtype != expected_dtype(name):
                problems.append(f"{name}: header {meta.dtype}{meta.shape}, derived {expected_dtype(name)}{shape}")
        return problems

    # -- tensors
    def tensor(self, name: str) -> torch.Tensor:
        meta = self.metadata(name)
        with safe_open(self._path(meta.shard), framework="pt", device="cpu") as handle:
            tensor = handle.get_tensor(name)
        if tuple(tensor.shape) != meta.shape:
            raise ValueError(f"loaded shape disagrees with header for {name}")
        return tensor

    def tensor_slice(self, name: str, selection) -> torch.Tensor:
        """Only the selected region is read (``selection`` is anything ``tensor[selection]`` accepts)."""

        meta = self.metadata(name)
        with safe_open(self._path(meta.shard), framework="pt", device="cpu") as handle:
            return handle.get_slice(name)[selection]

    def tensor_rows(self, name: str, indices: torch.Tensor) -> torch.Tensor:
        """Rows ``indices`` of a rank>=2 tensor by ``pread`` (embedding / n-gram table rows); nothing else is read."""

        meta = self.metadata(name)
        if len(meta.shape) < 2 or meta.dtype not in _TORCH_DTYPE or indices.dtype != torch.long:
            raise ValueError(
                f"row reads need a rank>=2 BF16/I64 tensor and torch.long indices: {meta}, {indices.dtype}"
            )
        flat = indices.contiguous().view(-1)
        if flat.numel() and (int(flat.min()) < 0 or int(flat.max()) >= meta.shape[0]):
            raise IndexError(f"row index is outside [0, {meta.shape[0]}) for {name}")
        row_elements = math.prod(meta.shape[1:])
        row_bytes = row_elements * _DTYPE_BYTES[meta.dtype]
        base = 8 + self._header(meta.shard)[0] + meta.data_offsets[0]
        output = torch.empty((flat.numel(), row_elements), dtype=_TORCH_DTYPE[meta.dtype])
        descriptor = os.open(self._path(meta.shard), os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        try:
            cache: dict[int, torch.Tensor] = {}
            for position, row in enumerate(flat.tolist()):
                if row not in cache:
                    payload = os.pread(descriptor, row_bytes, base + row * row_bytes)
                    if len(payload) != row_bytes:
                        raise ValueError(f"truncated row {row} of {name}")
                    cache[row] = torch.frombuffer(bytearray(payload), dtype=_TORCH_DTYPE[meta.dtype])
                output[position] = cache[row]
        finally:
            os.close(descriptor)
        return output.reshape(*indices.shape, *meta.shape[1:])

    def layer_tensors(self, layer: int, *, experts: bool = False, ple_table: bool = False) -> dict[str, torch.Tensor]:
        """One backbone layer's tensors keyed by the name after ``layers.{layer}.``.

        The routed-expert stacks (``mlp.experts.*``, ~2 GB/layer) and the n-gram table shards are skipped unless
        asked for; use :meth:`expert` for a single expert.
        """

        prefix = f"{LM}.layers.{layer}."
        out = {}
        for name in layer_shapes(self.config, layer):
            if (not experts and ".mlp.experts." in name) or (not ple_table and ".ngram_embedding.shard_" in name):
                continue
            out[name[len(prefix) :]] = self.tensor(name)
        return out

    def expert(self, layer: int | None, index: int, *, mtp: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(gate_up [2I, H], down [H, I]) of ONE routed expert of backbone ``layer`` (or MTP layer ``mtp``)."""

        prefix = f"{LM}.layers.{layer}" if mtp is None else f"{MTP_PREFIX}.layers.{mtp}"
        pick = (slice(index, index + 1), slice(None), slice(None))
        return (
            self.tensor_slice(f"{prefix}.mlp.experts.gate_up_proj", pick).squeeze(0),
            self.tensor_slice(f"{prefix}.mlp.experts.down_proj", pick).squeeze(0),
        )
