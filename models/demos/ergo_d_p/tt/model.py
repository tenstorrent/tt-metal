# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill model on one Blackhole galaxy: embedding -> 64 decoder layers -> final norm -> LM head.

The 4x8 mesh runs TP=8 on the columns, SP=4 on the rows and EP=32 for the routed experts. A prompt is
prefilled in chunks; each chunk is split evenly over the SP rows, every layer writes its K/V into the
block-cyclic SP cache, and the chunk attends to the cached prefix through the ring SDPA.

Weights convert once into a tensor cache keyed on the checkpoint fingerprint, the mesh, the expert dtype
and ``CACHE_VERSION``; a layer whose cache is complete is built from the cache alone, without reading the
checkpoint. Bump ``CACHE_VERSION`` whenever a weight transform changes.
"""

from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.gpt_oss_d_p.tt.config import MeshConfig
from models.demos.gpt_oss_d_p.tt.rope import build_transformation_mat
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name

from .layer import ErgoDecoderLayer

CACHE_VERSION = 3
COMPLETE_MARKER = ".complete"


def weight_cache_dir(cache_root, config, mesh_shape, expert_dtype, attention_dtype=ttnn.bfloat8_b) -> Path:
    rows, cols = mesh_shape
    attention = "" if attention_dtype == ttnn.bfloat8_b else f"-attn-{attention_dtype.name.lower()}"
    name = f"{config.fingerprint}-mesh{rows}x{cols}-{expert_dtype.name.lower()}{attention}-v{CACHE_VERSION}"
    return Path(cache_root) / name


class ErgoModel:
    def __init__(
        self,
        mesh_device,
        config,
        checkpoint,
        ccl_manager,
        chunk_size,
        cache_root,
        layer_ids=None,
        with_embedding=True,
        with_head=True,
        expert_dtype=ttnn.bfloat4_b,
        residual_dtype=ttnn.bfloat16,
        expert_dtype_overrides=None,
        attention_dtype=ttnn.bfloat8_b,
    ):
        self.mesh_device = mesh_device
        self.residual_dtype = residual_dtype
        self.config = config
        self.ccl = ccl_manager
        self.mesh_config = MeshConfig(mesh_device.shape, tp=mesh_device.shape[1])
        self.seq_len_per_chip = chunk_size // self.mesh_config.sp
        self.cache_dir = weight_cache_dir(cache_root, config, tuple(mesh_device.shape), expert_dtype)
        expert_dtypes = {i: expert_dtype for i in range(config.num_hidden_layers)} | dict(expert_dtype_overrides or {})
        self.transformation_mat = build_transformation_mat(mesh_device)
        self.layer_ids = list(range(config.num_hidden_layers)) if layer_ids is None else list(layer_ids)
        self.cache_hits = []

        if with_embedding:
            state = self._state(self.cache_dir / "embedding", lambda: checkpoint.tensors(["tok_embeddings.weight"]))
            table = state["tok_embeddings.weight"].to(torch.bfloat16)[None, None] if state else None
            del state
            self.embedding = ttnn.as_tensor(
                table,
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self.mesh_config.column_parallel(mesh_device),
                cache_file_name=get_cache_file_name(self.cache_dir / "embedding", "table"),
            )
            del table
            self._mark_complete(self.cache_dir / "embedding")
        if with_head:
            state = self._state(self.cache_dir / "head", lambda: checkpoint.tensors(["norm.weight", "output.weight"]))
            norm = state["norm.weight"].float().reshape(1, 1, 1, -1) if state else None
            head = state["output.weight"].T.contiguous()[None, None] if state else None
            del state
            self.final_norm = ttnn.as_tensor(
                norm,
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                cache_file_name=get_cache_file_name(self.cache_dir / "head", "final_norm"),
            )
            self.lm_head = ttnn.as_tensor(
                head,
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self.mesh_config.column_parallel(mesh_device),
                cache_file_name=get_cache_file_name(self.cache_dir / "head", "lm_head"),
            )
            del head
            self._mark_complete(self.cache_dir / "head")

        self.layers = []
        for layer_idx in self.layer_ids:
            # A layer's cache lives with the other layers of its expert dtype.
            unit = weight_cache_dir(
                cache_root, config, tuple(mesh_device.shape), expert_dtypes[layer_idx], attention_dtype
            )
            unit = unit / f"layer_{layer_idx:02d}"
            state = self._state(unit, lambda i=layer_idx: checkpoint.layer(i))
            self.layers.append(
                ErgoDecoderLayer(
                    mesh_device,
                    config,
                    state,
                    layer_idx,
                    ccl_manager,
                    self.mesh_config,
                    self.seq_len_per_chip,
                    unit,
                    expert_dtype=expert_dtypes[layer_idx],
                    attention_dtype=attention_dtype,
                )
            )
            del state
            self._mark_complete(unit)
        self.head_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def _state(self, unit: Path, read) -> dict:
        """The checkpoint tensors of cache unit ``unit``, or {} when it is complete (load from cache only)."""
        hit = (unit / COMPLETE_MARKER).exists()
        self.cache_hits.append((unit.name, hit))
        logger.info(f"[ergo-pf] weight cache {'hit' if hit else 'miss'}: {unit}")
        if hit:
            return {}
        unit.mkdir(parents=True, exist_ok=True)
        return read()

    def _mark_complete(self, unit: Path) -> None:
        (unit / COMPLETE_MARKER).touch()

    def embed(self, tokens):
        """SP-sharded uint32 tokens [1, 1, chunk/SP] -> the residual stream [1, 1, chunk/SP, hidden]."""
        x = ttnn.embedding(tokens, self.embedding, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        x = ttnn.unsqueeze_to_4D(x)
        full = self.mesh_config.allgather(x, self.ccl, axis=self.mesh_config.tp_axis, dim=3)
        x.deallocate(True)
        if self.residual_dtype == ttnn.bfloat16:
            return full
        cast = ttnn.typecast(full, self.residual_dtype)
        full.deallocate(True)
        return cast

    def prefill_forward(
        self, x, rope_mats, kv_cache, slot, actual_start, actual_end, skip_lm_head=True, on_layer_complete=None
    ):
        """One chunk of the residual stream through every built layer, then the head unless skipped.

        ``on_layer_complete(i)`` runs after layer ``i``; the prefill runner hooks per-layer KV migration on it.
        """
        for i, layer in enumerate(self.layers):
            out = layer(x, rope_mats, self.transformation_mat, kv_cache, slot, i, actual_start, actual_end)
            x.deallocate(True)
            x = out
            if on_layer_complete is not None:
                on_layer_complete(i)
        if skip_lm_head:
            return x
        logits = self.head(x)
        x.deallocate(True)
        return logits

    def head(self, x):
        """Final norm + LM head: [1, 1, chunk/SP, hidden] -> logits [1, 1, chunk/SP, vocab/TP]."""
        normed = ttnn.rms_norm(
            x, weight=self.final_norm, epsilon=self.config.rms_norm_eps, compute_kernel_config=self.head_compute
        )
        if normed.dtype != ttnn.bfloat16:
            cast = ttnn.typecast(normed, ttnn.bfloat16)
            normed.deallocate(True)
            normed = cast
        logits = ttnn.matmul(normed, self.lm_head, dtype=ttnn.bfloat16, compute_kernel_config=self.head_compute)
        normed.deallocate(True)
        return logits
