# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill model on one Blackhole galaxy: embedding -> 64 decoder layers -> final norm -> LM head.

The 4x8 mesh runs TP=8 on the columns, SP=4 on the rows and EP=32 for the routed experts; the residual stream
is sharded on hidden over TP. A prompt is prefilled in chunks; each chunk is split evenly over the SP rows, every
layer writes its K/V into the block-cyclic SP cache, and the chunk attends to the cached prefix through the ring
SDPA. The chunk's slot and real-token range live in persistent device scalars (``ChunkMetadata``) the forward reads
on device, so the same forward runs eagerly or as one captured trace replayed for every chunk. Capture and replay go
through ``trace_controller``, which splits the trace wherever a MoE layer loads or clears its sub-devices: that
cannot happen inside a capture.

Weights convert once into a tensor cache keyed on the checkpoint fingerprint, the mesh, the expert dtype
and ``CACHE_VERSION``; a layer whose cache is complete is built from the cache alone, without reading the
checkpoint. Bump ``CACHE_VERSION`` whenever a weight transform changes.
"""

from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController
from models.demos.gpt_oss_d_p.tt.config import MeshConfig
from models.demos.gpt_oss_d_p.tt.rope import build_transformation_mat
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name

from .layer import ErgoDecoderLayer

CACHE_VERSION = 3
COMPLETE_MARKER = ".complete"


def weight_cache_dir(cache_root, config, mesh_shape, expert_dtype) -> Path:
    rows, cols = mesh_shape
    return Path(cache_root) / f"{config.fingerprint}-mesh{rows}x{cols}-{expert_dtype.name.lower()}-v{CACHE_VERSION}"


def allocate_chunk_metadata(mesh_device) -> ChunkMetadata:
    """Persistent device scalars for one chunk's slot and real-token range, rewritten per chunk."""

    def scalar():
        return ttnn.from_torch(
            torch.zeros(1, 1, 1, 1, dtype=torch.int32),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    return ChunkMetadata(slot_id=scalar(), actual_start=scalar(), actual_end=scalar())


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
    ):
        self.mesh_device = mesh_device
        self.config = config
        self.ccl = ccl_manager
        self.mesh_config = MeshConfig(mesh_device.shape, tp=mesh_device.shape[1])
        self.seq_len_per_chip = chunk_size // self.mesh_config.sp
        # Before any forward: trace capture must not allocate.
        ccl_manager.preallocate_fused_rmsnorm_resources(
            [1, 1, self.seq_len_per_chip, self.mesh_config.shard_size(config.hidden_size)],
            ttnn.bfloat16,
            self.mesh_config.tp_axis,
        )
        self.cache_dir = weight_cache_dir(cache_root, config, tuple(mesh_device.shape), expert_dtype)
        self.transformation_mat = build_transformation_mat(mesh_device)
        self.layer_ids = list(range(config.num_hidden_layers)) if layer_ids is None else list(layer_ids)
        self.cache_hits = []
        self.trace_controller = SubDeviceTraceController(mesh_device)

        if with_embedding:
            state = self._state("embedding", lambda: checkpoint.tensors(["tok_embeddings.weight"]))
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
            self._mark_complete("embedding")
        if with_head:
            state = self._state("head", lambda: checkpoint.tensors(["norm.weight", "output.weight"]))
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
            self._mark_complete("head")

        self.layers = []
        for layer_idx in self.layer_ids:
            name = f"layer_{layer_idx:02d}"
            state = self._state(name, lambda i=layer_idx: checkpoint.layer(i))
            self.layers.append(
                ErgoDecoderLayer(
                    mesh_device,
                    config,
                    state,
                    layer_idx,
                    ccl_manager,
                    self.mesh_config,
                    self.seq_len_per_chip,
                    self.cache_dir / name,
                    self.trace_controller,
                    expert_dtype=expert_dtype,
                )
            )
            del state
            self._mark_complete(name)
        self.head_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def _state(self, name, read) -> dict:
        """The checkpoint tensors of ``name``, or {} when its cache is complete (load from cache only)."""
        hit = (self.cache_dir / name / COMPLETE_MARKER).exists()
        self.cache_hits.append((name, hit))
        logger.info(f"[ergo-pf] weight cache {'hit' if hit else 'miss'}: {self.cache_dir / name}")
        if hit:
            return {}
        (self.cache_dir / name).mkdir(parents=True, exist_ok=True)
        return read()

    def _mark_complete(self, name) -> None:
        (self.cache_dir / name / COMPLETE_MARKER).touch()

    def embed(self, tokens):
        """SP-sharded uint32 tokens [1, 1, chunk/SP] -> the bf16 residual stream [1, 1, chunk/SP, hidden/TP]."""
        x = ttnn.embedding(tokens, self.embedding, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        return ttnn.unsqueeze_to_4D(x)

    def prefill_forward(
        self,
        x,
        rope_mats,
        kv_cache,
        metadata: ChunkMetadata,
        slot_start: tuple[int, int],
        skip_lm_head=True,
        on_layer_complete=None,
    ) -> ttnn.Tensor:
        """One chunk of the residual stream through every built layer, then the head unless skipped."""
        for i, layer in enumerate(self.layers):
            out = layer(x, rope_mats, self.transformation_mat, kv_cache, metadata, i, slot_start)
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
        """Final norm + LM head: [1, 1, chunk/SP, hidden/TP] -> logits [1, 1, chunk/SP, vocab/TP]."""
        full = self.mesh_config.allgather(x, self.ccl, axis=self.mesh_config.tp_axis, dim=3)
        normed = ttnn.rms_norm(
            full, weight=self.final_norm, epsilon=self.config.rms_norm_eps, compute_kernel_config=self.head_compute
        )
        full.deallocate(True)
        logits = ttnn.matmul(normed, self.lm_head, dtype=ttnn.bfloat16, compute_kernel_config=self.head_compute)
        normed.deallocate(True)
        return logits
