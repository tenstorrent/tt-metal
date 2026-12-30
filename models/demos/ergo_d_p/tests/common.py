# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared pieces of the Ergo prefill tests: input locations, trace streams, SP sharding, readback and the chunk trace.

Traces follow the ``ergo-reference-trace-v1`` format: ``index.json`` maps each stream (``decoder_output_layer_3``,
``k_cache_layer_3``, ``logits``, ...) to a safetensors file with token positions as rows. The 218-token trace
covers all 64 layers and the head; the 15,360-token long-document trace covers layers 0-3 in three
production-size chunks.

A ``Prefill`` built with ``moe_chunks`` > 1 also holds one token buffer and one chunk metadata per chunk of the largest
grouped forward (``ErgoModel.prefill_forward_group``); a smaller group uses the leading ones. ``capture_group_traces``
captures one trace per group size, each reading its size's leading buffers.
"""

import json
import os
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tt.mla.rope import write_chunk_metadata
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_fabric_router_config
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS
from models.demos.ergo_d_p.tt.model import ErgoModel, allocate_chunk_metadata
from models.demos.ergo_d_p.tt.rope import build_indexed_rope
from models.demos.ergo_d_p.tt.runners.adapters.ergo import ErgoModelConfig
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import allocate_kv_cache
from models.demos.gpt_oss_d_p.tt.ccl import CCLManager
from models.demos.gpt_oss_d_p.utils.general_utils import get_default_num_links

MODEL_DIR = Path(os.environ.get("ERGO_MODEL_PATH", "/mnt/weka/model-cache/scratch/amazon-fmr/Ergo-bf16"))
DSPARK_DIR = Path(os.environ.get("ERGO_DSPARK_PATH", "/mnt/weka/model-cache/scratch/amazon-fmr/Ergo-dspark"))
TRACE_DIR = Path(os.environ.get("ERGO_TRACE", "/mnt/weka/model-cache/scratch/ergo-prefill-ref/trace-218"))
LONG_TRACE_DIR = Path(os.environ.get("ERGO_LONG_TRACE", "/mnt/weka/model-cache/scratch/ergo-prefill-ref/longdoc-15k"))
CACHE_ROOT = Path(os.environ.get("ERGO_PREFILL_CACHE", "/mnt/weka/model-cache/scratch/ergo-prefill"))
TTFT_DOC = Path(os.environ.get("ERGO_TTFT_DOC", "/mnt/weka/model-cache/scratch/ergo-prefill-ref/ttft-doc/ids.json"))

PCC_GATE = 0.99
MESH_SHAPE = (4, 8)
# The runner's fabric mode: 1d_ring on torus galaxies, 1d on a galaxy without wraparound links.
RING_FABRIC = os.environ.get("PREFILL_FABRIC_MODE", "1d_ring") == "1d_ring"
DEVICE_PARAMS = {
    "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING if RING_FABRIC else ttnn.FabricConfig.FABRIC_1D,
    "fabric_router_config": create_fabric_router_config(ErgoModelConfig.FABRIC_PAYLOAD_SIZE),
}
TOPOLOGY = ttnn.Topology.Ring if RING_FABRIC else ttnn.Topology.Linear
CHUNK_SIZE = PREFILL_CHUNK_TOKENS
# GLM-5.3 prefill's trace region size.
TRACE_REGION_SIZE = 512 * 1024 * 1024
TRACE_DEVICE_PARAMS = {**DEVICE_PARAMS, "trace_region_size": TRACE_REGION_SIZE}


def trace_streams(trace_dir: Path, names: list[str]) -> dict[str, torch.Tensor]:
    index = json.loads((trace_dir / "index.json").read_text())["merged_streams"]
    out = {}
    for name in names:
        with safe_open(str(trace_dir / index[name]["path"]), framework="pt") as fh:
            out[name] = fh.get_tensor(name)
    return out


def num_tokens(trace_dir: Path) -> int:
    return json.loads((trace_dir / "index.json").read_text())["num_tokens"]


def layer_input_name(layer_idx: int) -> str:
    return "decoder_input_layer_0" if layer_idx == 0 else f"decoder_output_layer_{layer_idx - 1}"


def pcc(name: str, reference: torch.Tensor, output: torch.Tensor) -> float:
    """PCC of ``output`` vs ``reference``, logged with max-abs error as a sanity flag."""
    value = float(comp_pcc(reference.float(), output.float(), 0.0)[1])
    err = (reference.float() - output.float()).abs().max().item()
    logger.info(f"[ergo-pf] {name} pcc={value:.5f} max_abs_err={err:.4g} ref_max={reference.abs().max().item():.4g}")
    return value


def position_pccs(name: str, reference: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    """PCC of each position (row) of ``output`` vs ``reference``; logs the lowest and its position."""
    ref = reference.float() - reference.float().mean(-1, keepdim=True)
    out = output.float() - output.float().mean(-1, keepdim=True)
    per_row = (ref * out).sum(-1) / (ref.norm(dim=-1) * out.norm(dim=-1)).clamp_min(1e-30)
    worst = int(per_row.argmin())
    logger.info(f"[ergo-pf] {name} min_position_pcc={per_row[worst]:.5f} at position {worst}")
    return per_row


class Prefill:
    """Mesh-wide prefill state: CCL manager, indexed RoPE, chunk metadata and a ``cache_layers``-layer KV cache."""

    def __init__(self, mesh_device, config, n_tokens, cache_layers, chunk_size=CHUNK_SIZE, num_users=1, moe_chunks=1):
        self.mesh_device = mesh_device
        self.config = config
        self.rows, self.cols = tuple(mesh_device.shape)
        self.chunk_size = chunk_size
        self.n_chunks = -(-n_tokens // chunk_size)
        # The sliding ring SDPA's two-halo gather buffer must stay shorter than the cache.
        self.max_seq_len = (self.n_chunks + 2) * chunk_size
        self.ccl = CCLManager(mesh_device, num_links=get_default_num_links(mesh_device), topology=TOPOLOGY)
        self.rope = build_indexed_rope(
            mesh_device,
            head_dim=config.head_dim,
            theta=config.rope_theta,
            max_seq_len=self.max_seq_len,
            chunk_size=chunk_size,
        )
        self.kv = allocate_kv_cache(
            mesh_device,
            num_layers=cache_layers,
            max_seq_len=self.max_seq_len,
            num_users=num_users,
            head_dim=config.head_dim,
        )
        self.metadata = allocate_chunk_metadata(mesh_device)
        self.slot_start = (0, 0)
        empty = self._host_tokens(torch.zeros(0, dtype=torch.int32), 0)
        self.tokens = ttnn.to_device(empty, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.group_tokens = [
            ttnn.to_device(empty, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for _ in range(moe_chunks if moe_chunks > 1 else 0)
        ]
        self.group_metadata = [allocate_chunk_metadata(mesh_device) for _ in self.group_tokens]
        self.group_slot_starts = [(0, 0)] * len(self.group_tokens)

    def chunks(self, n_tokens):
        """``(start, end)`` of each chunk's real tokens."""
        return [(a, min(a + self.chunk_size, n_tokens)) for a in range(0, n_tokens, self.chunk_size)]

    def write_metadata(self, start: int, end: int, slot: int = 0) -> None:
        """Point the chunk metadata at real tokens ``[start, end)`` of KV slot ``slot``."""
        self.slot_start = (slot, start)
        write_chunk_metadata(
            self.metadata,
            (slot, start, end),
            hf_config=self.config,
            mesh_device=self.mesh_device,
            chunk_size_global=self.chunk_size,
        )

    def write_group(self, ids: torch.Tensor | None, chunks: list[tuple[int, int]], slot: int = 0) -> list[PrefillChunk]:
        """Chunk k ``(start, end)`` of a grouped forward into group metadata k and, unless ``ids`` is None (a forward
        fed its residual stream), group token buffer k; returns the group for ``ErgoModel.write_group_padding``."""
        assert 1 < len(chunks) <= len(self.group_tokens), f"groups hold 2-{len(self.group_tokens)} chunks, got {chunks}"
        for k, (start, end) in enumerate(chunks):
            if ids is not None:
                ttnn.copy_host_to_device_tensor(self._host_tokens(ids, start), self.group_tokens[k])
            write_chunk_metadata(
                self.group_metadata[k],
                (slot, start, end),
                hf_config=self.config,
                mesh_device=self.mesh_device,
                chunk_size_global=self.chunk_size,
            )
            self.group_slot_starts[k] = (slot, start)
        return [PrefillChunk(slot, start, end) for start, end in chunks]

    def shard_rows(self, x: torch.Tensor, start: int, tp_sharded: bool = False) -> ttnn.Tensor:
        """Rows ``[start, start + chunk)`` of ``x`` [T, H] (zero-padded) split over the SP rows, and its columns over
        the TP columns if ``tp_sharded`` (the residual stream's layout), else whole on every column."""
        chunk = torch.zeros(self.chunk_size, x.shape[-1])
        rows = x[start : start + self.chunk_size]
        chunk[: rows.shape[0]] = rows.float()
        return ttnn.from_torch(
            chunk.reshape(self.rows, 1, self.chunk_size // self.rows, -1),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device, mesh_shape=(self.rows, self.cols), dims=(0, 3 if tp_sharded else None)
            ),
        )

    def _host_tokens(self, ids: torch.Tensor, start: int) -> ttnn.Tensor:
        """Host uint32 ids ``[start, start + chunk)`` of ``ids`` (zero-padded), split over the SP rows."""
        chunk = torch.zeros(self.chunk_size, dtype=torch.int32)
        part = ids[start : start + self.chunk_size]
        chunk[: part.shape[0]] = part.to(torch.int32)
        return ttnn.from_torch(
            chunk.reshape(self.rows, 1, self.chunk_size // self.rows),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=(self.rows, self.cols), dims=(0, None)),
        )

    def shard_tokens(self, ids: torch.Tensor, start: int) -> ttnn.Tensor:
        """One chunk of token ids copied into the persistent token buffer a captured trace reads."""
        ttnn.copy_host_to_device_tensor(self._host_tokens(ids, start), self.tokens)
        return self.tokens

    def gather_rows(self, t: ttnn.Tensor, tp_sharded: bool = False) -> torch.Tensor:
        """One chunk back to host [chunk, H]: rows from each SP row, columns concatenated if TP-sharded."""
        shards = ttnn.get_device_tensors(t)
        cols = range(self.cols) if tp_sharded else range(1)
        rows = [
            torch.cat([ttnn.to_torch(shards[r * self.cols + c]).float() for c in cols], dim=-1).reshape(
                -1, t.shape[-1] * len(cols)
            )
            for r in range(self.rows)
        ]
        return torch.cat(rows)


def capture_chunk_trace(model: ErgoModel, prefill: Prefill) -> ttnn.Tensor:
    """Capture embed + forward of one chunk from ``prefill``'s token and metadata buffers into
    ``model.trace_controller``, which replays it; returns the output the replays write."""
    mesh_device = prefill.mesh_device
    programs = mesh_device.num_program_cache_entries()
    model.trace_controller.begin_capture()
    out = model.prefill_forward(
        model.embed(prefill.tokens), prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start
    )
    model.trace_controller.end_capture()
    ttnn.synchronize_device(mesh_device)
    logger.info(
        f"[ergo-pf] captured {len(model.layers)}-layer chunk trace in {model.trace_controller.num_segments} segments: "
        f"{trace_region_mb(mesh_device):.1f} of {TRACE_REGION_SIZE / 2**20:.0f} MB, "
        f"{mesh_device.num_program_cache_entries() - programs} programs compiled"
    )
    return out


def capture_group_traces(model: ErgoModel, prefill: Prefill) -> dict[int, list[ttnn.Tensor]]:
    """Capture embed + grouped forward of each group size, smallest first, from ``prefill``'s leading group buffers
    into ``model.group_trace_controllers``; returns each size's outputs the replays write, one per chunk."""
    mesh_device = prefill.mesh_device
    outs = {}
    for size, controller in model.group_trace_controllers.items():
        programs = mesh_device.num_program_cache_entries()
        controller.begin_capture()
        outs[size] = model.prefill_forward_group(
            [model.embed(tokens) for tokens in prefill.group_tokens[:size]],
            prefill.rope,
            prefill.kv,
            prefill.group_metadata[:size],
            prefill.group_slot_starts[:size],
        )
        controller.end_capture()
        ttnn.synchronize_device(mesh_device)
        logger.info(
            f"[ergo-pf] captured {len(model.layers)}-layer {size}-chunk trace in {controller.num_segments} segments: "
            f"traces so far {trace_region_mb(mesh_device):.1f} of {TRACE_REGION_SIZE / 2**20:.0f} MB, "
            f"{mesh_device.num_program_cache_entries() - programs} programs compiled"
        )
    return outs


def dram_mb(mesh_device) -> dict:
    """One chip's DRAM in use, free and largest free block, in MB."""
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    return {
        "allocated_mb": round(view.total_bytes_allocated_per_bank * view.num_banks / 2**20, 1),
        "free_mb": round(view.total_bytes_free_per_bank * view.num_banks / 2**20, 1),
        "largest_free_mb": round(view.largest_contiguous_bytes_free_per_bank * view.num_banks / 2**20, 1),
    }


def trace_region_mb(mesh_device) -> float:
    """MB of one chip's trace region in use."""
    region = ttnn.get_memory_view(mesh_device, ttnn.BufferType.TRACE)
    return region.total_bytes_allocated_per_bank * region.num_banks / 2**20
