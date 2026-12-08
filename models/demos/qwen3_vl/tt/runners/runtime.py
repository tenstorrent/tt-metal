# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The Qwen3-VL-8B prefill runtime the common prefill runner drives (``ADDING_A_PREFILL_MODEL.md`` section 2).

One (1, 4) column, one rank. Per chunk:
  1. prefill of the chunk's tokens on the model's own single-user paged cache (``Qwen3VLPrefill.prefill``);
  2. publish in the d-gen form: every layer's K / V rows ``[0, actual_end)`` copied on device into the engine-owned
     migration cache (``kv_table``, ``update_padded_kv_cache``), then the slot record (M-RoPE delta);
  3. one layer-completion record for the chunk (all 36 layers) once 2 is enqueued.
The LM head output is unused: decode feeds the prompt tail itself (tt-d-gen ``recurrent_state``: the prefill stops at
the last whole ``kv_block_size`` block below the prompt end).

Limits of this version: a request is one chunk (``actual_start == 0``; ``chunk_size`` 4096 covers every prompt);
text only (image requests need the encoder service and media refs).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import torch
from loguru import logger

import ttnn
from models.demos.qwen3_vl.tt.runners import kv_table


@dataclass
class RuntimeConfig:
    """The fields the runner reads off ``runtime.config``."""

    chunk_size: int
    max_seq_len: int
    num_users: int
    first_layer_idx: int = 0
    num_layers: int = 36
    is_first_rank: bool = True
    is_last_rank: bool = True
    use_trace: bool = False


class TtQwen3VLPrefillRuntime:
    def __init__(self, *, mesh_device, prefill, config: RuntimeConfig, warm_lengths=()):
        self.mesh_device = mesh_device
        self.prefill = prefill  # models.demos.qwen3_vl.tt.prefill.Qwen3VLPrefill
        self.config = config
        self.warm_lengths = tuple(warm_lengths)
        self.block = prefill.block_size
        self._sink = None
        self._host_ids = None
        self._slot_host = None
        self.last_timing = {}

    # --- runner contract ---------------------------------------------------------------------------------------
    def compile(self, kv_caches) -> None:
        """Warm every prefill length bucket in ``warm_lengths`` (and the publish programs: one per layer row)."""
        t0 = time.perf_counter()
        self._slot_host = torch.zeros(
            kv_caches.num_layers * kv_caches.num_users, kv_table.SLOT_WORDS, dtype=torch.int32
        )
        for n in self.warm_lengths or (128,):
            n = min(int(n), self.config.max_seq_len)
            ids = torch.full((n,), 151643, dtype=torch.long)
            self.prefill.prefill(ids, n_prefill=n)
            self._export(kv_caches, slot=0, n=n)
        ttnn.synchronize_device(self.mesh_device)
        logger.info(
            f"[qwen3_vl_8b] compiled: {self.config.num_users} slot(s) x {self.config.max_seq_len} tokens, "
            f"{kv_caches.num_layers} layers, warm lengths {self.warm_lengths or (128,)} in {time.perf_counter() - t0:.1f} s"
        )

    def make_chunk_input(self, token_ids):
        ids = torch.as_tensor(token_ids, dtype=torch.int32).reshape(1, -1)
        dev = ttnn.from_torch(
            ids,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        self._host_ids = (dev, ids)
        return dev

    def set_layer_completion_sink(self, sink) -> None:
        self._sink = sink

    def prefill_chunk(
        self,
        input_tensor,
        kv_cache,
        *,
        slot_id,
        actual_start,
        actual_end,
        request_id=0,
        d2h_service=None,
        metadata_msg=None,
        **unused,
    ):
        del request_id, d2h_service, metadata_msg
        if unused:
            raise NotImplementedError(f"qwen3_vl_8b prefill: unsupported chunk inputs {sorted(unused)}")
        if actual_start != 0:
            raise NotImplementedError(
                f"qwen3_vl_8b: chunk [{actual_start}, {actual_end}) of slot {slot_id} resumes a request; this runtime "
                "prefills a request in one chunk"
            )
        n = int(actual_end)
        t0 = time.perf_counter()
        ids = self._ids_for(input_tensor, n)
        res = self.prefill.prefill(ids[0].long(), n_prefill=n)
        t1 = time.perf_counter()
        kv_table.write_slot_params(self.mesh_device, kv_cache, slot_id, 0, self._slot_host)
        self._export(kv_cache, slot=slot_id, n=n)
        if self._sink is not None:
            self._sink.layers_completed(0, kv_cache.num_layers, slot_id, actual_start, actual_end)
        self.last_timing = dict(
            prefill_ms=(t1 - t0) * 1e3,
            export_enqueue_ms=(time.perf_counter() - t1) * 1e3,
            model_prefill_ms=res.timings.get("prefill_s", 0.0) * 1e3,
            tokens=n,
        )
        logger.info(
            "[qwen3_vl_8b] PREFILL "
            + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.last_timing.items())
        )
        return None  # one rank: the published caches are the output

    # --- KV chunk table ----------------------------------------------------------------------------------------
    def kv_migration_stages(self, kv_cache, first_layer_idx=None, num_my_layers=None):
        return kv_table.migration_stages(kv_cache)

    def build_kv_chunk_table(self, kv_cache, path, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None):
        if stage_layouts is None:
            stage_layouts = kv_table.local_layouts(self.mesh_device, kv_cache, self.mesh_device.dram_grid_size().x)
        table = kv_table.build_table(
            stage_layouts=stage_layouts,
            num_users=kv_cache.num_users,
            max_seq_len=kv_cache.max_seq_len,
            head_dim=kv_cache.head_dim,
            num_layers=kv_cache.num_layers,
        )
        ttnn.experimental.disaggregation.export_to_protobuf_file(table, path)
        logger.info(f"[qwen3_vl_8b] KV chunk table -> {path} (17 configs, entries {table.total_entries()})")
        return path

    # --- internals ---------------------------------------------------------------------------------------------
    def _ids_for(self, input_tensor, n):
        if self._host_ids is not None and self._host_ids[0] is input_tensor:
            return self._host_ids[1][:, :n]
        host = ttnn.to_torch(ttnn.get_device_tensors(input_tensor)[0]).reshape(1, -1)
        return host[:, :n].to(torch.int32)

    def _export(self, kv, *, slot, n):
        """Copy positions [0, n) of every layer's K / V from the model's paged cache (blocks 0.. of the identity page
        table) into ``slot`` of the migration cache. update_padded_kv_cache writes a power-of-two window that divides
        the cache length; rows past n are stale rows at positions the migration never reads."""
        w = max(32, 1 << (int(n) - 1).bit_length())
        assert w <= kv.max_seq_len, (n, w)
        nb = w // self.block
        for layer, (k_src, v_src) in enumerate(self.prefill.kv_cache):
            for src, dst in ((k_src, kv.k), (v_src, kv.v)):
                hd = int(src.shape[-1])
                for j in range(kv.kv_heads_per_chip):
                    blk = ttnn.slice(src, [0, j, 0, 0], [nb, j + 1, self.block, hd])
                    x = ttnn.reshape(blk, [1, 1, nb * self.block, hd])
                    if x.dtype != ttnn.bfloat8_b:
                        y = ttnn.typecast(x, ttnn.bfloat8_b)
                        if x is not blk:
                            ttnn.deallocate(x)
                        x = y
                    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                        dst,
                        x,
                        slot_idx=slot,
                        layer_idx=layer * kv.kv_heads_per_chip + j,
                        num_layers=kv.num_rows,
                        kv_actual_global=0,
                        cluster_axis=0,
                    )
                    ttnn.deallocate(x)
                    if blk is not x and blk.is_allocated():
                        ttnn.deallocate(blk)


def warm_lengths_from_env(default="128,256,512,1024,2048") -> list[int]:
    return [int(v) for v in os.environ.get("QWEN3_VL_PREFILL_WARM", default).split(",") if v.strip()]
