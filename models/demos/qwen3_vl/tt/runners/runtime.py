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

Images: the engine lists, per chunk, the media items it holds (``media_refs``: ``MediaRef(chunk_index, start_pos,
end_pos, media_key)``). Each item's value (:mod:`models.demos.qwen3_vl.multimodal.format`: grid, embeddings, deepstack
features), written by the media service, is read from the media embedding store in one batch and spliced into the
prompt at its ``<|image_pad|>`` run; the rope delta of the grids goes into the slot record for decode. A chunk whose
media cannot be served fails its request only (``chunk_failed`` on the layer sink, or on the failure sink the runner
registers when layer acks go over D2H); its layers are still reported and nothing is computed or migrated for it.

A chunk may start past 0 (``actual_start > 0``): the engine asks for ``[matched, end)`` when the decode already holds
the prompt's first ``matched`` positions (prefix reuse). Those positions came from this prefill's previous request on
the slot, so the runtime keeps each slot's last prompt (ids and media refs) and recomputes the whole prompt from it;
only the KV of ``[matched, end)`` is migrated. A prefix this prefill never saw (decode-generated tokens) fails.

Limits of this version: ``chunk_size`` = ``max_seq_len`` (4096 covers every prompt), so a request's new tokens are one
chunk and an image is never split across chunks; a reused prefix is recomputed, not read back from the cache.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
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


class MediaError(ValueError):
    """A media ref this runtime cannot serve (not a run of image tokens, missing or malformed value)."""


class TtQwen3VLPrefillRuntime:
    def __init__(self, *, mesh_device, prefill, config: RuntimeConfig, warm_lengths=(), media_reader=None):
        self.media_reader = media_reader  # models.common.multimedia_store reader, or None (text only)
        self.mesh_device = mesh_device
        self.prefill = prefill  # models.demos.qwen3_vl.tt.prefill.Qwen3VLPrefill
        self.config = config
        self.warm_lengths = tuple(warm_lengths)
        self.block = prefill.block_size
        self._sink = None
        self._failure_sink = None
        self._host_ids = None
        self._slot_host = None
        self._history = {}  # slot -> (prompt ids [0, end) int32, media refs of [0, end))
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
        self._sink = self._failure_sink = sink

    def set_chunk_failure_sink(self, sink) -> None:
        """Where ``chunk_failed`` goes when the layer acks do not travel through ``set_layer_completion_sink``."""
        self._failure_sink = sink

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
        media_refs = unused.pop("media_refs", None) or ()
        if unused:
            raise NotImplementedError(f"qwen3_vl_8b prefill: unsupported chunk inputs {sorted(unused)}")
        s, n = int(actual_start), int(actual_end)
        try:
            return self._prefill_chunk(input_tensor, kv_cache, slot_id, s, n, media_refs)
        except MediaError as e:
            if self._failure_sink is None:
                raise
            self._history.pop(slot_id, None)
            logger.error(f"[qwen3_vl_8b] failing slot {slot_id} chunk [{s}, {n}): {e}")
            self._failure_sink.chunk_failed(slot_id, actual_start, actual_end)
            if self._sink is not None:
                self._sink.layers_completed(0, kv_cache.num_layers, slot_id, actual_start, actual_end)
            return None

    def _prefill_chunk(self, input_tensor, kv_cache, slot_id, s, n, media_refs):
        actual_start, actual_end = s, n
        t0 = time.perf_counter()
        new_ids = self._ids_for(input_tensor, n - s)[0]
        refs = list(media_refs)
        if s > 0:
            prev = self._history.get(slot_id)
            if prev is None or len(prev[0]) < s:
                raise MediaError(
                    f"qwen3_vl_8b: chunk [{s}, {n}) of slot {slot_id} resumes a prefix of {s} positions, but this prefill "
                    f"computed only {0 if prev is None else len(prev[0])} of that slot's last prompt"
                )
            kept = [r for r in prev[1] if int(r.end_pos) <= s]
            if any(int(r.start_pos) < s < int(r.end_pos) for r in prev[1]):
                raise MediaError(f"qwen3_vl_8b: the reused prefix of {s} positions ends inside an image")
            refs = kept + refs  # the engine's refs name every item overlapping [s, n)
            ids = torch.cat([prev[0][:s], new_ids])[None]
        else:
            ids = new_ids[None]
        self._history[slot_id] = (ids[0].clone(), refs)
        image_kw, media_ms = {}, 0.0
        if refs:
            tm = time.perf_counter()
            image_kw = self._media_inputs(refs, ids[0], 0, n)
            media_ms = (time.perf_counter() - tm) * 1e3
        res = self.prefill.prefill(ids[0].long(), n_prefill=n, **image_kw)
        t1 = time.perf_counter()
        kv_table.write_slot_params(self.mesh_device, kv_cache, slot_id, res.rope_delta, self._slot_host)
        self._export(kv_cache, slot=slot_id, n=n)
        if self._sink is not None:
            self._sink.layers_completed(0, kv_cache.num_layers, slot_id, actual_start, actual_end)
        self.last_timing = dict(
            prefill_ms=(t1 - t0) * 1e3,
            export_enqueue_ms=(time.perf_counter() - t1) * 1e3,
            model_prefill_ms=res.timings.get("prefill_s", 0.0) * 1e3,
            tokens=n,
            reused=s,
            images=len(refs),
            image_tokens=res.n_image_tokens,
            media_fetch_ms=media_ms,
            rope_delta=res.rope_delta,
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

    # --- media -------------------------------------------------------------------------------------------------
    def _media_inputs(self, refs, ids, actual_start, actual_end) -> dict:
        """``prefill`` kwargs of a chunk's images: the grids and (embeddings, deepstack) in prompt order, from one
        batched read of the media store. Each ref must lie inside the chunk on a run of ``<|image_pad|>`` tokens."""
        from models.common.multimedia_store.reader import FetchRequest
        from models.demos.qwen3_vl.multimodal import format as media_format

        if self.media_reader is None:
            raise MediaError("an image request, but this prefill has no media store (PREFILL_MEDIA_STORE_MASTER)")
        image_token = int(self.prefill.hf_config.image_token_id)
        refs = sorted(refs, key=lambda r: int(r.start_pos))
        prev = actual_start
        for r in refs:
            s, e = int(r.start_pos), int(r.end_pos)
            if not (prev <= s < e <= actual_end):
                raise MediaError(
                    f"media [{s}, {e}) is not inside the chunk [{actual_start}, {actual_end}) after {prev}"
                )
            run = ids[s - actual_start : e - actual_start]
            if not bool((run == image_token).all()):
                raise MediaError(f"media [{s}, {e}) is not a run of image tokens ({image_token})")
            prev = e
        values = self.media_reader.fetch_batch([FetchRequest(bytes(r.media_key)) for r in refs])
        grids, blocks = [], []
        for r, v in zip(refs, values):
            if isinstance(v, Exception):
                raise MediaError(f"media {bytes(r.media_key).hex()[:16]}: {v!r}")
            try:
                header, rows = media_format.parse(v)
            except ValueError as e:
                raise MediaError(f"media {bytes(r.media_key).hex()[:16]}: {e}") from None
            if header.n_tokens != int(r.end_pos) - int(r.start_pos):
                raise MediaError(
                    f"media {bytes(r.media_key).hex()[:16]}: {header.n_tokens} rows for a span of "
                    f"{int(r.end_pos) - int(r.start_pos)}"
                )
            grids.append(header.grid_thw)
            # A value in this host's segment is a view into it: copy the rows out before the next fetch.
            blocks.append(torch.from_numpy(rows.astype(np.int16, copy=True)).view(torch.bfloat16))
        n_blocks = {b.shape[0] for b in blocks}
        if len(n_blocks) != 1:
            raise MediaError(f"images with different deepstack depths {sorted(n_blocks)}")
        cat = [torch.cat([b[i] for b in blocks], 0) for i in range(n_blocks.pop())]
        return {
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
            "image_embeds": (cat[0], cat[1:]),
        }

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
