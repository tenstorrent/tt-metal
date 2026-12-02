# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ssport (12-02): the prefill RUNNER with the compute done REMOTELY by ssinghal's release-0.25.0 prefill (its vLLM server
on another galaxy, ``SSPORT_REMOTE=<host>``), everything else ours: tt-d-gen's H2D chunks, the export caches in the ring's
contract (``kv_export.py``), the KV chunk table, the per-layer acks and the KV Manager migration are unchanged.

Per chunk the runner keeps the slot's token ids; chunks are HELD (not acked) until a flush, so several chunks -- of one
burst or of several slots -- become ONE remote prefill call per slot, issued concurrently (the remote server batches the
slots over its mesh-row lanes and continues each prompt from its own prefix cache). A flush happens on a burst's last chunk
(tt-d-gen ``mark_last_chunk``) or when SSPORT_HOLD chunks are held (must stay below tt-d-gen's chunk FIFO, max(8, 4 x
max_slots), or the engine stops sending). Per slot the remote returns the export rows [lo, E) -- entries / index keys of
the KV sources (2, 8, 14 at ratio 2; 20 at ratio 1) and the window rings (last 128 tokens before E) of every layer -- which
are written with the export's own writers (CP2 chip-major included), then every held chunk is acked, in FIFO order.

Why the acks are held: tt-d-gen's PrefillReader ships a layer's rows to the decode ring as soon as that layer's ack for a
migrating chunk arrives (prefill_reader.hpp), so an ack must never precede its rows.

The remote side is ``ssport/hook`` (a sitecustomize in the server image): ``REG`` a prompt key + the first row wanted,
POST /v1/completions (token ids, max_tokens 1), ``TAKE`` the rows the hook extracted from its pool right after that
request's prefill (``engine_client.py``).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.prefix_reuse import split_slot_word

from ..kv_export import (
    HEAD_DIM,
    INDEX_HEAD_DIM,
    RING,
    TILE,
    _write_entry_rows,
    _write_window,
    cp2_split,
    index_split_chunk,
)
from ..runtime import V41PrefillRuntime
from .engine_client import EngineClient
from .row_store import SOURCES, RowStore

HOLD = int(os.environ.get("SSPORT_HOLD", "6"))
PIECE = int(os.environ.get("SSPORT_WRITE_PIECE", "4096"))  # entry rows per export write (one program shape per piece)


class _RmWriter:
    """TtCSA's unified-cache RM writer (``_write_rm`` + its helpers) without an attention module: what the export's own
    ``_write_window`` / ``_write_entry_rows`` call on ``attn``."""

    def __init__(self, sp_factor: int, sp_axis: int = 0):
        from models.demos.deepseek_v3_d_p.tt.v4.attention.csa import TtCSA

        self.sp_factor, self.sp_axis = int(sp_factor), int(sp_axis)
        self._T = TtCSA

    def _write_rm(self, cache, block_tile, batch_idx, row):
        H = int(block_tile.shape[2])
        assert row + H <= int(cache.shape[2]), (row, H, cache.shape)
        piece = self._T._piece_rows(H, row, int(cache.shape[2]))
        self._T._write_rm_pieces(self, cache, self._T._rm_pieces(self, block_tile, piece, cache.dtype), batch_idx, row)


class SsRemoteRuntime(V41PrefillRuntime):
    """The ``V41PrefillRuntime`` surface the generic runner calls, without a local model: the export allocation, KV table and
    migration stages are inherited (``V41PrefillRuntime.__init__`` is NOT called -- it builds the model)."""

    def __init__(self, mesh_device, cfg, *, chunk_size, max_seq_len, num_users=1, sp_axis=0, tp_axis=1, remote=None):
        self.mesh_device, self.cfg = mesh_device, cfg
        self.config = SimpleNamespace(
            is_first_rank=True,
            is_last_rank=True,
            use_trace=False,
            num_users=num_users,
            chunk_size=int(chunk_size),
            max_seq_len=int(max_seq_len),
            mesh_shape=tuple(mesh_device.shape),
            first_layer_idx=0,
            num_layers=int(cfg.n_layers),
        )
        self.chunk_size, self.max_seq_len, self.num_users = int(chunk_size), int(max_seq_len), int(num_users)
        self.sp_axis, self.tp_axis = sp_axis, tp_axis
        self.mesh_shape = tuple(mesh_device.shape)
        self.num_layers = int(cfg.n_layers)
        self._ack = None
        self._request_id = 0
        self._reuse_table = None
        self.toks = [[] for _ in range(self.num_users)]  # per slot: the burst's token ids so far
        self.done = [0] * self.num_users  # per slot: export rows written up to (tokens)
        self.held = []  # FIFO of (slot, start, end, last, request_id)
        self.writer = _RmWriter(int(self.mesh_shape[sp_axis]), sp_axis)
        self.client = EngineClient(remote or os.environ["SSPORT_REMOTE"])
        self.pool = ThreadPoolExecutor(max_workers=max(4, self.num_users))
        self.stats = dict(flushes=0, chunks=0, remote_s=0.0, write_s=0.0, stored_rows=0, remote_rows=0)
        # entry writes start on whole 32-row tiles, or (CP2) on whole 2 x index_split_chunk() blocks: ALIGN tokens at ratio 2
        self.align = 2 * (2 * index_split_chunk() if cp2_split() else TILE)
        grid = int(os.environ.get("SSPORT_STORE_GRID", str(max(self.chunk_size, self.align))))
        assert grid % self.align == 0, f"SSPORT_STORE_GRID {grid} must be a multiple of {self.align}"
        self.store = RowStore(grid, int(float(os.environ.get("SSPORT_STORE_GB", "64")) * 2**30))
        assert HOLD < max(8, 4 * self.num_users), f"SSPORT_HOLD {HOLD} must stay below tt-d-gen's chunk FIFO"
        logger.info(
            f"[ssport] remote prefill {self.client.desc()}: {self.num_users} slot(s), chunk {self.chunk_size}, hold {HOLD}, "
            f"CP2 {cp2_split()}"
        )

    # ---- what the generic runner calls -------------------------------------------------------------------------------
    def compile(self, kv_caches) -> None:
        kv_caches.zero_all()
        ttnn.synchronize_device(self.mesh_device)
        self.client.ping()
        logger.info("[ssport] compiled (no local model; the export zeroed; remote reachable)")

    def on_services_ready(self, kv_caches) -> None:
        return None

    def release(self) -> None:
        self.pool.shutdown(wait=False)

    def make_chunk_input(self, token_ids: list):
        return list(token_ids)

    def set_layer_ack_channel(self, channel) -> None:
        self._ack = lambda layer_idx: channel.inject(1)

    def set_layer_completion_sink(self, sink) -> None:
        self._ack = lambda layer_idx: sink(layer_idx, self._request_id)

    def set_reuse_table(self, table) -> None:
        self._reuse_table = table

    def flush_acks(self) -> None:
        return None

    def tail_hidden_row(self, tail_out, row: int):
        raise NotImplementedError("V4.1's first token comes from the ring's replay of the prompt tail")

    def _token_ids_from_device(self, input_tensor) -> list:
        full = ttnn.to_torch(
            input_tensor,
            mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh_device, mesh_shape=self.mesh_shape, dims=(0, 1)),
        )
        return full[:, 0, :].reshape(-1).to(torch.int64).tolist()

    def prefill_chunk(self, input_tensor, kv_caches, *, metadata_msg=None, **kwargs):
        try:
            return self._prefill_chunk(input_tensor, kv_caches, **kwargs)
        finally:
            if metadata_msg is not None:
                ttnn.deallocate(metadata_msg)

    def _prefill_chunk(
        self,
        input_tensor,
        kv_caches,
        *,
        slot_id,
        actual_start,
        actual_end,
        request_id=0,
        d2h_service=None,
        record_dev=None,
        warmup=False,
    ):
        if warmup:
            return None
        slot, last = split_slot_word(int(slot_id))
        s, e = int(actual_start), int(actual_end)
        assert 0 <= slot < self.num_users, (slot, self.num_users)
        self._request_id = int(request_id)
        if e > s:
            ids = input_tensor if isinstance(input_tensor, list) else self._token_ids_from_device(input_tensor)
            if s == 0:
                self.toks[slot], self.done[slot] = [], 0
                kv_caches.zero_slot(slot)
            if len(self.toks[slot]) != s:
                # tt-d-gen re-submits from align_down(prompt_start): keep the ids up to s (they are the same prompt)
                assert len(self.toks[slot]) > s, (slot, len(self.toks[slot]), s)
                self.toks[slot] = self.toks[slot][:s]
                self.done[slot] = min(self.done[slot], s)
            self.toks[slot].extend(int(v) for v in ids[: e - s])
        self.held.append((slot, s, e, bool(last), int(request_id)))
        self.stats["chunks"] += 1
        if last or len(self.held) >= HOLD:
            self._flush(kv_caches)
        return None

    # ---- the flush: one remote call per slot, the rows written, the held chunks acked in order ------------------------
    def _flush(self, kv_caches) -> None:
        t0 = time.time()
        want = {}  # slot -> end of its furthest held chunk
        for slot, s, e, _, _ in self.held:
            if e > s:
                want[slot] = max(want.get(slot, 0), e)
        local, start = {}, {}
        for slot, E in want.items():
            lo = (
                self.done[slot] // self.align
            ) * self.align  # a mid-burst flush restarts on the write grid (rows re-sent)
            if E <= self.done[slot]:
                continue
            if lo == 0:
                B, blocks = self.store.match(self.toks[slot], E)
                if B:
                    local[slot] = RowStore.concat(blocks, 0, B)
                    lo = B
            start[slot] = lo
        calls = {
            slot: self.pool.submit(self.client.prefill_rows, self.toks[slot][: want[slot]], lo, want[slot])
            for slot, lo in start.items()
        }
        for slot, part in local.items():  # the stored prefix goes in while the remote computes
            self._write_blob(kv_caches, slot, part)
            self.stats["stored_rows"] += int(part["hi"])
        blobs = {}
        for slot, f in calls.items():
            try:
                blobs[slot] = f.result()
            except (
                Exception
            ) as e:  # 12-02: one remote failure must not kill the runner -- retry the slot once from row 0, no store
                logger.warning(
                    f"[ssport] slot {slot}: remote rows [{start[slot]}, {want[slot]}) failed ({str(e)[:300]}); retrying from 0"
                )
                local.pop(slot, None)
                start[slot] = 0
                blobs[slot] = self.client.prefill_rows(self.toks[slot][: want[slot]], 0, want[slot])
        t1 = time.time()
        for slot, blob in blobs.items():
            self._write_blob(kv_caches, slot, blob)
            self.done[slot] = int(blob["hi"])
            self.stats["remote_rows"] += int(blob["hi"]) - int(blob["lo"])
            self.store.put(self.toks[slot], int(blob["lo"]), int(blob["hi"]), blob)
        ttnn.synchronize_device(self.mesh_device)
        t2 = time.time()
        n = len(self.held)
        for slot, s, e, last, rid in self.held:
            self._request_id = rid
            if self._reuse_table is not None:
                self._reuse_table.set(slot, 0)
            if self._ack is not None:
                for L in range(self.num_layers):
                    self._ack(L)
        self.held = []
        t3 = time.time()
        self.stats["flushes"] += 1
        self.stats["remote_s"] += t1 - t0
        self.stats["write_s"] += t2 - t1
        logger.info(
            f"[ssport] flush {n} chunk(s), slots {sorted(want)} -> rows "
            + ", ".join(f"s{k}:[{blobs[k]['lo']},{blobs[k]['hi']})" for k in sorted(blobs))
            + f" in {t3 - t0:.2f} s (remote {t1 - t0:.2f} + write/sync {t2 - t1:.2f} + acks {t3 - t2:.3f})"
            + (
                f"; from the host store s{sorted(local)} rows "
                + ", ".join(f"[0,{local[k]['hi']})" for k in sorted(local))
                if local
                else ""
            )
            + f"; store {self.store.bytes / 2**30:.1f} GiB"
            + "; remote "
            + ", ".join(f"s{k}: {blobs[k].get('timing', {})}" for k in sorted(blobs))
        )

    def _dev(self, host, dtype, layout=ttnn.TILE_LAYOUT):
        """A host [n, W] block -> [1, 1, n, W] on every chip. Blocks that split into whole tiles over mesh axis 0 go up SHARDED
        over it and are all_gathered on device (prefix_reuse's V41_PREFILL_RESTORE_GATHER trick: 1 / rows of the PCIe bytes of a
        replicated upload, DS41F-0161); small ones (the 128-row windows) replicated. SSPORT_GATHER=0: always replicated.
        """
        mesh = self.mesh_device
        n, W = int(host.shape[-2]), int(host.shape[-1])
        R = int(mesh.shape[0])
        x = host.reshape(1, 1, n, W).contiguous()
        if os.environ.get("SSPORT_GATHER", "1") == "1" and R > 1 and n % (R * TILE) == 0 and layout == ttnn.TILE_LAYOUT:
            part = ttnn.from_torch(
                x,
                dtype=dtype,
                layout=layout,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(2, None)),
            )
            full = ttnn.all_gather(
                part, dim=2, cluster_axis=0, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            ttnn.deallocate(part)
            return full
        return ttnn.from_torch(
            x,
            dtype=dtype,
            layout=layout,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def _write_blob(self, exp, slot: int, blob: dict) -> None:
        """blob: lo / hi (token range of the entry rows, hi = E the hand-off boundary, 128-aligned), win [40, 128, 512] the window
        rows of every layer (positions E-128 .. E-1 in order), ent{L} [n_L, 512] / key{L} [n_L, 128] for each source L
        (entry rows lo / ratio .. ceil(hi / ratio))."""
        lo, E = int(blob["lo"]), int(blob["hi"])
        assert E % 128 == 0, f"hand-off boundary {E} is not 128-aligned"
        row0 = (E - 128) % RING
        win = blob.get(
            "win"
        )  # None: a host-store part (entries / keys only; the windows come with the remote part at E)
        assert win is None or tuple(win.shape) == (self.num_layers, 128, HEAD_DIM), tuple(win.shape)
        for L in range(self.num_layers if win is not None else 0):
            mode = self.cfg.role(L).mode
            if mode == "swa":
                t = self._dev(win[L], ttnn.bfloat8_b)
                ttnn.kv_cache.fill_cache_for_user_(exp.swa, t, exp.swa_batch(slot, L), update_idx=row0)
                ttnn.deallocate(t)
            elif L - 2 < exp.n_win:
                t = self._dev(win[L], ttnn.bfloat16)
                _write_window(exp, self.writer, t, exp.win_batch(slot, L), row0)
                ttnn.deallocate(t)
        gran = 2 * index_split_chunk() if cp2_split() else TILE
        for L, ratio in SOURCES:
            rows, keys = blob[f"ent{L}"], blob[f"key{L}"]
            if rows is None or int(rows.shape[0]) == 0:
                continue
            ent, idx = (exp.ent2, exp.idx2) if ratio == 2 else (exp.ent1, exp.idx1)
            cap = exp.max_seq_len // ratio
            e0 = lo // ratio
            assert e0 % gran == 0, f"layer {L}: entry row {e0} is not a multiple of {gran} (chunk starts must be)"
            n_real = int(rows.shape[0])
            n = -(-n_real // gran) * gran
            n = min(n, cap - e0)
            if n_real < n:
                pad = n - n_real
                rows = torch.cat([rows, torch.zeros(pad, HEAD_DIM, dtype=rows.dtype)])
                keys = torch.cat([keys, torch.zeros(pad, INDEX_HEAD_DIM, dtype=keys.dtype)])
            b = exp.ent_batch(slot, L)
            step = max(gran, (PIECE // gran) * gran)
            for a in range(0, n, step):
                m = min(step, n - a)
                r_t = self._dev(rows[a : a + m], ttnn.bfloat16)
                k_t = self._dev(keys[a : a + m], ttnn.bfloat8_b)
                _write_entry_rows(exp, self.writer, b, e0 + a, m, r_t, k_t, ratio=ratio, ent=ent, idx=idx)
                ttnn.deallocate(r_t)
                ttnn.deallocate(k_t)
