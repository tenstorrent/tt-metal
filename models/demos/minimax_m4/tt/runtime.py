# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill runtime for the common prefill runner (models/demos/common/prefill).

The structural runtime contract (docs/ADDING_A_PREFILL_MODEL.md section 2): compile / make_chunk_input /
prefill_chunk / set_layer_completion_sink / kv_migration_stages / build_kv_chunk_table, with the engine-owned
M4Caches passed into every call. One chunk per forward (no packed forwards). With config.use_trace, capture_traces()
records one trace per prefix bucket and prefill_chunk replays the chunk's bucket (persistent inputs, tensor metadata).

Lookahead: layer l's index query reads layer (l-2)'s pre-FFN rows of the same tokens, so the runtime keeps the
chunk's pre-FFN rows per layer while it runs the slice. A pipeline boundary before layer b ships them on the D2D
payload: [1, planes, cl, H] per chip, plane 0 the hidden, then pre-FFN of layers max(0, b-2) .. b-1 in order
(`activation_planes(b)` = 1 + min(b, lookahead); MiniMaxM4PrefillAdapter.pipeline_activation_planes sizes the socket
with the same function).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from loguru import logger

import ttnn

from .chunked import M4Caches, M4ChunkedLayer, allocate_m4_caches
from .long_context import check_chunk_end, max_context
from .profiling import COARSE, zone


def activation_planes(boundary_layer_idx: int, lookahead: int = 2) -> int:
    """D2D planes at a boundary before `boundary_layer_idx`: the hidden + the pre-FFN rows of the up-to-`lookahead`
    layers before it, which the next rank's index queries read."""
    return 1 + min(boundary_layer_idx, lookahead)


@dataclass
class M4RuntimeConfig:
    num_layers: int
    first_layer_idx: int
    is_first_rank: bool
    is_last_rank: bool
    chunk_size: int
    max_seq_len: int
    num_users: int
    mesh_shape: tuple
    sp_axis: int = 0
    tp_axis: int = 1
    num_links: int = 1
    use_trace: bool = False
    forward_chunks: int = 1
    latent_dtype: object = ttnn.fp8_e4m3

    @property
    def sp_factor(self) -> int:
        return self.mesh_shape[self.sp_axis]


class TtM4PrefillRuntime:
    def __init__(
        self,
        mesh_device,
        cfg,
        weights,
        config: M4RuntimeConfig,
        *,
        weight_cache_path=None,
        expert_weight_dtype=ttnn.bfloat4_b,
    ):
        assert config.sp_axis == 0 and config.mesh_shape[1] == 1, "M4 prefill stage is an (SP, 1) ring"
        assert config.forward_chunks == 1, "packed forwards are not supported yet"
        self.mesh_device, self.cfg, self.config = mesh_device, cfg, config
        sp = config.sp_factor
        assert config.chunk_size % (sp * cfg.block) == 0, "each chip's rows must be whole 16-token blocks"
        first, n = config.first_layer_idx, config.num_layers
        self.in_planes = 1 if config.is_first_rank else activation_planes(first, cfg.lookahead)
        self.out_planes = activation_planes(first + n, cfg.lookahead)
        t0 = time.perf_counter()
        self.layers = []
        for l in range(first, first + n):
            self.layers.append(
                M4ChunkedLayer(
                    mesh_device,
                    cfg,
                    weights,
                    l,
                    seq_len_per_chip=config.chunk_size // sp,
                    num_links=config.num_links,
                    expert_weight_dtype=expert_weight_dtype,
                    cache_path=None if weight_cache_path is None else str(weight_cache_path),
                )
            )
            if weight_cache_path is not None and cfg.is_moe(l):
                # The layer's tilized FFN weights are on disk now (ttnn.as_tensor writes synchronously): mark the
                # wcache layer complete (cache-only restarts, streaming-bank delete guard).
                from models.demos.minimax_m4.tt.expert_bank import mark_wcache_layer_complete

                mark_wcache_layer_complete(f"{weight_cache_path}/layer{l}")
            if hasattr(weights, "layer_done"):
                weights.layer_done(l)  # streaming bank: release the layer, record this rank's .used marker
        self.embedding = None
        if config.is_first_rank:
            self.embedding = ttnn.from_torch(
                weights.embedding(),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
        logger.info(f"[minimax_m4] built layers {first}..{first + n - 1} in {time.perf_counter() - t0:.0f}s")
        self._sink = None
        self.compiled = False
        # Trace state (use_trace): {bucket slabs: (trace id, persistent output)}, the persistent chunk input, the
        # persistent D2H ack record and the D2H service bound by set_d2h_ack_service.
        self._traces: dict = {}
        self._tin = None
        self._md = None
        self._d2h_service = None
        # Bring-up hook: set to a dict to receive {global layer: (pre_ffn, out)} device tensors of the last chunk, and
        # self.last_hidden (the final residual) on the last rank. Off in serving.
        self.taps = None
        self._pool_users = None  # kv_cache.num_users when the open-group window (config 02) is exported
        self._pool_layers = (self.config.first_layer_idx, self.config.num_layers)  # model layer ids in the stamp
        self.last_hidden = None

    # ------------------------------------------------------------------ inputs
    def _shard(self, t: torch.Tensor, **kw):
        return ttnn.from_torch(
            t,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, self.config.mesh_shape, dims=(0, None)),
            **kw,
        )

    def make_chunk_input(self, token_ids: list, actual_start: int = 0):
        """First rank: the chunk's token ids, SP-sharded uint32 [1,cl] per chip (block-cyclic rows of a chunk-aligned
        start are contiguous slices). Other ranks: a zero activation placeholder [1,planes,cl,H] per chip."""
        cfg, sp = self.config, self.config.sp_factor
        cl = cfg.chunk_size // sp
        from .long_context import check_start

        check_start(actual_start)  # any 128-aligned start; tokens arrive rotated by it (chunk_layout)
        if not cfg.is_first_rank:
            return self._shard(
                torch.zeros(sp, self.in_planes, cl, self.cfg.hidden, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
        assert len(token_ids) == cfg.chunk_size, f"pad the chunk to chunk_size={cfg.chunk_size}"
        tok = torch.tensor(token_ids, dtype=torch.int32).reshape(sp, cl)
        return self._shard(tok, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    def _embed(self, tokens):
        x = ttnn.embedding(tokens, self.embedding, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        return ttnn.reshape(x, (1, 1, x.shape[-2], x.shape[-1]))

    # ------------------------------------------------------------------ D2D planes
    def _unpack(self, packed):
        """[1,P,cl,H] -> hidden [1,1,cl,H] and {layer: pre-FFN [1,1,cl,H]} for layers first-(P-1) .. first-1."""
        P, first = packed.shape[1], self.config.first_layer_idx
        assert P == self.in_planes, f"inbound payload has {P} planes, rank expects {self.in_planes}"
        shape = list(packed.shape)
        plane = lambda j: ttnn.slice(packed, [0, j, 0, 0], [1, j + 1, shape[2], shape[3]])  # noqa: E731
        return plane(0), {first - (P - 1) + (j - 1): plane(j) for j in range(1, P)}

    def _pack(self, x, pre: dict):
        end = self.config.first_layer_idx + self.config.num_layers
        k = self.out_planes - 1
        return ttnn.concat([x] + [pre[l] for l in range(end - k, end)], dim=1) if k else x

    # ------------------------------------------------------------------ forward
    def prefill_chunk(
        self,
        input_tensor,
        kv_cache: M4Caches,
        slot_id: int = 0,
        actual_start: int = 0,
        actual_end: int = 0,
        request_id: int = 0,
        d2h_service=None,
        metadata_msg=None,
        **_,
    ):
        """Prefill one chunk [actual_start, actual_end) of user slot_id into kv_cache. Returns this rank's D2D payload
        [1,out_planes,cl,H] per chip on a non-last rank, None on the last. With d2h_service (PREFILL_LAYER_ACK_D2H=1)
        each layer's completion is a device-side D2H record (metadata_msg, enqueued after the layer's cache writes on
        the same queue); otherwise the host sink, if set, gets layers_completed after a device sync."""
        assert d2h_service is None or metadata_msg is not None, "the D2H ack record needs metadata_msg"
        # Admission (frontend context_window) enforces prompt + output <= M4_MAX_CONTEXT; this is the backstop.
        check_chunk_end(actual_end)
        # P2D migrate ranges are cut at the engine's chunk positions (tt-d-gen prefill_reader: [chunk start, end)):
        # alias 02's order safety needs every interior boundary on 128 (decode reads only the home of chunk
        # (len-1)//128, which only the final command may write). Starts are 128-aligned; only a ragged (final)
        # chunk may end off 128.
        assert actual_start % 128 == 0 and (actual_end % 128 == 0 or actual_end < actual_start + self.config.chunk_size), (
            f"chunk [{actual_start}, {actual_end}): migrate-range boundaries must be 128-aligned except a ragged "
            f"final chunk's end"
        )
        if self.config.use_trace and self._traces:
            return self._replay(input_tensor, slot_id, actual_start, actual_end, d2h_service, metadata_msg)
        cfg = self.config
        with zone("chunk_context", COARSE):  # positions, RoPE tables, device row tensors: once per chunk
            self._pool_users = kv_cache.num_users if getattr(kv_cache, "pool_window", None) is not None else None
            ctx = self.layers[0].attn.chunk_context(
                actual_start, cfg.chunk_size, slot=slot_id, end=actual_end, pool_users=self._pool_users, pool_layers=self._pool_layers
            )
        if d2h_service is not None:  # P7: the layer's 12 B {slot,start,end} record goes out over D2H, no host sync

            def ack(l):
                with zone("ack_d2h", COARSE):
                    ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(d2h_service, metadata=metadata_msg)

        elif self._sink is not None:

            def ack(l):
                with zone("ack_sync", COARSE):  # host fallback: a full device drain per layer for the completion ack
                    ttnn.synchronize_device(self.mesh_device)
                    self._sink.layers_completed(l, l + 1, slot_id, actual_start, actual_end)

        else:
            ack = None
        return self._forward(input_tensor, kv_cache, ctx, slot_id, actual_start, actual_end, ack)

    def _forward(self, input_tensor, kv_cache, ctx, slot_id, actual_start, actual_end, ack):
        """The chunk's device work (traceable when ctx holds persistent inputs and ack enqueues device ops only)."""
        cfg = self.config
        with zone("embed" if cfg.is_first_rank else "unpack", COARSE):
            if cfg.is_first_rank:
                x, pre = self._embed(input_tensor), {}
            else:
                x, pre = self._unpack(input_tensor)
        for i, layer in enumerate(self.layers):
            l = cfg.first_layer_idx + i
            q_src = self.cfg.query_source(l)
            src = x if q_src == l else pre[q_src]
            with zone(f"layer{l:02d}_{'moe' if self.cfg.is_moe(l) else 'dense'}", COARSE):
                o = layer.forward_chunk(
                    x, src, kv_cache, user=slot_id, layer_slot=i, start=actual_start, end=actual_end, ctx=ctx
                )
            pre[l], x = o["pre_ffn"], o["out"]
            pre.pop(l - self.cfg.lookahead, None)  # layer l + 1 reads at most l + 1 - lookahead
            if self.taps is not None:
                self.taps[l] = (o["pre_ffn"], o["out"])
            if ack is not None:
                ack(l)
        if cfg.is_last_rank:
            self.last_hidden = x if self.taps is not None else None
            return None
        with zone("pack", COARSE):
            return self._pack(x, pre)

    def compile(self, kv_cache: M4Caches) -> None:
        """Warm the program cache: one chunk per prefix bucket (chunked.prefix_buckets) on slot 0, at the bucket's last
        chunk index, so every chunk index of every request reuses a compiled program set (PERF_GAPS P12). Offsets and
        slots are runtime arguments; the warm-up writes rows the real run overwrites."""
        from .chunked import prefix_buckets

        cfg = self.config
        t0 = time.perf_counter()
        buckets = prefix_buckets(cfg.max_seq_len // cfg.chunk_size)
        starts = [(b - 1) * cfg.chunk_size for b in buckets]
        for s in starts:
            end = min(s + cfg.chunk_size, max_context())  # the 1M request's last chunk is partial (cache 1,064,960)
            self.prefill_chunk(self.make_chunk_input([0] * cfg.chunk_size, s), kv_cache, 0, s, end)
        ttnn.synchronize_device(self.mesh_device)
        logger.info(
            f"[minimax_m4] compile(): {len(starts)} warm-up chunks (prefix buckets {buckets} slabs) in "
            f"{time.perf_counter() - t0:.1f}s"
        )
        self.compiled = True

    # ------------------------------------------------------------------ trace (P8)
    def _bucket(self, start: int) -> int:
        from .chunked import prefix_slabs
        from .long_context import populated_slabs

        C = self.config.chunk_size
        return prefix_slabs(populated_slabs(start, C), self.config.max_seq_len // C)

    def _trace_ack(self, warm: bool):
        """In-trace D2H ack: one record per layer reading the persistent self._md (refreshed before each replay)."""
        if self._d2h_service is None:
            return None
        d2h, md = self._d2h_service, self._md
        return lambda l: ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(d2h, metadata=md)

    def capture_traces(self, kv_cache: M4Caches) -> None:
        """One trace per prefix bucket (the shapes depend on the bucket only; slot / start / end and the RoPE / row
        inputs are persistent device tensors, tensor_meta). Per bucket: refresh the persistent inputs, a warm pass on
        them (compiles every program the capture records, incl. the staging copies, before any capture: a program
        first compiled after a capture allocates buffers the replays may overwrite), then the capture. Only the first
        bucket's warm pass emits D2H acks (warmup_ack_count). Run after compile()."""
        from .chunked import prefix_buckets, tensor_meta

        assert self.config.use_trace and tensor_meta(), "capture_traces needs use_trace and M4_TENSOR_META=1"
        assert not self._traces, "traces already captured"
        cfg, C = self.config, self.config.chunk_size
        t0 = time.perf_counter()
        if self._d2h_service is not None and self._md is None:
            md = lambda: ttnn.from_torch(  # noqa: E731
                torch.tensor([0, 0, C], dtype=torch.int64).reshape(1, 1, 1, 3),
                device=self.mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
            self._md = md()
            ttnn.copy(md(), self._md)  # compiles the staging copy
        buckets = prefix_buckets(cfg.max_seq_len // C)
        for k, b in enumerate(buckets):
            s = (b - 1) * C
            inp = self.make_chunk_input([0] * C, s)
            if self._tin is None:
                self._tin = inp
                inp = self.make_chunk_input([0] * C, s)
            ttnn.copy(inp, self._tin)  # the replay's staging copy (compiled here)
            self._pool_users = kv_cache.num_users if getattr(kv_cache, "pool_window", None) is not None else None
            ctx = self.layers[0].attn.chunk_context(s, C, slot=0, end=s + C, pool_users=self._pool_users, pool_layers=self._pool_layers)
            self._forward(self._tin, kv_cache, ctx, 0, s, s + C, self._trace_ack(True) if k == 0 else None)
            ttnn.synchronize_device(self.mesh_device)
            tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
            try:
                out = self._forward(self._tin, kv_cache, ctx, 0, s, s + C, self._trace_ack(False))
            finally:
                ttnn.end_trace_capture(self.mesh_device, tid, cq_id=0)
            self._traces[b] = (tid, out)
        ttnn.synchronize_device(self.mesh_device)
        logger.info(f"[minimax_m4] captured {len(buckets)} bucket traces {buckets} in {time.perf_counter() - t0:.1f}s")

    def _replay(self, input_tensor, slot_id, actual_start, actual_end, d2h_service, metadata_msg):
        """Traced chunk: stage the input, the D2H record and the chunk's persistent inputs, then replay the bucket's
        trace (non-blocking). Host-sink acks follow a synchronize (the sink needs the KV in DRAM)."""
        tid, out = self._traces[self._bucket(actual_start)]
        assert d2h_service is None or d2h_service is self._d2h_service, "use_trace: bind D2H via set_d2h_ack_service"
        with zone("stage", COARSE):
            ttnn.copy(input_tensor, self._tin)
            if d2h_service is not None:
                ttnn.copy(metadata_msg, self._md)
            self.layers[0].attn.chunk_context(
                actual_start, self.config.chunk_size, slot=slot_id, end=actual_end, pool_users=self._pool_users, pool_layers=self._pool_layers
            )
        with zone("replay", COARSE):
            ttnn.execute_trace(self.mesh_device, tid, cq_id=0, blocking=False)
        if d2h_service is None and self._sink is not None:
            with zone("ack_sync", COARSE):
                ttnn.synchronize_device(self.mesh_device)
                first = self.config.first_layer_idx
                self._sink.layers_completed(first, first + self.config.num_layers, slot_id, actual_start, actual_end)
        return None if self.config.is_last_rank else out

    def release_trace(self) -> None:
        for tid, _ in self._traces.values():
            ttnn.release_trace(self.mesh_device, tid)
        self._traces = {}

    def warmup_ack_count(self) -> int:
        """D2H records capture_traces' first warm pass emits (one per layer); the runner drains them."""
        return self.config.num_layers if self.config.use_trace and self._d2h_service is not None else 0

    def capture_trace(self, kv_caches) -> None:
        """Runner hook (PREFILL_USE_TRACE=1): called once after compile() and set_d2h_ack_service."""
        if self.config.use_trace and not self._traces:
            self.capture_traces(kv_caches)

    def set_d2h_ack_service(self, service) -> None:
        """Traced runtimes take the D2H ack service once here (recorded into the traces); the eager path gets it per
        chunk in prefill_chunk."""
        if not self.config.use_trace:
            raise NotImplementedError("M4 eager prefill: the runner passes d2h_service to prefill_chunk")
        self._d2h_service = service

    def set_layer_completion_sink(self, sink) -> None:
        self._sink = sink

    # ------------------------------------------------------------------ KV table (milestone 3 hand-off)
    def kv_migration_stages(self, kv_cache, first_layer_idx=None, num_my_layers=None):
        """One KvCacheStage per migratable cache, in build_kv_chunk_table's config order: latent, index_k (index_k
        only with PREFILL_M4_MIGRATE_INDEX_K=1, the default). Both hold every layer of this stage: same range."""
        from models.demos.common.prefill.runners.migration import KvCacheStage

        first = self.config.first_layer_idx if first_layer_idx is None else int(first_layer_idx)
        n = self.config.num_layers if num_my_layers is None else int(num_my_layers)
        from models.demos.minimax_m4.tt.runners.kv_chunk_table import migrate_index_k

        from models.demos.minimax_m4.tt.runners.kv_chunk_table import migrate_pool_state

        caches = (kv_cache.latent, kv_cache.keys) if migrate_index_k() else (kv_cache.latent,)
        if migrate_pool_state():
            caches += (kv_cache.pool_window,)
        return [KvCacheStage(int(t.buffer_address()), first, n) for t in caches]

    def build_kv_chunk_table(self, kv_cache, path, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None):
        """Configs "00" latent (16 tok / entry) and "01" index_k (128 tok / entry; PREFILL_M4_MIGRATE_INDEX_K, default
        1); see runners/kv_chunk_table.py."""
        from models.demos.minimax_m4.tt.runners.kv_chunk_table import (
            build_and_serialize_kv_chunk_table,
            migrate_index_k,
            migrate_pool_state,
        )

        c = self.config
        return build_and_serialize_kv_chunk_table(
            mesh_device=self.mesh_device,
            kv_cache=kv_cache,
            num_layers=c.num_layers,
            sp=c.sp_factor,
            chunk_size=c.chunk_size,
            pool_ratio=self.cfg.pool_ratio,
            path=path,
            stage_layouts=stage_layouts,
            include_index_k=migrate_index_k(),
            include_pool_state=migrate_pool_state(),
        )

    # ------------------------------------------------------------------ test / bring-up read-back
    def read_layer_cache(self, kv_cache: M4Caches, slot_id: int, layer_slot: int, n_tokens: int):
        """(latent [n, 256] device channel order [V|rope], pooled keys [n/4, 128]) in natural token order. Position p
        lives at chip (p // cl) % sp, row (p // (sp*cl))*cl + p % cl whatever chunk start wrote it (a rotated chunk
        only changes which chunk writes a block, test_m4_rotated_starts_host), so no per-start un-permute is needed."""
        sp, C = self.config.sp_factor, self.config.chunk_size
        cl = C // sp
        att = self.layers[layer_slot].attn
        nslab = -(-n_tokens // C)

        def natural(t, rows_per_chip, chunk_local):
            if t.dtype == ttnn.fp8_e4m3:
                t = ttnn.typecast(t, ttnn.bfloat16)
            g = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(sp, nslab, chunk_local, -1)
            return g.permute(1, 0, 2, 3).reshape(sp * nslab * chunk_local, -1)

        lat = natural(att._slot_prefix(kv_cache, "latent", slot_id, layer_slot, nslab * cl), nslab * cl, cl)[:n_tokens]
        r = self.cfg.pool_ratio
        keys = natural(
            att._slot_prefix(kv_cache, "keys", slot_id, layer_slot, nslab * cl // r), nslab * cl // r, cl // r
        )
        return lat, keys[: n_tokens // r]


def allocate_runtime_caches(mesh_device, cfg, config: M4RuntimeConfig) -> M4Caches:
    from .runners.kv_chunk_table import migrate_pool_state

    return allocate_m4_caches(
        mesh_device,
        cfg,
        num_users=config.num_users,
        num_layers=config.num_layers,
        max_seq_len=config.max_seq_len,
        latent_dtype=config.latent_dtype,
        pool_window=migrate_pool_state(),
    )
