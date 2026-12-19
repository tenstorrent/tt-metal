# SPDX-License-Identifier: Apache-2.0
"""TP4 transformer ownership and replay bindings shared by the generator and layer tests."""

import os
import time
from pathlib import Path

import torch

import ttnn

from .attention import Attention
from .batch.dense import bind_dense
from .batch.mixer import bind_mixer
from .batch.wide import Boundary
from .cache_size import BF16_SLOTS, conversation_pool
from .dense import BF16, Dense, Exchange, flat
from .dispatch import HEAD_PRECISION
from .dsa import cache as dsa_cache
from .gdp import history as history_format
from .mixer import GDP, Mixer
from .moe import MoE, MoeExchange
from .moe.multi import bind_moe
from .prefill import Prefill
from .runtime import Runtime
from .terminal import Embedding, Head


class Model:
    overlap_gdp = True
    bf16_million = False
    conversation_pool = False
    head_precision = HEAD_PRECISION
    wide_fp32 = True
    reuse_mixed = False
    stagger_input = False

    def __init__(self, mesh, ckpt, capacity, max_seq_len, *, cache_dir=None, stage_spares=False):
        assert tuple(mesh.shape) == (1, 4) and 1 <= capacity <= 16
        self.mesh = mesh
        self.capacity = capacity
        self.inline_prefix = os.getenv("NEMO_PREFIX_INLINE") == "1"
        if self.inline_prefix:
            assert capacity == 16 and self.conversation_pool and os.getenv("NEMO_PREFIX_PROMPT_ONLY") == "1"
        self.max_seq_len = max_seq_len
        if cache_dir is None:
            cache_dir = Path(os.environ["HF_HOME"]) / "tt-nemochonk" / "734979ee6f2e51b194a223139ce58b00f7a6dde2"
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        self.pattern = ckpt.config["hybrid_layer_pattern"]
        self.embedding = Embedding(mesh, ckpt)
        self.head = Head(mesh, ckpt, precision=self.head_precision)
        self.early_weights = None
        self.layers = []
        index_norm = None
        for i, kind in enumerate(self.pattern):
            print(f"loading {i:02d} {kind} after {time.monotonic()-start:.2f}s", flush=True)
            if kind == "M":
                full = not GDP.uses_bfp8(i)
                overlap = self.overlap_gdp and not GDP.head_waves
                replicas = (stage_spares or self.stagger_input) and not full and i > 0 and self.pattern[i - 1] == "E"
                layer = Mixer(mesh, ckpt, i, GDP, 4, rebalance=overlap and full, stage_spares=replicas)
                layer.stage.compact = True
                if overlap:
                    layer.stage.early_gate = layer.stage.pipelined = layer.stage.batch_overlap = True
                    layer.stage.readout_mode = 3
            elif kind == "*":
                layer = Mixer(mesh, ckpt, i, Attention, 3)
                # CQ0 reuses the indexer normalization buffer at every sparse layer.
                if index_norm is None:
                    index_norm = layer.stage.normalized
                layer.stage.normalized = index_norm
            elif kind == "-":
                layer = Dense(mesh, ckpt, i)
            else:
                assert kind == "E"
                layer = MoE(mesh, ckpt, i - 1, cache_dir)
            self.layers.append(layer)
        self.prefill_trace = None
        self.prompt = None
        self.packed = None
        self.pack_prefill = 0
        self.bucket = 1 << (capacity - 1).bit_length()
        self.boundary = None
        if self.bucket > 1:
            self.boundary = Boundary(mesh, self.bucket, wide_fp32=self.wide_fp32, early_experts=bool(MoE.ahead))
            if MoE.ahead:
                self.early_weights = self.boundary.projection
        self.head_scratch = self.boundary.projection if self.boundary else flat(mesh, 3)
        sites = self.boundary.sites if self.boundary is not None else None
        self.moe_exchange = MoeExchange(mesh, sites)
        self.exchange = Exchange(mesh, self.moe_exchange.sites)
        if self.boundary is not None:
            b = self.boundary
            # All buckets use one CQ. The leader's sharded pages also back B1.
            # DSA and GDP use 3 and 5 projection pages respectively. B1
            # occupies the first row of the same flat tiles as batched decode.
            shortcut_pages = 9 if MoE.gate_fraction else 6 if MoE.correction else 3
            if self.reuse_mixed:
                from .batch.arena import reserve_mixed

                reserve_mixed(b, shortcut_pages)
            else:
                b.mixed = flat(mesh, b.capacity)
            if history_format.wide_input("decode"):
                self.exchange._gdp_input = b.gdp_input
            self.exchange._buffers.update(
                {
                    (0, 3): b.x,
                    (1, 3): b.update,
                    (2, 3): b.partial,
                    (3, 3): b.projection,
                    (3, 5): b.projection,
                    (4, 1): b.mixed,
                }
            )
            latent_pages = 2 if MoE.routed_precision & 2 else 1
            values = [
                b.x,
                b.scratch("shortcut", shortcut_pages),
                b.routed,
                b.update,
                b.scratch("scores", 1),
                b.scratch("selection", 1),
                b.scratch("latent", latent_pages),
                b.normed,
                b.scratch("acts", 10),
                b.partial,
            ]
            pages = (3, shortcut_pages, 3, 3, 1, 1, latent_pages, 1, 10, -4)
            self.moe_exchange._buffers.update({(i, n): buf for i, (n, buf) in enumerate(zip(pages, values))})
        if self.wide_fp32:
            # One CQ, so the leader shard can hold the B1 path too.
            self.residuals = (
                self.boundary.residuals
                if self.boundary is not None
                else [flat(mesh, 9, dtype=ttnn.float32) for _ in range(3)]
            )
            self.single_io = self.boundary.endpoint if self.boundary is not None else flat(mesh, 9)
        else:
            self.residuals = [flat(mesh, 9) for _ in range(3)]
        ttnn.synchronize_device(mesh)
        print(f"model loaded in {time.monotonic()-start:.2f}s", flush=True)

    def allocate_kv_cache(self, pages, block_size):
        assert block_size == 32 and pages > 1

        def allocate(width):
            return ttnn.empty(
                [pages * block_size, width],
                layout=ttnn.ROW_MAJOR_LAYOUT,
                dtype=BF16,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        cache = {}
        slots = pages * block_size
        compressed = slots > BF16_SLOTS
        if self.conversation_pool:
            assert not self.bf16_million and block_size == 32
            assert all(layer.dual for kind, layer in zip(self.pattern, self.layers, strict=True) if kind == "E")
            pool = conversation_pool(int(os.environ["NEMO_KV_TOKENS"]), self.capacity, self.max_seq_len)
            info = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
            free = info.total_bytes_free_per_bank
            largest = info.largest_contiguous_bytes_free_per_bank
            print(
                "B16 BF16 conversation pool bytes", pool.kv_bytes, "per-bank free", free, "largest", largest, flush=True
            )
            pool.check_memory(slots, free, largest)
            compressed = False
        if self.bf16_million:
            assert self.capacity == 1 and 1048576 <= slots <= 1049600
            assert all(layer.dual for kind, layer in zip(self.pattern, self.layers, strict=True) if kind == "E")
            # Eight replicated attention layers, 512 KV and 128 index
            # elements per slot. One layer's KV allocation must be contiguous.
            info = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
            per_bank = 2 * slots * (512 + 128)
            free = info.total_bytes_free_per_bank
            largest = info.largest_contiguous_bytes_free_per_bank
            print("BF16 million KV per bank", per_bank, "free", free, "largest", largest, flush=True)
            assert free >= per_bank and largest >= per_bank // 8
            compressed = False
        print(f"DSA cache slots={slots} KV={'BFP8_B' if compressed else 'BF16'} index=BF16")
        for i, kind in enumerate(self.pattern):
            if kind == "*":
                kv = dsa_cache.allocate(self.mesh, pages, block_size) if compressed else allocate(512)
                cache[i] = (kv, allocate(128), block_size)
            elif kind == "M":
                stage = self.layers[i].stage
                if self.capacity != 1:
                    # One extra private lane. Each prompt and the following
                    # prefix-store copy run in order on the same CQ.
                    stage.snapshot_lane = self.capacity if self.inline_prefix else None
                    lanes = self.capacity + int(self.inline_prefix)
                    stage.reset(torch.zeros(lanes, 24, 3, 704), torch.zeros(lanes, 24, 128, 64))
                cache[i] = (stage.history, stage.state)
        return cache

    def reset(self, cache):
        # Position zero reads an all-zero carry and overwrites both state tensors.
        # Attention never touches a position beyond the current causal prefix.
        ttnn.synchronize_device(self.mesh)

    def residual_path(self, batch):
        buf = self.residuals if batch == 1 else self.boundary.residuals
        path = [buf[i % 3] for i in range(len(self.layers) + 1)]
        if self.wide_fp32:
            assert self.pattern[1] != "E" and len(self.layers) > 2
            path[0] = path[-1] = self.single_io if batch == 1 else self.boundary.endpoint
        return path

    def bind_decode(self, cache, tokens, positions, page_table, state_ids, batch, *, include_head=True):
        assert batch in (1, 2, 4, 8, 16) and batch <= self.bucket
        if batch > 1:
            assert include_head
            return self.bind_batch(cache, tokens, positions, page_table, state_ids, batch)
        res = self.residual_path(1)
        ops = [self.embedding.bind(tokens, res[0], batch)]
        ahead = None
        staged = None
        projection = None
        for i, (kind, layer) in enumerate(zip(self.pattern, self.layers)):
            src, dst = res[i], res[i + 1]
            if kind == "E":
                assert staged is None
                if layer.next_input and self.pattern[i : i + 2] == "EM" and self.layers[i + 1].shadow_v:
                    from .moe.ahead import workspace
                    from .next_input import NextInput

                    if self.early_weights is None:
                        self.early_weights = workspace(self.mesh)
                    staged = NextInput(self.early_weights, layer.workers[0], self.layers[i + 1], layer.next_input)
                run, _ = layer.bind(self.moe_exchange, i % 2, res[i - 1], src, dst, ahead=ahead, staged=staged)
                ahead = None
            else:
                if kind == "*":
                    layer.stage.cache = (positions, page_table, *cache[i])
                    if self.pattern[i : i + 2] == "*E" and self.layers[i + 1].sparse_ahead:
                        from .moe.ahead import Ahead, workspace

                        if self.early_weights is None:
                            self.early_weights = workspace(self.mesh)
                        ahead = Ahead(self.early_weights, self.layers[i + 1], sparse=True)
                elif kind == "M":
                    layer.stage.history, layer.stage.state = cache[i]
                    layer.stage.routing = (state_ids, positions)
                    if self.pattern[i : i + 2] == "ME" and self.layers[i + 1].prior:
                        from .moe.prior import Prior

                        ahead = Prior(self.moe_exchange, src, self.layers[i + 1])
                    elif self.pattern[i : i + 2] == "ME" and self.layers[i + 1].ahead:
                        from .moe.ahead import Ahead, workspace

                        if self.early_weights is None:
                            self.early_weights = workspace(self.mesh)
                        ahead = Ahead(self.early_weights, self.layers[i + 1])
                    elif self.pattern[i : i + 2] == "M*" and self.layers[i + 1].stage.projection_ahead:
                        from .moe.ahead import workspace
                        from .next_projection import NextProjection

                        if self.early_weights is None:
                            self.early_weights = workspace(self.mesh)
                        attention = self.layers[i + 1]
                        projection = NextProjection(self.early_weights, attention, attention.stage.projection_ahead)
                if projection is not None:
                    assert (kind == "M" and ahead is None) or (kind == "*" and staged is None)
                    run, _, _ = layer.bind(
                        self.exchange, i % 2, src, dst, projection=projection, staged=staged, ahead=ahead
                    )
                    staged = None
                    if kind == "*":
                        projection = None
                elif staged is not None:
                    assert kind == "M" and not getattr(ahead, "precomputed", False)
                    run, _, _ = layer.bind(self.exchange, i % 2, src, dst, ahead=ahead, staged=staged)
                    staged = None
                elif ahead is not None:
                    run, _, _ = layer.bind(self.exchange, i % 2, src, dst, ahead=ahead)
                else:
                    run, _, _ = layer.bind(self.exchange, i % 2, src, dst)
            ops.append(run)
        project, logits = self.head.bind(res[-1], batch, scratch=self.head_scratch)
        if include_head:
            ops.append(project)

        def step():
            for op in ops:
                op()

        step.programs = tuple(ops)
        if not include_head:
            return step, project, logits
        return step, logits

    def bind_batch(self, cache, tokens, positions, page_table, state_ids, batch):
        b = self.boundary
        res = self.residual_path(batch)
        ops = [self.embedding.bind(tokens, res[0], batch, boundary=b)]
        ahead = staged = None
        for i, (kind, layer) in enumerate(zip(self.pattern, self.layers)):
            src, dst = res[i], res[i + 1]
            site = i % 2
            if kind == "E":
                reuse = layer.reuse_window(batch)
                assert staged is None
                if batch == 16 and b.batch_next_w1 and self.pattern[i : i + 2] == "EM" and self.layers[i + 1].shadow_v:
                    from .batch.next_w1 import NextW1

                    staged = NextW1(b, self.early_weights, self.layers[i + 1])
                run, _ = bind_moe(
                    layer,
                    b,
                    site,
                    res[i - 1],
                    src,
                    dst,
                    batch,
                    reuse=reuse,
                    positions=positions
                    if layer.padded_route and layer.parallel_shortcut and reuse and batch >= 8
                    else None,
                    striped=layer.striped,
                    pipeline=layer.pipeline and batch >= 8,
                    ahead=ahead,
                    staged=staged,
                )
                ahead = None
            elif kind == "-":
                run, _, _ = bind_dense(layer, b, site, src, dst, batch)
            else:
                if kind == "*":
                    layer.stage.cache = (positions, page_table, *cache[i])
                else:
                    layer.stage.history, layer.stage.state = cache[i]
                    layer.stage.routing = (state_ids, positions)
                    if self.pattern[i : i + 2] == "ME" and self.layers[i + 1].batch_ahead:
                        from .moe.batch_ahead import BatchAhead

                        ahead = BatchAhead(b, self.early_weights, self.layers[i + 1], batch)
                    if batch == 16 and self.pattern[i : i + 2] == "ME" and self.layers[i + 1].route_stage:
                        from .moe.route_stage import RouteStage

                        assert ahead is None
                        ahead = RouteStage(b, self.early_weights, self.layers[i + 1], src)
                run, _, _ = bind_mixer(layer, b, site, src, dst, batch, ahead=ahead, staged=staged)
                staged = None
            ops.append(run)
        assert staged is None
        project, logits = self.head.bind(res[-1], batch, scratch=self.head_scratch, boundary=b)
        ops.append(project)

        def step():
            for op in ops:
                op()

        step.programs = tuple(ops)
        return step, logits

    def warmup_prefill(self, cache):
        """All persistent allocations precede capture. One-token suffixes reuse decode programs."""
        self.prompt = Prefill(self, cache)
        self.prompt.warmup()
        if self.pack_prefill:
            from .packed import Packed

            self.packed = Packed(self, cache, self.pack_prefill)
        rt = self.prefill_runtime = Runtime(self.mesh, sampler=False)
        self.prefill_tokens = rt.zeros(1, 32, unsigned=True)
        self.prefill_pos = rt.zeros(1, 32)
        self.prefill_ids = rt.zeros(1, 32)
        self.prefill_table = rt.zeros(1, 32 * ((self.max_seq_len + 1023) // 1024))
        rt.put(self.prefill_table, torch.ones(1, self.prefill_table.shape[-1], dtype=torch.int32))
        self.prefill_step, self.prefill_head, self.prefill_logits = self.bind_decode(
            cache, self.prefill_tokens, self.prefill_pos, self.prefill_table, self.prefill_ids, 1, include_head=False
        )
        self.prefill_step()
        self.prefill_head()
        rt.sync()

    def capture_prefill(self):
        # All decode and sampler bindings must be allocated and warmed first.
        self.prompt.capture()
        if self.packed is not None:
            self.packed.capture()
        if self.prefill_trace is None:
            self.prefill_trace = self.prefill_runtime.capture(self.prefill_step)

    def release_prefill(self):
        if self.prompt is not None:
            self.prompt.release()
        if self.packed is not None:
            self.packed.release()
        if self.prefill_trace is not None:
            self.prefill_runtime.release(self.prefill_trace)
            self.prefill_trace = None

    def prefill(self, cache, chunks, starts, page_table, slots, final):
        assert len(chunks) == 1 and self.prefill_trace is not None
        # Keep continuations on prompt arithmetic even for 1–4 token tails
        # after a prefix save or restore. Only tiny standalone prompts use B1.
        if starts[0] or len(chunks[0]) > 4:
            return self.prompt.run(chunks[0], starts[0], slots[0], page_table, final[0])
        return self.replay_generated(chunks[0], starts[0], page_table, slots[0], final[0])

    def replay_generated(self, tokens, start, page_table, lane, final):
        """Rebuild the generated suffix using the same arithmetic as token-by-token decode."""
        assert len(tokens) and self.prefill_trace is not None
        rt = self.prefill_runtime
        rt.put(self.prefill_table, page_table)
        host = torch.zeros(1, 32, dtype=torch.int32)
        positions = torch.full_like(host, -1)
        host[0, 0] = lane
        rt.put(self.prefill_ids, host)
        for i, token in enumerate(tokens):
            host[0, 0] = token
            positions[0, 0] = start + i
            rt.put(self.prefill_tokens, host)
            rt.put(self.prefill_pos, positions)
            rt.replay(self.prefill_trace)
        if final:
            self.prefill_head()
            return self.prefill_logits
        return None
