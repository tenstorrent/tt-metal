# SPDX-License-Identifier: Apache-2.0
"""One reusable trace for each physical prompt bucket with device-side prefix metadata."""

import os

import torch

import ttnn

from . import million_scan, window_kv
from .cache_size import ExtendedConversationPool
from .dispatch import prompt_buckets, prompt_gdp_mode
from .gdp.connection import Exchange
from .gdp.mixer import ProjectionPair, allocate
from .moe.prompt.front import bind_prompt
from .runtime import Runtime
from .terminal.prompt import bind_embedding
from .terminal.prompt_dense import bind_dense


class LongExchange(Exchange):
    """Share 72 MiB across disjoint layer programs at 4096 rows.

    The only values passed to a subsequent layer are the residuals, KV and
    GDP states. The three named mixer workspaces are always distinct within
    GDP, DSA or dense, and none is an input to the routed FFN. Each has the
    same row stride as its corresponding FFN allocation. Use full capacity
    even for the first window, as later programs keep bound addresses.
    """

    _roles = {"moe/x": "mixer_input", "moe/update": "mixer_update", "moe/routed": "mixer_partial"}

    def scratch(self, role, rows, width, pages=1, *, limit=None):
        role = self._roles.get(role, role)
        if role in self._roles.values():
            assert width == 3072 and pages == 1 and rows <= self.capacity
            limit = None
        return super().scratch(role, rows, width, pages, limit=limit)


class Prefill:
    buckets = prompt_buckets(
        prefill_256=os.environ.get("NEMO_PREFILL_256") == "1",
        prefill_1024=os.environ.get("NEMO_PREFILL_1024") == "1",
        prefill_4096=os.environ.get("NEMO_PREFILL_CHUNK") == "4096",
        prefill_8192=os.environ.get("NEMO_PREFILL_CHUNK") == "8192",
    )
    # Ordered K accumulation with 128-row projection reuse. Keep the
    # reduction order fixed through the dynamic 512-row subwindows.
    # Five readers per bank with directed next-panel delivery.
    gdp_mode = 5658840892669947
    dense_pipeline = 1
    dense_alias = False
    long_layout = True
    standard_dsa = True
    four_scatter = False
    retain_down = False
    tiled_up = False
    join_first = False
    later_gdp_mode = None
    ordered_layers = 0
    rolling_gdp = False
    tp_4096 = "control"
    # Bit offsets from mode bit 66, for paired T4096 GDP profiling.
    wave64_trials = {
        "wave64": 0,
        "wave64_roll": 1,
        "wave64_mix": 2,
        "wave64_both": 3,
        "wave64_lag": 4,
        "wave64_pull": 8,
        "wave64_lag_pull": 12,
        "wave64_lag_heads": 36,
        "wave64_lag_pull_heads": 44,
        "wave64_lag_even_heads": 52,
        "wave64_lag_pull_heads_scan": 44,
        "wave64_compact": 108,
        "wave64_gate": 236,
        "wave64_raw_gate": 364,
        # Keep the original W1 reader. Values here encode extra mode
        # bits above 65. Compact also selects ordered scan bits 58/59.
        "wave64_x16": 512,
        "wave64_x24": 1024,
        "wave64_local_compact": 64,
        "wave64_local_compact_x16": 576,
        "wave64_local_compact_x24": 1088,
        "wave64_lag_compact": 68,
        "wave64_lag_compact_x16": 580,
        "wave64_lag_compact_x24": 1092,
        "wave64_lag_compact_k2": 2116,
        "wave64_lag_compact_k2_x16": 2628,
        "wave64_lag_compact_k2_x24": 3140,
        "wave64_duplex": 16384,
        "wave64_fold": 32768,
        "wave64_duplex_fold": 49152,
        "wave64_gains": 65536,
        "wave64_duplex_gains": 81920,
        "wave64_fold_gains": 98304,
        "wave64_duplex_fold_gains": 114688,
        "wave64_lag_compact_x24_duplex": 17476,
        "wave64_lag_compact_x24_fold": 33860,
        "wave64_lag_compact_x24_duplex_fold": 50244,
        "wave64_lag_compact_x24_gains": 66628,
        "wave64_lag_compact_x24_duplex_gains": 83012,
        "wave64_lag_compact_x24_fold_gains": 99396,
        "wave64_lag_compact_x24_duplex_fold_gains": 115780,
        "wave64_lag_compact_x24_edges": 132164,
        "wave64_lag_compact_x24_query": 263236,
        "wave64_lag_compact_x24_edges_query": 394308,
        "wave64_lag_compact_x24_scatter": 525380,
        "wave64_lag_compact_x24_edges_scatter": 656452,
        "wave64_lag_compact_x24_query_scatter": 787524,
        "wave64_lag_compact_x24_edges_query_scatter": 918596,
        "wave64_lag_compact_x24_edges_roll": 132165,
        "wave64_lag_compact_x24_query_roll": 263237,
        "wave64_lag_compact_x24_edges_query_roll": 394309,
        "wave64_lag_compact_x24_scatter_roll": 525381,
        "wave64_lag_compact_x24_edges_scatter_roll": 656453,
        "wave64_lag_compact_x24_query_scatter_roll": 787525,
        "wave64_lag_compact_x24_edges_query_scatter_roll": 918597,
    }

    def __init__(self, model, cache, sizes=None):
        self.rt = rt = Runtime(model.mesh, sampler=False)
        self.sizes = tuple(sorted(set(sizes or self.buckets)))
        rows = self.sizes[-1]
        self.tokens = rt.zeros((rows + 31) // 32, 32, unsigned=True)
        self.metadata = rt.zeros(1, 32)
        self.table = rt.zeros(1, 32 * ((model.max_seq_len + 1023) // 1024))
        self.extended_scan = os.getenv("NEMO_EXTENDED_SCAN") == "1"
        if self.extended_scan:
            assert model.conversation_pool and model.max_seq_len == ExtendedConversationPool.length
            assert self.table.shape[-1] * 32 == model.max_seq_len
            assert self.long_layout and not model.bf16_million
        self.host_tokens = torch.zeros(tuple(self.tokens.shape), dtype=torch.int32)
        self.host_metadata = torch.zeros(1, 32, dtype=torch.int32)
        storage = LongExchange if rows == 4096 and model.max_seq_len >= 262144 else Exchange
        self.exchange = storage(model.mesh, links=2).reserve(rows)
        precision = os.getenv("NEMO_PROMPT_PRECISION", "standard")
        if precision not in ("standard", "compute", "fp32", "fp32-direct"):
            raise ValueError("NEMO_PROMPT_PRECISION must be standard, compute, fp32 or fp32-direct")
        if precision != "standard":
            # Keep the exact normalization and TP update in both trials.
            # Each fp32 variant also preserves the three streams across programs.
            self.exchange.precise = True
            print("Prompt residual precision", precision, flush=True)
        self.exchange.direct_update = precision == "fp32-direct"
        dtype = ttnn.float32 if precision in ("fp32", "fp32-direct") else ttnn.bfloat16
        self.residuals = [allocate(model.mesh, 3 * rows, 3072, dtype=dtype) for _ in range(3)]
        self.bindings = {n: self.bind(model, cache, n) for n in self.sizes}
        self.traces = {}
        self.last = self.residuals[len(model.layers) % 3]
        self.head, self.logits = model.head.bind(self.last, scratch=model.head_scratch, metadata=self.metadata)

    def bind(self, model, cache, rows):
        x = self.residuals
        ops = [bind_embedding(model.embedding, self.tokens, x[0], rows)]
        for i, (kind, layer) in enumerate(zip(model.pattern, model.layers)):
            src, dst = x[i % 3], x[(i + 1) % 3]
            if kind == "E":
                op, _ = bind_prompt(layer, self.exchange, x[(i - 1) % 3], src, dst, rows)
            elif kind == "-":
                op, _, _ = bind_dense(
                    layer, self.exchange, src, dst, rows, pipeline=self.dense_pipeline, alias_down=self.dense_alias
                )
            else:
                mode = self.gdp_mode
                if self.later_gdp_mode is not None and i >= self.ordered_layers:
                    mode = self.later_gdp_mode
                pair = ProjectionPair(layer, mode=prompt_gdp_mode(mode, rows, self.rolling_gdp) if kind == "M" else 0)
                if rows == 4096 and kind == "M" and self.tp_4096 != "control":
                    assert self.rolling_gdp
                    if self.tp_4096 in self.wave64_trials:
                        # Shadow W1 consumes 64-row slices. Issue up to
                        # two at the next opportunity on the input link.
                        pair.mode |= 3 << 64
                        if layer.shadow_v:
                            pair.mode |= self.wave64_trials[self.tp_4096] << 66
                            if self.tp_4096 == "wave64_lag_pull_heads_scan" or pair.mode & (1 << 72):
                                pair.mode |= 3 << 58
                        pair.tp_plan = "direct8lead8"
                    else:
                        pair.tp_plan = self.tp_4096
                if kind == "*" and not self.extended_scan and 32768 <= self.table.shape[-1] * 32 < 262144:
                    pair.stage.parallel_select = True
                    pair.stage.dual_sender = True
                    pair.stage.fast_scatter = True
                    pair.stage.prefetch_panels = True
                    pair.stage.local_kv = cache[i][0].shape[-1] == 512
                    if rows == 4096 and (options := os.environ.get("NEMO_WINDOW_KV")):
                        assert self.standard_dsa and pair.stage.local_kv and model.bucket == 16
                        assert self.retain_down and self.tiled_up and self.join_first
                        window_kv.configure(pair.stage, options)
                    if rows == 4096 and pair.stage.hold_kv:
                        # Decode projections and the vocabulary head share
                        # these shards. Neither runs between DSA windows.
                        assert model.bucket == 16 and model.early_weights is not None
                        assert model.boundary.projection is model.early_weights is model.head_scratch
                        pair.stage.kv_workspace = model.early_weights
                    if self.standard_dsa and pair.stage.local_kv:
                        # BF16 keys fit in the local gather layout. Keep projection
                        # and index workers busy across the 512-row windows.
                        pair.stage.four_scatter = self.four_scatter
                        if self.retain_down and 512 <= rows <= 4096:
                            pair.stage.retain_down = True
                        if rows == 4096 and self.tiled_up:
                            # The 256 + 10 × 384 schedule has nine equal-sized
                            # boundaries and a separate first W2 + W1 case.
                            pair.stage.tiled_up = True
                            pair.stage.join_first = self.join_first
                        pair.stage.overlap_projections = True
                        pair.stage.interleave_rows = True
                        pair.stage.local_index = 4
                        pair.stage.pull_rows = 8
                        pair.stage.split_suffix = True
                        pair.stage.split_pair_suffix = True
                        pair.stage.split_small_suffix = True
                        pair.stage.implicit_first = True
                if (
                    self.long_layout
                    and kind == "*"
                    and (self.extended_scan or self.table.shape[-1] * 32 >= 262144)
                    and pair.stage.long_shards is None
                ):
                    # All buckets use native ordering below 32K. In the
                    # six-shard program switch per query across the boundary.
                    if self.extended_scan:
                        # Keep native table length and score refinement on all
                        # prompt buckets, including the shorter final block.
                        assert cache[i][0].shape[-1] == 512 and cache[i][-1] == 32
                        pair.stage.refine = True
                    pair.stage.early_direct = True
                    pair.stage.hybrid, pair.stage.hybrid_native = True, False
                    pair.stage.long_shards = 6
                    pair.stage.split_merge = True
                    pair.stage.ordered_bits = True
                    pair.stage.fast_refine = True
                    pair.stage.four_head_refine = True
                    pair.stage.local_refine = True
                    pair.stage.screen_rows = True
                    pair.stage.multicast_after = 32768
                    pair.stage.align_cutoff = True
                    pair.stage.global_cutoff = True
                    pair.stage.detach_at = 3456
                    pair.stage.overlap_loader = True
                    pair.stage.adaptive_compact = True
                    pair.stage.screen_bands = True
                    # Split over the same six ordered shards. Reuse the
                    # initial cutoff sample while refining sparse winners.
                    pair.stage.third_direct = True
                    pair.stage.dual_sender = True
                    pair.stage.prefetch_panels = True
                    pair.stage.paired_counts = 1
                    pair.stage.sample_threshold = 4
                    pair.stage.fast_cutoff = True
                    pair.stage.blend_and_screen = True
                    pair.stage.pilot_carry = True
                    pair.stage.pilot_tail = 81920
                    if cache[i][0].shape[-1] == 272:
                        pair.stage.resident_compact = True
                        pair.stage.fast_compact = True
                        pair.stage.kv_pairs = True
                    else:
                        assert cache[i][0].shape[-1] == 512
                        pair.stage.block_qk = True
                        pair.stage.early_stream = True
                        # Above 32K, seven additional workers read the last
                        # shard of the BF16 million-token scan. Only the
                        # 512-row, six-shard shape binds the extra workers.
                        if self.extended_scan:
                            million_scan.configure(pair.stage, "paired_adjacent")
                        elif model.bf16_million:
                            scan = os.environ.get("NEMO_MILLION_SCAN", "striped")
                            million_scan.configure(pair.stage, scan, os.environ.get("NEMO_RESIDENT_OPTIONS") or None)
                            if pair.stage.relay_depth == 3:
                                from .moe.ahead import workspace

                                assert model.bucket == 1
                                if model.early_weights is None:
                                    model.early_weights = workspace(model.mesh)
                                pair.stage.relay_workspace = model.early_weights
                if kind == "*" and rows == 4096 and getattr(pair.stage, "rolling_tail", 0):
                    from .dsa.prefill.overlay.rolling import bind as bind_rolling

                    assert self.long_layout and model.bf16_million and pair.stage.overlap_projections
                    op, _, _ = bind_rolling(
                        pair,
                        self.exchange,
                        src,
                        dst,
                        rows,
                        metadata=self.metadata,
                        cache=cache[i],
                        table=self.table,
                        tail=pair.stage.rolling_tail,
                        edges=getattr(pair.stage, "rolling_edges", None),
                    )
                else:
                    op, _, _ = pair.bind_wide(
                        self.exchange, src, dst, rows, metadata=self.metadata, cache=cache[i], table=self.table
                    )
            ops.append(op)

        def run():
            for op in ops:
                op()

        run.programs = tuple(ops)
        return run

    def inputs(self, tokens, start, lane):
        n = len(tokens)
        self.host_tokens.zero_()
        self.host_tokens.view(-1)[:n] = torch.as_tensor(tokens, dtype=torch.int32)
        self.host_metadata[0, :3] = torch.tensor([start, lane, n], dtype=torch.int32)
        self.rt.put(self.tokens, self.host_tokens)
        self.rt.put(self.metadata, self.host_metadata)

    def warmup(self):
        self.rt.put(self.table, torch.ones(tuple(self.table.shape), dtype=torch.int32))
        self.inputs([1], 0, 0)
        for size, op in self.bindings.items():
            print("warm prompt bucket", size, flush=True)
            op()
            self.rt.sync()
        self.head()
        self.rt.sync()

    def capture(self):
        for size, op in self.bindings.items():
            if size not in self.traces:
                self.traces[size] = self.rt.capture(op)

    def release(self):
        for trace in self.traces.values():
            self.rt.release(trace)
        self.traces.clear()

    def run(self, tokens, start, lane, table, final):
        self.rt.put(self.table, table)
        stride = self.sizes[-1]
        for offset in range(0, len(tokens), stride):
            piece = tokens[offset : offset + stride]
            self.inputs(piece, start + offset, lane)
            size = next(n for n in self.sizes if n >= len(piece))
            self.rt.replay(self.traces[size])
        if final:
            self.head()
            return self.logits
        return None
