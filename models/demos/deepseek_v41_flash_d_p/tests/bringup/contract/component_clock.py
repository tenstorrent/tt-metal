# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Investigation only. Device wall-clock spans include queue stalls and timestamp marker overhead."""

from contextlib import contextmanager
from time import perf_counter_ns

import pytest

import ttnn
from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, history_gather, single_gather
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

PROBES = (0, 9, 19, 50, 101, 203)


class Timeline(gather_hide.Stamps):
    SLOTS = 8192


class ComponentClock:
    def __init__(self, mesh, model):
        self.mesh, self.model = mesh, model
        assert settings.get("ENGRAM_TABLE") == "resident"
        assert all(rows.mode == "resident" for rows in model.engram.values())
        self.data = {
            "layers": {
                i: dict(part=b.part, steps=[s.name for s in b.steps], ratio=model.cfg.ratio(i))
                for i, b in model.blocks.items()
            },
            "settings": {
                key: settings.get(key)
                for key in (
                    "ENGRAM_TABLE",
                    "FFN_FEED",
                    "HISTORY_FORMAT",
                    "SINGLE_GATHER_ENGINE",
                    "SINGLE_GATHER_ENGINE_MIN_HIST",
                    "HISTORY_GATHER_HIDE",
                    "DECODER_SKIP",
                    "SERVING_LOAD",
                    "PREFILL_END",
                    "MOE_SHARED_OWNER_MOVE",
                )
            },
            "spans": {},
            "host_wait_ms": [],
            "calibration": [],
        }
        self.in_engine = False

        self.timeline = Timeline(mesh, None)
        self.mark()  # Compile before warmup.
        self.calibrate()

    def mark(self):
        assert self.timeline.n < self.timeline.SLOTS
        return self.timeline("compute")

    def calibrate(self):
        # Outside timed submissions. Bound clock conversion against host monotonic time over the run.
        ttnn.synchronize_device(self.mesh)
        start = perf_counter_ns()
        slots = [self.mark() for _ in range(65)]
        ttnn.synchronize_device(self.mesh)
        self.data["calibration"].append((start, slots, perf_counter_ns()))

    def read(self):
        self.calibrate()
        chips = [row[: self.timeline.n].tolist() for row in self.timeline.read()]
        assert len(chips) == 32
        assert all(0 < row[0] and all(a < b for a, b in zip(row, row[1:])) for row in chips)
        self.data["chip_cycles"] = chips
        return self.data

    def wrap(self, name, fn, *, engine=False):
        def run(*args, **kwargs):
            if self.in_engine:
                return fn(*args, **kwargs)
            # Never enqueue a marker between the live gather engine's launch and STOP.
            if engine and not args[0].live():
                return fn(*args, **kwargs)
            self.in_engine = engine
            try:
                before = perf_counter_ns()
                start = self.mark()
                out = fn(*args, **kwargs)
                returned = perf_counter_ns()
                end = self.mark()
                self.spans.append((self.layer, name, before, start, returned, end))
                return out
            finally:
                self.in_engine = False

        return run

    @contextmanager
    def measure(self, chunk):
        self.layer = -1
        self.spans = []
        self.data["spans"][chunk] = self.spans
        with pytest.MonkeyPatch.context() as patch:

            def methods(obj, names, prefix):
                for key in names.split():
                    if hasattr(obj, key):
                        patch.setattr(obj, key, self.wrap(prefix + key, getattr(obj, key)))

            methods(single_gather, "begin", "history.")
            methods(self.model, "embed _snapshot prefetch_history prefetch_index_keys", "model.")
            methods(ttnn.bringup.ds41.moe_block, "moe_head sparse_dispatch_2d routed_experts_combine moe_tail", "moe.")
            methods(ttnn.bringup.ds41, "ring_indexer_score", "index.")
            methods(history_gather, "_pack _gather_full _tail_part _tail_gather _write_owner_rows", "history.")
            cls = single_gather.SingleEngine
            patch.setattr(cls, "phase", self.wrap("engine.phase", cls.phase, engine=True))
            for block in self.model.blocks.values():
                # Full blocks dispatch through the cached LEAN_PY overrides. Terminal KV uses the raw step table.
                full = block.part == "full"
                steps = block._lean_overrides() if full else block.fns
                for key, fn in steps.items():
                    if key not in (
                        "router",
                        "shared_expert",
                        "moe_add",
                        "attn_collapse",
                        "ffn_collapse",
                        "ffn_hc",
                        "ffn_norm",
                    ):
                        patch.setitem(steps, key, self.wrap("step." + key, fn))
                if full:
                    methods(block.attention, "_window_region _compressed _index_region _q _sdpa _out", "attn.")
                    if block.indexer is not None:
                        methods(block.indexer, "_keys topk_of", "index.")
            # The no-sink adapter runs in order. Mark the entire call, including
            # time outside step functions, without introducing extra mesh waits.
            layer = self.model.layer

            def tagged(i, *args, **kwargs):
                self.layer = i
                return layer(i, *args, **kwargs)

            patch.setattr(self.model, "layer", tagged)
            start = self.mark()
            yield
            end = self.mark()
            assert self.layer == 39
            self.data.setdefault("bounds", {})[chunk] = (start, end)

    def waits(self):
        # The model already records blocking time inside Future.result(). Do not add this to the outer scopes.
        self.data["host_wait_ms"].append(
            {i: row["wait"] for i, row in self.model.engram_times.items() if isinstance(i, int) and "wait" in row}
        )
