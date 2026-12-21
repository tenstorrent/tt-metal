# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Compare plain and timestamped trace replays at identical SC1 depths."""

from functools import wraps
from pathlib import Path
from time import perf_counter_ns

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import (
    attention,
    compression,
    engram,
    engram_block,
    front,
    history,
    index_query,
    output,
    query,
    residual,
    serving,
    shared_experts,
    window_kv,
)


class Timeline:
    """A boundary writes the local worker clock on every chip without a host wait."""

    def __init__(self, mesh):
        self.labels = []
        self.layer = -1
        self.buffer = ttnn.allocate_tensor_on_device(
            ttnn.Shape([2048, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        origin = ttnn.CoreCoord(0, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(origin, origin)])
        self.scratch = ttnn.CBDescriptor(
            total_size=128, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, 128)]
        )
        self.kwargs = dict(
            kernel_source=str(Path(__file__).with_name("stamp.cpp")),
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(self.buffer).get_compile_time_args(),
            config=ttnn.ReaderConfigDescriptor(),
        )

    def mark(self, name):
        if len(self.labels) >= 2048:
            raise ValueError("Too many Flash profiling intervals")
        args = ttnn.RuntimeArgs()
        args[0][0] = [self.buffer.buffer_address(), len(self.labels)]
        kernel = ttnn.KernelDescriptor(runtime_args=args, **self.kwargs)
        program = ttnn.MeshProgramDescriptor()
        program[
            ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(7, 3))
        ] = ttnn.ProgramDescriptor(kernels=[kernel], cbs=[self.scratch], semaphores=[])
        ttnn.generic_op([self.buffer, self.buffer], program)
        self.labels.append((self.layer, name))

    def read(self):
        data = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(self.buffer)])
        stamps = data[:, : len(self.labels), 0] + (data[:, : len(self.labels), 1] << 32)
        cycles = stamps.diff(dim=1)
        assert cycles.shape == (32, len(self.labels) - 1) and cycles.min() > 0
        return cycles.tolist()

    def install(self, patch):
        # Labels describe the interval that starts at each marker. Nested calls
        # return to the enclosing label, so each cycle is counted once.
        self.current = "stage"

        def hook(owner, method, label, only=None):
            fn = getattr(owner, method)

            @wraps(fn)
            def call(*args, **kw):
                if only and self.current != only:
                    return fn(*args, **kw)
                if label in ("mix", "terminal"):
                    self.layer += 1
                parent = self.current
                self.current = label
                self.mark(label)
                result = fn(*args, **kw)
                self.current = parent
                self.mark(parent)
                return result

            patch.setattr(owner, method, call)

        for cls, name in [
            (front.FlashFront, "input"),
            (engram.EngramLookup, "lookup"),
            (residual.FlashResidual, "mix"),
            (attention.FlashAttention, "attention layout"),
            (attention.Window, "window"),
            (compression.HistoryProjection, "compression"),
            (shared_experts.SharedFlashExperts, "expert norm"),
            (shared_experts.TtMoEBlockFfn, "MoEBlock"),
            (residual.TerminalKV, "terminal"),
        ]:
            hook(cls, "__call__", name)
        for cls, name in [
            (engram_block.TtEngram, "engram gate"),
            (query.TtV41Query, "query"),
            (window_kv.TtV41WindowKV, "window KV"),
            (index_query.TtV41IndexQuery, "index query"),
            (output.TtV41Output, "output"),
        ]:
            hook(cls, "forward", name)
        hook(history.History, "write", "history")
        hook(history.PairSource, "extend", "concat")
        hook(history.PairSource, "update", "index layout")
        hook(ttnn, "all_gather", "history gather", only="history")
        hook(ttnn, "all_gather", "window gather", only="window")
        hook(ttnn, "to_layout", "key conversion", only="index layout")
        hook(history, "bfp4_round_trip", "KV round trip")
        hook(ttnn.experimental, "topk_large_indices", "topk")
        for op in ("stage_flash_history", "compose_flash_indices", "mhc_pre_mix", "mhc_post_mix", "mhc_split_sinkhorn"):
            hook(ttnn.experimental.deepseek_prefill, op, op)
        hook(residual.TtMHCWrap, "hc_mixes", "mix projection")
        hook(shared_experts, "_exchange", "exchange")
        hook(serving.ServedCache, "window", "snapshot")
        hook(serving.ServedCache, "history", "publish")
        hook(ttnn.transformer, "sparse_sdpa", "sparse SDPA")
        hook(ttnn.experimental, "indexer_score_dsa", "score")
        for op in ("moe_head", "sparse_dispatch_2d", "routed_experts_combine", "moe_tail"):
            hook(ttnn.experimental.moe_block, op, op)

    def capture(self, runtime, patch):
        mesh = runtime.mesh_device
        with patch.context() as local:
            self.install(local)
            for capture in (False, True):
                self.layer = -1
                self.labels.clear()
                if capture:
                    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
                try:
                    self.mark("stage")
                    runtime._run(1)
                    self.mark("end")
                finally:
                    if capture:
                        ttnn.end_trace_capture(mesh, trace, cq_id=0)
                ttnn.synchronize_device(mesh)
        assert self.layer == 20
        return trace

    def measure(self, runtime, trace, end):
        # Full aligned chunks leave all preceding IDs and 128 prior ring rows
        # intact. Reissue the same device inputs without advancing host state.
        mesh = runtime.mesh_device
        samples = []
        for pair in range(6):
            for marked in (True, False) if pair % 2 else (False, True):
                replay = trace if marked else runtime.traces[1]
                ttnn.synchronize_device(mesh)
                start = perf_counter_ns()
                ttnn.execute_trace(mesh, replay, cq_id=0, blocking=True)
                ms = (perf_counter_ns() - start) / 1e6
                if pair:
                    row = dict(end=end, pair=pair, wall_ms=ms)
                    if marked:
                        row["cycles"] = self.read()
                    samples.append(row)
        return samples
