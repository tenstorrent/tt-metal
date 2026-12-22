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
    stage,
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
            (shared_experts.SharedFlashExperts, "expert layout"),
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
        hook(history.HistoryScratch, "rank_and_gather", "rank + gather")
        hook(history, "rank_pairs", "topk", only="index layout")
        hook(history.RingScore, "__call__", "score layout")
        hook(stage, "bfp4_round_trip", "KV round trip")
        hook(stage, "gather_projection", "history gather")
        hook(ttnn, "matmul", "output matmul", only="output")
        hook(ttnn.experimental, "nlp_concat_heads", "output layout", only="output")
        hook(output.TtV41RoPE, "inverse", "inverse rope", only="output")
        hook(history.PairSource, "update", "index layout")
        hook(ttnn, "all_gather", "history gather", only="history")
        hook(ttnn, "all_gather", "window gather", only="window")
        hook(ttnn, "to_layout", "key conversion", only="score layout")
        hook(history, "bfp4_round_trip", "KV round trip")
        hook(ttnn.experimental, "sparse_kv_plan", "plan")
        hook(ttnn.experimental, "sparse_kv_dispatch", "dispatch")
        hook(ttnn.experimental.deepseek_prefill, "attach_flash_window", "attach")
        for op in (
            "stage_flash_history",
            "compose_flash_indices",
            "pack_flash_bfp4_rows",
            "mhc_pre_mix",
            "mhc_post_mix",
            "mhc_post_norm",
            "mhc_split_sinkhorn",
        ):
            hook(ttnn.experimental.deepseek_prefill, op, op)
        hook(residual.TtMHCWrap, "hc_mixes", "mix projection")
        hook(shared_experts, "_exchange", "exchange")
        hook(serving.ServedCache, "window", "snapshot")
        hook(serving.ServedCache, "history", "publish")
        hook(ttnn.transformer, "sparse_sdpa", "sparse SDPA")
        hook(ttnn.transformer, "sparse_sdpa_two_source", "sparse SDPA")
        hook(ttnn.experimental, "ring_indexer_score_dsa", "score")
        for op in ("moe_head", "sparse_dispatch_2d", "routed_experts_combine", "moe_tail"):
            hook(ttnn.experimental.moe_block, op, op)

    def capture(self, runtime, patch, dispatch):
        # Keep the overlap region intact. A worker inside the subdevice manager
        # cannot safely stamp both branches. Measure the joint interval instead.
        runtime._set_delivery(dispatch)
        self.layer = -1
        self.labels.clear()
        trace = runtime.overlap.controller = history.SubDeviceTraceController(runtime.mesh_device)
        with patch.context() as local:
            self.install(local)
            trace.begin_capture()
            try:
                self.mark("stage")
                runtime._run(1)
                self.mark("end")
                trace.end_capture()
            except BaseException:
                trace.abort_capture()
                raise
        assert self.layer == 20 and trace.num_segments == runtime.traces[1, dispatch].num_segments
        return trace, self.labels[:-1]

    @staticmethod
    def replay(runtime, trace):
        try:
            trace.replay()
        except BaseException:
            runtime.mesh_device.clear_loaded_sub_device_manager()
            runtime.overlap.ccl.reset_sparse_mla_overlap_semaphores()
            raise

    def measure(self, runtime, marked_traces, end):
        # Full aligned chunks leave all preceding IDs and prior ring rows intact.
        # Reissue the same device inputs without advancing host state.
        mesh = runtime.mesh_device
        dispatch = runtime._use_dispatch([end - 5120])
        trace, labels = marked_traces[dispatch]
        self.labels = labels + [(20, "end")]
        samples = []
        for pair in range(6):
            for marked in (True, False) if pair % 2 else (False, True):
                replay = trace if marked else runtime.traces[1, dispatch]
                ttnn.synchronize_device(mesh)
                start = perf_counter_ns()
                self.replay(runtime, replay)
                ms = (perf_counter_ns() - start) / 1e6
                if pair:
                    row = dict(end=end, pair=pair, wall_ms=ms, mode="dispatch" if dispatch else "gather")
                    if marked:
                        row["cycles"] = self.read()
                    samples.append(row)
        return samples
