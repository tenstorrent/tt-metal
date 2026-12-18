"""Faster pieces of the traced sampler step (serving/README.md, "Sampler step speed").

GrammarMask replaces TTSampling._apply_grammar_bitmask (about 9 programs that unpack the int32 mask into
[32, 2048, 32] int32 tensors, then a full-vocab where + add: 1.13 ms of the 1.65 ms step, prof_sampler) with one
dataflow program (sampler_kernels/gmask.cpp) that reads the packed mask and rewrites, in place, only the logits tiles
some row restricts. Exact: a logit becomes -inf where its bit is 0 and is untouched elsewhere, as logits + where(bit,
0, -inf) for every finite logit.

CandidateStage replaces the ~32 small programs after the all-gather (global indices, min_p + bound watch, greedy
tie-break; about 150 us) with one program on 16 cores (sampler_kernels/cand.cpp).

GrammarMask is the default since job gmask (NEMOCHONK_SAMPLER_GMASK=ttnn restores the ttnn ops). CandidateStage is opt-in
(NEMOCHONK_SAMPLER_CAND=fused) until its device check passes.
"""
from __future__ import annotations

import os
from pathlib import Path

import ttnn

KDIR = Path(__file__).resolve().parent / "sampler_kernels"
ROWS = 32
TILE = 2048  # bf16 32 x 32


class GrammarMask:
    """Callable with TTSampling._apply_grammar_bitmask's contract: logits (bf16 [1,1,32,W] TILE, DRAM interleaved,
    W = this chip's vocab shard) masked in place by sampler.grammar_bitmask_tensor and returned."""

    def __init__(self, mesh, sampler, cores=(8, 8)):
        self.mesh = mesh
        self.sampler = sampler
        grid = mesh.compute_with_storage_grid_size()
        self.cx, self.cy = min(cores[0], grid.x), min(cores[1], grid.y)
        self._pd = {}

    def _program(self, logits, mask):
        W = logits.padded_shape[-1]
        tiles = W // 32
        words = mask.shape[-1]
        assert logits.padded_shape[-2] == ROWS and logits.dtype == ttnn.bfloat16 and logits.layout == ttnn.TILE_LAYOUT
        assert words * 32 == W, (words, W)
        assert mask.shape[-2] == ROWS and mask.dtype == ttnn.int32 and mask.layout == ttnn.ROW_MAJOR_LAYOUT
        for t in (logits, mask):
            mc = t.memory_config()
            assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        ncores = self.cx * self.cy
        workers = 2 * ncores
        assert tiles % workers == 0, (tiles, workers)
        n = tiles // workers
        assert n <= 32 and n % 16 == 0, n  # dirty bitmask; 64 B aligned mask reads
        scratch = ROWS * n * 4 + n * TILE  # per RISC
        cores = [ttnn.CoreCoord(x, y) for y in range(self.cy) for x in range(self.cx)]
        rs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.cx - 1, self.cy - 1))])
        pages = -(-2 * scratch // TILE)
        cb = ttnn.CBDescriptor(total_size=pages * TILE, core_ranges=rs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=TILE)])
        common = [logits.buffer_address(), mask.buffer_address(), words * 4, n]
        kernels = []
        for risc, (proc, noc) in enumerate(((ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
                                            (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1))):
            rt = [(c, [(2 * i + risc) * n, risc * scratch]) for i, c in enumerate(cores)]
            kernels.append(ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "gmask.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=rs, compile_time_args=[], named_compile_time_args=[], defines=[], runtime_args=rt,
                common_runtime_args=common, config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc)))
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])

    def __call__(self, logits):
        mask = self.sampler.grammar_bitmask_tensor
        if mask is None:
            raise RuntimeError("device grammar buffers were not enabled before sampling")
        key = (logits.buffer_address(), mask.buffer_address(), tuple(logits.padded_shape))
        if key not in self._pd:
            self._pd[key] = self._program(logits, mask)
        ttnn.generic_op([mask, logits], self._pd[key])
        return logits


class CandidateStage:
    """One program (sampler_kernels/cand.cpp) for the gathered candidates: global indices (untilized uint32), min_p with
    the bound watch, and the greedy tie-break -- TTSampling's typecast / add / to_memory_config / untilize,
    _apply_min_p and _adjust_values_for_tiebreak (about 32 programs, 150 us of the step). Contract of
    TTSampling.candidate_stage: (gathered values bf16 [1,1,32,C] TILE, gathered per-shard indices uint16/uint32
    [1,1,32,C] TILE) -> (sampling values bf16 TILE, global indices uint32 ROW_MAJOR), both [1,1,32,C]."""

    def __init__(self, mesh, sampler, cores=(8, 2)):
        self.mesh = mesh
        self.s = sampler
        self.cx, self.cy = cores
        assert self.cx * self.cy * 2 == ROWS
        self._pd = {}

    def _program(self, CT, ib):
        cores = [ttnn.CoreCoord(x, y) for y in range(self.cy) for x in range(self.cx)]
        rs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.cx - 1, self.cy - 1))])
        scratch = 4096 * -(-(CT * 2 * 64 * 2 + 5 * 64 + CT * 2 * 32 + CT * 32 * 4) // 4096)
        cb = ttnn.CBDescriptor(total_size=2 * scratch, core_ranges=rs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=TILE)])
        kernels = []
        for risc, (proc, noc) in enumerate(((ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
                                            (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1))):
            rt = [(c, [2 * i + risc, risc * scratch]) for i, c in enumerate(cores)]
            kernels.append(ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "cand.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=rs, compile_time_args=[], named_compile_time_args=[], defines=[], runtime_args=rt,
                common_runtime_args=[0] * 13, config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc)))
        return kernels, [cb]

    def __call__(self, values, indices):
        s = self.s
        C = values.padded_shape[-1]
        assert values.padded_shape[-2] == ROWS and C % 32 == 0 and tuple(indices.padded_shape) == tuple(values.padded_shape)
        assert values.dtype == ttnn.bfloat16 and values.layout == ttnn.TILE_LAYOUT and indices.layout == ttnn.TILE_LAYOUT
        assert indices.dtype in (ttnn.uint16, ttnn.uint32, ttnn.int32), indices.dtype
        assert s.min_p_offset_tensor is not None, "CandidateStage needs enable_min_p()"
        ib = 2 if indices.dtype == ttnn.uint16 else 4
        CT = C // 32
        nshards = C // s.max_top_k
        key = (CT, ib)
        if key not in self._pd:
            self._pd[key] = self._program(CT, ib)
        kernels, cbs = self._pd[key]
        out_v = ttnn.allocate_tensor_on_device(values.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                               ttnn.DRAM_MEMORY_CONFIG)
        out_i = ttnn.allocate_tensor_on_device(values.shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh,
                                               ttnn.DRAM_MEMORY_CONFIG)
        cols = (s.min_p_offset_tensor, s.min_p_watch, s.min_p_watch_steps, s.min_p_bound_hits, s._greedy_col)
        common = [values.buffer_address(), indices.buffer_address(), ib, CT] + [t.buffer_address() for t in cols] + [
            out_v.buffer_address(), out_i.buffer_address(), s.padded_vocab_size // nshards, s.max_top_k]
        for k in kernels:
            k.common_runtime_args = common
        ttnn.generic_op([values, indices, *cols, out_v, out_i],
                        ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out_v, out_i


def enabled() -> bool:
    # default since job gmask (d6acaf703a2): bit-exact vs the ttnn path and the host on 5 masks, test_sampler_card PASS
    return os.environ.get("NEMOCHONK_SAMPLER_GMASK", "fused") == "fused"


def cand_enabled() -> bool:
    return os.environ.get("NEMOCHONK_SAMPLER_CAND", "ttnn") == "fused"


def install(mesh, sampler):
    """Route the sampler's grammar mask through GrammarMask (instance attribute; models/common is unchanged)."""
    sampler._apply_grammar_bitmask = GrammarMask(mesh, sampler)
    return sampler
