"""Faster pieces of the traced sampler step (serving/README.md, "Sampler step speed").

GrammarMask replaces TTSampling._apply_grammar_bitmask (about 9 programs that unpack the int32 mask into
[32, 2048, 32] int32 tensors, then a full-vocab where + add: 1.13 ms of the 1.65 ms step, prof_sampler) with one
dataflow program (sampler_kernels/gmask.cpp) that reads the packed mask and rewrites, in place, only the logits tiles
some row restricts. Exact: a logit becomes -inf where its bit is 0 and is untouched elsewhere, as logits + where(bit,
0, -inf) for every finite logit.

CandidateStage replaces the ~32 small programs after the all-gather (global indices, min_p + bound watch, greedy
tie-break; about 150 us) with one program on 16 cores (sampler_kernels/cand.cpp).

GrammarMask is the default since job gmask, CandidateStage since job cand (NEMOCHONK_SAMPLER_GMASK=ttnn /
NEMOCHONK_SAMPLER_CAND=ttnn restore the ttnn ops), LocalTopK since jobs topk32 + draw2 (NEMOCHONK_SAMPLER_TOPK=ttnn).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn

from .sampler_draw_ref import draw_reference, draw_uniform  # noqa: F401  (host emulation of the draw)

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

    def __init__(self, mesh, sampler, cores=(8, 2), draws=False):
        self.mesh = mesh
        self.s = sampler
        self.cx, self.cy = cores
        assert self.cx * self.cy * 2 == ROWS
        self._pd = {}
        # draws=True: TTSampling calls self.draw (the token is drawn in this program; no manual_seed + ttnn.sampling)
        self.draws = draws

    def _program(self, CT, ib, draw=False, packed=False):
        cores = [ttnn.CoreCoord(x, y) for y in range(self.cy) for x in range(self.cx)]
        rs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.cx - 1, self.cy - 1))])
        # [vals][idx][5 column chunks][out vals][out idx, 64 B rounded][4 param chunks + token chunk (draw)]
        scratch = 4096 * -(-(CT * 2 * 64 * 2 + 5 * 64 + CT * 2 * 32 + -(-CT * 32 * 4 // 64) * 64 + 5 * 64) // 4096)
        cb = ttnn.CBDescriptor(total_size=2 * scratch, core_ranges=rs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=TILE)])
        kernels = []
        for risc, (proc, noc) in enumerate(((ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
                                            (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1))):
            rt = [(c, [2 * i + risc, risc * scratch]) for i, c in enumerate(cores)]
            kernels.append(ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "cand.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=rs, compile_time_args=[], named_compile_time_args=[],
                defines=([("CAND_DRAW", "1")] if draw else []) + ([("CAND_PACKED", "1")] if packed else []),
                runtime_args=rt,
                common_runtime_args=[0] * (18 if draw else 13),
                config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc)))
        return kernels, [cb]

    def _run(self, values, indices, out_v, out_i, draw_args):
        s = self.s
        packed = indices is None  # LocalTopK packed output gathered once: tile 2t values, 2t + 1 uint16 index bits
        C = values.padded_shape[-1] // (2 if packed else 1)
        assert values.padded_shape[-2] == ROWS and C % 32 == 0
        assert values.dtype == ttnn.bfloat16 and values.layout == ttnn.TILE_LAYOUT
        if not packed:
            assert tuple(indices.padded_shape) == tuple(values.padded_shape) and indices.layout == ttnn.TILE_LAYOUT
            assert indices.dtype in (ttnn.uint16, ttnn.uint32, ttnn.int32), indices.dtype
        assert s.min_p_offset_tensor is not None, "CandidateStage needs enable_min_p()"
        ib = 2 if packed or indices.dtype == ttnn.uint16 else 4
        CT = C // 32
        nshards = C // s.max_top_k
        key = (CT, ib, draw_args is not None, packed)
        if key not in self._pd:
            self._pd[key] = self._program(CT, ib, draw=draw_args is not None, packed=packed)
        kernels, cbs = self._pd[key]
        cols = (s.min_p_offset_tensor, s.min_p_watch, s.min_p_watch_steps, s.min_p_bound_hits, s._greedy_col)
        outs = [t for t in (out_v, out_i) if t is not None]
        common = [values.buffer_address(), (values if packed else indices).buffer_address(), ib, CT] + [
            t.buffer_address() for t in cols] + [
            out_v.buffer_address() if out_v is not None else 0, out_i.buffer_address() if out_i is not None else 0,
            s.padded_vocab_size // nshards, s.max_top_k]
        if draw_args is not None:  # CAND_DRAW build: k, p, 1/T, seeds, tokens
            common += [t.buffer_address() for t in draw_args]
            outs.append(draw_args[-1])
        assert len(common) == (18 if draw_args is not None else 13)
        for k in kernels:
            k.common_runtime_args = common
        ins = [values] if packed else [values, indices]
        ttnn.generic_op([*ins, *cols, *outs], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))

    def __call__(self, values, indices):
        """indices None: values is LocalTopK's packed output gathered (bf16 [1,1,32,2C])."""
        shape = values.shape if indices is not None else ttnn.Shape([1, 1, ROWS, values.padded_shape[-1] // 2])
        out_v = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                               ttnn.DRAM_MEMORY_CONFIG)
        out_i = ttnn.allocate_tensor_on_device(shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh,
                                               ttnn.DRAM_MEMORY_CONFIG)
        self._run(values, indices, out_v, out_i, None)
        return out_v, out_i

    def draw(self, values, indices, out_tok=None):
        """Candidate stage + the draw in one program (cand.cpp draw mode): the token of every row -> out_tok (uint32
        ROW_MAJOR [1,1,1,32], DRAM interleaved; allocated if None) from k_tensor, p_tensor, temp_tensor (1/T) and
        seeds_tt_tensor. Replaces manual_seed + ttnn.sampling; draw_reference is its host emulation."""
        s = self.s
        if out_tok is None:
            out_tok = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, ROWS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                                     self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        params = (s.k_tensor, s.p_tensor, s.temp_tensor, s.seeds_tt_tensor, out_tok)
        for t, dt in zip(params, (ttnn.uint32, ttnn.bfloat16, ttnn.bfloat16, ttnn.uint32, ttnn.uint32)):
            mc = t.memory_config()
            assert t.dtype == dt and t.layout == ttnn.ROW_MAJOR_LAYOUT and t.padded_shape[-1] == ROWS, (t.dtype, t.shape)
            assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
            assert math.prod(t.padded_shape) == ROWS, t.padded_shape  # one page (k/seeds/tokens 128 B, p/temp 64 B)
        self._run(values, indices, None, None, params)
        return out_tok


class LocalTopK:
    """Per-chip top-32 of the logits rows (TTSampling.local_topk contract: (x bf16 [1,1,32,W] TILE DRAM, k=32) ->
    (values bf16 TILE [1,1,32,32], indices uint16 TILE [1,1,32,32] within the shard), sorted descending; ties pick
    arbitrary indices as the stock unstable ttnn.topk). One program on G cores (sampler_kernels/topk_*.cpp): the FPU's
    row maxima of every tile ("groups"), the 32 best groups per row on a merge core, then the exact top-32 of those
    groups' 1024 values (topk_writer.cpp states why that is exact)."""

    def __init__(self, mesh, cores=(8, 8)):
        self.mesh = mesh
        self.cx, self.cy = cores
        self.G = self.cx * self.cy
        assert self.G >= ROWS
        self._pd = {}
        # merge version: 1 topk_writer.cpp, 2 topk_writer2.cpp (job topk2), 3 topk_writer3.cpp + topk_reader3.cpp (both
        # merge scans split between BRISC and NCRISC; default since job topk3 at b6ad78b3eda: exact, test_sampler_card
        # and test_draw PASS, LocalTopK 76.8 -> 62.5 us)
        self.version = int(os.environ.get("NEMOCHONK_SAMPLER_TOPK_WRITER", "3"))
        assert self.version in (1, 2, 3), self.version
        # grammar fold (FoldedMask, version 3 only): the packed mask the next call applies (consumed by that call)
        self.pending_mask = None
        # TTSampling may call (x, k, packed=True) -> (values and indices in one bf16 [1,1,32,64], None), gathered once
        # (NEMOCHONK_SAMPLER_AG=one, the default since job ag1; version 3 only)
        self.packed = ag_one_enabled() and self.version == 3

    def _program(self, tiles, masked=False, packed=False):
        G = self.G
        n = tiles // G
        assert tiles % G == 0 and n % 8 == 0, (tiles, G)
        cores = [ttnn.CoreCoord(x, y) for y in range(self.cy) for x in range(self.cx)]
        rs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.cx - 1, self.cy - 1))])
        noc = [self.mesh.worker_core_from_logical_core(c) for c in cores[:ROWS]]

        def cb(i, pages):
            return ttnn.CBDescriptor(total_size=pages * TILE, core_ranges=rs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=TILE)])

        stage = -(-ROWS * n * 2 // TILE)
        land = -(-G * n * 2 // TILE)
        assert not (masked or packed) or self.version == 3
        # TK_MASK: merge scratch + 2 KB of mask chunks (4 pages), CB 6 = the reader's mask block (32 rows x n words)
        cbs = [cb(0, 16), cb(1, 1), cb(2, n), cb(3, stage), cb(4, land), cb(5, 4 if masked else 3)]
        if masked:
            cbs.append(cb(6, -(-ROWS * n * 4 // TILE)))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=rs, initial_value=0)
                for i in range(3 if self.version == 3 else 1)]
        merge = []
        for v in noc:
            merge += [v.x, v.y]
        dm = ttnn.DataMovementConfigDescriptor

        def kd(name, rt, ncommon, config, defines=()):
            return ttnn.KernelDescriptor(
                kernel_source=str(KDIR / name), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=rs, compile_time_args=[], named_compile_time_args=[], defines=list(defines),
                runtime_args=rt, common_runtime_args=[0] * ncommon, config=config)

        mdef = [("TK_MASK", "1")] if masked else []
        rd = kd("topk_reader3.cpp", [(c, [i * n, i]) for i, c in enumerate(cores)], 3 + masked,
                dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0), mdef) if self.version == 3 else kd(
                dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)) if self.version == 3 else kd(
                "topk_reader.cpp", [(c, [i * n]) for i, c in enumerate(cores)], 2,
                dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0))
        # NEMOCHONK_SAMPLER_TOPK_WRITER=2 / 1 select the earlier merges
        writer = {1: "topk_writer.cpp", 2: "topk_writer2.cpp", 3: "topk_writer3.cpp"}[self.version]
        wr = kd(writer, [(c, [i] + merge) for i, c in enumerate(cores)], 5 + masked,
                dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                mdef + ([("TK_PACKED", "1")] if packed else []))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False,
                                          math_approx_mode=False)
        cp = kd("topk_compute.cpp", [(c, []) for c in cores], 1, cc)
        return [rd, wr, cp], cbs, sems, n

    def __call__(self, x, k=32, packed=False):
        assert k == 32, k
        W = x.padded_shape[-1]
        assert x.padded_shape[-2] == ROWS and x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT
        mc = x.memory_config()
        assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        assert W <= 65536
        tiles = W // 32
        mask, self.pending_mask = self.pending_mask, None
        if mask is not None:
            assert mask.shape[-1] * 32 == W and mask.shape[-2] == ROWS, (mask.shape, W)
            assert mask.dtype == ttnn.int32 and mask.layout == ttnn.ROW_MAJOR_LAYOUT
            mmc = mask.memory_config()
            assert mmc.buffer_type == ttnn.BufferType.DRAM and mmc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        key = (tiles, mask is not None, packed)
        if key not in self._pd:
            self._pd[key] = self._program(tiles, masked=mask is not None, packed=packed)
        (rd, wr, cp), cbs, sems, n = self._pd[key]
        if packed:
            out_v = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, ROWS, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                   self.mesh, ttnn.DRAM_MEMORY_CONFIG)
            out_i = None
        else:
            shape = ttnn.Shape([1, 1, ROWS, 32])
            out_v = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                   ttnn.DRAM_MEMORY_CONFIG)
            out_i = ttnn.allocate_tensor_on_device(shape, ttnn.uint16, ttnn.TILE_LAYOUT, self.mesh,
                                                   ttnn.DRAM_MEMORY_CONFIG)
        oi = out_v if packed else out_i
        madd = [mask.buffer_address()] if mask is not None else []
        rd.common_runtime_args = [x.buffer_address(), n] + ([self.G] if self.version == 3 else []) + madd
        wr.common_runtime_args = [n, self.G, x.buffer_address(), out_v.buffer_address(), oi.buffer_address()] + madd
        cp.common_runtime_args = [n]
        ttnn.generic_op([x, out_v] + ([] if packed else [out_i]) + ([mask] if mask is not None else []),
                        ttnn.ProgramDescriptor(kernels=[rd, wr, cp], semaphores=sems, cbs=cbs))
        return out_v, out_i


def ag_one_enabled() -> bool:
    # LocalTopK values + indices in one tensor, one all-gather; default since job ag1 (08c4ed5dbaf: packed output
    # bit-exact on 7 cases, same tokens as two gathers over 10 sets, test_sampler_card PASS alone and with the fold,
    # test_draw PASS; traced step 99.3 -> 93.0 us). NEMOCHONK_SAMPLER_AG=two keeps two all-gathers
    return os.environ.get("NEMOCHONK_SAMPLER_AG", "one") == "one"


def topk_enabled() -> bool:
    # default since job topk32 (c316ee56d35; exact on 7 cases, test_sampler_card PASS with it) and job draw2 (traced step
    # 432 -> 246 us with it); NEMOCHONK_SAMPLER_TOPK=ttnn keeps ttnn.topk
    return os.environ.get("NEMOCHONK_SAMPLER_TOPK", "fused") == "fused"


def enabled() -> bool:
    # the device grammar mask program (GrammarMask) since job gmask (d6acaf703a2): bit-exact vs the ttnn path and the
    # host on 5 masks, test_sampler_card PASS. NEMOCHONK_SAMPLER_GMASK=fused keeps GrammarMask; =ttnn the ttnn ops
    return os.environ.get("NEMOCHONK_SAMPLER_GMASK", "fold") in ("fused", "fold")


def fold_enabled() -> bool:
    # the mask folded into LocalTopK v3 (FoldedMask; falls back to GrammarMask off that path), default since job fold
    # (37f010b7177: exact vs torch.topk of the masked shards on 5 masks, test_sampler_card and test_draw PASS; traced
    # grammar step 120.1 -> 106.5 us) and job ag1 (08c4ed5dbaf: test_sampler_card PASS with the fold + one all-gather)
    return os.environ.get("NEMOCHONK_SAMPLER_GMASK", "fold") == "fold"


class FoldedMask(GrammarMask):
    """The grammar mask folded into LocalTopK (topk_reader3/topk_writer3 built with TK_MASK): called where
    TTSampling applies the mask, it hands the packed mask to the sampler's LocalTopK for its next call and returns the
    logits unchanged (they stay unmasked in DRAM). Only when that call is certain to be the next consumer of the
    logits: LocalTopK version 3 on the per-shard path, no forced argmax, no multi-step reduction, no logprobs (the
    logprob logits would be unmasked). Otherwise GrammarMask runs as before."""

    def __call__(self, logits):
        s = self.sampler
        lt = getattr(s, "local_topk", None)
        mask = s.grammar_bitmask_tensor
        if mask is None:
            raise RuntimeError("device grammar buffers were not enabled before sampling")
        W = logits.padded_shape[-1]
        if (isinstance(lt, LocalTopK) and lt.version == 3 and s.max_top_k == 32 and logits.dtype == ttnn.bfloat16
                and mask.shape[-1] * 32 == W and W & (W - 1) == 0 and W // 32 % (8 * lt.G) == 0  # no pad before topk
                and not getattr(s, "_force_argmax_sampling", True) and not getattr(s, "multi_step_reduction", True)
                and not s.log_probs_calculator.enable_log_probs):
            lt.pending_mask = mask
            return logits
        return super().__call__(logits)


def draw_enabled() -> bool:
    # the draw inside the candidate stage (no manual_seed + ttnn.sampling), default since jobs draw2 (550f873ba9f) and
    # topk2 (a00619cfb0b): tokens bit-exact vs the host emulation (stage and TTSampling, eager and traced, all chips),
    # seed traps, distribution, test_sampler_card PASS; NEMOCHONK_SAMPLER_DRAW=ttnn keeps manual_seed + ttnn.sampling
    return os.environ.get("NEMOCHONK_SAMPLER_DRAW", "fused") == "fused"


def cand_enabled() -> bool:
    # default since job cand (bc181ee898b): values, indices and watch counters equal to the ttnn ops; test_sampler_card
    # PASS with it alone and with the fused mask
    return os.environ.get("NEMOCHONK_SAMPLER_CAND", "fused") == "fused"


def install(mesh, sampler):
    """Route the sampler's grammar mask through GrammarMask, or FoldedMask with NEMOCHONK_SAMPLER_GMASK=fold (instance
    attribute; models/common is unchanged)."""
    sampler._apply_grammar_bitmask = (FoldedMask if fold_enabled() else GrammarMask)(mesh, sampler)
    return sampler
