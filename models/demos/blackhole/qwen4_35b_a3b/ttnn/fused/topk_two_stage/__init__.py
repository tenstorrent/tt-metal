# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``TopkTwoStage`` (TK2, P5.2): top-512 of the indexer score rows in two stages, so the cost follows the LIVE width and a row never exceeds the fused body.

Stage 1 ranks every 16,384-column segment (32 chunks of 512 = the ``FusedEndToEnd`` body: unique ``[bf16 | index]`` keys, a function of the key set alone) of every
user row on its own core, under the user's live bound (``valid`` [users, 1] u32; clamped on device to ``[min(512, W), W]``; an empty segment is one synthesized
-inf chunk; the ragged last segment holds the last ``W - (S - 1) * 16384`` columns) into candidate tables ``ids1`` / ``vals1`` [users, 1, 1, S * 512]; stage 2 ranks the
``S * 512`` candidates per user and translates the winning slots to columns (``(slot // 512) * 16384 + ids1[slot]``).  Segment rows are read in place from the
[users, 1, 1, W] score rows (no copy) and dealt STRIDED over the compute grid (a user's S segments land on S different cores).

The kernels are the GLM-5.3 ``custom_ops/topk_rows`` ones (compute and the writer's translation verbatim; the reader / writer ``row_stride`` and the reader's
``seg_in_row`` + bound clamp are the ``TK2:``-tagged hunks): ``kernels/``.  ``plan.py`` is the host model of every integer they compute.  K = 512 only.
"""

from __future__ import annotations

from pathlib import Path

import torch

import ttnn

from .plan import FUSED_MAX_CHUNKS, K, SEG, deal, n_segments

TILE_HW = 1024
FACE_WIDTH = 16
KERNELS = Path(__file__).resolve().parent / "kernels"
CB_IN, CB_IDX, CB_SCRATCH, CB_META, CB_VALUES, CB_IDS1 = 0, 1, 2, 3, 4, 5


class TopkTwoStage:
    def __init__(
        self,
        device,
        *,
        width: int,
        users: int = 32,
        strided: bool = True,
        seg: int = SEG,
        read_ahead: int = 1,
        prof: bool = False,
    ):
        self.device, self.width, self.users, self.strided = device, int(width), int(users), strided
        self.seg = int(seg)  # production 16384; the ttsim rung runs a toy segment width
        # K3 (D-599): read_ahead = chunk pages the reader reads per barrier (CB_IN = 2 * read_ahead pages); 1 = the v2 reader file and CB exactly.  prof = the TK2_PROF device-profiler zones (build flag).
        self.read_ahead, self.prof = int(read_ahead), bool(prof)
        if not 1 <= self.read_ahead <= 16:
            raise ValueError(f"read_ahead {read_ahead} outside [1, 16] (CB_IN would be 2 * read_ahead * 2 KiB of L1)")
        self.S = n_segments(self.width, self.seg)
        if self.S > FUSED_MAX_CHUNKS:
            raise ValueError(f"stage 2 over {self.S} candidate chunks would leave the fused body")
        if self.width % 32:  # the DRAM page of a row (W * 2 bytes) must be 64 B aligned for the in-place segment reads
            raise ValueError(f"row width {self.width} is not a multiple of 32 columns (64 B aligned DRAM page)")
        grid = device.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]  # row-wise
        self.core_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
        )
        shape = (self.users, 1, 1, self.S * K)
        kw = dict(
            layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )  # persistent: trace-stable addresses
        self.ids1 = ttnn.from_torch(torch.zeros(shape, dtype=torch.int32), dtype=ttnn.uint32, **kw)
        self.vals1 = ttnn.from_torch(torch.zeros(shape, dtype=torch.float32), dtype=ttnn.float32, **kw)

    def _program(self, scores, out, *, valid=None, vals=None, ids1=None, seg_rows=0, translate=False):
        """Stage 1 (``valid`` + ``vals`` + ``seg_rows`` = S: segment rows of ``scores`` [users, 1, 1, W] into ``out`` = ids1 and ``vals``) or stage 2 (``translate``: ranks the
        candidate row ``scores`` [users, 1, 1, S * K] bf16 into ``out`` through ``ids1``)."""
        rows = scores.shape[0] * (seg_rows or 1)
        W = scores.shape[-1]
        fmt = ttnn.CBFormatDescriptor
        row_bytes, cb_row = K * 4, K * 4
        f_idx = fmt(buffer_index=CB_IDX, data_format=ttnn.float32, page_size=cb_row)
        f_idx.face_geometry = ttnn.FaceGeometry(FACE_WIDTH, 2)
        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * self.read_ahead * TILE_HW * 2,
                core_ranges=self.core_set,
                format_descriptors=[fmt(buffer_index=CB_IN, data_format=ttnn.bfloat16, page_size=TILE_HW * 2)],
            ),
            ttnn.CBDescriptor(total_size=2 * cb_row, core_ranges=self.core_set, format_descriptors=[f_idx]),
            ttnn.CBDescriptor(
                total_size=row_bytes,
                core_ranges=self.core_set,
                format_descriptors=[fmt(buffer_index=CB_SCRATCH, data_format=ttnn.float32, page_size=row_bytes)],
            ),
            ttnn.CBDescriptor(
                total_size=64,
                core_ranges=self.core_set,
                format_descriptors=[fmt(buffer_index=CB_META, data_format=ttnn.uint32, page_size=64)],
            ),
        ]
        if vals is not None:
            f_val = fmt(buffer_index=CB_VALUES, data_format=ttnn.float32, page_size=cb_row)
            f_val.face_geometry = ttnn.FaceGeometry(FACE_WIDTH, 2)
            cbs.append(ttnn.CBDescriptor(total_size=2 * cb_row, core_ranges=self.core_set, format_descriptors=[f_val]))
        if translate:
            tb = ids1.buffer_aligned_page_size()
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=tb,
                    core_ranges=self.core_set,
                    format_descriptors=[fmt(buffer_index=CB_IDS1, data_format=ttnn.uint32, page_size=tb)],
                )
            )
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        has_meta = valid is not None
        # reader: [cb_in, chunk_bytes, tile_bytes, tiles, acc(scores), meta flag, meta cb, 0, acc(valid), acc(scores) placeholder, per_row, seg rows, seg cols, phantom 0, seg_in_row]
        reader_ct = (
            [CB_IN, K * 2, TILE_HW * 2, 1]
            + acc(scores)
            + [1 if has_meta else 0, CB_META if has_meta else 0, 0]
            + acc(valid if has_meta else scores)
            + acc(scores)
        )
        reader_ct += [1 if has_meta else 0, seg_rows, self.seg if seg_rows else 0, 0, 1 if seg_rows else 0]
        k3 = (
            self.read_ahead > 1 or self.prof
        )  # K3 reader (append its read_ahead arg LAST); read_ahead == 1 without prof is the v2 reader file, byte for byte
        if k3:
            reader_ct += [self.read_ahead]
        defines = [("TK2_PROF", "1")] if self.prof else []
        # compute: [cb_in, cb_indices, K, body_mode (fused), meta, meta cb, per_row] (+ [values cb, phantom 0] for stage 1)
        compute_ct = [CB_IN, CB_IDX, K, 1, 1 if has_meta else 0, CB_META if has_meta else 0, 1 if has_meta else 0] + (
            [CB_VALUES, 0] if vals is not None else []
        )
        writer_ct = [CB_IDX, CB_SCRATCH, row_bytes, K // FACE_WIDTH, K // FACE_WIDTH, FACE_WIDTH * 4] + acc(out)
        user_page = (vals if vals is not None else ids1).buffer_aligned_page_size()
        writer_ct += [seg_rows, CB_VALUES if vals is not None else 0, 1 if translate else 0, self.seg, CB_IDS1]
        writer_ct += acc(vals if vals is not None else out) + acc(ids1 if ids1 is not None else out)
        reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for core, (start, n, stride) in zip(self.cores, deal(rows, len(self.cores), self.strided)):
            reader_rt[core.x][core.y] = [start, n, stride]
            compute_rt[core.x][core.y] = [n]
            writer_rt[core.x][core.y] = [start, n, stride]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / ("reader_topk_rows_k3.cpp" if k3 else "reader_topk_rows.cpp")),
                core_ranges=self.core_set,
                compile_time_args=reader_ct,
                runtime_args=reader_rt,
                common_runtime_args=[
                    scores.buffer_address(),
                    valid.buffer_address() if has_meta else 0,
                    W,
                    scores.buffer_page_size(),
                    0,
                ],
                config=ttnn.ReaderConfigDescriptor(),
                defines=defines,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(
                    KERNELS / ("compute_topk_rows_seg.cpp" if vals is not None else "compute_topk_rows.cpp")
                ),
                core_ranges=self.core_set,
                compile_time_args=compute_ct,
                runtime_args=compute_rt,
                common_runtime_args=[W],
                config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=True),
                defines=defines,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "writer_topk_rows_seg.cpp"),
                core_ranges=self.core_set,
                compile_time_args=writer_ct,
                runtime_args=writer_rt,
                common_runtime_args=[
                    out.buffer_address(),
                    vals.buffer_address() if vals is not None else 0,
                    ids1.buffer_address() if ids1 is not None else 0,
                    user_page,
                ],
                config=ttnn.WriterConfigDescriptor(),
            ),
        ]
        io = (
            [scores]
            + ([valid] if has_meta else [])
            + ([vals] if vals is not None else [])
            + ([ids1] if translate else [])
            + [out]
        )
        return ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))

    def __call__(self, scores: ttnn.Tensor, valid: ttnn.Tensor, out: ttnn.Tensor) -> ttnn.Tensor:
        """scores [users, 1, 1, W] bf16 ROW_MAJOR DRAM (the scorer's masked rows); valid [users, 1] u32 RM DRAM; out [users, 1, 1, 512] u32 RM DRAM (pre-allocated, -inf survivor = 0xFFFFFFFF)."""
        u, W = self.users, self.width
        if not (
            scores.layout == ttnn.ROW_MAJOR_LAYOUT
            and scores.dtype == ttnn.bfloat16
            and list(scores.shape) == [u, 1, 1, W]
            and scores.buffer_page_size() == W * 2
        ):
            raise ValueError(
                f"scores must be bf16 ROW_MAJOR [{u}, 1, 1, {W}] with one row per page, got {scores.layout} {scores.dtype} {scores.shape}"
            )
        if not (valid.layout == ttnn.ROW_MAJOR_LAYOUT and valid.dtype == ttnn.uint32 and list(valid.shape) == [u, 1]):
            raise ValueError(
                f"valid must be uint32 ROW_MAJOR [{u}, 1] (u32: a negative int32 would read as a huge bound), got {valid.dtype} {valid.shape}"
            )
        if not (out.layout == ttnn.ROW_MAJOR_LAYOUT and out.dtype == ttnn.uint32 and list(out.shape) == [u, 1, 1, K]):
            raise ValueError(f"out must be uint32 ROW_MAJOR [{u}, 1, 1, {K}], got {out.dtype} {out.shape}")
        for name, t in (("scores", scores), ("valid", valid), ("out", out)):
            mc = t.memory_config()
            if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
                raise ValueError(f"{name} must be INTERLEAVED DRAM, got {mc.buffer_type} / {mc.memory_layout}")
        self._program(scores, self.ids1, valid=valid, vals=self.vals1, seg_rows=self.S)
        cand = ttnn.typecast(self.vals1, ttnn.bfloat16)  # exact: the candidates came from bf16
        self._program(cand, out, ids1=self.ids1, translate=True)
        ttnn.deallocate(cand)
        return out
