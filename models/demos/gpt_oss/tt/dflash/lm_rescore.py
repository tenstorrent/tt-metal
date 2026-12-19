# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Two-stage verify LM head: stage 1 streams the BFP4 LM head (half the BF8 head's bytes) keeping each row's K best
columns per core (LinearStream out_mode 6 + LM_TOPK); stage 2 (this op, fused_decode/kernels/lm_rescore_*.cpp)
rescores each row's K best candidates of the device with the BF8 weights: the row cores merge the stage-1 lists into a
table multicast to every core; each distinct candidate column tile is read once and multiplied (every row of x) by the
first entry that has it (the same LoFi custom_mm over the same K tiles as the BF8 LM head, so the logit is the BF8
head's), which writes [key, column] for every entry of that tile into the argmax merge's per-core lists
(dflash/argmax.py). On 1304 captured verify rows the BF8 argmax ranked at most 5th among the BFP4 logits (K = 8)."""

import ttnn

from ..fused_decode.boundary import KERNEL_DIR
from ..fused_decode.stream import BFP8_TILE_BYTES, NBIAS, TILE


class LMRescore:
    def __init__(self, mesh_device, rows, K, n1, hidden, select=False):
        """n1: stage-1 cores (lists). The BF8 weights are the padded stream of dflash/lm_head.py padded_lm_head with
        round_robin (column tile n on bank n % banks: the random column reads spread over the banks).
        select (the sampled verify, dflash/verify.py): stage 1 already streamed the BF8 head, so its keys are the
        logits: only the per-row merge of the stage-1 lists into the device's K best (kernels/lm_rescore_reader.cpp
        RS_SELECT, one core per row), no rescore; any K."""
        self.select = select
        # (B1_PEN, kernels/lm_rescore_reader.cpp RS_SELECT RS_THR) each row's K-th key in its lists' column words
        self.thr = False
        # (B1_PREMASK, RS_SELECT RS_MASK) (mask tensor, mask page bytes, params tensor, merge core noc (x, y)): the
        # merge's token mask chooses the candidates (attach_mask)
        self.mask = None
        if select:
            assert rows <= 8
            self.mesh, self.M, self.K, self.n1 = mesh_device, rows, K, n1
            self.kx, self.col_bytes = hidden // TILE, 0
            self.core_list = [ttnn.CoreCoord(0, r) for r in range(rows)]
            self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, rows - 1))])
            return
        self.mesh, self.M, self.K, self.n1 = mesh_device, rows, K, n1
        self.kx = hidden // TILE
        self.kt = self.kx + 1
        self.col_bytes = self.kt * BFP8_TILE_BYTES
        grid = mesh_device.compute_with_storage_grid_size()
        n = rows * K
        # one K x rows rectangle at (0, 0) (single-core ranges launch measurably slower under trace): candidate j of
        # row r on (j, r)
        assert K <= grid.x and rows <= grid.y
        self.core_list = [ttnn.CoreCoord(i // rows, i % rows) for i in range(n)]
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(K - 1, rows - 1))])

    def attach_mask(self, mask, page, params, noc_xy):
        assert self.select and self.thr, "RS_MASK: the select merge with RS_THR"
        self.mask = (mask, page, params, noc_xy)

    def __call__(self, lists1, x, w8, lists2):
        if self.select:
            self._select(lists1, lists2)
            return
        assert not self.thr and self.mask is None, "RS_THR / RS_MASK: the select merge (the sampled verify)"
        M, K = self.M, self.K
        cb_x, cb_w, cb_tab, cb_scr, cb_out = 0, 1, 2, 3, 16
        rows_tile = ttnn.TileDescriptor(ttnn.Tile([M, TILE]))

        def cb(i, dtype, page, pages, tile=None):
            fmt = dict(buffer_index=i, data_format=dtype, page_size=page)
            if tile is not None:
                fmt["tile"] = tile
            return ttnn.CBDescriptor(
                total_size=page * pages, core_ranges=self.cores, format_descriptors=[ttnn.CBFormatDescriptor(**fmt)]
            )

        cbs = [
            cb(cb_x, ttnn.bfloat16, 2 * TILE * M, self.kt, rows_tile),
            cb(cb_w, ttnn.bfloat8_b, BFP8_TILE_BYTES, self.kt),
            cb(cb_tab, ttnn.uint32, max(4 * M * K, 64), 1),
            cb(cb_scr, ttnn.uint32, self.n1 * K * 8, 1),
            cb(cb_out, ttnn.bfloat16, 2 * TILE * M, 1, rows_tile),
        ]
        reader_ct = [cb_x, cb_w, cb_tab, cb_scr, self.n1, K, M, self.kx, self.col_bytes, NBIAS]
        for t in (lists1, x):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [cb_out, cb_tab, M, K, K * M * 8] + ttnn.TensorAccessorArgs(lists2).get_compile_time_args()
        c0, c1 = self.core_list[0], self.core_list[-1]
        a_, b_ = self.mesh.worker_core_from_logical_core(c0), self.mesh.worker_core_from_logical_core(c1)
        reader_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.core_list):
            r, j = i % M, i // M  # (x0 + j, y0 + r)
            reader_rt[c.x][c.y] = [lists1.buffer_address(), x.buffer_address(), w8.buffer_address(), r, j]
            reader_rt[c.x][c.y] = list(reader_rt[c.x][c.y]) + [a_.x, a_.y, b_.x, b_.y, a_.x, a_.y]
            writer_rt[c.x][c.y] = [lists2.buffer_address(), r, j]
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "lm_rescore_reader.cpp"),
                core_ranges=self.cores,
                compile_time_args=reader_ct,
                runtime_args=reader_rt,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                defines=[("RS_RR", str(self.mesh.dram_grid_size().x))],
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "lm_rescore_writer.cpp"),
                core_ranges=self.cores,
                compile_time_args=writer_ct,
                runtime_args=writer_rt,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "lm_rescore_compute.cpp"),
                core_ranges=self.cores,
                compile_time_args=[cb_x, cb_w, cb_out, self.kt],
                runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
                ),
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, self.cores, 0) for i in (0, 1)]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        ttnn.generic_op([lists1, x, w8, lists2], program)

    def _select(self, lists1, lists2):
        M, K = self.M, self.K
        cb_scr = 3
        mk = self.mask
        scr_bytes = self.n1 * K * 8 + (64 + mk[1] if mk is not None else 0)  # (RS_MASK: + the mask page)
        cbs = [
            ttnn.CBDescriptor(
                total_size=scr_bytes,
                core_ranges=self.cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=cb_scr, data_format=ttnn.uint32, page_size=scr_bytes)
                ],
            )
        ]
        # (the rescore reader's compile-time layout: [cb_x, cb_w, cb_tab, cb_scr, n1, K, rows, kx, col_bytes, nbias])
        ct = [0, 1, 2, cb_scr, self.n1, K, M, self.kx, 0, NBIAS]
        for t in (lists1, lists2) + ((mk[0],) if mk is not None else ()):
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        rt = ttnn.RuntimeArgs()
        for r, c in enumerate(self.core_list):
            rt[c.x][c.y] = [lists1.buffer_address(), lists2.buffer_address(), r]
            if mk is not None:  # (RS_MASK: the params' address and core, the mask tensor)
                rt[c.x][c.y] = list(rt[c.x][c.y]) + [mk[2].buffer_address(), mk[3][0], mk[3][1], mk[0].buffer_address()]
        defs = [("RS_SELECT", "1")] + ([("RS_THR", "1")] if self.thr else [])
        defs += [("RS_MASK", "1"), ("MASK_PAGE", str(mk[1]))] if mk is not None else []
        k = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "lm_rescore_reader.cpp"),
            core_ranges=self.cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            defines=defs,
        )
        ins = [lists1] + ([mk[0], mk[2]] if mk is not None else []) + [lists2]
        ttnn.generic_op(ins, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
