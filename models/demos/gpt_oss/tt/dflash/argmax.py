# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""On-device merge of the multi-row LM head's per-core argmax lists (LinearStream out_mode 6) across cores and devices
(fused_decode/kernels/argmax_merge.cpp, one program per device): each device merges its cores' lists, exchanges its
per-row bests with the other devices through the fabric (kernels/boundary_sender.cpp) and merges those, then writes
either the verify block [last token, 7 drafts] (kind 0: drafts go straight from the drafter to the verify pass) or
[block, 8 target argmaxes] (kind 1: the host's single read per round; with `accept`, also the round's acceptance and
the next round's inputs)."""

import torch

import ttnn
from models.demos.gpt_oss.tt.topo import hops as _hops

from ..fused_decode.boundary import KERNEL_DIR

CORE = ttnn.CoreCoord(0, 0)


class ArgmaxGather:
    def __init__(self, mesh_device, rows, n_lists, vocab_per_device, kind, remap=None, cut=None):
        self.mesh_device = mesh_device
        self.remap = remap  # kind 0, pruned drafter head: [*, 16] UINT32 virtual id -> token id (DRAM)
        self.rows, self.n_lists, self.vd, self.kind = rows, n_lists, vocab_per_device, kind
        rep = ttnn.ReplicateTensorToMesh(mesh_device)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(CORE, CORE)])
        self.coords = [ttnn.MeshCoordinate(0, c) for c in range(mesh_device.shape[1])]
        self.ring = mesh_device.shape[1]
        self.cut = cut  # DFLASH_CUT: (L1 word on CORE, margin threshold or None)
        self.slot = 128 if (cut is not None and kind == 0) else 64  # [key, id] x rows (<= 8) (+ second key)
        if rows == 16:  # DFLASH_B1_LOOK16: [key, id] x 16 rows (kernels/argmax_merge.cpp ARGMAX_ROWS16)
            assert cut is None and remap is None, "16 rows: no cut, no remap"
            self.slot = 128

        def on_core(words):
            mem = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(self.cores, (1, words), ttnn.ShardOrientation.ROW_MAJOR),
            )
            return ttnn.from_torch(
                torch.zeros(1, 1, 1, words, dtype=torch.int32),
                device=mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=mem,
                mesh_mapper=rep,
            )

        self.payload_buf = on_core(self.slot // 4)
        self.slots = on_core(self.ring * self.slot // 4)
        self.recv_sem = ttnn.create_global_semaphore(mesh_device, self.cores, 0)
        phys = mesh_device.worker_core_from_logical_core(CORE)
        self.noc_xy = (phys.x, phys.y)

    def _kernel(self, ct, rt_args, scratch, defines=None):
        rt = ttnn.RuntimeArgs()
        rt[CORE.x][CORE.y] = rt_args
        k = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "argmax_merge.cpp"),
            core_ranges=self.cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
            defines=list(defines or []),
        )
        cb = ttnn.CBDescriptor(
            total_size=scratch,
            core_ranges=self.cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)],
        )
        return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])

    SEND_SEM = 1  # merge -> sender (same core)

    def __call__(self, lists, tokens_src, out, accept=None, out_rows=None, out_off=0):
        """lists: the LM head's [1, n_lists * rows * 2] UINT32 lists; tokens_src: kind 0 the drafter's token input
        (element 0 = the block's first token), kind 1 the verify block tokens; out: kind 0 the verify token input
        [1, rows] UINT32, kind 1 a [1, 2 * rows] UINT32 result buffer; accept = (mask id, [verify pos, t_toks, t_pos,
        t_rot, t_bound, t_cpos, t_crot]): device rounds (kind 1); two users (rows 8: blocks of 4): accept = (mask id,
        [verify pos, user 0's 6 drafter tensors, user 1's 6], draft rows). out_rows / out_off (kind 0): write
        [last, drafts 1 .. out_rows - 1] at entries out_off .. of out (one user's rows of a two-user verify block)."""
        rows, mesh = self.rows, self.mesh_device
        lists_page = self.n_lists * rows * 8
        src_page = tokens_src.shape[-1] * 4
        out_page = out.shape[-1] * 4
        ct = [rows, self.n_lists, self.kind, 0, lists_page, out_page, src_page]
        for t in (lists, out, tokens_src):
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        io = [lists, tokens_src, out, self.payload_buf, self.slots]
        if self.remap is not None:
            ct += ttnn.TensorAccessorArgs(self.remap).get_compile_time_args()
            io.append(self.remap)
        defines = [("ARGMAX_RING", str(self.ring)), ("ARGMAX_SEND_SEM", str(self.SEND_SEM))]
        if rows == 16:
            assert accept is None and out_rows is None, "16 rows: kind 1 with host acceptance"
            defines.append(("ARGMAX_ROWS16", "1"))
        import os as _os

        if self.kind == 0 and _os.environ.get("DFLASH_DRAFT_KEEP"):
            defines.append(("DRAFT_KEEP", _os.environ["DFLASH_DRAFT_KEEP"]))
        if self.remap is not None:
            defines.append(("REMAP", "1"))
        cut_rt = []
        if self.cut is not None:
            cut_rt = [self.cut[0].buffer_address()]
            io.append(self.cut[0])
            if self.kind == 0:
                defines += [("CUT_T", str(int(round(self.cut[1] * 256)))), ("CUT_ARG", "7")]
                if _os.environ.get("DFLASH_CUT_FIX"):  # (fixed cut row, 1..rows-1; needs DFLASH_CUT set)
                    defines.append(("CUT_FIX", str(int(_os.environ["DFLASH_CUT_FIX"]))))
        acc_addrs = []
        if accept is not None:
            mask_id, ts = accept[0], accept[1]
            for t in ts[:7]:  # (user 1's tensors are laid out like user 0's: their addresses only)
                ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
            acc_addrs = [t.buffer_address() for t in ts]
            io += list(ts)
            defines += [("ACCEPT", "1"), ("ACCEPT_MASK_ID", str(mask_id))]
            if len(ts) == 13:
                assert rows == 8 and len(accept) == 3
                defines += [("ACCEPT_USERS", "2"), ("ACCEPT_DRAFT_ROWS", str(accept[2]))]
            elif len(accept) == 3 and accept[2] != rows:  # (img_b1k DFLASH_B1_V4: 4 verify rows, 8 drafter rows)
                assert accept[2] > rows and accept[2] <= 32
                defines += [("ACCEPT_DRAFT_ROWS", str(accept[2]))]
        if self.cut is not None and self.kind == 1:
            defines += [("CUT_K1", "1"), ("CUT_ARG", str(7 + len(acc_addrs)))]
        if out_rows is not None:
            assert self.kind == 0 and (out_off * 4) % 16 == 0
            defines += [("ARGMAX_OUT_ROWS", str(out_rows))]
            acc_addrs = [out_off]  # (runtime arg 7; kind 0 has no accept tensors)
        scratch = max(lists_page, 64) + src_page + 2048
        fwd_hops = self.ring // 2
        bwd_hops = self.ring - 1 - fwd_hops
        sem_addr = ttnn.get_global_semaphore_address(self.recv_sem)
        mesh_program = ttnn.MeshProgramDescriptor()
        for d, coord in enumerate(self.coords):
            program = self._kernel(
                ct,
                [lists.buffer_address(), out.buffer_address(), tokens_src.buffer_address(), d * self.vd]
                + [self.payload_buf.buffer_address(), self.slots.buffer_address(), sem_addr]
                + acc_addrs
                + ([self.remap.buffer_address()] if self.remap is not None else [])
                + cut_rt,
                scratch,
                defines,
            )
            program.semaphores = [ttnn.SemaphoreDescriptor(self.SEND_SEM, ttnn.CoreType.WORKER, self.cores, 0)]
            srt = ttnn.RuntimeArgs()
            srt[CORE.x][CORE.y] = [
                self.payload_buf.buffer_address(),
                self.slots.buffer_address() + d * self.slot,
                self.noc_xy[0],
                self.noc_xy[1],
                sem_addr,
            ]
            sender = ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "boundary_sender.cpp"),
                core_ranges=self.cores,
                compile_time_args=[self.slot, self.slot, *_hops(self.ring, coord[1]), 1, self.SEND_SEM, 0, 1, 1, 0, 0],
                runtime_args=srt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                ),
            )
            program.kernels = list(program.kernels) + [sender]
            src = mesh.get_fabric_node_id(coord)
            fabric_args = []
            for step, hops in zip((1, -1), _hops(self.ring, coord[1])):
                fabric_args.append(1 if hops > 0 else 0)
                if hops > 0:
                    dst = ttnn.MeshCoordinate(coord[0], (coord[1] + step) % self.ring)
                    fabric_args += ttnn.setup_fabric_connection(
                        mesh_device=mesh,
                        src_fabric_node_id=src,
                        dst_fabric_node_id=mesh.get_fabric_node_id(dst),
                        link_idx=0,
                        program_descriptor=program,
                        worker_core=CORE,
                    )
            program.kernels[len(program.kernels) - 1].runtime_args[CORE.x][CORE.y].extend(fabric_args)
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = program
        ttnn.generic_op(io, mesh_program)
