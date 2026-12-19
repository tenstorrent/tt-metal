# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""On-device merge of the multi-row LM head's per-core argmax lists (LinearStream out_mode 6) across cores and devices
(fused_decode/kernels/argmax_merge.cpp, one program per device): each device merges its cores' lists, exchanges its
per-row bests with the other devices through the fabric (kernels/boundary_sender.cpp) and merges those, then writes
either the verify block [last token, 7 drafts] (kind 0: drafts go straight from the drafter to the verify pass) or
[block, 8 target argmaxes] (kind 1: the host's single read per round; with `accept`, also the round's acceptance and
the next round's inputs)."""

import torch
from loguru import logger

import ttnn
from models.demos.gpt_oss.tt.topo import hops as _hops

from ..fused_decode.boundary import KERNEL_DIR

CORE = ttnn.CoreCoord(0, 0)
LEV_USER_BYTES = 2048  # (kernels/argmax_merge.cpp LEV_USER_BYTES: one user's stash record)
LEV_DRAFT_SALT = 0x2545F491


_LEV_STASH = {}
# the merge's top K from sorted runs (False: by insertion over all candidates)
_RUNS = True


def lev_stash(mesh_device):
    """(SAMPLE_LEV) the drafter merge -> verify merge stash of q per draft row, two users (DRAM, one per mesh;
    tags start invalid)."""
    k = id(mesh_device)
    if k not in _LEV_STASH:
        _LEV_STASH[k] = ttnn.from_torch(
            torch.full((1, 2 * LEV_USER_BYTES // 4), -1, dtype=torch.int32), dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )  # fmt: skip
    return _LEV_STASH[k]


MAX_SAMPLE_TOP_K = 32  # (the candidates each device keeps: the device sampler draws from at most these)
_warned_top_k = set()


def sample_top_k(top_k):
    """A sampled request's top_k as the device sampler runs it: top_k <= 0 (unrestricted) or > 32 samples from the
    top 32 only. That is a different distribution from the one requested (tokens outside the top 32 are never drawn),
    so it is logged once per requested value rather than applied silently. (Every device sends its exact top 32 per
    row: the batch-1 / two-user verify merge and the lanes alike, so any top_k <= 32 is exact.)"""
    k = int(top_k or 0)
    if 0 < k <= MAX_SAMPLE_TOP_K:
        return k
    if k not in _warned_top_k:
        _warned_top_k.add(k)
        logger.warning(
            f"gpt-oss DFlash sampling: top_k={k} requested; the device sampler draws from the top "
            f"{MAX_SAMPLE_TOP_K} tokens only (set top_k <= {MAX_SAMPLE_TOP_K} to get exactly the requested distribution)"
        )
    return MAX_SAMPLE_TOP_K


class ArgmaxGather:
    def __init__(
        self,
        mesh_device,
        rows,
        n_lists,
        vocab_per_device,
        kind,
        sample=False,
        lev=False,
        lev_n=8,
        tree=False,
    ):
        self.mesh_device = mesh_device
        self.rows, self.n_lists, self.vd, self.kind = rows, n_lists, vocab_per_device, kind
        rep = ttnn.ReplicateTensorToMesh(mesh_device)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(CORE, CORE)])
        self.coords = [ttnn.MeshCoordinate(0, c) for c in range(mesh_device.shape[1])]
        self.ring = mesh_device.shape[1]
        self.slot = 64  # [key, id] x rows (<= 8)
        # sample (SAMPLE, kernels/argmax_merge.cpp SAMPLE): every device sends all n_lists candidates per row and
        # the merge draws each row's token (temperature / top-k / top-p) from the gathered candidates; self.params:
        # [seed, inv_temp Q16, top_k, top_p Q16] per user (two users: 8 words), set by the host (set_params)
        self.sample = sample
        if sample:
            assert kind == 1 and rows <= 8, "sample: the verify merge, <= 8 rows"
            self.slot = rows * n_lists * 8
        # lev (SAMPLE_LEV, kernels/argmax_merge.cpp LEV_DRAFT / LEV_VERIFY): kind 0 sends each device's top lev_n
        # candidates per row, draws the drafts from them and stashes q; kind 1 (with sample) verifies them against q
        self.lev = lev
        self.lev_n = min(lev_n, n_lists, 64 // self.ring) if lev else 0
        self.stash = lev_stash(mesh_device) if lev else None
        if lev and kind == 0:
            assert rows <= 8, "lev drafter merge: <= 8 rows"
            self.slot = rows * self.lev_n * 8
        if lev and kind == 1:
            assert sample, "lev verify merge: with sample"
        # tree (TREE, kind 1, the 4-row batch-1 verify: kernels/argmax_merge.cpp TREE_VERIFY): the gated
        # 2-candidate depth-1 verify; tree_mv = [move, src slot, dst slot, ..] (INT32 [16], DRAM) for kernels/kv_move.cpp.
        # The drafter merge's tree draft (TREE_DRAFT) is per call (__call__ tree_vpos).
        self.tree = bool(tree)
        self.tree_mv = None
        if self.tree:
            assert kind == 1 and lev and sample and rows == 4, "tree verify: the 4-row LEV verify merge"
            self.tree_mv = ttnn.from_torch(
                torch.zeros(1, 16, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )  # fmt: skip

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

        # pen (B1_PEN, kernels/argmax_merge.cpp B1_PEN): the lane penalty state (dflash/penalty.py
        # LanePenalties) this batch-1 verify merge applies to the slot in params word 4 (attach_pen)
        self.pen = None
        self.mask = None  # (B1_MASK) the per-verify-row token mask tensor (attach_mask)
        self.premask = False  # (B1_PREMASK) the RS_SELECT merge chose the candidates under the mask
        self.params = on_core(8) if sample else None
        self.payload_buf = on_core(self.slot // 4)
        self.slots = on_core(self.ring * self.slot // 4)
        self.recv_sem = ttnn.create_global_semaphore(mesh_device, self.cores, 0)
        phys = mesh_device.worker_core_from_logical_core(CORE)
        self.noc_xy = (phys.x, phys.y)

    PEN_EPS = 2.0  # (logits; the flag margin)
    PEN_SCR_BYTES = 64 + 384 + 64 * 8  # (kernels/argmax_merge.cpp B1_PEN L1, RING 64; + 2 rows x n_lists x 64 B)

    def attach_pen(self, pen):
        """(B1_PEN) apply pen's penalties (the slot in params word 4) in this batch-1 verify merge: kind 1,
        sample, device acceptance, <= 8 rows, the lists' column words carrying the RS_SELECT merge's threshold
        (RS_THR)."""
        from .penalty import RING

        assert self.kind == 1 and self.sample and self.rows <= 8 and 4 <= self.n_lists <= 32 and RING == 64
        assert pen.W == self.vd, f"B1_PEN: penalty shards of {pen.W} columns, the merge's {self.vd}"
        self.pen = pen

    MASK_WORDS = 1584  # (B1_MASK) mask words per row and device: vd / 32 = 1571, padded to 64 bytes

    def attach_mask(self):
        """(B1_MASK) a token mask on this batch-1 verify merge's candidates (kernels/argmax_merge.cpp B1_MASK;
        params word 5: 0 off, 1 on): with attach_pen (the thresholds), 8 rows, no tree. The mask: one row per verify
        row (upload_mask)."""
        assert self.pen is not None and self.rows == 8 and not self.tree and self.n_lists <= 32 and _RUNS
        assert self.vd % 32 == 0 and self.vd // 32 <= self.MASK_WORDS
        self.mask = ttnn.from_torch(
            torch.full((1, 1, self.rows, self.ring * self.MASK_WORDS), -1, dtype=torch.int32), dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=3),
        )  # fmt: skip

    def mask_host(self, cols):
        """cols: [n <= rows, ceil(V / 32)] int32 (xgrammar packing: bit t % 32 of word t / 32 allows token t; row i =
        the mask of verify row i) -> the host tensor for upload_mask (missing rows: unconstrained)."""
        dw, W = self.vd // 32, self.MASK_WORDS
        n = min(int(cols.shape[0]), self.rows)
        full = torch.full((self.rows, self.ring * W), -1, dtype=torch.int32)
        for d in range(self.ring):
            seg = cols[:n, d * dw : (d + 1) * dw]
            full[:n, d * W : d * W + seg.shape[1]] = seg
        return ttnn.from_torch(full.reshape(1, 1, self.rows, -1), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=3))  # fmt: skip

    def upload_mask(self, cols):
        ttnn.copy_host_to_device_tensor(cols if isinstance(cols, ttnn.Tensor) else self.mask_host(cols), self.mask)

    @staticmethod
    def param_words(users):
        """users: [(seed, temperature, top_k, top_p)] (1 or 2) -> the params words. temperature <= 0 or top_k == 1:
        greedy (top_k 1); top_k <= 0 or > 32: 32 (the candidates the merge keeps; sample_top_k)."""
        words = []
        for seed, temp, top_k, top_p in users:
            greedy = temp is None or float(temp) <= 0.0 or int(top_k or 0) == 1
            k = 1 if greedy else sample_top_k(top_k)
            inv = 65536 if greedy else max(1, min(0xFFFFFFFF, int(round(65536.0 / float(temp)))))
            p = 65536 if top_p is None or float(top_p) >= 1.0 else max(1, int(round(float(top_p) * 65536)))
            words += [int(seed) & 0xFFFFFFFF, inv, k, p]
        return (words + [0] * 8)[:8]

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

    def __call__(
        self, lists, tokens_src, out, accept=None, out_rows=None, out_off=0, lev=None, joint=False, tree_vpos=None
    ):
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
        defines = [("ARGMAX_RING", str(self.ring)), ("ARGMAX_SEND_SEM", str(self.SEND_SEM))]
        acc_addrs = []
        if accept is not None:
            mask_id, ts = accept[0], accept[1]
            for t in ts[:7]:  # (user 1's tensors are laid out like user 0's: their addresses only)
                ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
            acc_addrs = [t.buffer_address() for t in ts]
            io += list(ts)
            defines += [("ACCEPT", "1"), ("ACCEPT_MASK_ID", str(mask_id))]
            if len(ts) in (13, 17):
                assert rows == 8 and len(accept) == 3
                defines += [("ACCEPT_USERS", "2"), ("ACCEPT_DRAFT_ROWS", str(accept[2]))]
                if len(ts) == 17:  # (two-user JOINT: + the joint draft pass's t_toks, t_pos, t_rot, t_bound)
                    defines.append(("ACCEPT_JOINT", "1"))
            elif len(accept) == 3 and accept[2] != rows:  # (img_b1k B1_V4: 4 verify rows, 8 drafter rows)
                assert accept[2] > rows and accept[2] <= 32
                defines += [("ACCEPT_DRAFT_ROWS", str(accept[2]))]
        if joint:  # (two-user JOINT: two users' 4-row blocks, row 4 = user 1's last token)
            assert self.kind == 0 and rows == 8 and out_rows is None and accept is None
            defines.append(("ARGMAX_JOINT2", "1"))
        if out_rows is not None:
            assert self.kind == 0 and (out_off * 4) % 16 == 0
            defines += [("ARGMAX_OUT_ROWS", str(out_rows))]
            acc_addrs = [out_off]  # (runtime arg 7; kind 0 has no accept tensors)
        scratch = max(lists_page, 64) + src_page + 2048
        sample_rt = []
        if self.lev and self.kind == 0:
            # lev = (the verify merge's params tensor (this core's L1), the drafter positions t_pos)
            assert lev is not None, "lev drafter merge: (params, t_pos)"
            params, t_pos = lev
            for t in (t_pos, self.stash):
                ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
            nc = self.ring * self.lev_n
            defines += [("SAMPLE_RUNS", "1")] if _RUNS else []
            defines += [("LEV_DRAFT", "1"), ("LEV_N", str(self.lev_n)), ("LEV_DRAFT_SALT", f"{LEV_DRAFT_SALT}u"),
                        ("SAMPLE_SCR", str(scratch)), ("LEV_ARG", str(7 + len(acc_addrs)))]  # fmt: skip
            sample_rt = [t_pos.buffer_address(), self.stash.buffer_address(), params.buffer_address()]
            io += [t_pos, self.stash, params]
            scratch += 64 + nc * 8 + 128 + 128 + 128 + LEV_USER_BYTES + 256  # (+ row_weights' packed words)
            # (TREE: the 4-row round's drafter merge; tree_vpos = the verify positions)
            if tree_vpos is not None:
                assert out_rows is None and not joint and rows >= 4
                ct += ttnn.TensorAccessorArgs(tree_vpos).get_compile_time_args()
                defines.append(("TREE_DRAFT", "1"))
                sample_rt.append(tree_vpos.buffer_address())
                io.append(tree_vpos)
                scratch += 1024  # (the verify positions' 64-byte aligned staging after row_weights' words)
        if self.sample:
            assert accept is not None, "sample: device acceptance (the verify positions)"
            nc = self.ring * self.n_lists
            defines += [("SAMPLE_RUNS", "1")] if _RUNS and self.n_lists <= 32 else []
            defines += [("SAMPLE", "1"), ("SAMPLE_SCR", str(scratch)),
                        ("SAMPLE_ARG", str(7 + len(acc_addrs)))]  # fmt: skip
            sample_rt = [self.params.buffer_address()]
            io.append(self.params)
            scratch += 64 + nc * 8 + 384 + 64 + 320  # (+ row_weights' packed words at vpb + 128 (+ stash))
            if self.lev:
                ct += ttnn.TensorAccessorArgs(self.stash).get_compile_time_args()
                defines.append(("LEV_VERIFY", "1"))
                sample_rt.append(self.stash.buffer_address())
                io.append(self.stash)
                scratch += 128 + 2 * LEV_USER_BYTES + 512  # (+ lev_row's q table after the packed words)
                if self.tree:  # (TREE) the K / V move record after the stash (runtime arg SAMPLE_ARG + 2)
                    assert accept is not None and len(accept[1]) == 7, "tree verify: one user, device acceptance"
                    ct += ttnn.TensorAccessorArgs(self.tree_mv).get_compile_time_args()
                    defines += [("TREE_VERIFY", "1"),
                                ("TREE_MV_ARG", str(7 + len(acc_addrs) + 2))]  # fmt: skip
                    sample_rt.append(self.tree_mv.buffer_address())
                    io.append(self.tree_mv)
        if self.pen is not None and self.kind == 1:  # (B1_PEN) the penalty tables, after every other tensor
            assert self.sample and accept is not None and len(accept[1]) == 7, "B1_PEN: one user, device acceptance"
            P = self.pen
            pts = [P.cnt, P.a, P.sp, P.sn, P.ring, P.prm] + ([self.mask] if self.mask is not None else [])
            pen_ct = len(ct)
            for t in pts:
                ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
            pen_arg = 7 + len(acc_addrs) + len(sample_rt)
            defines += [("B1_PEN", "1"), ("PEN_CT", str(pen_ct)), ("PEN_ARG", str(pen_arg)), ("PEN_SCR", str(scratch)),
                        ("PEN_W", str(P.W)), ("PEN_RING", "64"),
                        ("PEN_EPS_Q8", str(int(round(self.PEN_EPS * 256))))]  # fmt: skip
            if self.mask is not None:
                defines += [("B1_MASK", "1"), ("MASK_PAGE", str(self.MASK_WORDS * 4))]
                if self.premask:
                    defines += [("B1_PREMASK", "1")]
            sample_rt = sample_rt + [t.buffer_address() for t in pts]
            io += pts
            scratch += self.PEN_SCR_BYTES + 2 * self.n_lists * 64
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
                + sample_rt,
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
