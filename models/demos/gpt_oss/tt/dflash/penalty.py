# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""DFLASH_PEN: presence / frequency / repetition penalties inside the batched DFlash lane rounds.

vLLM's penalties (vllm.model_executor.layers.utils.apply_penalties): a token in the prompt or the output so far has its
logit divided by repetition_penalty when positive, multiplied when not; then presence_penalty is subtracted from every
token of the output so far and frequency_penalty times its count. A verify row (step i, user u) of a DFlash round
predicts the token after the anchor and drafts d_1 .. d_i, so its history is the committed output plus those drafts.

Device state (one row per state slot), each device holding its vocabulary shard (W columns): CNT (FP32: the output
count, + 0.25 for a prompt token), and A = -(pres (count > 0) + freq count), SP = seen ? 1 / rep : 1, SN = seen ? rep
: 1 (BF16) for the drafts' correction and the batch-1 merge. A ring per slot of the last RING committed (position,
token) keeps the counts exact when a round queued ahead is dropped (pen_ring.cpp). The round: REWIND (before the
verify), the dense pass (pen_sparse.cpp: the logits of seen tokens) and the drafts' correction (pen_fix.cpp) on the
verify logits before the sampler's top-k, COMMIT after the acceptance. The host writes a slot's rows (prompt mask,
counts of the output so far) on its first penalised decode step."""

import torch

import ttnn
from models.demos.gpt_oss.tt.fused_decode.boundary import KERNEL_DIR

SLOTS = 32
RING = 64


def neutral(pres, freq, rep):
    return float(pres) == 0.0 and float(freq) == 0.0 and float(rep) == 1.0


class LanePenalties:
    def __init__(self, mesh, per_dev):
        self.mesh, self.W = mesh, int(per_dev)
        self.ndev = mesh.get_num_devices()
        W, n, S = self.W, self.ndev, SLOTS
        shard = ttnn.ShardTensor2dMesh(mesh, dims=(None, 1), mesh_shape=tuple(mesh.shape))
        rep = ttnn.ReplicateTensorToMesh(mesh)

        def dev(t, dtype, mapper):
            return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=mapper,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip

        self._dev = dev
        self.cnt = dev(torch.zeros(S, n * W), ttnn.float32, shard)
        self.a = dev(torch.zeros(S, n * W), ttnn.bfloat16, shard)
        self.sp = dev(torch.ones(S, n * W), ttnn.bfloat16, shard)
        self.sn = dev(torch.ones(S, n * W), ttnn.bfloat16, shard)
        self.ring = dev(torch.full((S, 2 * RING), -1, dtype=torch.int32), ttnn.int32, rep)
        self.prm_host = torch.zeros(S, 16)
        self.prm_host[:, 2:4] = 1.0
        self.prm = dev(self.prm_host, ttnn.float32, rep)
        off = torch.zeros(1, 16 * n, dtype=torch.int32)
        for d in range(n):
            off[0, 16 * d] = d * W
        self.devoff = dev(off, ttnn.int32, shard)
        # staging rows for pen_rows.cpp
        self.st = [
            dev(torch.zeros(1, n * W), ttnn.float32, shard),
            dev(torch.zeros(1, n * W), ttnn.bfloat16, shard),
            dev(torch.ones(1, n * W), ttnn.bfloat16, shard),
            dev(torch.ones(1, n * W), ttnn.bfloat16, shard),
            dev(torch.full((1, 2 * RING), -1, dtype=torch.int32), ttnn.int32, rep),
        ]
        self.params = [None] * SLOTS  # slot -> (pres, freq, rep) of its request, None: no penalties
        self.ready = [False] * SLOTS  # slot -> its rows were written for its current request
        self.grid = mesh.compute_with_storage_grid_size()
        self.anchor_stat = [0, 0, 0]  # write_rows: (no anchor, anchor = last output token, anchor not in the output)

    # -- host ----------------------------------------------------------------------------------------------------------
    def set_params(self, slot, pres, freq, rep):
        p = None if neutral(pres, freq, rep) else (float(pres), float(freq), float(rep))
        if p != self.params[slot]:
            self.params[slot] = p
            self.ready[slot] = False
            if p is not None:
                self.prm_host[slot, :4] = torch.tensor([p[0], p[1], p[2], 1.0 / p[2]])
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(self.prm_host, dtype=ttnn.float32,
                                                                layout=ttnn.ROW_MAJOR_LAYOUT,
                                                                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)),
                                                self.prm)  # fmt: skip

    def release(self, slot):
        self.params[slot] = None
        self.ready[slot] = False

    def permute(self, remap):
        """Slot i now holds the request of slot remap[i]: the rows (device), the parameters and the flags follow."""
        n = len(remap)
        moved = [i for i in range(n) if remap[i] != i and self.params[remap[i]] is not None]
        if not moved:
            self.params = [self.params[remap[i]] for i in range(n)] + self.params[n:]
            self.ready = [self.ready[remap[i]] for i in range(n)] + self.ready[n:]
            return
        seen = set()
        for i0 in range(n):  # (cycles of the permutation: dst <- src along each, the first row through staging)
            if i0 in seen or remap[i0] == i0:
                continue
            cyc, i = [], i0
            while i not in seen:
                seen.add(i)
                cyc.append(i)
                i = remap[i]
            if not any(self.params[c] is not None for c in cyc):
                continue
            self._rows(0, cyc[0], mode=1)  # staging <- slot cyc[0]
            for a_, b_ in zip(cyc, cyc[1:]):
                self._rows(a_, b_, mode=2)  # slot a_ <- slot remap[a_] = b_
            self._rows(cyc[-1], 0, mode=0)  # slot cyc[-1] <- (old) slot cyc[0]
        self.params = [self.params[remap[i]] for i in range(n)] + self.params[n:]
        self.ready = [self.ready[remap[i]] for i in range(n)] + self.ready[n:]
        self.prm_host[:n] = self.prm_host[torch.tensor(remap)].clone()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self.prm_host, dtype=ttnn.float32,
                                                        layout=ttnn.ROW_MAJOR_LAYOUT,
                                                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)),
                                        self.prm)  # fmt: skip

    def active(self, slot):
        return slot < SLOTS and self.params[slot] is not None

    def write_rows(self, slot, prompt_ids, output_ids, anchor=None):
        """Slot's rows from its request's prompt and its output so far (the ring empty: the next round's anchor is
        the last output token). anchor = (position, token) of the next round's anchor: when it is the last output
        token, the ring records it (the batch-1 merge's REWIND re-commits its anchor, kernels/argmax_merge.cpp B1_PEN:
        a recorded anchor is not counted twice; an anchor not in the output is counted there)."""
        pres, freq, rep = self.params[slot]
        V = self.ndev * self.W
        cnt = torch.zeros(V)
        ids = torch.as_tensor(list(output_ids), dtype=torch.long)
        ids = ids[(ids >= 0) & (ids < V)]
        cnt.index_add_(0, ids, torch.ones(len(ids)))
        pm = torch.zeros(V, dtype=torch.bool)
        p = torch.as_tensor(list(prompt_ids), dtype=torch.long)
        pm[p[(p >= 0) & (p < V)]] = True
        seen = (cnt > 0) | pm
        a = -(pres * (cnt > 0).float() + freq * cnt)
        sp = torch.where(seen, torch.tensor(1.0 / rep), torch.tensor(1.0))
        sn = torch.where(seen, torch.tensor(rep), torch.tensor(1.0))
        cnt = cnt + 0.25 * pm.float()
        shard = ttnn.ShardTensor2dMesh(self.mesh, dims=(None, 1), mesh_shape=tuple(self.mesh.shape))
        for t, src, dt in ((self.st[0], cnt, ttnn.float32), (self.st[1], a, ttnn.bfloat16),
                           (self.st[2], sp, ttnn.bfloat16), (self.st[3], sn, ttnn.bfloat16)):  # fmt: skip
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(src.reshape(1, V), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                            mesh_mapper=shard), t)  # fmt: skip
        out_l = list(output_ids)
        ring = torch.full((1, 2 * RING), -1, dtype=torch.int32)
        if anchor is not None and out_l and int(out_l[-1]) == int(anchor[1]) and int(anchor[0]) >= 0:
            e = int(anchor[0]) % RING
            ring[0, 2 * e], ring[0, 2 * e + 1] = int(anchor[0]), int(anchor[1])
        self.anchor_stat[0 if anchor is None else 1 if out_l and int(out_l[-1]) == int(anchor[1]) else 2] += 1
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(ring, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)),
                                        self.st[4])  # fmt: skip
        self._rows(slot)
        self.ready[slot] = True

    # -- device --------------------------------------------------------------------------------------------------------
    def _rows(self, slot, src=0, mode=0):
        io = self.st + [self.cnt, self.a, self.sp, self.sn, self.ring]
        ct = [self.W, RING, 16384]
        for t in io:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        ra = ttnn.RuntimeArgs()
        ra[0][0] = [int(slot), int(src), int(mode)]
        k = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "pen_rows.cpp"), core_ranges=core,
                                  compile_time_args=ct, runtime_args=ra,
                                  common_runtime_args=[t.buffer_address() for t in io],
                                  config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                                           noc=ttnn.NOC.NOC_0))  # fmt: skip
        cb = ttnn.CBDescriptor(total_size=16384, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=16384)])  # fmt: skip
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))

    def _cores(self, n):
        g = self.grid
        cs = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)][:n]
        return cs, ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])

    def ring_op(self, slot_t, pos0, U, commit=None):
        """REWIND (commit None) or COMMIT (commit: (d_tok, v_tok, k)) for a lane of U users: slot_t [1, 32] INT32 (the
        lane user's state slot, -1: none), pos0 [U] INT32 (the anchors' positions)."""
        io = [slot_t, pos0] + (list(commit) if commit is not None else []) + [self.cnt, self.a, self.sp, self.sn,
                                                                              self.ring, self.prm, self.devoff]  # fmt: skip
        ct = [U, self.W, RING]
        for t in io:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        cs, cores = self._cores(U)
        ra = ttnn.RuntimeArgs()
        for u, c in enumerate(cs):
            ra[c.x][c.y] = [u]
        size = 448 + RING * 8 + 256
        k = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "pen_ring.cpp"), core_ranges=cores,
                                  compile_time_args=ct, runtime_args=ra,
                                  common_runtime_args=[t.buffer_address() for t in io],
                                  config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                                           noc=ttnn.NOC.NOC_0),
                                  defines=[("COMMIT", "1")] if commit is not None else [])  # fmt: skip
        cb = ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=size)])  # fmt: skip
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))

    def sparse(self, x, slot_t, U):
        """The dense pass on BF16 TILE logits x [1, 1, R, W] in place (pen_sparse.cpp): only the logits of tokens some
        lane user has seen (count > 0; the others' penalties are the identity) are rewritten, from the counts and the
        parameters, one BF16 rounding."""
        R, W = int(x.shape[-2]), int(x.shape[-1])
        assert R % 32 == 0 and W == self.W, (R, W, self.W)
        g = self.grid
        allc = [ttnn.CoreCoord(cx, cy) for cy in range(g.y) for cx in range(g.x)]
        NT = W // 32
        k = min(NT, 2 * len(allc))
        units = [(p, k) for p in range(k)]  # (interleaved tile columns: the seen tokens cluster in the low ids)
        span = -(-NT // k) * 128
        size = 64 + 128 + U * 64 + U * span + 2048
        io = [x, slot_t, self.cnt, self.prm]
        acc = []
        for t in io:
            acc += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        dm = ttnn.DataMovementConfigDescriptor
        kernels, cbs = [], []
        for kk, (proc, noc) in enumerate(((ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
                                          (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1))):  # fmt: skip
            mine = units[kk::2]
            if not mine:
                continue
            cl = allc[: len(mine)]
            cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cl])
            ra = ttnn.RuntimeArgs()
            for c, un in zip(cl, mine):
                ra[c.x][c.y] = list(un)
            kernels.append(ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "pen_sparse.cpp"), core_ranges=cores,
                                                 compile_time_args=[kk, U, W, R, span] + acc, runtime_args=ra,
                                                 common_runtime_args=[t.buffer_address() for t in io],
                                                 config=dm(processor=proc, noc=noc)))  # fmt: skip
            cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=kk, data_format=ttnn.float32, page_size=size)]))  # fmt: skip
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return x

    def apply(self, logits, v_tokens, slot_t, U):
        """logits: [1, 1, R, W] (BFP8 / BF16) verify logits; v_tokens: [1, R] UINT32 the verify inputs (None: no
        drafts' correction, the drafter's rows); slot_t: the lane users' state slots. Returns the penalised BF16
        logits."""
        R = logits.shape[-2]
        y = ttnn.typecast(logits, ttnn.bfloat16) if logits.dtype != ttnn.bfloat16 else ttnn.clone(logits)
        self.sparse(y, slot_t, U)
        if v_tokens is None:
            return y
        return self._fix(y, v_tokens, slot_t, U, R)

    def _fix(self, y, v_tokens, slot_t, U, R):
        # the drafts' correction, one core per row tile
        io = [y, v_tokens, slot_t, self.cnt, self.a, self.prm, self.devoff]
        ct = [U, self.W, R]
        for t in io:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        cs, cores = self._cores(R // 32)
        ra = ttnn.RuntimeArgs()
        for i, c in enumerate(cs):
            ra[c.x][c.y] = [i]
        size = 448 + R * 4 + 64
        k = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "pen_fix.cpp"), core_ranges=cores,
                                  compile_time_args=ct, runtime_args=ra,
                                  common_runtime_args=[t.buffer_address() for t in io],
                                  config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                                           noc=ttnn.NOC.NOC_0))  # fmt: skip
        cb = ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=size)])  # fmt: skip
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
        return y


def reference(logits, prompt_ids, output_ids, drafts_before, pres, freq, rep):
    """vLLM's penalties on one row (torch FP32): history = output_ids + drafts_before."""
    V = logits.shape[-1]
    hist = list(output_ids) + list(drafts_before)
    cnt = torch.zeros(V)
    if hist:
        cnt.index_add_(0, torch.tensor(hist), torch.ones(len(hist)))
    pm = torch.zeros(V, dtype=torch.bool)
    if len(prompt_ids):
        pm[torch.tensor(list(prompt_ids))] = True
    seen = pm | (cnt > 0)
    x = logits.clone().float()
    x = torch.where(seen, torch.where(x > 0, x / rep, x * rep), x)
    x = x - pres * (cnt > 0).float() - freq * cnt
    return x
