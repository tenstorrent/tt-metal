# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Attention of the DFlash verify block with one K / V cache read for all M rows (fused_decode/kernels/ba_*.cpp),
row attention's design (dflash/row_attention.py: its own kernels, fused into the QKV program so the history is read
while QKV runs) with the rows sharing the reads:

  - the M rows' queries of kv head g are Tt = M / 4 packed tiles (tile t, rows 8 i .. 8 i + 7 = block row 4 t + i's
    query heads 8 g .. 8 g + 7: every tile row is real; the verify QKV writes Q in this layout with spec_tt);
  - one core per (kv head g, tile group t, history slice s), each running one packed Q tile (tile t): the block's
    history (positions 0 .. pos[M - 1]) is cut into A <= S contiguous slices of at least min_chunks 32-position chunks;
    each slice core runs its Q tile over the slice's chunks (row group i masked causally at pos[4 t + i]), in groups of
    G chunks with a running softmax (any length streams through L1);
  - the Tt = 2 tile-group cores of a (kv head, slice) share the K / V reads: the tile-group-0 core (the leader) reads
    each group from DRAM, its partner copies it from the leader's L1 (the groups holding the block's rows, written by
    QKV, the partner reads from DRAM itself);
  - the slices of each tile group merge their softmax partials (m, l, O) up a binary tree (log2 A rounds, NOC writes
    of the partial into the parent's L1); slice 0 (with the sink logits) writes out = O / l as its tile of the packed
    output, which o_proj reads with spec_tt.

  - tq2 (DFLASH_BA_TQ2=1 in dflash/batched.py; M = 8, the verify's full-attention layers): both packed Q tiles of a
    (kv head, slice) on one core (ba_compute_tq2.cpp): each K / V tile is read once and unpacked once for both tiles (no
    partner copy), and the freed cores take more users / slices (cores_needed halves). G_TQ2 chunks per group
    (BA_TQ2_G, default 4: cb_p holds 2 groups of both tiles' P), CAP_TQ2 groups in flight (BA_TQ2_CAP, default 6).
  - BA_PIPE=1 (with BA_FIXM and BA_LMM): the compute kernel issues group g + 1's scores / exps before group g's P . V,
    so the pack thread's SFPU exps overlap the P . V matmuls (cb_p holds 2 groups); the same results bit for bit.
"""

import os
import struct

import torch

import ttnn

from ..fused_decode.boundary import KERNEL_DIR

TILE = ttnn.TILE_SIZE
TREE_SEM = 9
OUT_SEM = 12  # BA_OUT_SPLIT: the reader's half of the root's output written
Q_SEM = 13  # BA_Q_SPLIT: the writer's half of the packed Q tile read
LAND_SEM, COPY_SEM = 10, 11  # the shared K / V reads: groups landed in the leader / copied by its partner
MIN_CHUNKS = 4  # 32-position chunks per slice at least
G = int(os.environ.get("BA_G", "8"))  # chunks per K / V group (one running-softmax step)
CAP = int(
    os.environ.get("BA_CAP", "3")
)  # groups in flight per core (4 clashes with the verify pass's L1 buffers; at least 2: the compute kernel's
# pipelined loop computes group g + 1's scores while it still holds group g's V)
assert CAP >= 2
G_TQ2 = int(os.environ.get("BA_TQ2_G", "4"))
G_BA3 = int(os.environ.get("BA3_G", "8"))  # (img_ba3, DFLASH_BA3=1 with tq2: ba_compute_ba3.cpp chunks per group)
# tq2 groups in flight: BA_TQ2_CAP, else as many (2 .. 6) as keep the CBs within BA_TQ2_L1 KB per core (default 345:
# the 4-user FIXM program's CBs, which run; CAP 4 (364 KB) clashed with the verify pass's L1 buffers)
CAP_TQ2 = int(os.environ["BA_TQ2_CAP"]) if os.environ.get("BA_TQ2_CAP") else None
TQ2_L1 = float(os.environ.get("BA_TQ2_L1", "345")) * 1024
assert CAP_TQ2 is None or CAP_TQ2 >= 2
_L1_LOGGED = set()


def _f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


class BlockAttention:
    _shared_mask_libs = {}  # id(mesh) -> the mask library (shared_mask_lib)

    def __init__(
        self,
        mesh_device,
        rows,
        n_heads,
        n_kv,
        head_dim,
        block_size,
        cores,
        slices,
        uniform=False,
        window=0,
        q_rows=False,
        min_chunks=None,
        swin=0,
        users=1,
        shared_mask_lib=False,
        io_buffers=True,
        tt_users=False,
        tq2=False,
    ):
        """cores: cores_needed(n_kv, rows, slices) logical cores: (kv head g, tile group t, slice s) = cores[(g Tt + t)
        slices + s], each tile group (packed Q tile t, one per core) with its own slices and merge tree.
        uniform: every row attends [0, pos[M - 1]] (the drafter's block: no causal mask inside it), no sinks; window
        (uniform only): the rows attend the last `window` positions [pos[M - 1] + 1 - window, pos[M - 1]].
        q_rows: q comes in the rows layout [1, M, heads, 64] (the reader gathers the packed tiles: no repacking op).
        swin (not uniform): a sliding window, row r attends [pos[r] + 1 - swin, pos[r]] (with the sinks).
        users (batch-32 verify, parts(user=...)): users side by side in one kernel set, cores user-major
        (cores_needed cores each).
        shared_mask_lib: one mask library per mesh for every instance asking for it (its contents are fixed); io_buffers:
        allocate the instance's packed Q / output tensors (False: the caller always passes q and out).
        tt_users (M = 8, DFlash two-user verify): packed Q tile t is user t (block rows 4 t .. 4 t + 3, page-table row
        4 t); the two tile groups read their own K / V.
        tq2 (M = 8, not uniform / swin / tt_users): both packed Q tiles on one core (ba_compute_tq2.cpp): cores =
        cores_needed(n_kv, rows, slices, tq2=True), (kv head g, slice s) = cores[g slices + s].
        """
        # rows = 16 (DFLASH_B1_LOOK16): Tt = 4 tile groups, one leader and 3 partners sharing each K / V read
        assert head_dim == 64 and n_heads // n_kv == 8 and rows in (1, 2, 4, 8, 16)
        assert uniform or not window
        assert not (uniform and swin) and (not swin or swin >= 128)
        self.mesh, self.M, self.nq, self.nkv, self.hd = mesh_device, rows, n_heads, n_kv, head_dim
        # Tt packed Q tiles per kv head (M < 4: one, its first M row groups real)
        self.block, self.S, self.Tt = block_size, slices, max(1, rows // 4)
        self.uniform, self.window, self.q_rows, self.swin = uniform, window, q_rows, swin
        # (DFLASH_B2_R8: rows = 16, two users of 8 rows: tile groups 2 u, 2 u + 1 are user u, BA_TT_USER_ROWS = 8)
        assert not tt_users or (
            rows in (8, 16) and users == 1 and (not uniform or rows == 8)
        ), "tt_users: one 8 / 16-row block, two users (uniform: 4-row users, DFLASH_B2_JOINT)"
        self.tt_users = tt_users
        assert not tq2 or (rows == 8 and not uniform and not swin and not tt_users), "tq2: the verify's 8-row block"
        self.tq2 = tq2
        # one DRAM read of each K / V group per (kv head, slice): the tile-group-1 core copies it from the tile-group-0
        # core's L1
        assert len(cores) == users * self.cores_needed(n_kv, rows, slices, tq2)
        self.users = users
        # (img_b1att) per-instance kernel settings (verify.py sets it on the batch-1 4-row verify's instance with
        # DFLASH_B1ATT=1): dict(G=, cap=): the pipelined fixed-reference loop (BA_LMM + BA_FIXM + BA_PIPE + the ba3
        # overflow guard) with G chunks per group and cap groups in flight, whatever the global BA_* settings
        self.b1att = None
        # (DFLASH_TREE, set by dflash/verify.py on the 4-row batch-1 verify) row 3's position word may carry bit 30
        # (kernels/ba_reader.cpp BA_SPEC_TREE)
        self.spec_tree = False
        self.core_list = list(cores)
        self.grid = mesh_device.compute_with_storage_grid_size()
        assert len(self.core_list) < 0xFF
        self.cores = _rects(self.core_list)
        self.min_chunks = min_chunks or MIN_CHUNKS
        self.rounds = max(1, (slices - 1).bit_length())
        # one 256-byte segment per page, interleaved over L1 (as one DRAM page every core of a program read its masks
        # from one bank: a 16-user verify program 57 us vs 37 with 8 users)
        key = id(mesh_device)
        if shared_mask_lib and key in BlockAttention._shared_mask_libs:
            self.mask_lib = BlockAttention._shared_mask_libs[key]
        else:
            self.mask_lib = ttnn.from_torch(
                self._mask_lib().reshape(1, 1, -1, 64),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
            if shared_mask_lib:
                BlockAttention._shared_mask_libs[key] = self.mask_lib
        # the packed Q (a producer writes it in this layout: the verify QKV with spec_tt) and the packed output (o_proj
        # reads it with spec_tt), both in L1 (the consumer's reads skip DRAM latency; o_proj reads rows straight from
        # an L1 source, a DRAM one is staged first)
        rep = ttnn.ReplicateTensorToMesh(mesh_device)
        self.q = self.out = None
        if io_buffers:
            self.q, self.out = (
                ttnn.from_torch(
                    torch.zeros(1, n_kv, self.Tt * TILE, head_dim),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh_device,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                    mesh_mapper=rep,
                )
                for _ in range(2)
            )

    @staticmethod
    def _mask_lib():
        """The mask library: segment (a, b, f) (columns [a, b) kept, a, b = 0 .. 32, half f) = 8 rows x 16 BF16 columns
        of a 32x32 tile face, 0 at the kept columns and -1e30 elsewhere (64 words)."""
        w = torch.zeros(33, 33, 2, 8, 8, dtype=torch.int64)
        cols = torch.arange(32).reshape(2, 8, 2)  # [f, c, lo / hi half of the word]
        for a in range(33):
            for k in range(33):
                cut = ((cols < a) | (cols >= k)).long() * 0xF14A
                w[a, k] = (cut[..., 0] | (cut[..., 1] << 16))[:, None, :].expand(2, 8, 8)
        w = w.reshape(1, -1)
        return torch.where(w >= 1 << 31, w - (1 << 32), w).to(torch.int32)

    @staticmethod
    def cores_needed(n_kv, rows, slices, tq2=False):
        return n_kv * (1 if tq2 else max(1, rows // 4)) * slices

    def noc_cores(self):
        return [self.mesh.worker_core_from_logical_core(c) for c in self.core_list]

    def notify_order(self):
        """NOC coordinates of the cores in slice order (the producer's signals reach slice 0 first: the slices that
        have work at short context)."""
        noc = self.noc_cores()
        return [noc[i] for i in sorted(range(len(noc)), key=lambda i: (i % self.S, i))]

    def parts(
        self,
        q,
        k_cache,
        v_cache,
        pos,
        page_table,
        sinks,
        scale,
        wait,
        patch=None,
        out_notify=None,
        user=None,
        out=None,
    ):
        """(kernels, cbs, io); q: the packed Q [1, nkv, Tt * 32, 64] (tile (g, t, d) at page (g Tt + t) 2 + d); pos:
        INT32 [>= M] (row r at pos[r], non-decreasing, consecutive rows within 32 positions); page_table: INT32 [*,
        blocks] (row 0 used); sinks: the heads' [heads, 32] BF16 sink tile; wait = (semaphore id, count): the QKV
        writers' signal that q and the block's K / V rows are written.
        user = (u, users) (batch 32, q_rows): the block of user u among `users` (with self.users > 1: users u ..
        u + self.users - 1, one per core group): positions pos[M u ..], page table row u; q in the heads layout [1,
        heads, M users, 64] (the RoPE output) and `out` in the concatenated-heads layout [1, 1, M users, heads * 64]
        (o_proj's input), row r users + u."""
        out = self.out if out is None else out
        ba3 = self.tq2 and os.environ.get("DFLASH_BA3", "0") == "1"  # (img_ba3: ba_compute_ba3.cpp, the tq2 data path)
        cap, S, G = (0, self.S, G_BA3 if ba3 else G_TQ2) if self.tq2 else (CAP, self.S, globals()["G"])
        lane_pipe = getattr(
            self, "lane_pipe", False
        )  # (DFLASH_BA_LANE_PIPE: narrow lanes use the FIXM / PIPE base kernel)
        fixm = os.environ.get("BA_FIXM", "0") == "1" or lane_pipe  # (fixed score reference after group 0: needs BA_LMM)
        # (img_ba3) BA_FIXM_GUARD: the ba3 overflow guard (BA3_MARGIN, BA3_NORM) on the base kernel's FIXM / PIPE path
        fixm_guard = os.environ.get("BA_FIXM_GUARD", "0") == "1" or (
            lane_pipe and os.environ.get("DFLASH_BA_LANE_PIPE_GUARD", "1") == "1"
        )
        lmm = os.environ.get("BA_LMM", "0") == "1"  # (row sum of P as P . ones, with the P . V matmuls)
        # (tq2: always pipelined; img_ba3: the windowed / drafter instances ignore BA_PIPE instead of asserting)
        pipe = (
            (os.environ.get("BA_PIPE", "0") == "1" or lane_pipe) and not self.tq2 and not self.swin and not self.uniform
        )
        if self.b1att is not None:  # (img_b1att, DFLASH_B1ATT=1)
            assert not self.tq2 and not self.swin and not self.uniform and not self.tt_users and user is None
            cap, G = self.b1att["cap"], self.b1att["G"]
            fixm = fixm_guard = lmm = pipe = True
        assert not pipe or (fixm and lmm), "BA_PIPE: needs BA_FIXM and BA_LMM"
        assert not self.tq2 or (lmm and os.environ.get("BA_MMBLOCK", "0") != "1"), "tq2: needs BA_LMM, no BA_MMBLOCK"
        # DFLASH_BA_DYN (a multi-user program's full-attention layers): the users of each (kv head, tile group) share
        # their users x S cores as one pool split by history length at run time (ba_reader_dyn.cpp), at most
        # DFLASH_BA_DYN_CAP slices per user (the merge tree's receive slots: rounds = bit length of cap - 1)
        dyn = (
            os.environ.get("DFLASH_BA_DYN", "0") == "1"
            and user is not None
            and self.users > 1
            and not self.uniform
            and not self.swin
            and not self.tt_users
        )
        dyn_cap = int(os.environ.get("DFLASH_BA_DYN_CAP", "4"))
        if os.environ.get("DFLASH_BA_DYN_CAP_S", "0") == "1" and S > dyn_cap:
            # (img_lane) a program whose static split gives each user more slices than the cap (lane 4: 4 users x 6
            # slices) leaves pool cores idle at cap 4: cap 8 there
            dyn_cap = 8
        dyn_cap = min(dyn_cap, 8, self.users * S)
        rounds = max(1, (dyn_cap - 1).bit_length()) if dyn else self.rounds
        sinks = sinks if sinks is not None else self.mask_lib  # uniform: no sinks (a placeholder address)
        kv_dtype = k_cache.dtype
        kv_tile = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}[kv_dtype]
        pt_page = page_table.shape[-1] * 4
        pos_page = pos.shape[-1] * 4
        f32, bf16 = ttnn.float32, ttnn.bfloat16
        partial = 8 if self.tq2 else 4  # [m, l, O_0, O_1] of each of the core's Q tiles
        cb_q, cb_k, cb_v, cb_aux, cb_scr, cb_qs, cb_s, cb_p = range(8)
        cb_m, cb_l, cb_o = 8, 10, 12  # the running state
        cb_ab, cb_out, cb_send, cb_recv, cb_scr2, cb_lacc = range(14, 20)

        l1_sizes = {}

        def cb(i, dtype, page, pages):
            l1_sizes[i] = page * pages  # (the last descriptor of each index: the one used)
            return ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=self.cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=page)],
            )

        cbs = (
            []
            if self.tq2
            else [
                cb(cb_q, bf16, 2048, 2),
                cb(cb_k, kv_dtype, kv_tile, 2 * G * cap),
                cb(cb_v, kv_dtype, kv_tile, 2 * G * cap),
                cb(
                    cb_aux, bf16, 2048, (8 if self.swin else 6) + (1 if lmm else 0)
                ),  # [scaler, NM masks, sink mask, sink, zero]
                cb(cb_scr, bf16, 256 + max(pt_page, 64), 1),
                cb(cb_qs, bf16, 2048, 2),
                (
                    cb(cb_s, bf16, 2048, 2 * (G + 1))
                    if os.environ.get("BA_S16", "0") == "1"  # (BA_S16: BF16 scores)
                    # 2 groups: the next group's scores while P of this one runs (BA_PIPE, FIXM: group 0's scores only)
                    else cb(cb_s, f32, 4096, (1 if pipe else 2) * (G + 1))
                ),
                cb(cb_p, bf16, 2048, (2 if pipe else 1) * (G + 1)),  # (BA_PIPE: 2 groups' P)
                cb(cb_ab, f32, 4096, 2),
                cb(cb_out, bf16, 2048, 2),
                cb(cb_send, f32, 4096, partial),
                cb(cb_recv, f32, 4096, partial * rounds),
                cb(cb_scr2, bf16, max(64, pos_page), 1),
                cb(cb_lacc, f32, 4096, 1),
                # the running state, double-buffered (the update pushes before it pops)
                cb(cb_m, f32, 4096, 2),
                cb(cb_l, f32, 4096, 2),
                cb(cb_o, f32, 4096, 4),
            ]
        )
        smax = os.environ.get("BA_SMAX", "0") == "1" and not self.tq2  # (per 4-chunk block S max: 2 groups' worth)
        if smax:
            cbs.append(cb(20, f32, 4096, 2 * ((G + 3) // 4)))
        if fixm and not self.tq2:
            cbs.append(cb(21, bf16, 2048, (4 if self.swin else 2) + 4))  # aux masks minus the reference m
            cbs.append(cb(22, bf16, 2048, 1))  # m rounded to BF16
        if self.tq2:
            # cb_m / cb_l / cb_o + t: Q tile t's state, single-buffered (the kernel pops before it pushes); cb_s: group
            # 0's scores of one tile; cb_p: 2 groups x both tiles' P (+ the sink's in group 0); cb_ab: the sink tile
            # through group 0, then the merge scratch; no cb_lacc
            cbs = [
                cb(cb_q, bf16, 2048, 4),
                cb(cb_aux, bf16, 2048, 2 * 2 + 5),  # [scaler, 2 masks per tile, sink mask, sink, zero, ones]
                cb(cb_scr, bf16, 256 + max(pt_page, 64), 1),
                cb(cb_qs, bf16, 2048, 4),
                cb(cb_s, f32, 4096, G + 1),
                cb(cb_p, bf16, 2048, 2 * 2 * (G + 1)),
                cb(cb_ab, f32, 4096, 2),
                cb(cb_out, bf16, 2048, 4),
                cb(cb_send, f32, 4096, partial),
                cb(cb_recv, f32, 4096, partial * rounds),
                cb(cb_scr2, bf16, max(64, pos_page), 1),
                cb(21, bf16, 2048, 2 * 3),  # per tile [mask e = 0, e = 1, zero] minus m_t
                cb(22, bf16, 2048, 2),  # m_t rounded to BF16
            ]
            for t in range(2):
                cbs += [cb(cb_m + t, f32, 4096, 1), cb(cb_l + t, f32, 4096, 1), cb(cb_o + t, f32, 4096, 2)]
            cap = CAP_TQ2 or max(2, min(6, int((TQ2_L1 - sum(l1_sizes.values())) // (2 * 2 * G * kv_tile))))
            cbs += [cb(cb_k, kv_dtype, kv_tile, 2 * G * cap), cb(cb_v, kv_dtype, kv_tile, 2 * G * cap)]
        l1_key = (self.tq2, ba3, pipe, G, cap, rounds, kv_tile)
        if l1_key not in _L1_LOGGED:
            _L1_LOGGED.add(l1_key)
            l1 = sum(l1_sizes.values())
            print(f"block_attention: tq2={self.tq2} ba3={ba3} pipe={pipe} G={G} cap={cap} rounds={rounds}: CBs {l1 / 1024:.1f} KB per core", flush=True)  # fmt: skip
        reader_ct = [
            cb_q,
            cb_k,
            cb_v,
            cb_aux,
            cb_scr,
            cb_recv,
            self.M,
            self.nkv,
            self.block,
            kv_tile,
            pt_page,
            pos_page,
        ]
        reader_ct += [S, self.min_chunks, G, cap, partial]
        for t in (q, k_cache, v_cache, pos, page_table, sinks, self.mask_lib):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [cb_out, cb_scr2, cb_send, cb_recv, self.M, S, self.min_chunks, partial]
        writer_ct += ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_ct = [cb_q, cb_k, cb_v, cb_aux, cb_qs, cb_s, cb_p, cb_m, cb_l, cb_o, cb_ab, cb_out, cb_send, cb_recv]
        compute_ct += [cb_lacc, _f32_bits(scale), self.M, G, 20, 21, 22]
        # every argument is common (no per-core runtime args: dispatch writes those core by core): each core finds its
        # index in the core list from its logical coordinates (a byte table over the grid) and its tree parent's NOC
        # coordinates from a table over the core list
        noc = self.noc_cores()
        gx, gy = self.grid.x, self.grid.y
        idx = [0xFF] * (gx * gy)
        for i, c in enumerate(self.core_list):
            idx[c.y * gx + c.x] = i
        idx += [0xFF] * (-len(idx) % 4)
        idx_words = [sum(idx[w + k] << (8 * k) for k in range(4)) for w in range(0, len(idx), 4)]
        nocs = [(p.x << 8) | p.y for p in noc] + [0] * (len(noc) % 2)
        noc_words = [nocs[w] | (nocs[w + 1] << 16) for w in range(0, len(nocs), 2)]
        reader_common = (
            [
                q.buffer_address(),
                k_cache.buffer_address(),
                v_cache.buffer_address(),
                pos.buffer_address(),
                page_table.buffer_address(),
                sinks.buffer_address(),
                self.mask_lib.buffer_address(),
            ]
            + idx_words
            + noc_words
        )
        if patch is not None:
            # patch = (k, v, noc coords (x, y) per row): the head-sharded K / V the block's rows come from (uniform,
            # BF16 cache; the wait semaphore signals them written, dflash/kv_write.py DraftKVWrite.parts notify)
            assert self.uniform and kv_dtype == ttnn.bfloat16 and len(patch[2]) >= self.M
            patch_arg = len(reader_common)
            pn = [(x << 8) | y for x, y in patch[2][: self.M]] + [0] * (self.M % 2)
            reader_common += [patch[0].buffer_address(), patch[1].buffer_address()]
            reader_common += [pn[w] | (pn[w + 1] << 16) for w in range(0, len(pn), 2)]
        writer_common = [out.buffer_address()] + idx_words + noc_words
        defines = [("BA_WAIT_SEM", str(wait[0])), ("BA_WAIT_N", str(wait[1])), ("BA_TREE_SEM", str(TREE_SEM))]
        # (img_b1att) DFLASH_B1ATT_VNOC=1: V reads on NOC 1 (K on NOC 0): one tile group per (kv head, slice) only (no
        # leader / partner copy), no BA_Q_SPLIT (the writer reads nothing on NOC 1 then)
        if (
            os.environ.get("DFLASH_B1ATT_VNOC", "0") == "1"
            and self.Tt // (2 if self.tq2 else 1) == 1
            and user is None
            and patch is None
        ):
            defines.append(("BA_V_NOC1", "1"))
        # (img_b1att) DFLASH_B1ATT_SKEW=D: merge-tree parents get D chunks fewer per receive round (ba_common.hpp
        # BA_SKEW); the 4-row (or fewer) verify instance only (one packed Q tile, static split, causal + sinks)
        if (
            os.environ.get("DFLASH_B1ATT_SKEW", "0") != "0"
            and self.M <= 4
            and user is None
            and patch is None
            and not self.uniform
            and not self.swin
            and not self.tt_users
            and not self.tq2
        ):
            defines.append(("BA_SKEW", str(int(os.environ["DFLASH_B1ATT_SKEW"]))))
        if os.environ.get("BA_NOSHARE", "0") == "1":  # (no leader / partner K / V sharing: both cores read DRAM)
            defines.append(("BA_NOSHARE", "1"))
        if os.environ.get("BA_MMBLOCK", "0") == "1":  # (matmul_block QK / PV; K groups laid out [d][j])
            defines.append(("BA_MMBLOCK", "1"))
        if ba3 and os.environ.get("BA3_TREE_TILE", "1") == "1":  # (img_ba3: the merge tree pipelined per Q tile)
            defines.append(("BA_TREE_TILE", "1"))
        if ba3 and os.environ.get("BA3_QFIRST", "1") == "1":  # (img_ba3: Q read ahead of further K / V issues)
            defines.append(("BA_Q_FIRST", "1"))
        if os.environ.get("BA_PHASES", "0") == "1":  # (diagnosis: phase timestamps for the device profiler)
            defines.append(("BA_PHASES", "1"))
        if os.environ.get("BA_SKIP_KV"):  # (diagnosis only: 1 = skip the V reads, 2 = skip K and V; wrong outputs)
            defines += [("BA_SKIP_KV", os.environ["BA_SKIP_KV"])]
        if self.spec_tree:
            defines.append(("BA_SPEC_TREE", "1"))
        if getattr(self, "lane_tree", False):  # (DFLASH_LANE_TREE: flagged users' tree masks, dflash/batched.py)
            defines.append(("BA_LANE_TREE", "1"))
        defines += [("BA_TQ", str(self.Tt)), ("BA_GX", str(gx)), ("BA_NKV", str(self.nkv))]
        if self.tq2:
            defines.append(("BA_TQC", "2"))  # (readers / writers: both Q tiles on each core, no leader / partner)
        defines += [("BA_NIDX", str(len(idx_words))), ("BA_CB_POS", str(cb_scr2))]
        defines += [("BA_LAND_SEM", str(LAND_SEM)), ("BA_COPY_SEM", str(COPY_SEM))]
        if self.tt_users:
            defines.append(("BA_TT_USERS", "1"))
            if self.M == 16:  # (DFLASH_B2_R8: two users of 8 rows; M = 8 keeps the 4-row default, no define)
                defines.append(("BA_TT_USER_ROWS", "8"))
        if self.uniform:
            defines.append(("BA_UNIFORM", "1"))
        if self.q_rows:
            defines.append(("BA_Q_ROWS", "1"))
        if patch is not None:
            defines.append(("BA_PATCH", str(patch_arg)))
        if out_notify is not None:  # (noc cores, semaphore id): the roots signal a consumer once out is written
            nw = [(p.x << 8) | p.y for p in out_notify[0]] + [0] * (len(out_notify[0]) % 2)
            defines += [
                ("BA_OUT_NOTIFY_N", str(len(out_notify[0]))),
                ("BA_OUT_NOTIFY_SEM", str(out_notify[1])),
                ("BA_OUT_NOTIFY_ARG", str(len(writer_common))),
            ]
            writer_common += [nw[w] | (nw[w + 1] << 16) for w in range(0, len(nw), 2)]
        if user is not None:
            assert self.q_rows and patch is None and out_notify is None
            defines += [("BA_USER_ARG", str(len(reader_common))), ("BA_USER_ARG_W", str(len(writer_common)))]
            defines += [("BA_Q_RSTRIDE", str(user[1]))]
            defines += [("BA_Q_HEADS", str(q.shape[2] // TILE)), ("BA_OUT_CONCAT", str(out.shape[-1] // TILE))]
            # the root's output writes split between the writer (column tile 0) and the reader (1)
            defines += [
                ("BA_OUT_SPLIT", str(len(reader_common) + 1)),
                ("BA_OUT_SEM", str(OUT_SEM)),
                ("BA_CB_OUT", str(cb_out)),
            ]
            reader_ct += ttnn.TensorAccessorArgs(out).get_compile_time_args()
            reader_common.append(user[0])  # (BA_USER_ARG)
            writer_common.append(user[0])
            reader_common.append(out.buffer_address())  # (BA_OUT_SPLIT)
            # the packed Q tile's reads split between the reader (column tile 0) and the writer (1)
            defines += [("BA_Q_SPLIT", str(len(writer_common))), ("BA_Q_SEM", str(Q_SEM)), ("BA_CB_Q", str(cb_q))]
            writer_common.append(q.buffer_address())
            writer_ct += ttnn.TensorAccessorArgs(q).get_compile_time_args()
        if dyn:
            defines += [("BA_DYN", "1"), ("BA_DYN_N", str(self.users)), ("BA_DYN_CAP", str(dyn_cap))]
        if lmm:
            defines.append(("BA_LMM", "1"))
        if self.window:  # one window for all rows
            defines.append(("BA_WINDOW", str(self.window)))
        if self.swin:
            defines.append(("BA_SWIN", str(self.swin)))
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / ("ba_reader_dyn.cpp" if dyn else "ba_reader.cpp")),
                core_ranges=self.cores,
                compile_time_args=reader_ct,
                runtime_args=[],
                common_runtime_args=reader_common,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                defines=defines,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / ("ba_writer_dyn.cpp" if dyn else "ba_writer.cpp")),
                core_ranges=self.cores,
                compile_time_args=writer_ct,
                runtime_args=[],
                common_runtime_args=writer_common,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                defines=defines,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(
                    KERNEL_DIR
                    / (("ba_compute_ba3.cpp" if ba3 else "ba_compute_tq2.cpp") if self.tq2 else "ba_compute.cpp")
                ),
                core_ranges=self.cores,
                compile_time_args=compute_ct,
                runtime_args=[],
                defines=[
                    (k, v)
                    for k, v in defines
                    if k in ("BA_UNIFORM", "BA_SWIN", "BA_MMBLOCK", "BA_LMM", "BA_PHASES", "BA_TREE_TILE")
                ]
                + ([("BA_SMAX", "1")] if smax else [])
                + ([("BA_FIXM", "1")] if fixm else [])
                + ([("BA_PIPE", "1")] if pipe else [])
                + ([("BA_TQ2_QKT", "1")] if self.tq2 and os.environ.get("BA_TQ2_QKT", "0") == "1" else [])
                + (
                    [("BA3_NORM", "1")]
                    if (ba3 or (fixm_guard and fixm and not self.tq2)) and os.environ.get("BA3_NORM", "1") == "1"
                    else []
                )
                + (
                    [("BA3_NORM2", "1")] if ba3 and os.environ.get("BA3_NORM2", "1") == "1" else []
                )  # (both tiles per pass)  # (img_ba3: partials re-referenced before the merge)
                # (img_ba3: the fixed reference raised by BA3_MARGIN, default 32; 0 = off)
                + (
                    [
                        (
                            "BA3_MARGIN",
                            str(struct.unpack("<I", struct.pack("<f", float(os.environ.get("BA3_MARGIN", "32"))))[0]),
                        )
                    ]
                    if (ba3 or (fixm_guard and fixm and not self.tq2))
                    and float(os.environ.get("BA3_MARGIN", "32")) != 0
                    else []
                )
                + ([("BA_TIMING", os.environ["BA_TIMING"])] if os.environ.get("BA_TIMING", "0") != "0" else [])
                + ([("BA_EXP_APPROX", os.environ["BA_EXP_APPROX"])] if os.environ.get("BA_EXP_APPROX") else [])
                + ([("BA_MASK_SKIP", "1")] if os.environ.get("BA_MASK_SKIP", "0") == "1" else [])
                + ([("BA_ABL", os.environ["BA_ABL"])] if os.environ.get("BA_ABL") else []),
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("BA_FID", "HiFi2")),
                    fp32_dest_acc_en=os.environ.get("BA_FP32", "1") == "1",
                    math_approx_mode=False,
                ),
            ),
        ]
        io = [q, k_cache, v_cache, pos, page_table, sinks, self.mask_lib, out]
        return kernels, cbs, [t for i, t in enumerate(io) if all(t is not u for u in io[:i])]

    def semaphores(self):
        """The op's own program semaphores (besides the wait semaphore)."""
        return [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, self.cores, 0)
            for i in (TREE_SEM, LAND_SEM, COPY_SEM, OUT_SEM, Q_SEM)
        ]


def _rects(cores):
    """The cores as few rectangles as possible (row runs, stacked when consecutive rows share the run): dispatch writes
    kernel binaries and arguments per core range."""
    rows = {}
    for c in cores:
        rows.setdefault(c.y, []).append(c.x)
    runs = []  # (x0, x1, y)
    for y in sorted(rows):
        xs = sorted(rows[y])
        x0 = prev = xs[0]
        for x in xs[1:] + [None]:
            if x is None or x != prev + 1:
                runs.append((x0, prev, y))
                x0 = x
            prev = x if x is not None else prev
    rects = []  # [x0, x1, y0, y1]
    for x0, x1, y in runs:
        r = next((r for r in rects if r[0] == x0 and r[1] == x1 and r[3] == y - 1), None)
        if r is not None:
            r[3] = y
        else:
            rects.append([x0, x1, y, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, c), ttnn.CoreCoord(b, d)) for a, b, c, d in rects])


def free_cores(mesh_device, taken, n):
    """n logical worker cores not in taken ((x, y) set), row-major from the grid's top-left."""
    grid = mesh_device.compute_with_storage_grid_size()
    out = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in taken]
    assert len(out) >= n, f"{len(out)} free cores, {n} needed"
    return out[:n]
