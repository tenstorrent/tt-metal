# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Speculative verification (n = 1 + k token rows per user) on the PAGED KV pool of ``paged_ops.PagedKVPool`` (stage 1: <= 512 selected entries, no indexer).

Every (user, j) row is a "virtual user": ``paged_kv_step`` is called with ``nq = n`` (user = row // n, position of the row = base + j) so ONE op

  * writes the n window rows of a user into its ring region (slot = pos % ring_rows, ring_rows >= 128 + k so a rejected speculative write never overwrites an entry the
    next round still needs),
  * (compressed owners) writes the latent of every GROUP-COMPLETING row into the shared page pool (even positions of ratio-2 layers write nothing),
  * builds one ``sparse_sdpa`` index row per virtual user: the window rows <= pos (causal inside the block, no mask) + the compressed entries <= pos.

The block compression of ratio-2 layers (previous-token chain inside the block, ``prev_cs`` commit by the accepted count) is ``SpecCompressedAttention``'s.
"""

import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import fused_key_chain as _KC
from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as P
from models.demos.blackhole.deepseek_v41_flash.tt.attention import HEAD_DIM
from models.demos.blackhole.deepseek_v41_flash.tt.indexer import _FP4_FUSED, DIM, HEADS, DSV41DecodeIndexer, _cs_consts
from models.demos.blackhole.deepseek_v41_flash.tt.model import DSV41DecodeChain
from models.demos.blackhole.deepseek_v41_flash.tt.paged_attention import (
    DSV41PagedAttention,
    DSV41PagedCompressedAttention,
)
from models.demos.blackhole.deepseek_v41_flash.tt.spec_attention import SpecCompressedAttention
from models.demos.blackhole.deepseek_v41_flash.tt.spec_attention import _PagedMixin as _SpecFinish

_FUSED_SCORE = os.environ.get("DSV41_IDX_FUSED", "1") == "1"


def _canonical_ids(ids, max_id=None):
    """select() of the base tree post-processes the selected ids with indexer.canonical_ids when that exists (ascending id order); the fused path returns from SpecIndexer.forward without select(), so it applies the same pass.
    max_id: all ids are < max_id (the scored width): lets the sort take the bitmap kernel (DSV41_OL_IDS_BM=1)."""
    from models.demos.blackhole.deepseek_v41_flash.tt import indexer as _ix

    f = getattr(_ix, "canonical_ids", None)
    if f is None:
        return ids
    return f(ids, max_id=max_id) if max_id is not None else f(ids)


RING_SPEC = 160  # 128 + margin (k <= 5 needs 133; 160 keeps the ring a multiple of 32)


class SpecIndexer(DSV41DecodeIndexer):
    """Multi-query decode indexer (matmul backend) for verify blocks: R = U * n token rows (user-major, row u*n + j), ONE key slab per USER.

    Queries of the n rows of a user are stacked on the head axis ([U, 1, 32 n, 128] @ K_u^T), the per-row head weights contract the 32-row groups, and the selection
    is the base class's ``select`` with per-ROW valid counts (``st["nvalid"]``, causal inside the block: row j only ranks entries completed by its own position).
    Keys of the block's group-completing rows are written first (one ``paged_update_cache`` per block index, others skipped with -1).
    """

    def __init__(self, *args, n=2, **kw):
        super().__init__(*args, **kw)
        assert self.backend == "matmul"
        self.n = n
        self.R = self.T * n

    def project(self, x, qr, st, want_w=True):
        U, n, R = self.T, self.n, self.R
        w = ttnn.linear(x, self.wproj, compute_kernel_config=self.ckc, core_grid=ttnn.CoreGrid(y=2, x=8))  # [1,1,R,32]
        self._w_flat = w  # [1,1,R,32] tile: the gates as the fused score op reads them
        qb1d = int(
            os.environ.get("DSV41_OL_QB_1D", "0")
        )  # otherlayers: the attention wq_b 1D multicast config (same [1280, 4096] shape): 39 -> ~21 us
        if qb1d:
            from models.demos.blackhole.deepseek_v41_flash.tt.attention import _cfg_1d

            qkw = dict(program_config=_cfg_1d(int(qr.shape[-1]), int(self.wq_b.shape[-1]), qb1d))
        else:
            qkw = dict(core_grid=ttnn.CoreGrid(y=2, x=8))
        qpost = os.environ.get("DSV41_OL_QPOST", "0") == "1"
        if qpost:  # otherlayers: the wq_b output stays in L1 (transient) for the RoPE program
            qkw["memory_config"] = ttnn.L1_MEMORY_CONFIG
        q = ttnn.linear(qr, self.wq_b, compute_kernel_config=self.ckc, **qkw)  # [1,1,R,4096]
        fp4_done = False
        if qpost:
            from models.demos.blackhole.deepseek_v41_flash.tt import kf_attn_p4 as _P4
            from models.demos.blackhole.deepseek_v41_flash.tt import ol_idx

            q4 = None
            if self.fp4_q and _FP4_FUSED and _P4.enabled() and ol_idx.qpost_ok(q, st["C"], st["S"], R):
                # DSV41_KF_ATTN_P4: qpost + fp4 in one program (None: stock programs below)
                q4 = _P4.qpost_fp4(q, st["C"], st["S"], R, out_l1=os.environ.get("DSV41_OL_QL1", "0") == "1")
            if q4 is not None:
                q, fp4_done = q4, True
            elif ol_idx.qpost_ok(q, st["C"], st["S"], R):
                # one program: heads -> rows relayout + RoPE (x * C + (x @ P) * S), bit-identical to the reshape / multiply / matmul / addcmul chain below
                q = ol_idx.idx_qpost(q, st["C"], st["S"], R, out_l1=True)
            else:
                q = ttnn.reshape(q, (R, 1, HEADS, DIM))
                q = ttnn.addcmul(
                    ttnn.multiply(q, st["C"]), ttnn.matmul(q, self.P, compute_kernel_config=self.ckc), st["S"]
                )
        else:
            q = ttnn.reshape(q, (R, 1, HEADS, DIM))
            q = ttnn.addcmul(ttnn.multiply(q, st["C"]), ttnn.matmul(q, self.P, compute_kernel_config=self.ckc), st["S"])
        if self.fp4_q and not fp4_done:
            if _FP4_FUSED and q.dtype == ttnn.bfloat16 and q.layout == ttnn.TILE_LAYOUT:
                q = self._fp4_fused_q(q)
            else:
                x4 = ttnn.reshape(ttnn.typecast(q, ttnn.float32), (R, 1, HEADS * 4, 32))
                q = ttnn.typecast(ttnn.reshape(self._fp4_blocks(x4), (R, 1, HEADS, DIM)), ttnn.bfloat16)
        q = ttnn.reshape(q, (U, 1, n * HEADS, DIM))  # the n rows of a user stacked on the head axis
        return q, (ttnn.reshape(w, (R, 1, 1, HEADS)) if want_w else None)

    def _nvalid_u32(self, st):
        """st["nvalid"] (float32 [R,1,1,1] tile, valid entries of every row) -> uint32 [1,1,1,32] row-major (the fused score op's mask input); cached in ``st``."""
        key = ("nvalid_u32", self.R)
        if key not in st:
            nv = ttnn.reshape(ttnn.to_layout(st["nvalid"], ttnn.ROW_MAJOR_LAYOUT), [1, 1, 1, self.R])
            nv = ttnn.pad(nv, [(0, 0), (0, 0), (0, 0), (0, 32 - self.R)], 0.0)
            st[key] = ttnn.typecast(nv, ttnn.uint32)
        return st[key]

    def _cs_nvalid_u32(self, st):
        """column-sharded slab: the valid LOCAL slots of every query row on this column, ceil((nvalid - c) / cols) (entry e is slot e // cols of column e % cols), uint32 [1,1,1,32] row-major; cached in ``st``."""
        key = ("nvalid_loc_u32", self.R)
        if key not in st:
            nv = ttnn.reshape(ttnn.to_layout(st["nvalid"], ttnn.ROW_MAJOR_LAYOUT), [1, 1, 1, self.R])
            nv = ttnn.to_layout(ttnn.pad(nv, [(0, 0), (0, 0), (0, 0), (0, 32 - self.R)], 0.0), ttnn.TILE_LAYOUT)
            cc = _cs_consts(self.md, self.n_alloc)["col_id"]
            loc = ttnn.floor(ttnn.multiply(ttnn.subtract(ttnn.add(nv, float(self.cols - 1)), cc), 1.0 / self.cols))
            st[key] = ttnn.typecast(ttnn.to_layout(loc, ttnn.ROW_MAJOR_LAYOUT), ttnn.uint32)
        return st[key]

    def forward(self, x, qr, st, return_scores=False):
        if _FUSED_SCORE and not return_scores and "nvalid" in st and self.R <= 32:
            # fused score + validity mask (tt/idx_score.py, bit-identical to score() + mask_scores(); DSV41_IDX_FUSED=0 restores the chain)
            from models.demos.blackhole.deepseek_v41_flash.tt.idx_score import score_mask_fused

            q, w = self.project(
                x, qr, st, want_w=os.environ.get("DSV41_OL_QPOST", "0") != "1"
            )  # (the fused score reads self._w_flat)
            if self.cs and not self.head_mode:
                # column-sharded slab: this column scores its local slots (valid local counts per row), local top-k, candidate all_gather, global top-k (tt/indexer_colshard.py)
                from models.demos.blackhole.deepseek_v41_flash.tt.indexer_colshard import _cs_fast, cs_select

                vl = self._cs_vl(st)
                sc = score_mask_fused(
                    q, self.k_cache, self._w_flat, self._cs_nvalid_u32(st), self.n, self.n_score, valid=vl
                )
                ids = cs_select(
                    self,
                    _cs_consts(self.md, self.n_alloc),
                    ttnn.reshape(sc, [self.R, 1, 1, self.n_score]),
                    self.R,
                    self.n_score,
                    None,
                    vl,
                )[0]
                return ids if _cs_fast() else _canonical_ids(ids)  # (the fast merge returns the ids ascending already)
            slab = self.k_head if self.head_mode else self.k_cache
            sc = score_mask_fused(q, slab, self._w_flat, self._nvalid_u32(st), self.n, self.n_score, valid=st["valid"])
            from models.demos.blackhole.deepseek_v41_flash.tt import idx_select as _SEL

            if _SEL.enabled():
                # DSV41_IDX_SELASC (NOT bit-exact: ties at the k-th score lowest index first): top-k ids ascending in one program
                return _SEL.sel_asc(sc, self.topk, valid=st["valid"])
            ids = ttnn.experimental.topk_large_indices(sc, k=self.topk, valid_length_tensor=st["valid"])
            ids = ids if ids.shape[0] == self.R else ttnn.reshape(ids, [self.R, 1, 1, self.topk])
            return _canonical_ids(
                ids, int(sc.shape[-1])
            )  # the ascending-order pass of select() when the base has it (DSV41_IDX_SORT), else identity
        return super().forward(x, qr, st, return_scores)

    def score(self, q, w):
        U, n, R = self.T, self.n, self.R
        kc = self._scoring_slab(
            U
        )  # (a decode bucket: the users u < U of the shared slab, sliced once per round by the owner's key append)
        NS = self.n_score
        SP = int(os.environ.get("DSV41_SPEC_SCORE_PIECE", "131072"))
        if NS > SP and NS % 32 == 0:
            # long slab: the [U,1,n * heads,NS] score matrix of the whole slab takes 384 MiB per chip at 1M entries (OOM at the spec trace capture): score the slab in pieces of SP entries
            # (static offsets, one program per piece shape) and join the small per-block scores [R,1,1,SP]
            outs = []
            for j0 in range(0, NS, SP):
                j1 = min(NS, j0 + SP)
                kp = ttnn.slice(kc, [0, 0, j0, 0], [U, 1, j1, DIM])
                sp = ttnn.matmul(q, kp, transpose_b=True, activation="relu", compute_kernel_config=self.ckc)
                ttnn.deallocate(kp)
                sp = ttnn.reshape(sp, (R, 1, HEADS, j1 - j0))
                sp = ttnn.matmul(w, sp, compute_kernel_config=self.ckc)  # [R,1,32,piece]: row 0 valid
                sp = ttnn.to_layout(ttnn.slice(sp, [0, 0, 0, 0], [R, 1, 1, j1 - j0]), ttnn.ROW_MAJOR_LAYOUT)
                # the R rows move to the row axis of ONE tile (a tile tensor [R,1,1,n] pads every block row to 32 rows: 400 MiB at 1M entries; a row-major concat along the entries
                # needs a page of the whole slab, 2 MiB > L1)
                outs.append(ttnn.to_layout(ttnn.reshape(sp, (1, 1, R, j1 - j0)), ttnn.TILE_LAYOUT))
            s_all = ttnn.concat(outs, dim=3)  # [1,1,32 (R valid),NS]
            for o in outs:
                ttnn.deallocate(o)
            s_all = ttnn.to_layout(ttnn.slice(s_all, [0, 0, 0, 0], [1, 1, R, NS]), ttnn.ROW_MAJOR_LAYOUT)
            return ttnn.reshape(s_all, (R, 1, 1, NS))
        if self.nb is not None:  # position bucket (``set_pos_bucket``): the first nb entries of every user's slab
            kc = ttnn.slice(kc, [0, 0, 0, 0], [U, 1, self.nb, DIM])
        s = ttnn.matmul(q, kc, transpose_b=True, activation="relu", compute_kernel_config=self.ckc)  # [U,1,32n,T]
        s = ttnn.reshape(s, (R, 1, HEADS, self.n_score))
        s = ttnn.matmul(w, s, compute_kernel_config=self.ckc)  # [R,1,1(32),T]
        return ttnn.to_layout(ttnn.slice(s, [0, 0, 0, 0], [R, 1, 1, self.n_score]), ttnn.ROW_MAJOR_LAYOUT)

    def _ent_matrix(self, st):
        """float32 TILE [U, n]: entry written by block row j of user u (pos // ratio) + 1 when the row completes a group, else 0 (skip)."""
        U, n, R, r = self.T, self.n, self.R, self.ratio
        posf = ttnn.typecast(ttnn.to_layout(ttnn.reshape(st["pos"], [1, 1, 1, R]), ttnn.TILE_LAYOUT), ttnn.float32)
        p1 = ttnn.add(posf, 1.0)
        comp = ttnn.eq(ttnn.multiply(ttnn.floor(ttnn.multiply(p1, 1.0 / r)), float(r)), p1)  # (pos + 1) % r == 0
        ent1 = ttnn.multiply(ttnn.add(ttnn.floor(ttnn.multiply(posf, 1.0 / r)), 1.0), comp)  # entry + 1, 0 = skip
        return ttnn.to_layout(
            ttnn.reshape(ttnn.to_layout(ent1, ttnn.ROW_MAJOR_LAYOUT), [U, n]), ttnn.TILE_LAYOUT
        )  # [U, n]

    def _ent_per_j(self, st):
        """int32 [U] row-major per block index j: key slab entry written by row j (pos // ratio) when the row completes a group, else -1 (skip)."""
        U, n = self.T, self.n
        m = self._ent_matrix(st)
        out = []
        for j in range(n):
            col = ttnn.slice(m, [0, j], [U, j + 1])  # [U,1]
            v = ttnn.subtract(col, 1.0)
            out.append(ttnn.reshape(ttnn.to_layout(ttnn.typecast(v, ttnn.int32), ttnn.ROW_MAJOR_LAYOUT), [U]))
        return out

    def _cs_ent_lists(self, st):
        """column-sharded slab: (local slots, head entries), each a list over the block index j of int32 [U] row-major (-1 = skip): the update indices of the sharded slab (slot e // cols on the owner column
        e % cols, -1 on the others) and of the replicated head slab (entries < n_head). Computed ONCE per step for all the owner layers of the ratio (``st`` is the step state of the ratio, built per step).
        """
        key = ("ent_cs_lists", self.R)
        if key not in st:
            U, n, cols = self.T, self.n, self.cols
            if os.environ.get("DSV41_ENT_FUSED", "1") == "1" and U * n <= 64 and U <= 16:
                from models.demos.blackhole.deepseek_v41_flash.tt.ent_lists import ent_lists_fused

                st[key] = ent_lists_fused(
                    self.md,
                    st["pos"],
                    _cs_consts(self.md, self.n_alloc)["col_u32"],
                    U,
                    n,
                    self.ratio,
                    cols,
                    self.n_head,
                )
                if not getattr(type(self), "_ent_logged", False):
                    type(self)._ent_logged = True
                    if (
                        os.environ.get("DSV41_ENT_CHECK", "0") == "1"
                    ):  # first (eager) call only: compare with the op chain, all devices
                        pass

                        e = ttnn.reshape(ttnn.subtract(self._ent_matrix(st), 1.0), [1, 1, U, n])
                        cc = _cs_consts(self.md, self.n_alloc)["col_id"]
                        loc = ttnn.floor(ttnn.multiply(e, 1.0 / cols))
                        own = ttnn.eq(ttnn.subtract(e, ttnn.multiply(loc, float(cols))), cc)
                        ref_l = ttnn.where(own, loc, -1.0)
                        ref_h = ttnn.where(ttnn.lt(e, float(self.n_head)), e, -1.0)
                        bad = 0
                        for j in range(n):
                            for ref, got in ((ref_l, st[key][0][j]), (ref_h, st[key][1][j])):
                                for dr, dg in zip(ttnn.get_device_tensors(ref), ttnn.get_device_tensors(got)):
                                    a = ttnn.to_torch(dr).float()[0, 0, :, j].round().int()
                                    b = ttnn.to_torch(dg).int().reshape(-1)[:U]
                                    bad += int((a != b).sum())
                        print(f"OVERLAP2 ent_lists CHECK mismatches={bad}", flush=True)
                    print(
                        f"OVERLAP2 ent_lists fused: U={U} n={n} ratio={self.ratio} cols={cols} n_head={self.n_head}",
                        flush=True,
                    )
                return st[key]
            e = ttnn.reshape(ttnn.subtract(self._ent_matrix(st), 1.0), [1, 1, U, n])  # entry, -1 = skip
            cc = _cs_consts(self.md, self.n_alloc)["col_id"]
            loc = ttnn.floor(ttnn.multiply(e, 1.0 / cols))
            own = ttnn.eq(ttnn.subtract(e, ttnn.multiply(loc, float(cols))), cc)
            vloc = ttnn.where(own, loc, -1.0)
            vhead = ttnn.where(ttnn.lt(e, float(self.n_head)), e, -1.0)

            def per_j(mat):
                return [
                    ttnn.reshape(
                        ttnn.to_layout(
                            ttnn.typecast(ttnn.slice(mat, [0, 0, 0, j], [1, 1, U, j + 1]), ttnn.int32),
                            ttnn.ROW_MAJOR_LAYOUT,
                        ),
                        [U],
                    )
                    for j in range(n)
                ]

            st[key] = (per_j(vloc), per_j(vhead))
        return st[key]

    def append_key_block(self, lat_pre, st):
        """lat_pre [1,1,R,512] bf16 tile: the block's pooled latents BEFORE RoPE; writes the keys of the group-completing rows."""
        U, n, R = self.T, self.n, self.R
        k = None
        if _KC.enabled():  # DSV41_FUSE_KEY_CHAIN=1: the 6 programs below as one (None: not covered, stock chain)
            k = _KC.key_chain(lat_pre, self.wk, self.k_norm_w, st["iCg"], st["iSg"], self.P, self.k_eps)
        if k is None:
            k = ttnn.linear(lat_pre, self.wk, compute_kernel_config=self.ckc)  # [1,1,R,128]
            k = ttnn.rms_norm(ttnn.typecast(k, ttnn.bfloat16), weight=self.k_norm_w, epsilon=self.k_eps)
            k = ttnn.addcmul(
                ttnn.multiply(k, st["iCg"]), ttnn.matmul(k, self.P, compute_kernel_config=self.ckc), st["iSg"]
            )
        if os.environ.get("DSV41_OL_KEYROWS", "0") == "1" and self.cs and getattr(self, "U_slab", None) in (None, U):
            from models.demos.blackhole.deepseek_v41_flash.tt import ol_idx

            if ol_idx.keyrows_ok(k, U, n, self._kcfg):
                from models.demos.blackhole.deepseek_v41_flash.tt import kf_attn_p4 as _P4

                if _P4.enabled():
                    # DSV41_KF_ATTN_P4: key_rows + key_append in one program (False: stock programs below)
                    ents, ents_head = self._cs_ent_lists(st)
                    if _P4.keyrows_append(k, U, n, self._kcfg, self.k_cache, self.k_head, ents, ents_head):
                        return
                # otherlayers: fp4 + the per-block-index update tiles in ONE program (pad, fp4_fused, slice, to_layout and n x (slice, to_layout, to_memory_config) removed)
                kjs = ol_idx.key_rows(k, U, n, self._kcfg)
                ents, ents_head = self._cs_ent_lists(st)
                from models.demos.blackhole.deepseek_v41_flash.tt import ol_kappend

                # U_slab != U (decode bucket) never gets here (outer condition) and kappend_ok also refuses a slab whose user count != U: stock path below

                if ol_kappend.enabled() and ol_kappend.kappend_ok(
                    kjs, self.k_cache, self.k_head, ents, ents_head, U, n
                ):
                    ol_kappend.key_append(kjs, self.k_cache, self.k_head, ents, ents_head, U, n)
                    for kj in kjs:
                        ttnn.deallocate(kj)
                    return
                for j in range(n):
                    ttnn.experimental.paged_update_cache(
                        self.k_cache, kjs[j], update_idxs_tensor=ents[j], page_table=None
                    )
                    ttnn.experimental.paged_update_cache(
                        self.k_head, kjs[j], update_idxs_tensor=ents_head[j], page_table=None
                    )
                    ttnn.deallocate(kjs[j])
                return
        if _FP4_FUSED and k.dtype == ttnn.bfloat16:
            k = self._fp4_fused_rows(k)
        else:
            k = ttnn.typecast(
                self._fp4_blocks(ttnn.reshape(ttnn.typecast(k, ttnn.float32), (1, 1, R * 4, 32))), ttnn.bfloat16
            )
        k_rm = ttnn.reshape(ttnn.to_layout(ttnn.reshape(k, (1, 1, R, DIM)), ttnn.ROW_MAJOR_LAYOUT), (U, n, DIM))
        if (
            self.cs
        ):  # column-sharded slab: the local slot on the owner column, -1 (skip) elsewhere; head slab: the entries < n_head (both computed once per step and ratio)
            ents, ents_head = self._cs_ent_lists(st)
        else:
            ents = self._ent_per_j(st)
        for j in range(n):
            kj = ttnn.slice(k_rm, [0, j, 0], [U, j + 1, DIM])  # [U,1,128] row-major
            Us = getattr(self, "U_slab", None)
            if Us is not None and Us != U:
                # decode bucket: the update takes one row per slab user: the users outside the bucket get a zero key and the skip index -1
                kj = ttnn.pad(kj, [(0, Us - U), (0, 0), (0, 0)], 0.0)
                ent_j = ttnn.concat([ents[j], self._pad_idx], dim=0)
                Uk = Us
            else:
                ent_j, Uk = ents[j], U
            kj = ttnn.to_layout(ttnn.reshape(kj, (1, Uk, 1, DIM)), ttnn.TILE_LAYOUT)  # one tile per user, key in row 0
            kj = ttnn.to_memory_config(kj, self._kcfg)
            ttnn.experimental.paged_update_cache(self.k_cache, kj, update_idxs_tensor=ent_j, page_table=None)
            if (
                self.cs
            ):  # the replicated head slab holds the entries < n_head too (ent_j is already the LOCAL slot: the head takes the global entry)
                ent_h = ents_head[j] if Us is None or Us == U else ttnn.concat([ents_head[j], self._pad_idx], dim=0)
                ttnn.experimental.paged_update_cache(self.k_head, kj, update_idxs_tensor=ent_h, page_table=None)
            ttnn.deallocate(kj)
        Us = getattr(self, "U_slab", None)
        if Us is not None and Us != U:
            self._slab_view()


class SpecPagedWindowAttention(_SpecFinish, DSV41PagedAttention):
    def __init__(self, md, mesh_config, ccl, w, freqs_cis, kvpool, ring_slot, users_per_row=4, n=2):
        super().__init__(md, mesh_config, ccl, w, freqs_cis, kvpool, ring_slot, users_per_row=users_per_row * n)
        self.U, self.n, self.nq = users_per_row, n, n

    def commit(self, m=None):
        pass


class SpecPagedCompressedAttention(_SpecFinish, DSV41PagedCompressedAttention):
    per_row_rope = (
        True  # verify blocks hold rows at different positions: no fused rows-layout RoPE (one angle for all rows)
    )

    def __init__(
        self,
        md,
        mesh_config,
        ccl,
        w,
        freqs_cis,
        ratio,
        comp_w,
        kvpool,
        ring_slot,
        src_layer,
        users_per_row=4,
        n=2,
        source=None,
        indexer=None,
    ):
        super().__init__(
            md,
            mesh_config,
            ccl,
            w,
            freqs_cis,
            ratio,
            comp_w,
            kvpool,
            ring_slot,
            src_layer,
            users_per_row=users_per_row * n,
            source=source,
            indexer=indexer,
        )
        self.U, self.n, self.nq = users_per_row, n, n
        self.cs_block = None

    _compress_block = SpecCompressedAttention._compress_block
    commit = SpecCompressedAttention.commit

    def init_state(self, B):
        """Empty compressor state: prev_cs = [kv 0 | score -1e9] (position 0 pools only itself)."""
        if self.source is None and self.ratio == 2:
            cs = torch.cat([torch.zeros(B, HEAD_DIM), torch.full((B, HEAD_DIM), -1e9)], dim=-1).reshape(
                1, 1, B, 2 * HEAD_DIM
            )
            self.prev_cs = ttnn.from_torch(
                cs.contiguous(),
                device=self.mesh_device,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=(2, None), mesh_shape=(self.rows, self.cols)),
            )

    def _compress_keep_pre(self, x, st):
        """block compression; keeps the pooled latent BEFORE RoPE (``_lat_pre``): the indexer key is derived from it."""
        self._lat_pre = None
        orig = self._rope_rows

        def capture(lat, c, s, name="SW"):
            self._lat_pre = ttnn.clone(lat)  # the fused RoPE rotates ``lat`` in place
            return orig(lat, c, s, name)

        self._rope_rows = capture
        try:
            return self._compress_block(x, st)
        finally:
            del self._rope_rows

    def forward(self, x, st):
        owner = self.source is None
        lat = (
            (self._compress_keep_pre(x, st) if self.indexer is not None else self._compress_block(x, st))
            if owner
            else self.source.last_lat
        )
        self.last_lat = lat
        q = self._qkv_q_paged(x, st)
        if (
            self.indexer is not None
        ):  # index-source layer: (owners: write the block's keys,) then the per-row top-512 shared with the next layers of this kind
            if owner:
                self.indexer.append_key_block(self._lat_pre, st)
            if not getattr(
                self.indexer, "dense", False
            ):  # (dense position bucket: no ids, the attention op selects every valid entry)
                st["topk_ids"] = self.indexer.forward(x, self._last_qr, st)
        o = self._paged_attend(q, lat if owner else None, st, self.ratio, P.SRC_OFF[self.src_layer], P.WINDOW + 512)
        return self._finish(o, st)


class SpecPagedChain(DSV41DecodeChain):
    """Layer builder for paged spec verification: one pool (users_per_row users per mesh row, ring_rows = 160), every attention layer a ring slot."""

    def __init__(self, mesh_device, users_per_row=4, n=2, ctx=512, log=print):
        super().__init__(
            mesh_device, users_per_row=users_per_row * n, max_comp=32, log=log
        )  # base paged flag stays off (own pool below)
        self.U, self.n, self.ctx = users_per_row, n, ctx
        self.n_users = self.rows * users_per_row
        pages_per_user = -(-ctx // P.PAGE_TOKENS)
        self.kvpool = P.PagedKVPool(
            mesh_device,
            users_per_row,
            num_pages=users_per_row * pages_per_user,
            n_ring_layers=40,
            max_ctx=ctx,
            ring_rows=RING_SPEC,
        )
        for b in range(self.n_users):
            self.kvpool.admit(b, ctx)
        self.kvpool.sync_page_table()
        self.ring_slots = 0
        self.use_indexer = (
            ctx > 512
        )  # ratio-1 layers hold <= 512 selected entries without the indexer (ratio-2: 1024 positions)
        self.index_owner = {}

    def _indexer(self, L, meta, w):
        if not (self.use_indexer and "indexer" in w):
            return None
        iw = w["indexer"]
        r = meta["ratio"]
        idx = SpecIndexer(
            self.md,
            iw,
            w["freqs_cis"],
            users_per_row=self.U,
            n_alloc=-(-(self.ctx // r + 32) // 32) * 32,
            ratio=r,
            key_dtype=ttnn.bfloat8_b,
            fp4_q=True,
            backend="matmul",
            n=self.n,
        )
        if meta["is_kv_source"]:
            idx.set_key_weights(iw["wk"], iw["k_norm"])
            idx.load_keys(torch.zeros(self.n_users, 0, 128))
            self.index_owner[L] = idx
        else:
            idx.k_cache = self.index_owner[meta["kv_source"]].k_cache  # layers 24..36 score against layer 20's keys
        return idx

    def build_layer(self, L, chain, w=None):
        from models.demos.blackhole.deepseek_v41_flash.tt.layer import DSV41Layer
        from models.demos.blackhole.deepseek_v41_flash.tt.loader import load_layer

        w = w if w is not None else load_layer(L, max_seq_len=self.ctx + 64, with_indexer=self.use_indexer)
        meta = w["meta"]
        slot, self.ring_slots = self.ring_slots, self.ring_slots + 1
        kw = dict(users_per_row=self.U, n=self.n)
        pool = self.kvpool
        if meta["ratio"] == 0:
            attn = SpecPagedWindowAttention(
                self.md, self.mesh_config, self.ccl, w["attn"], w["freqs_cis"], pool, slot, **kw
            )
        elif meta["is_kv_source"]:
            attn = SpecPagedCompressedAttention(
                self.md,
                self.mesh_config,
                self.ccl,
                w["attn"],
                w["freqs_cis"],
                meta["ratio"],
                w["compressor"],
                pool,
                slot,
                L,
                indexer=self._indexer(L, meta, w),
                **kw,
            )
            attn.init_state(self.n_users)
            self.sources[L] = attn
        else:
            attn = SpecPagedCompressedAttention(
                self.md,
                self.mesh_config,
                self.ccl,
                w["attn"],
                w["freqs_cis"],
                meta["ratio"],
                None,
                pool,
                slot,
                meta["kv_source"],
                source=self.sources[meta["kv_source"]],
                indexer=self._indexer(L, meta, w),
                **kw,
            )
        layer = DSV41Layer(
            self.md,
            self.mesh_config,
            self.ccl,
            attn,
            w["norms"],
            w["mhc"],
            w["moe"],
            gate_bias_shift=chain["gate_cutoff"],
            users_per_row=self.T,
            moe_buffers=self.moe_buffers,
        )
        if self.moe_buffers is None:
            self.moe_buffers = layer.moe.decode.buffers
        return layer, attn
