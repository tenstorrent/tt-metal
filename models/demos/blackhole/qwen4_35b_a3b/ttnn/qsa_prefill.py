# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA PREFILL core for ONE chip of the TP2 x DP2 layout (B2-QSA, prefill build step 1, component C2), STOCK ttnn ops only.

Chip = (pair p, kv head h): the user's 8 q heads (head_dim 256, partial RoPE 64, sigmoid gate), ONE kv head, the 4-head indexer. ``QsaPrefill`` shares
the decode chain's state tensors (``QsaChipStock.kv / idx / ring``, the zero-centred gammas) and writes them DIRECTLY in the decode layout:
  * ``kv``   [1,U,ctx,512] bf16 RM, row u*ctx + p = [V | K roped] of position p of user slot u           (``ttnn.experimental.slice_write``)
  * ``idx``  [U,1,block_rows,128] bf16 TILE, row b of slot u = pooled -> zero-centred rms_norm -> RoPE(4b) index key of the COMPLETE block b
  * ``ring`` [1,U,32,128] bf16 TILE, tile row s of slot u = the raw index key of the latest position < T with position % 4 == s
(``update_padded_kv_cache`` on the flat views for the two TILE caches: 32-row aligned starts, so the unaligned head of a chunk is re-written from
the cache itself.)  The chunk (positions ``p0 .. p0 + T - 1``) may start anywhere: the previous chunk's state IS this chunk's initial state (K/V rows,
compressed blocks, the ring that carries the raw keys of the open block).

Attention regimes (``qsa_selected_token_mask`` / the decode chain): query position p sees ``(p + 1) // 4`` complete blocks; while that is <= 512 (budget
2048 / ratio 4), i.e. p + 1 <= 2051, every visible token is selected -> plain causal SDPA; no index query / score / top-k is needed (the index KEYS are
still written). ``forward`` raises beyond ``DENSE_CTX`` = 2051 unless ``sparse`` is enabled (``forward_sparse``, see its docstring).
"""
from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import DTYPES
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import DRAM, TILE, _rope

DENSE_CTX = 2051  # last context length whose selection is "everything"
MASK_NEG = -1.0e9


def _dram(x):
    """``apply_partial_rope_prefill`` leaves its result in L1 up to S = 2048; the 256-row SDPA chunks need that L1 for their circular buffers."""
    if x.memory_config().buffer_type == ttnn.BufferType.DRAM:
        return x
    y = ttnn.to_memory_config(x, DRAM)
    ttnn.deallocate(x)
    return y


def update_rows(cache, slab, start: int):
    """``update_padded_kv_cache`` of a TILE ``slab`` [1,1,R,D] (R % 32 == 0) at row ``start`` (32-aligned) of the flat cache [1,1,N,D]. The op requires the
    written chunk to divide the cache rows N, so the slab goes in as the fewest power-of-two (x 32 rows) pieces that divide N.
    """
    n, r = cache.shape[2], slab.shape[2]
    sizes = [TILE << k for k in range(12) if n % (TILE << k) == 0][::-1]
    off = 0
    while off < r:
        size = next(z for z in sizes if z <= r - off)
        piece = (
            slab
            if (off == 0 and size == r)
            else ttnn.slice(slab, (0, 0, off, 0), (1, 1, off + size, slab.shape[3]), memory_config=DRAM)
        )
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(cache, piece, 0, 0, 1, start + off, 0)
        if piece is not slab:
            ttnn.deallocate(piece)
        off += size


def _ceil(x: int, m: int) -> int:
    return -(-x // m) * m


class QsaPrefill:
    def __init__(
        self,
        dev,
        chain,
        w,
        cos_tab: torch.Tensor,
        sin_tab: torch.Tensor,
        *,
        wdtype="bf8",
        sdpa_fid="HiFi2",
        sdpa_approx=True,
        sdpa_chunk=256,
        mask_chunks=(256, 128),
        write="slice_write",
    ):
        """``chain`` = the QsaChipStock whose pool this prefill fills; ``w`` = the chip's QsaWeights shard (same host weights the chain was built from);
        cos_tab / sin_tab [positions, rope] bf16 (the chain's StepInputs tables)."""
        self.dev, self.chain, self.s = dev, chain, chain.s
        self.cos, self.sin = cos_tab, sin_tab
        self.eps = chain.eps
        s = self.s
        self.write = write
        d = w.dims
        self.dims = d
        wm = torch.cat([w.index_qk.T, w.qg.T, w.k.T, w.v.T], dim=1)  # [2048, 640 + 4096 + 256 + 256]
        assert wm.shape[1] == s.proj_width
        mk = lambda t: ttnn.from_torch(
            t.reshape(1, 1, *t.shape).bfloat16(),
            dtype=DTYPES[wdtype],
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=DRAM,
        )
        self.w_proj, self.w_out = mk(wm.float()), mk(w.out.T.float())
        fid = {"bf8": "HiFi2", "bf16": "HiFi4", "bf4": "LoFi"}.get(wdtype, "HiFi2")
        self.ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.ckc_norm = chain.ckc
        self.ckc_sdpa = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, sdpa_fid),
            math_approx_mode=sdpa_approx,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        self.sdpa_chunk = sdpa_chunk
        self.mask_chunks = (
            mask_chunks  # (q, k) chunk of the masked (chunk > 0) SDPA: the mask CBs do not fit L1 at 256 / 256
        )
        self.grid = dev.compute_with_storage_grid_size()
        self.ring_flat = ttnn.experimental.view(chain.ring, (1, 1, s.users * TILE, s.idx_dim))
        self._prep: dict = {}
        self.t: dict = {}

    # ------------------------------------------------------------------ host-built per-chunk constants
    def _pad_rows(self, t: int) -> int:
        """Rows of the padded chunk: the SDPA chunk multiple once T reaches it, else the next tile."""
        return _ceil(t, self.sdpa_chunk) if t > self.sdpa_chunk else _ceil(t, TILE)

    def prepare(self, p0: int, t: int, sparse_blocks: bool = False):
        """Host tensors of one chunk (positions p0..p0+t-1), uploaded once and cached by (p0, t)."""
        key = (p0, t)
        if key in self._prep:
            return self._prep[key]
        s = self.s
        tp = self._pad_rows(t)
        if p0 + t > s.ctx - 1:
            raise ValueError(f"chunk positions {p0}..{p0 + t - 1} exceed the pool (ctx {s.ctx}, row ctx-1 stays zero)")
        pos = torch.arange(p0, p0 + tp).clamp(max=len(self.cos) - 1)
        bf = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM)

        def up(x):
            return ttnn.from_torch(x.bfloat16(), **bf)

        prep = dict(
            tp=tp,
            cos=up(self.cos[pos].reshape(1, 1, tp, -1)),
            sin=up(self.sin[pos].reshape(1, 1, tp, -1)),
        )
        m = p0 % s.ratio
        n = m + t  # raw index-key rows from the chunk's first open block start
        nb = n // s.ratio  # complete blocks that this chunk finishes (incl. the one it continues)
        b0 = p0 // s.ratio
        nbp = _ceil(max(nb, 1), TILE)
        starts = (b0 + torch.arange(nbp)) * s.ratio
        starts = starts.clamp(max=len(self.cos) - 1)
        prep.update(
            m=m,
            n=n,
            nb=nb,
            b0=b0,
            nbp=nbp,
            cosb=up(self.cos[starts].reshape(1, 1, nbp, -1)),
            sinb=up(self.sin[starts].reshape(1, 1, nbp, -1)),
        )
        if p0 > 0:  # rectangular mask over the history keys (causal: key j visible to query i iff j <= p0 + i)
            lk = self.kv_rows(p0, t)
            qi = torch.arange(tp).reshape(-1, 1) + p0
            kj = torch.arange(lk).reshape(1, -1)
            mask = torch.where(kj <= qi, 0.0, MASK_NEG)
            prep.update(lk=lk, mask=up(mask.reshape(1, 1, tp, lk)))
        self._prep[key] = prep
        return prep

    def kv_rows(self, p0: int, t: int) -> int:
        """History rows read back for the chunk's attention: through the last chunk row, rounded to the SDPA chunk (capped at the pool slot)."""
        return min(_ceil(p0 + t, self.sdpa_chunk), self.s.ctx)

    def free_prepared(self):
        for p in self._prep.values():
            for v in p.values():
                if isinstance(v, ttnn.Tensor):
                    ttnn.deallocate(v)
        self._prep.clear()

    # ------------------------------------------------------------------ the chunk
    def upload(self, x: torch.Tensor, p0: int):
        """x [T, hidden] bf16 -> device [1,1,Tp,hidden] TILE (zero padded rows)."""
        t = x.shape[0]
        tp = self._pad_rows(t)
        xp = torch.zeros(1, 1, tp, x.shape[1], dtype=torch.bfloat16)
        xp[0, 0, :t] = x.bfloat16()
        return ttnn.from_torch(xp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM)

    def _free(self, *names):
        for n in names:
            x = self.t.pop(n, None)
            if x is not None:
                ttnn.deallocate(x)

    def forward(self, x_dev, user: int, p0: int, t: int, sparse_ok: bool = False):
        """Prefill one chunk of ``t`` tokens (``x_dev`` = ``upload`` result) for pool slot ``user`` at positions p0..p0+t-1. Returns the layer output
        ``[1,1,Tp,hidden]`` (rows >= t are padding). Writes kv / idx / ring of that slot only."""
        if p0 + t > DENSE_CTX and not sparse_ok:
            raise NotImplementedError(
                f"QsaPrefill dense regime only: context {p0 + t} > {DENSE_CTX} (top-512-block selection starts to drop tokens); "
                "use forward_sparse (see RESULT.md for what it needs)"
            )
        for name, fn in self.steps(x_dev, user, p0, t):
            fn()
        out = self.t.pop("out")
        self._free(*list(self.t))
        return out

    def steps(self, x_dev, user: int, p0: int, t: int):
        s, T = self.s, self.t
        pr = self.prepare(p0, t)
        tp, m, n, nb, b0, nbp = pr["tp"], pr["m"], pr["n"], pr["nb"], pr["b0"], pr["nbp"]
        rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        qh, hd, idm, ih = s.q_heads, s.head_dim, s.idx_dim, s.idx_heads
        qd = qh * hd
        o_ik, o_qg, o_k, o_v = ih * idm, (ih + 1) * idm, (ih + 1) * idm + 2 * qd, (ih + 1) * idm + 2 * qd + hd
        ch = self.chain

        def sl(x, a, b):
            return ttnn.slice(x, (0, 0, 0, a), (1, 1, tp, b), memory_config=DRAM)

        def proj():
            T["y"] = ttnn.linear(
                x_dev, self.w_proj, dtype=ttnn.bfloat16, compute_kernel_config=self.ckc, memory_config=DRAM
            )

        def qkv():
            y = T["y"]
            qg = ttnn.to_layout(sl(y, o_qg, o_k), rm, memory_config=DRAM)
            g = ttnn.reshape(qg, (1, tp, qh, 2 * hd))
            q = ttnn.slice(g, (0, 0, 0, 0), (1, tp, qh, hd), memory_config=DRAM)
            gt = ttnn.slice(g, (0, 0, 0, hd), (1, tp, qh, 2 * hd), memory_config=DRAM)
            q = ttnn.permute(q, (0, 2, 1, 3), memory_config=DRAM)
            T["q8"] = ttnn.to_layout(q, tile, memory_config=DRAM)
            T["gate"] = ttnn.to_layout(ttnn.reshape(gt, (1, 1, tp, qd)), tile, memory_config=DRAM)
            T["k"], T["v"], T["rk"] = sl(y, o_k, o_v), sl(y, o_v, o_v + hd), sl(y, o_ik, o_qg)
            for x in (qg, q, gt):
                ttnn.deallocate(x)
            self._free("y")

        def qk_norm_rope():
            n_ = ttnn.rms_norm(
                T["q8"], epsilon=self.eps, weight=ch.g_q, memory_config=DRAM, compute_kernel_config=self.ckc_norm
            )
            T["q8r"] = _dram(_rope(n_, pr["cos"], pr["sin"], qh, s.rope))
            ttnn.deallocate(n_)
            n_ = ttnn.rms_norm(
                T["k"], epsilon=self.eps, weight=ch.g_k, memory_config=DRAM, compute_kernel_config=self.ckc_norm
            )
            T["kr"] = _dram(_rope(n_, pr["cos"], pr["sin"], 1, s.rope))
            ttnn.deallocate(n_)
            self._free("q8", "k")

        def kv_write():
            packed = ttnn.concat([T["v"], T["kr"]], dim=3, memory_config=DRAM)
            r = ttnn.to_layout(packed, rm, memory_config=DRAM)
            if tp != t:
                r = ttnn.slice(r, (0, 0, 0, 0), (1, 1, t, 2 * hd), memory_config=DRAM)
            ttnn.experimental.slice_write(r, ch.kv, [0, user, p0, 0], [1, user + 1, p0 + t, 2 * hd], [1, 1, 1, 1])
            ttnn.deallocate(packed)
            ttnn.deallocate(r)

        def attention():
            q = T["q8r"]
            pc = None
            if tp % self.sdpa_chunk == 0:
                pc = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=(self.grid.x, self.grid.y),
                    q_chunk_size=self.sdpa_chunk,
                    k_chunk_size=self.sdpa_chunk,
                    exp_approx_mode=True,
                )
            if p0 == 0:
                T["att"] = ttnn.transformer.scaled_dot_product_attention(
                    q,
                    T["kr"],
                    T["v"],
                    is_causal=True,
                    scale=hd**-0.5,
                    program_config=pc,
                    compute_kernel_config=self.ckc_sdpa,
                )
            else:
                lk = pr["lk"]
                kv = ttnn.slice(ch.kv, (0, user, 0, 0), (1, user + 1, lk, 2 * hd), memory_config=DRAM)
                kv = ttnn.to_layout(kv, tile, memory_config=DRAM)
                v = ttnn.slice(kv, (0, 0, 0, 0), (1, 1, lk, hd), memory_config=DRAM)
                k = ttnn.slice(kv, (0, 0, 0, hd), (1, 1, lk, 2 * hd), memory_config=DRAM)
                qc, kc = self.mask_chunks
                pc2 = (
                    ttnn.SDPAProgramConfig(
                        compute_with_storage_grid_size=(self.grid.x, self.grid.y),
                        q_chunk_size=qc,
                        k_chunk_size=kc,
                        exp_approx_mode=True,
                    )
                    if tp % qc == 0 and lk % kc == 0
                    else None
                )
                T["att"] = ttnn.transformer.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=pr["mask"],
                    is_causal=False,
                    scale=hd**-0.5,
                    program_config=pc2,
                    compute_kernel_config=self.ckc_sdpa,
                )
                for x in (kv, k, v):
                    ttnn.deallocate(x)
            self._free("q8r", "kr", "v")

        def gate_mul():
            a = ttnn.permute(T["att"], (0, 2, 1, 3), memory_config=DRAM)  # [1,Tp,8,256]
            a = ttnn.reshape(a, (1, 1, tp, qd))
            g = ttnn.sigmoid(T["gate"], memory_config=DRAM)
            T["flat"] = ttnn.multiply(ttnn.to_layout(a, tile, memory_config=DRAM), g, memory_config=DRAM)
            for x in (a, g):
                ttnn.deallocate(x)
            self._free("att", "gate")

        def out_proj():
            T["out"] = ttnn.linear(
                T["flat"], self.w_out, dtype=ttnn.bfloat16, compute_kernel_config=self.ckc, memory_config=DRAM
            )
            self._free("flat")

        def index_state():
            """Index blocks + ring from the raw keys (chunk rows) and the ring head (the open block's earlier keys of the previous chunk)."""
            tmp = []

            def keep(x):
                tmp.append(x)
                return x

            def row_slice(x, a, b):
                return keep(ttnn.slice(x, (0, 0, a, 0), (1, 1, b, idm), memory_config=DRAM))

            def ring_of_user():
                return keep(
                    ttnn.to_layout(
                        ttnn.slice(ch.ring, (0, user, 0, 0), (1, user + 1, TILE, idm), memory_config=DRAM),
                        rm,
                        memory_config=DRAM,
                    )
                )

            rk = keep(ttnn.to_layout(T["rk"], rm, memory_config=DRAM))
            rk = row_slice(rk, 0, t)
            old_ring = None
            if m:
                old_ring = ring_of_user()
                r = keep(ttnn.concat([row_slice(old_ring, 0, m), rk], dim=2, memory_config=DRAM))
            else:
                r = rk
            if (
                nb
            ):  # complete blocks: mean of 4 raw keys (fp32 acc, like the decode ring sum) -> zero-centred rms_norm -> RoPE at the block start
                grp = row_slice(r, 0, nb * s.ratio)
                grp = keep(ttnn.reshape(grp, (1, nb, s.ratio, idm)))
                grp = keep(ttnn.to_layout(grp, tile, memory_config=DRAM))
                pooled = keep(
                    ttnn.sum(
                        grp,
                        dim=2,
                        keepdim=True,
                        memory_config=DRAM,
                        compute_kernel_config=ch.ckc,
                        scalar=1.0 / s.ratio,
                    )
                )  # [1,nb,1,128]
                nrm = keep(
                    ttnn.rms_norm(
                        pooled,
                        epsilon=self.eps,
                        weight=ch.g_ik,
                        memory_config=DRAM,
                        compute_kernel_config=self.ckc_norm,
                    )
                )
                blk = keep(ttnn.to_layout(nrm, rm, memory_config=DRAM))
                blk = keep(ttnn.reshape(blk, (1, 1, nb, idm)))
                if nbp != nb:
                    blk = keep(ttnn.pad(blk, [(0, 0), (0, 0), (0, nbp - nb), (0, 0)], 0.0, memory_config=DRAM))
                blk = keep(ttnn.to_layout(blk, tile, memory_config=DRAM))
                blk = keep(_rope(blk, pr["cosb"], pr["sinb"], 1, s.rope))  # [1,1,nbp,128]
                self._write_blocks(blk, user, b0, nb)
            # ring: slot sl = the latest position < p0 + t with position % 4 == sl (rows of r are positions 4 * (p0 // 4) + i)
            rows = []
            for sl_ in range(s.ratio):
                if n >= s.ratio:
                    i = n - s.ratio + ((sl_ - n) % s.ratio)
                    rows.append(row_slice(r, i, i + 1))
                elif sl_ < n:
                    rows.append(row_slice(r, sl_, sl_ + 1))
                else:  # n < 4: this slot keeps the previous chunk's key
                    old_ring = old_ring or ring_of_user()
                    rows.append(row_slice(old_ring, sl_, sl_ + 1))
            tile4 = keep(ttnn.concat(rows, dim=2, memory_config=DRAM))
            tile32 = keep(ttnn.pad(tile4, [(0, 0), (0, 0), (0, TILE - s.ratio), (0, 0)], 0.0, memory_config=DRAM))
            tile32 = keep(ttnn.to_layout(tile32, tile, memory_config=DRAM))
            update_rows(self.ring_flat, tile32, user * TILE)
            for x in tmp:
                ttnn.deallocate(x)
            self._free("rk")

        return [
            ("proj", proj),
            ("qkv", qkv),
            ("qk_norm_rope", qk_norm_rope),
            ("kv_write", kv_write),
            ("attention", attention),
            ("gate_mul", gate_mul),
            ("out_proj", out_proj),
            ("index_state", index_state),
        ]

    def _write_blocks(self, blk, user, b0, nb):
        """blk [1,1,nbp,128] TILE (rows >= nb are padding): write block rows b0..b0+nb-1 of slot ``user`` of ``idx``. ``update_padded_kv_cache`` needs a
        32-row aligned start, so the slab is [rows ba..b0-1 re-read from idx | the new blocks | zero pad] from ba = b0 rounded down to 32.
        """
        s, ch = self.s, self.chain
        rm = ttnn.ROW_MAJOR_LAYOUT
        ba = (b0 // TILE) * TILE
        lead = b0 - ba
        tot = lead + nb
        totp = _ceil(tot, TILE)
        if lead == 0 and blk.shape[2] == totp:
            slab, tmp = blk, []
        else:
            tmp = []
            parts = []
            if lead:
                tile_rows = ttnn.slice(
                    ch.idx, (user, 0, ba, 0), (user + 1, 1, ba + TILE, s.idx_dim), memory_config=DRAM
                )
                tile_rows = ttnn.to_layout(tile_rows, rm, memory_config=DRAM)
                parts.append(ttnn.slice(tile_rows, (0, 0, 0, 0), (1, 1, lead, s.idx_dim), memory_config=DRAM))
                tmp += [tile_rows, parts[0]]
            new = ttnn.to_layout(
                ttnn.slice(blk, (0, 0, 0, 0), (1, 1, nb, s.idx_dim), memory_config=DRAM), rm, memory_config=DRAM
            )
            tmp.append(new)
            cat = ttnn.concat([*parts, new], dim=2, memory_config=DRAM) if parts else new
            if cat is not new:
                tmp.append(cat)
            if totp != tot:
                cat = ttnn.pad(cat, [(0, 0), (0, 0), (0, totp - tot), (0, 0)], 0.0, memory_config=DRAM)
                tmp.append(cat)
            slab = ttnn.to_layout(cat, ttnn.TILE_LAYOUT, memory_config=DRAM)
            tmp.append(slab)
        update_rows(ch.idx_flat, slab, user * s.block_rows + ba)
        for x in tmp:
            ttnn.deallocate(x)

    def close(self):
        self.free_prepared()
        for x in (self.w_proj, self.w_out, self.ring_flat):
            ttnn.deallocate(x)
