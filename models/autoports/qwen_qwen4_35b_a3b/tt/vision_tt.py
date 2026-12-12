# SPDX-License-Identifier: Apache-2.0
"""Qwen4 vision encoder on DEVICE (workstream V2, phase 2). Same math as tt/vision_host.py (fp32 HF tower), on the
mesh with fp32 activations everywhere (E0 CPU study: a bf16 residual stream costs rel 5e-2, bf16 matmul inputs 1.5e-2,
bf16 attention 8e-3; fp32 tensors through the FPU (tf32 operands, fp32 accumulate) land at the host tower's level).

Layout choices (all exact rewrites of the HF math):
- Patch order: attention is permutation-equivariant (positions enter only through the per-row pos-embed and RoPE),
  LayerNorm / MLP are per row, so the rows are reordered on the host into 4 contiguous groups by their position inside
  the 2x2 merge block: row j*T + t = patch j of merged token t. The merger's view(-1, 4*1152) then becomes
  concat([X_0, X_1, X_2, X_3], -1) of tile-aligned slices. Each group is padded to T (multiple of 32) rows; padded rows
  are masked out as keys (additive -inf-like mask before the softmax) and dropped at the end.
- Heads: 16 x 72 stored as 16 x 128: [x1 (36) | 0 (28) | x2 (36) | 0 (28)] so rotate_half = swap the two 64-halves
  with a sign (tile-aligned slices). Q/K/V/O weights and biases are re-laid on the host; pad lanes are exact zeros.
- Attention: explicit fp32 matmul -> scale -> mask -> softmax -> matmul, chunked over query rows so the score tensor
  stays <= ATT_BYTES per chip.
- Pos-embed (bilinear taps of the learned 48x48 table) and RoPE cos/sin are computed on the host (cheap, per image).
- pixels: vLLM hands bf16 pixel_values; the processor's values are 2*u/255 - 1 for uint8 u, exactly recoverable from
  the bf16 value (spacing < 2/255 everywhere), so the device sees the fp32 pixels (QWEN4_VENC_PX32=1, default).
QWEN4_VENC_SP=1 (default): sequence parallel over the 4 chips (each owns a quarter of the merged tokens and their
patches; K / V all-gathered per layer, exact). QWEN4_VENC_SP=0: the whole tower replicated on every chip.
"""

import math
import os
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import vision_host as VH

HP = 128  # padded head dim
HALF = 64
MASK_LANE = 126  # q lane 1, k lane = 0 (real key) / MASK_VAL (padded key): q.k adds scale * MASK_VAL for padded keys
MASK_VAL = -30000.0
ATT_BYTES = int(os.environ.get("QWEN4_VENC_ATT_MB", "256")) << 20
# WSHARD (SP only): the big weights live K-sharded over the mesh (1/nd per chip: 1.18 -> ~0.3 GB/chip) and are
# all-gathered right before their matmul, then freed (a transient <= ~10 MB, off the serving DRAM peak)
WSHARD = os.environ.get("QWEN4_VENC_WSHARD", "1") == "1"
SPLIT = os.environ.get("QWEN4_VENC_SPLIT", "1") == "1"  # 0: plain fp32-operand matmuls (truncated operands, faster)


def px32(pix):
    """exact fp32 pixels from vLLM's bf16 copy (processor: rescale 1/255, normalize mean = std = 0.5 on uint8 input)"""
    p = pix.float()
    return ((p + 1) * 127.5).round() / 127.5 - 1


def _bucket_T(t, quantum=32):
    """merged-token count per image -> padded T (multiple of 32; coarser steps for big images keep the set of compiled
    shapes small: 32-step up to 512, 128-step up to 2048, 512-step beyond)"""
    step = max(quantum, 32 if t <= 512 else 128 if t <= 2048 else 512)
    return max(quantum, -(-t // step) * step)


class Qwen4VisionTT:
    def __init__(self, mesh, host: VH.Qwen4VisionHost, px_exact=None):
        self.mesh, self.host, self.c = mesh, host, host.c
        c = self.c
        assert c.head_dim == 72 and c.merge == 2, (c.head_dim, c.merge)
        self.buckets = None  # serving: the warmed T buckets (every image pads to one); None: _bucket_T
        self.px_exact = (os.environ.get("QWEN4_VENC_PX32", "1") == "1") if px_exact is None else px_exact
        self.rep = ttnn.ReplicateTensorToMesh(mesh)
        # SP: sequence parallel over the mesh: chip c owns merged tokens [c*T/4, (c+1)*T/4) (its 4 patch groups),
        # everything per-row runs on the local rows; attention all-gathers K and V (exact fp32 copies, no reduction)
        self.sp = os.environ.get("QWEN4_VENC_SP", "1") == "1"
        self.nd = mesh.get_num_devices() if self.sp else 1
        self.shard = ttnn.ShardTensorToMesh(mesh, dim=2) if self.sp else self.rep
        self.ck = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True,
            math_approx_mode=False)  # fmt: skip
        # explicit full compute grid on the attention matmuls (QWEN4_VENC_ATT_GRID, default on): 8 MP tower 54.7 -> 21.4 s
        # (tests/probe_att.py: 1.97 -> 0.73 s per layer), same numerics (E1 rel identical), same activation peak
        g_ = mesh.compute_with_storage_grid_size()
        self.att_kw = {"core_grid": ttnn.CoreGrid(y=g_.y, x=g_.x)} if os.environ.get("QWEN4_VENC_ATT_GRID", "1") == "1" else {}
        self.wshard = WSHARD and self.nd > 1
        # K shards must be whole tiles per chip: pad the MLP width to 32 * nd (zero rows / columns: exact)
        q_ = 32 * self.nd if self.wshard else 32
        self.inter_p = -(-c.inter // q_) * q_
        self.wsh = ttnn.ShardTensorToMesh(mesh, dim=2) if self.wshard else None
        t0 = time.time()
        self._load()
        self.load_s = time.time() - t0

    # ------------------------------------------------------------------------------------------------- weights
    def _t(self, x, dtype=ttnn.float32, mapper=None):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                               mesh_mapper=mapper or self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip

    def _gather(self, x):
        """[1, H, R, 128] local rows -> [1, H, nd*R, 128] on every chip (global row order)"""
        if self.nd == 1:
            return x
        return ttnn.all_gather(x, 2, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _w(self, w):
        """torch [out, in] -> device [in, out] bf16 (checkpoint weights are bf16: exact); WSHARD: [1, 1, in, out]
        sharded on in (dim 2), gathered by _wg at use"""
        w = w.float()
        assert torch.equal(w, w.bfloat16().float()), "weight not bf16-exact"
        if self.wshard:
            assert w.shape[1] % (32 * self.nd) == 0, w.shape
            return self._t(w.t().reshape(1, 1, w.shape[1], w.shape[0]), ttnn.bfloat16, mapper=self.wsh)
        return self._t(w.t(), ttnn.bfloat16)

    def _wg(self, w):
        """the full weight for a matmul (WSHARD: all-gathered transient; the caller frees it with _wfree)"""
        if not self.wshard:
            return w
        return ttnn.all_gather(w, 2, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _wfree(self, w):
        if self.wshard:
            ttnn.deallocate(w)

    def _row(self, b):
        return self._t(b.float().reshape(1, -1))

    def _head_pad_out(self, w, b):
        """q/k/v projection [H*72, in] / [H*72] -> [H*128, in] / [H*128] in the padded head layout"""
        H = self.c.heads
        w = w.float().reshape(H, 2, 36, -1)
        b = b.float().reshape(H, 2, 36)
        W = torch.zeros(H, 2, HALF, w.shape[-1])
        B = torch.zeros(H, 2, HALF)
        W[:, :, :36] = w
        B[:, :, :36] = b
        return W.reshape(H * HP, -1), B.reshape(H * HP)

    def _load(self):
        c, W = self.c, self.host.W
        self.w_patch = self._w(W["patch_embed.proj.weight"].reshape(c.hidden, -1))
        self.b_patch = self._row(W["patch_embed.proj.bias"])
        self.blocks = []
        H = c.heads
        for i in range(c.depth):
            p = f"blocks.{i}."
            qkv_w, qkv_b = W[p + "attn.qkv.weight"], W[p + "attn.qkv.bias"]
            d = c.hidden
            L = {}
            for j, n in enumerate("qkv"):
                w_, b_ = self._head_pad_out(qkv_w[j * d:(j + 1) * d], qkv_b[j * d:(j + 1) * d])
                b_ = b_.reshape(H, HP)
                if n == "v":  # lane 127 of every head (a pad lane, zero weights) = 1: carries the softmax denominator
                    b_[:, HP - 1] = 1.0
                else:  # lane 126 = 1: q's stays 1 (cos 1 on pad lanes), k's becomes the key's mask value (cos_k lane 126)
                    b_[:, MASK_LANE] = 1.0
                b_ = b_.reshape(-1)
                L["w" + n], L["b" + n] = self._w(w_), self._row(b_)
            wo = W[p + "attn.proj.weight"].float().reshape(d, H, 2, 36)
            Wo = torch.zeros(d, H, 2, HALF)
            Wo[..., :36] = wo
            L["wo"], L["bo"] = self._w(Wo.reshape(d, H * HP)), self._row(W[p + "attn.proj.bias"])
            w1 = torch.zeros(self.inter_p, d)
            w1[: c.inter] = W[p + "mlp.linear_fc1.weight"].float()
            b1 = torch.zeros(self.inter_p)
            b1[: c.inter] = W[p + "mlp.linear_fc1.bias"].float()
            w2 = torch.zeros(d, self.inter_p)
            w2[:, : c.inter] = W[p + "mlp.linear_fc2.weight"].float()
            L["w1"], L["b1"], L["w2"], L["b2"] = self._w(w1), self._row(b1), self._w(w2), self._row(W[p + "mlp.linear_fc2.bias"])
            for n in ("norm1", "norm2"):
                L[n + "_g"], L[n + "_b"] = self._row(W[p + n + ".weight"]), self._row(W[p + n + ".bias"])
            self.blocks.append(L)
        self.ones_d = self._t(torch.ones(c.hidden, 32), ttnn.bfloat16)
        self.mg_g, self.mg_b = self._row(W["merger.norm.weight"]), self._row(W["merger.norm.bias"])
        self.m_w1, self.m_b1 = self._w(W["merger.linear_fc1.weight"]), self._row(W["merger.linear_fc1.bias"])
        self.m_w2, self.m_b2 = self._w(W["merger.linear_fc2.weight"]), self._row(W["merger.linear_fc2.bias"])

    def warm(self, buckets):
        """compile + run every bucket shape once (the server compiles nothing after its warm-up); returns s per bucket"""
        out = {}
        self.buckets = sorted(buckets)
        for T in self.buckets:
            t0 = time.time()
            pv = torch.zeros(4 * T, 3 * 2 * 16 * 16)
            self.encode_one(pv, (1, 2, 2 * T))  # T merged tokens: (h/2) * (w/2) = T
            ttnn.synchronize_device(self.mesh)
            out[T] = time.time() - t0
        return out

    def close(self):
        """free every device weight"""
        ts = [self.w_patch, self.b_patch, self.ones_d, self.mg_g, self.mg_b, self.m_w1, self.m_b1, self.m_w2, self.m_b2]
        for L in self.blocks:
            ts += list(L.values())
        for t_ in ts:
            ttnn.deallocate(t_)
        self.blocks = []

    # ------------------------------------------------------------------------------------------------- host prep
    def prep(self, pixel_values, grid_thw):
        """one image (t, h, w) -> host tensors in device row order (4 groups of T rows) + bookkeeping"""
        c = self.c
        g = torch.as_tensor(grid_thw).reshape(-1, 3).long()
        assert g.shape[0] == 1, "one image per call"
        t, h, w = (int(v) for v in g[0])
        N = t * h * w
        ntok = N // 4
        nd = self.nd
        if self.buckets:
            fit = [b for b in self.buckets if b >= ntok]
            if not fit:
                raise ValueError(f"image of {ntok} tokens > the largest warmed vision bucket {self.buckets[-1]}")
            T = fit[0]
        else:
            T = _bucket_T(ntok, 32 * nd)
        pix = px32(pixel_values) if self.px_exact else pixel_values.float()
        idx, wts = VH.interp_indices_weights(g, c.side, c.merge)
        pe = (torch.nn.functional.embedding(idx, self.host.W["pos_embed.weight"].float()) * wts[:, :, None]).sum(1)
        pid = VH.vision_pos_ids(g, c.merge)
        f = (pid[..., None].float() * self.host.inv_freq).flatten(1)  # [N, 36]
        cosv, sinv = f.cos(), f.sin()
        # HF patch order is merge-block-major: patch n = 4 * token + j. Device row j*T + token.
        # SP (nd chips): row c*T + j*(T/nd) + t' = patch j of token c*T/nd + t' (nd = 1: row j*T + t)
        Np = 4 * T
        Tl = T // nd
        tok = torch.arange(T).reshape(nd, 1, Tl).expand(nd, 4, Tl)  # token of each device row
        jj = torch.arange(4).reshape(1, 4, 1).expand(nd, 4, Tl)
        tok, jj = tok.reshape(-1), jj.reshape(-1)
        real = tok < ntok
        src = (4 * tok + jj)[real]  # HF patch index of each real row
        P = torch.zeros(Np, pix.shape[-1])
        PE = torch.zeros(Np, c.hidden)
        COS = torch.ones(Np, HP)  # pad lanes: cos 1, sin 0 -> RoPE passes them through
        SIN = torch.zeros(Np, HP)
        P[real] = pix[src]
        PE[real] = pe[src]
        for half in (0, 1):
            COS[:, half * HALF:half * HALF + 36] = 0.0
            COS[real, half * HALF:half * HALF + 36] = cosv[src]
            SIN[real, half * HALF:half * HALF + 36] = sinv[src]
        COSK = COS.clone()
        COSK[:, MASK_LANE] = torch.where(real, 0.0, MASK_VAL)
        return dict(T=T, ntok=ntok, Np=Np, pix=P.reshape(1, 1, Np, -1), pe=PE.reshape(1, 1, Np, -1),
                    cos=COS.reshape(1, 1, Np, HP), sin=SIN.reshape(1, 1, Np, HP), cosk=COSK.reshape(1, 1, Np, HP))  # fmt: skip

    # ------------------------------------------------------------------------------------------------- device
    # fp32 emulation: ttnn's FPU ops on fp32 tensors truncate the operands (probe: matmul / layer_norm / softmax rel
    # 1.1-1.8e-3, biased); fp32 eltwise (SFPU) is exact. So every matmul runs on bf16 halves of an fp32 value
    # (x = hi + lo, both bf16; products exact, fp32 accumulate): x @ W = hi @ W + lo @ W (W bf16-exact),
    # a @ b = ah @ bh + ah @ bl + al @ bh; LayerNorm / softmax are composed from those and SFPU eltwise ops.
    def _split(self, x):
        if not SPLIT:  # pass the fp32 tensor itself; _mm3 / _mmw then run one fp32-operand matmul
            return ttnn.clone(x), None
        hi = ttnn.typecast(x, ttnn.bfloat16)
        d = ttnn.subtract(x, ttnn.typecast(hi, ttnn.float32))
        lo = ttnn.typecast(d, ttnn.bfloat16)
        ttnn.deallocate(d)
        return hi, lo

    def _mmw(self, x, w, b=None, sharded=True):
        """fp32 x @ bf16-exact weight (+ fp32 bias row); sharded: w came from _w (gathered here under WSHARD)"""
        if sharded and self.wshard:
            wf = self._wg(w)
            y = self._mmw(x, wf, b, sharded=False)
            self._wfree(wf)
            return y
        if not SPLIT:
            y = ttnn.matmul(x, w, compute_kernel_config=self.ck, dtype=ttnn.float32)
        else:
            hi, lo = self._split(x)
            y = ttnn.matmul(hi, w, compute_kernel_config=self.ck, dtype=ttnn.float32)
            y2 = ttnn.matmul(lo, w, compute_kernel_config=self.ck, dtype=ttnn.float32)
            ttnn.deallocate(hi)
            ttnn.deallocate(lo)
            y = ttnn.add(y, y2, output_tensor=y)
            ttnn.deallocate(y2)
        if b is not None:
            y = ttnn.add(y, b, output_tensor=y)
        return y

    def _mm3(self, ah, al, bh, bl):
        f = lambda u, v: ttnn.matmul(u, v, compute_kernel_config=self.ck, dtype=ttnn.float32)  # noqa: E731
        if al is None:
            return f(ah, bh)
        y = f(ah, bh)
        for u, v in ((ah, bl), (al, bh)):
            t_ = f(u, v)
            y = ttnn.add(y, t_, output_tensor=y)
            ttnn.deallocate(t_)
        return y

    def _rowsum(self, x, ones):
        """[..., R, D] fp32 -> [..., R, 1] exact-ish row sums (split matmul against a bf16 ones [D, 32])"""
        s = self._mmw(x, ones, sharded=False)
        sh = list(s.shape)
        r = ttnn.slice(s, [0] * (len(sh) - 1) + [0], sh[:-1] + [1])
        ttnn.deallocate(s)
        return r

    def _ln(self, x, g, b):
        D = self.c.hidden
        mean = ttnn.multiply(self._rowsum(x, self.ones_d), 1.0 / D)
        xc = ttnn.subtract(x, mean)
        ttnn.deallocate(mean)
        sq = ttnn.multiply(xc, xc)
        var = ttnn.multiply(self._rowsum(sq, self.ones_d), 1.0 / D)
        ttnn.deallocate(sq)
        rstd = ttnn.rsqrt(ttnn.add(var, 1e-6, output_tensor=var))
        ttnn.deallocate(var)
        y = ttnn.multiply(xc, rstd, output_tensor=xc)
        ttnn.deallocate(rstd)
        y = ttnn.multiply(y, g, output_tensor=y)
        return ttnn.add(y, b, output_tensor=y)

    def _heads(self, x, Np):
        """[1, 1, Np, H*128] -> [1, H, Np, 128]"""
        H = self.c.heads
        return ttnn.permute(ttnn.reshape(x, (1, Np, H, HP)), (0, 2, 1, 3))

    def _rope(self, x, cos, sin):
        H, Np = x.shape[1], x.shape[2]
        x2 = ttnn.slice(x, [0, 0, 0, HALF], [1, H, Np, HP])
        x1 = ttnn.slice(x, [0, 0, 0, 0], [1, H, Np, HALF])
        rot = ttnn.concat([ttnn.neg(x2), x1], dim=-1)
        ttnn.deallocate(x1)
        ttnn.deallocate(x2)
        a = ttnn.multiply(x, cos)
        rot = ttnn.multiply(rot, sin, output_tensor=rot)
        y = ttnn.add(a, rot, output_tensor=a)
        ttnn.deallocate(rot)
        return y

    def _lo(self, S, hi):
        """bf16 remainder S - hi (exact fp32 difference, then rounded); one fused op where the build allows"""
        if getattr(self, "_mixed_sub", True):
            try:
                return ttnn.subtract(S, hi, dtype=ttnn.bfloat16)
            except Exception:  # noqa: BLE001
                self._mixed_sub = False
        d = ttnn.subtract(S, ttnn.typecast(hi, ttnn.float32))
        lo = ttnn.typecast(d, ttnn.bfloat16)
        ttnn.deallocate(d)
        return lo

    def _attn(self, q, k, v, R):
        """q, k, v [1, H, R, 128] fp32 local rows; keys / values all-gathered to Np = nd * R rows.
        Padded keys carry MASK_VAL in lane MASK_LANE (q's is 1); v lane 127 == 1 carries the softmax denominator.
        split: S = [qh | qh | ql] @ [kh ; kl ; kh] (one matmul, fp32 accumulate), O = eh @ [vh | vl] + el @ vh."""
        H = self.c.heads
        kg, vg = self._gather(k), self._gather(v)
        Np = R * self.nd
        kt = ttnn.transpose(kg, -2, -1)  # [1, H, 128, Np]
        if kg is not k:
            ttnn.deallocate(kg)
        q = ttnn.multiply(q, self.c.head_dim ** -0.5)  # one fp32 rounding (HF scales the scores)
        if SPLIT:
            kh, kl = self._split(kt)
            ttnn.deallocate(kt)
            Kc = ttnn.concat([kh, kl, kh], dim=2)  # [1, H, 384, Np]
            ttnn.deallocate(kl)
            ttnn.deallocate(kh)
            vh, vl = self._split(vg)
            Vc = ttnn.concat([vh, vl], dim=-1)  # [1, H, Np, 256]
            ttnn.deallocate(vl)
            qh, ql = self._split(q)
            Qc = ttnn.concat([qh, qh, ql], dim=-1)  # [1, H, R, 384]
            for t_ in (qh, ql, q):
                ttnn.deallocate(t_)
        else:
            Kc, Vc, Qc, vh = kt, vg, q, None
        if vg is not v and SPLIT:
            ttnn.deallocate(vg)
        C = max(32, min(R, (ATT_BYTES // (H * Np * 4)) // 32 * 32))
        outs = []
        mm = lambda a_, b_: ttnn.matmul(a_, b_, compute_kernel_config=self.ck, dtype=ttnn.float32, **self.att_kw)  # noqa: E731
        for s in range(0, R, C):
            e = min(R, s + C)
            qc = Qc if (s == 0 and e == R) else ttnn.slice(Qc, [0, 0, s, 0], [1, H, e, Qc.shape[-1]])
            S = mm(qc, Kc)
            if qc is not Qc:
                ttnn.deallocate(qc)
            mx = ttnn.max(S, dim=-1, keepdim=True)  # any per-row constant works; exactness not needed
            S = ttnn.subtract(S, mx, output_tensor=S)
            ttnn.deallocate(mx)
            S = ttnn.exp(S, output_tensor=S)
            if SPLIT:
                eh = ttnn.typecast(S, ttnn.bfloat16)
                el = self._lo(S, eh)
                ttnn.deallocate(S)
                o1 = mm(eh, Vc)  # [.., C, 256]: eh @ vh | eh @ vl
                ttnn.deallocate(eh)
                o2 = mm(el, vh)
                ttnn.deallocate(el)
                a_ = ttnn.slice(o1, [0, 0, 0, 0], [1, H, e - s, HP])
                b_ = ttnn.slice(o1, [0, 0, 0, HP], [1, H, e - s, 2 * HP])
                ttnn.deallocate(o1)
                o = ttnn.add(a_, b_, output_tensor=a_)
                ttnn.deallocate(b_)
                o = ttnn.add(o, o2, output_tensor=o)
                ttnn.deallocate(o2)
            else:
                o = mm(S, Vc)
                ttnn.deallocate(S)
            den = ttnn.slice(o, [0, 0, 0, HP - 1], [1, H, e - s, HP])
            rd = ttnn.reciprocal(den)
            ttnn.deallocate(den)
            o = ttnn.multiply(o, rd, output_tensor=o)
            ttnn.deallocate(rd)
            outs.append(o)
        for t_ in (Kc, Vc, Qc) + ((vh,) if vh is not None else ()):
            ttnn.deallocate(t_)
        o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
        if len(outs) > 1:
            for t_ in outs:
                ttnn.deallocate(t_)
        # [1, H, R, 128] -> [1, 1, R, H*128]
        return ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, R, H * HP))

    def _block(self, x, L, cos, sin, cosk, Np):
        h = self._ln(x, L["norm1_g"], L["norm1_b"])
        q = self._rope(self._heads(self._mmw(h, L["wq"], L["bq"]), Np), cos, sin)
        k = self._rope(self._heads(self._mmw(h, L["wk"], L["bk"]), Np), cosk, sin)
        v = self._heads(self._mmw(h, L["wv"], L["bv"]), Np)
        ttnn.deallocate(h)
        o = self._attn(q, k, v, Np)
        for t_ in (k, v):
            ttnn.deallocate(t_)
        a = self._mmw(o, L["wo"], L["bo"])
        ttnn.deallocate(o)
        x = ttnn.add(x, a, output_tensor=x)
        ttnn.deallocate(a)
        h = self._ln(x, L["norm2_g"], L["norm2_b"])
        m = self._mmw(h, L["w1"], L["b1"])
        ttnn.deallocate(h)
        m = ttnn.gelu(m, variant=ttnn.GeluVariant.Tanh, output_tensor=m)
        y = self._mmw(m, L["w2"], L["b2"])
        ttnn.deallocate(m)
        x = ttnn.add(x, y, output_tensor=x)
        ttnn.deallocate(y)
        return x

    @torch.no_grad()
    def __call__(self, pixel_values, grid_thw):
        """pixel_values [N, 1536] (bf16 or fp32, HF patch order), grid_thw: one or more images -> [sum tokens, 2048]
        fp32 on the host, in placeholder order"""
        g = torch.as_tensor(grid_thw).reshape(-1, 3).long()
        outs, o = [], 0
        for t, h, w in g.tolist():
            n = t * h * w
            outs.append(self.encode_one(pixel_values[o:o + n], (t, h, w)))
            o += n
        return torch.cat(outs, 0)

    def encode_one(self, pixel_values, thw):
        c = self.c
        d = self.prep(pixel_values, thw)
        T, Np = d["T"], d["Np"]
        pix, pe, cos, sin, cosk = (self._t(d[k], mapper=self.shard) for k in ("pix", "pe", "cos", "sin", "cosk"))
        x = self._mmw(pix, self.w_patch, self.b_patch)
        ttnn.deallocate(pix)
        x = ttnn.add(x, pe, output_tensor=x)
        ttnn.deallocate(pe)
        R = Np // self.nd  # local rows
        for L in self.blocks:
            x = self._block(x, L, cos, sin, cosk, R)
        for t_ in (cos, sin, cosk):
            ttnn.deallocate(t_)
        h = self._ln(x, self.mg_g, self.mg_b)
        ttnn.deallocate(x)
        Tl = T // self.nd
        parts = [ttnn.slice(h, [0, 0, j * Tl, 0], [1, 1, (j + 1) * Tl, c.hidden]) for j in range(4)]
        ttnn.deallocate(h)
        hc = ttnn.concat(parts, dim=-1)  # [1, 1, T, 4608]
        for t_ in parts:
            ttnn.deallocate(t_)
        y = self._mmw(hc, self.m_w1, self.m_b1)
        ttnn.deallocate(hc)
        y = ttnn.gelu(y, output_tensor=y)
        out = self._mmw(y, self.m_w2, self.m_b2)
        ttnn.deallocate(y)
        devs = ttnn.get_device_tensors(out)
        r = torch.cat([ttnn.to_torch(t_).float().reshape(Tl, -1) for t_ in (devs if self.nd > 1 else devs[:1])], 0)
        r = r[: d["ntok"]]
        ttnn.deallocate(out)
        return r


# ----------------------------------------------------------------------------------------------------- serving glue
def serve_buckets(max_tokens, quantum=128):
    """T buckets the server warms (every image pads to one): quantum * {1, 2, 3, 4, 6, 8, 12, 16, ...} up to the cap"""
    out, m = [], 1
    while True:
        for f in (1, 1.5):
            t = int(quantum * m * f)
            if t >= quantum and t % quantum == 0 and (not out or t > out[-1]):
                out.append(t)
        if out[-1] >= max_tokens:
            break
        m *= 2
    return [t for t in out if t < max_tokens] + [-(-max_tokens // quantum) * quantum]


class Pending:
    """one image whose rows the device tower computes later, inside the generator's parked prefill window (the decode
    stack's L1 tensors are parked there, so the tower's circular buffers have the L1)"""

    def __init__(self, enc, pv, grid):
        self.enc, self.pv, self.grid = enc, pv, tuple(int(v) for v in grid)
        t, h, w = self.grid
        self.n = t * (h // 2) * (w // 2)
        self.value = None
        self.ms = None

    @property
    def shape(self):
        return (self.n, 2048)

    def get(self):
        if self.value is None:
            t0 = time.time()
            self.value = self.enc(torch.as_tensor(self.pv), torch.tensor([self.grid]))
            self.ms = (time.time() - t0) * 1e3
            self.pv = None
        return self.value


class LazyRows:
    """img_emb of one prefill row: parts (tensor or Pending, rows used); called once by the generator after parking"""

    def __init__(self, parts):
        self.parts = parts

    def __call__(self):
        out = [(p.get() if isinstance(p, Pending) else p)[:n] for p, n in self.parts]
        return torch.cat(out) if out else torch.zeros(0, 2048)
