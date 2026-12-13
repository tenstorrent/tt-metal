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
# attention speed knobs (tests/probe_att.py measures them; defaults = the gated path): math fidelity of the hi.hi
# product (FID_MAIN) and of the two correction products (FID_CORR; SEP=1 runs them as separate matmuls so they can use
# a lower fidelity: they are 2^-8 of the main term)
_FID = {"4": "HiFi4", "3": "HiFi3", "2": "HiFi2", "0": "LoFi"}
FID_MAIN = os.environ.get("QWEN4_VENC_FID_MAIN", "4")
FID_CORR = os.environ.get("QWEN4_VENC_FID_CORR", "4")
ATT_SEP = os.environ.get("QWEN4_VENC_ATT_SEP", "0") == "1"
# PACK=1: the 72 real lanes (+ mask / denominator lane) of each split block packed before the attention matmuls:
# QK inner 384 -> 224, PV widths 256 + 128 -> 160 + 96 (~40 % fewer attention FLOPs); packing / unpacking are exact 0/1
# selection matmuls on bf16 operands (tests/probe_att.py variant "packed")
ATT_PACK = os.environ.get("QWEN4_VENC_ATT_PACK", "0") == "1"
# GRID=1: pass the full compute grid as core_grid to the attention matmuls (probe_att 8 MP: 1.97 -> 0.73 s per layer,
# same numerics); MM_GRID=1: the same for the weight matmuls
ATT_GRID = os.environ.get("QWEN4_VENC_ATT_GRID", "1") == "1"  # default on: 8 MP tower 54.7 -> 21.4 s, same numerics (E1 g1)
MM_GRID = os.environ.get("QWEN4_VENC_MM_GRID", "0") == "1"
# SDPA=1: flash attention (ttnn chunked SDPA, paged; scores stay in L1) on the split operands Q3 = [qh | qh | ql],
# K3 = [kh | kl | kh] (exact split scores), V3 = [vh | vl | 0]; heads as batch, Q at absolute positions [Np, Np + R)
# over K = [K3 (Np) ; Rp mask-lane padded keys] so causal-by-position == all Np keys. Built with
# TTNN_NANBEIGE_PRECISION=1 set around the call only (fp32 online softmax state). Loses P and the output to bf16
# (probe_att 8 MP: 0.278 vs 0.733 s per layer, rel 4.6e-3 vs 1.0e-3). Default off until gated.
ATT_SDPA = os.environ.get("QWEN4_VENC_ATT_SDPA", "0") == "1"
SDPA_BLK = 32
# heads per SDPA call: the most (dividing 16) whose Q3 / K3 / V3 copies fit SDPA_MB (E1 8 MP: peak act ~1.04 GB +
# 0.085 GB per head in a call; 16 heads 9.1 s / 2.50 GB, 4: 13.3 s / 1.48 GB, current path 21.4 s / 1.78 GB). HG > 0 forces.
SDPA_HG = int(os.environ.get("QWEN4_VENC_SDPA_HG", "0"))
SDPA_MB = int(os.environ.get("QWEN4_VENC_SDPA_MB", "768"))
REAL_LANES = list(range(0, 36)) + list(range(HALF, HALF + 36))
# video packing: P temporal groups per chip in one encode_groups call (block-diagonal attention). Group id g of a row in
# binary on pad-lane pairs (GA[b], GB[b]): q = (bit, 1 - bit), k = ((1 - bit), bit) * MASK_VAL, so q.k adds MASK_VAL
# once per differing bit (another group's key is masked like a padded key). q / k biases are 1 on these lanes and the
# lanes take their value from cos / cos_k, which are 0 there for every image row (exact 0 contribution: image path
# unchanged). GPACK_TOK: per-chip token budget of a packed call (0: one group per chip, as before).
GROUP_BITS = 6
GA = [40 + b for b in range(GROUP_BITS)]
GB = [HALF + 40 + b for b in range(GROUP_BITS)]
GPACK_TOK = int(os.environ.get("QWEN4_VENC_GPACK_TOK", "512"))  # device sweep ms per 28-token group 256: 9.7, 512: 10.8, 1024: 15, 2048: 24, unpacked 16; served 60 min video encoder 512: 5.1 s in 6 calls, 256: 5.0-5.7 s in 11-12 calls


def pack_mats():
    """SQ [384, 224]: [qh | qh | ql] -> [qh real + mask lane | qh real | ql real | 0]; SV1 [256, 160]: [vh | vl] ->
    [vh real + den lane | vl real | 0]; SV2 [128, 96]: vh -> vh real + den lane; U1 [160, 128], U2 [96, 128]: back to the
    128-lane layout (vh and vl columns land on the same lanes and are summed)"""
    SQ = torch.zeros(384, 224)
    for j, l in enumerate(REAL_LANES + [MASK_LANE]):
        SQ[l, j] = 1
    for j, l in enumerate(REAL_LANES):
        SQ[HP + l, 73 + j] = 1
        SQ[2 * HP + l, 145 + j] = 1
    SV1, U1 = torch.zeros(256, 160), torch.zeros(160, 128)
    for j, l in enumerate(REAL_LANES + [HP - 1]):
        SV1[l, j] = 1
        U1[j, l] = 1
    for j, l in enumerate(REAL_LANES):
        SV1[HP + l, 73 + j] = 1
        U1[73 + j, l] = 1
    SV2, U2 = torch.zeros(128, 96), torch.zeros(96, 128)
    for j, l in enumerate(REAL_LANES + [HP - 1]):
        SV2[l, j] = 1
        U2[j, l] = 1
    return SQ, SV1, SV2, U1, U2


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
        self.gbuckets = None  # serving: the warmed T buckets of encode_groups (video temporal groups)
        self._grp = False  # inside encode_groups: every chip holds one whole group, attention stays local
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
        g_ = mesh.compute_with_storage_grid_size()
        self.cgrid = ttnn.CoreGrid(y=g_.y, x=g_.x)
        self.att_kw = {"core_grid": self.cgrid} if ATT_GRID else {}
        self.mm_kw = {"core_grid": self.cgrid} if MM_GRID else {}
        self.ck_att = self._ck(FID_MAIN)
        self._sdpa_c = {}  # (Np, Rp, hg) -> (page table, chunk start); 'pad' -> (K pad block, V pad block)
        self.ncalls = {}  # encode_one / encode_groups calls (the adapter logs them per prefill step)
        self.ck_corr = self._ck(FID_CORR)
        self.wshard = WSHARD and self.nd > 1
        # K shards must be whole tiles per chip: pad the MLP width to 32 * nd (zero rows / columns: exact)
        q_ = 32 * self.nd if self.wshard else 32
        self.inter_p = -(-c.inter // q_) * q_
        self.wsh = ttnn.ShardTensorToMesh(mesh, dim=2) if self.wshard else None
        t0 = time.time()
        self._load()
        self.load_s = time.time() - t0

    def _ck(self, f):
        return ttnn.init_device_compute_kernel_config(
            self.mesh.arch(), math_fidelity=getattr(ttnn.MathFidelity, _FID[f]), fp32_dest_acc_en=True,
            packer_l1_acc=True, math_approx_mode=False)  # fmt: skip

    # ------------------------------------------------------------------------------------------------- weights
    def _t(self, x, dtype=ttnn.float32, mapper=None):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                               mesh_mapper=mapper or self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip

    def _gather(self, x):
        """[1, H, R, 128] local rows -> [1, H, nd*R, 128] on every chip (global row order)"""
        if self.nd == 1 or self._grp:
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
                    b_[:, GA + GB] = 1.0  # video group lanes (value from cos / cos_k; 0 for images)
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
        if ATT_PACK:
            SQ, SV1, SV2, U1, U2 = pack_mats()
            r4 = lambda m: self._t(m.reshape(1, 1, *m.shape), ttnn.bfloat16)  # noqa: E731
            self.pk = dict(SQt=r4(SQ.t()), SQ=r4(SQ), SV1=r4(SV1), SV2=r4(SV2), U1=r4(U1), U2=r4(U2))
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
        ts += list(getattr(self, "pk", {}).values())
        for t_ in ts:
            ttnn.deallocate(t_)
        self.blocks = []

    # ------------------------------------------------------------------------------------------------- host prep
    def prep(self, pixel_values, grid_thw, nd=None, buckets=None):
        """one image (t, h, w) -> host tensors in device row order (4 groups of T rows) + bookkeeping.
        nd / buckets: the row layout's chip count and bucket list (default: the SP layout and self.buckets)"""
        c = self.c
        g = torch.as_tensor(grid_thw).reshape(-1, 3).long()
        assert g.shape[0] == 1, "one image per call"
        t, h, w = (int(v) for v in g[0])
        N = t * h * w
        ntok = N // 4
        nd = self.nd if nd is None else nd
        buckets = self.buckets if buckets is None else buckets
        if buckets:
            fit = [b for b in buckets if b >= ntok]
            if not fit:
                raise ValueError(f"image of {ntok} tokens > the largest warmed vision bucket {buckets[-1]}")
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
        COS[:, GA + GB] = 0.0  # group lanes off (encode_groups sets them when it packs groups)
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
            y = ttnn.matmul(x, w, compute_kernel_config=self.ck, dtype=ttnn.float32, **self.mm_kw)
        else:
            hi, lo = self._split(x)
            y = ttnn.matmul(hi, w, compute_kernel_config=self.ck, dtype=ttnn.float32, **self.mm_kw)
            y2 = ttnn.matmul(lo, w, compute_kernel_config=self.ck, dtype=ttnn.float32, **self.mm_kw)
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

    def _sdpa_consts(self, Np, Rp, hg):
        """page table (padded key blocks of every head -> one shared masked block), chunk start, K / V pad block"""
        key = (Np, Rp, hg)
        if key not in self._sdpa_c:
            nr, nb = Np // SDPA_BLK, (Np + Rp) // SDPA_BLK
            pt = torch.tensor([[h * nr + j for j in range(nr)] + [hg * nr] * (nb - nr) for h in range(hg)], dtype=torch.int32)
            rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, mesh_mapper=self.rep)
            self._sdpa_c[key] = (ttnn.from_torch(pt, dtype=ttnn.int32, **rm),
                                 ttnn.from_torch(torch.tensor([Np], dtype=torch.int32), dtype=ttnn.int32, **rm))  # fmt: skip
        if "pad" not in self._sdpa_c:
            kp = torch.zeros(1, 1, SDPA_BLK, 3 * HP)
            kp[..., MASK_LANE] = MASK_VAL  # q lane MASK_LANE carries the (scaled) 1: padded keys -> exp 0
            self._sdpa_c["pad"] = (self._t(kp, ttnn.bfloat16), self._t(torch.zeros(1, 1, SDPA_BLK, 3 * HP), ttnn.bfloat16))
        return self._sdpa_c[key] + self._sdpa_c["pad"]

    def _attn_sdpa(self, q, k, v, R):
        """SDPA attention, SDPA_HG heads per call (the Q3 / K3 / V3 copies are the transient peak)"""
        H = self.c.heads
        kg, vg = self._gather(k), self._gather(v)
        Np = R * (1 if self._grp else self.nd)
        if SDPA_HG > 0 and H % SDPA_HG == 0:
            hg = SDPA_HG
        else:
            per = (Np + R + 256) * 3 * HP * 2 * 3  # bytes per head: K3 + V3 (+ the concat source) bf16
            hg = max([d for d in range(1, H + 1) if H % d == 0 and d * per <= SDPA_MB << 20] or [1])
        qs = ttnn.multiply(q, self.c.head_dim ** -0.5)
        Rp = -(-(Np + R) // (8 * SDPA_BLK)) * 8 * SDPA_BLK - Np  # page-table rows must be 32 B (8 blocks)
        pt, cs, kpad, vpad = self._sdpa_consts(Np, Rp, hg)
        qc = 128 if R % 128 == 0 else 64 if R % 64 == 0 else 32
        kc = 128 if Np % 128 == 0 else qc
        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(self.cgrid.x, self.cgrid.y),
                                    q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=False)  # fmt: skip
        outs = []
        for h0 in range(0, H, hg):
            sl = lambda t, n: t if hg == H else ttnn.slice(t, [0, h0, 0, 0], [1, h0 + hg, n, HP])  # noqa: E731
            kx, vx, qx = sl(kg, Np), sl(vg, Np), sl(qs, R)
            kh, kl = self._split(kx)
            vh, vl = self._split(vx)
            qh, ql = self._split(qx)
            if hg != H:
                for t_ in (kx, vx, qx):
                    ttnn.deallocate(t_)
            z = ttnn.zeros_like(vh)
            Q3 = ttnn.concat([qh, qh, ql], dim=-1)
            K3a = ttnn.concat([kh, kl, kh], dim=-1)
            V3a = ttnn.concat([vh, vl, z], dim=-1)
            for t_ in (qh, ql, kh, kl, vh, vl, z):
                ttnn.deallocate(t_)
            nr = Np // SDPA_BLK  # real key blocks per head; the padded blocks share the one pad block
            K3 = ttnn.concat([ttnn.reshape(K3a, (hg * nr, 1, SDPA_BLK, 3 * HP)), kpad], dim=0)
            V3 = ttnn.concat([ttnn.reshape(V3a, (hg * nr, 1, SDPA_BLK, 3 * HP)), vpad], dim=0)
            ttnn.deallocate(K3a)
            ttnn.deallocate(V3a)
            old = os.environ.get("TTNN_NANBEIGE_PRECISION")
            os.environ["TTNN_NANBEIGE_PRECISION"] = "1"
            try:
                o3 = ttnn.transformer.chunked_scaled_dot_product_attention(
                    ttnn.reshape(Q3, (hg, 1, R, 3 * HP)), K3, V3, pt, chunk_start_idx_tensor=cs, scale=1.0,
                    program_config=pc, compute_kernel_config=self.ck_att)  # fmt: skip
            finally:
                if old is None:
                    os.environ.pop("TTNN_NANBEIGE_PRECISION", None)
                else:
                    os.environ["TTNN_NANBEIGE_PRECISION"] = old
            for t_ in (Q3, K3, V3):
                ttnn.deallocate(t_)
            o3 = ttnn.reshape(o3, (1, hg, R, 3 * HP))
            a_ = ttnn.typecast(ttnn.slice(o3, [0, 0, 0, 0], [1, hg, R, HP]), ttnn.float32)
            b_ = ttnn.typecast(ttnn.slice(o3, [0, 0, 0, HP], [1, hg, R, 2 * HP]), ttnn.float32)
            ttnn.deallocate(o3)
            outs.append(ttnn.add(a_, b_, output_tensor=a_))
            ttnn.deallocate(b_)
        for t_ in (kg, vg):
            if t_ is not k and t_ is not v:
                ttnn.deallocate(t_)
        ttnn.deallocate(qs)
        o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=1)
        if len(outs) > 1:
            for t_ in outs:
                ttnn.deallocate(t_)
        return ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, R, H * HP))

    def _attn(self, q, k, v, R):
        if ATT_SDPA and SPLIT and not ATT_PACK and R % SDPA_BLK == 0:
            return self._attn_sdpa(q, k, v, R)
        """q, k, v [1, H, R, 128] fp32 local rows; keys / values all-gathered to Np = nd * R rows.
        Padded keys carry MASK_VAL in lane MASK_LANE (q's is 1); v lane 127 == 1 carries the softmax denominator.
        split: S = [qh | qh | ql] @ [kh ; kl ; kh] (one matmul, fp32 accumulate), O = eh @ [vh | vl] + el @ vh."""
        H = self.c.heads
        kg, vg = self._gather(k), self._gather(v)
        Np = R * (1 if self._grp else self.nd)
        kt = ttnn.transpose(kg, -2, -1)  # [1, H, 128, Np]
        if kg is not k:
            ttnn.deallocate(kg)
        q = ttnn.multiply(q, self.c.head_dim ** -0.5)  # one fp32 rounding (HF scales the scores)
        sep = SPLIT and ATT_SEP
        pack = SPLIT and ATT_PACK and not sep
        if pack:
            pk = self.pk
            kh, kl = self._split(kt)
            ttnn.deallocate(kt)
            K3 = ttnn.concat([kh, kl, kh], dim=2)
            for t_ in (kh, kl):
                ttnn.deallocate(t_)
            vh0, vl = self._split(vg)
            V2 = ttnn.concat([vh0, vl], dim=-1)
            ttnn.deallocate(vl)
            qh, ql = self._split(q)
            Q3 = ttnn.concat([qh, qh, ql], dim=-1)
            for t_ in (qh, ql, q):
                ttnn.deallocate(t_)
            sel = lambda a_, b_: ttnn.matmul(a_, b_, compute_kernel_config=self.ck_att, dtype=ttnn.bfloat16)  # noqa: E731
            Kc, Qc, Vc, vh = sel(pk["SQt"], K3), sel(Q3, pk["SQ"]), sel(V2, pk["SV1"]), sel(vh0, pk["SV2"])
            for t_ in (K3, Q3, V2, vh0):
                ttnn.deallocate(t_)
        elif sep:
            kh, kl = self._split(kt)
            ttnn.deallocate(kt)
            Kc = ttnn.concat([kl, kh], dim=2)  # corrections: [qh | ql] @ [kl ; kh]; main: qh @ kh
            ttnn.deallocate(kl)
            vh, vl = self._split(vg)
            Vc = vl
            qh, ql = self._split(q)
            Qc = ttnn.concat([qh, ql], dim=-1)
            ttnn.deallocate(ql)
            ttnn.deallocate(q)
        elif SPLIT:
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
        mm = lambda a_, b_, ck=self.ck_att: ttnn.matmul(a_, b_, compute_kernel_config=ck, dtype=ttnn.float32,  # noqa: E731
                                                       **self.att_kw)
        for s in range(0, R, C):
            e = min(R, s + C)
            qc = Qc if (s == 0 and e == R) else ttnn.slice(Qc, [0, 0, s, 0], [1, H, e, Qc.shape[-1]])
            if sep:
                qa = qh if (s == 0 and e == R) else ttnn.slice(qh, [0, 0, s, 0], [1, H, e, HP])
                S = mm(qa, kh)
                S2 = mm(qc, Kc, self.ck_corr)
                S = ttnn.add(S, S2, output_tensor=S)
                ttnn.deallocate(S2)
                if qa is not qh:
                    ttnn.deallocate(qa)
            else:
                S = mm(qc, Kc)
            if qc is not Qc:
                ttnn.deallocate(qc)
            mx = ttnn.max(S, dim=-1, keepdim=True)  # any per-row constant works; exactness not needed
            S = ttnn.subtract(S, mx, output_tensor=S)
            ttnn.deallocate(mx)
            S = ttnn.exp(S, output_tensor=S)
            if pack:
                eh = ttnn.typecast(S, ttnn.bfloat16)
                el = self._lo(S, eh)
                ttnn.deallocate(S)
                O1 = mm(eh, Vc)  # [.., C, 160]
                ttnn.deallocate(eh)
                O2 = mm(el, vh)  # [.., C, 96]
                ttnn.deallocate(el)
                o = None
                for O, U in ((O1, pk["U1"]), (O2, pk["U2"])):  # unpack: split fp32 rows x exact 0/1
                    oh, ol = self._split(O)
                    ttnn.deallocate(O)
                    for part in (oh, ol):
                        t_ = mm(part, U)
                        ttnn.deallocate(part)
                        if o is None:
                            o = t_
                        else:
                            o = ttnn.add(o, t_, output_tensor=o)
                            ttnn.deallocate(t_)
            elif sep:
                eh = ttnn.typecast(S, ttnn.bfloat16)
                el = self._lo(S, eh)
                ttnn.deallocate(S)
                o = mm(eh, vh)
                o2 = mm(eh, Vc, self.ck_corr)  # eh @ vl
                ttnn.deallocate(eh)
                o3 = mm(el, vh, self.ck_corr)
                ttnn.deallocate(el)
                o = ttnn.add(o, o2, output_tensor=o)
                o = ttnn.add(o, o3, output_tensor=o)
                ttnn.deallocate(o2)
                ttnn.deallocate(o3)
            elif SPLIT:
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
        for t_ in (Kc, Vc, Qc) + ((vh,) if vh is not None else ()) + ((kh, qh) if sep else ()):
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
        self.ncalls["one"] = self.ncalls.get("one", 0) + 1
        d = self.prep(pixel_values, thw)
        T, Np = d["T"], d["Np"]
        devs = self._forward(d, T, Np // self.nd, T // self.nd)
        return torch.cat(devs if self.nd > 1 else devs[:1], 0)[: d["ntok"]]

    def gpack(self, hw):
        """groups per chip of one packed call for groups of grid (h, w): the largest P with P * Tg a warmed group bucket
        and P * Tg <= GPACK_TOK (Tg = the group's own bucket); 1 without group buckets or when packing is off"""
        gb = getattr(self, "gbuckets", None)
        h, w = (int(v) for v in hw)
        n = (h // 2) * (w // 2)
        if not gb or GPACK_TOK <= 0 or ATT_PACK or n > gb[-1]:
            return 1
        Tg = next(b for b in gb if b >= n)
        P = 1
        for p in range(2, min(2**GROUP_BITS, GPACK_TOK // Tg) + 1):
            if p * Tg in gb:
                P = p
        return P

    def encode_groups(self, pvs, hw):
        """video: up to nd * P temporal groups of one (h, w); each chip runs P of them (no K / V gather; block-diagonal
        attention per group via the group lanes, see GA / GB), which is exactly the per-group attention of the tower;
        pvs: list of [h*w, 1536] pixel rows. Returns a list of [h/2 * w/2, 2048] fp32 rows. Shapes per bucket differ
        from encode_one's: warm_groups first."""
        G = len(pvs)
        h, w = (int(v) for v in hw)
        P = self.gpack(hw)
        self.ncalls["groups"] = self.ncalls.get("groups", 0) + 1
        assert 1 <= G <= self.nd * P, (G, self.nd, P)
        P = -(-G // self.nd)  # a short batch uses fewer slots per chip (P * Tg must still be a bucket: checked below)
        while P > 1 and getattr(self, "gbuckets", None) and P * self._gtok(hw) not in self.gbuckets:
            P += 1
        gb = getattr(self, "gbuckets", None)
        ds = [self.prep(pv, (1, h, w), nd=1, buckets=([b for b in gb if b >= (h // 2) * (w // 2)][:1] if gb else None))
              for pv in pvs]  # fmt: skip
        ds += [ds[-1]] * (self.nd * P - G)  # idle slots repeat the last group (rows dropped)
        Tg = ds[0]["T"]
        keys = ("pix", "pe", "cos", "sin", "cosk")
        chips = []
        for c_ in range(self.nd):
            grp = ds[c_ * P:(c_ + 1) * P]
            d = {}
            for k_ in keys:
                parts = []
                for p_, dg in enumerate(grp):
                    x = dg[k_].reshape(4, Tg, -1).clone() if P > 1 else dg[k_].reshape(4, Tg, -1)
                    if P > 1 and k_ in ("cos", "cosk"):
                        for b in range(GROUP_BITS):
                            bit = float((p_ >> b) & 1)
                            if k_ == "cos":
                                x[:, :, GA[b]], x[:, :, GB[b]] = bit, 1.0 - bit
                            else:
                                x[:, :, GA[b]], x[:, :, GB[b]] = (1.0 - bit) * MASK_VAL, bit * MASK_VAL
                    parts.append(x)
                d[k_] = torch.cat(parts, dim=1).reshape(1, 1, 4 * P * Tg, -1)
            chips.append(d)
        T = P * Tg
        cat = {k_: torch.cat([d_[k_] for d_ in chips], dim=2) for k_ in keys}
        self._grp = True
        try:
            devs = self._forward(cat, T, 4 * T, T)
        finally:
            self._grp = False
        n = ds[0]["ntok"]
        return [devs[i // P][(i % P) * Tg:(i % P) * Tg + n] for i in range(G)]

    def _gtok(self, hw):
        gb = self.gbuckets
        n = (int(hw[0]) // 2) * (int(hw[1]) // 2)
        return next(b for b in gb if b >= n)

    def warm_groups(self, buckets):
        out = {}
        self.gbuckets = sorted(buckets)
        for T in self.gbuckets:
            t0 = time.time()
            self.encode_groups([torch.zeros(4 * T, 3 * 2 * 16 * 16)] * self.nd, (2, 2 * T))
            ttnn.synchronize_device(self.mesh)
            out[T] = time.time() - t0
        return out

    def _forward(self, d, T, R, Tl):
        """host tensors (device row order, rows sharded over the mesh) -> per-device [Tl, 2048] fp32 torch rows.
        R = local rows per chip (4 * Tl), Tl = merged tokens per chip"""
        c = self.c
        pix, pe, cos, sin, cosk = (self._t(d[k], mapper=self.shard) for k in ("pix", "pe", "cos", "sin", "cosk"))
        x = self._mmw(pix, self.w_patch, self.b_patch)
        ttnn.deallocate(pix)
        x = ttnn.add(x, pe, output_tensor=x)
        ttnn.deallocate(pe)
        for L in self.blocks:
            x = self._block(x, L, cos, sin, cosk, R)
        for t_ in (cos, sin, cosk):
            ttnn.deallocate(t_)
        h = self._ln(x, self.mg_g, self.mg_b)
        ttnn.deallocate(x)
        parts = [ttnn.slice(h, [0, 0, j * Tl, 0], [1, 1, (j + 1) * Tl, c.hidden]) for j in range(4)]
        ttnn.deallocate(h)
        hc = ttnn.concat(parts, dim=-1)  # [1, 1, Tl, 4608]
        for t_ in parts:
            ttnn.deallocate(t_)
        y = self._mmw(hc, self.m_w1, self.m_b1)
        ttnn.deallocate(hc)
        y = ttnn.gelu(y, output_tensor=y)
        out = self._mmw(y, self.m_w2, self.m_b2)
        ttnn.deallocate(y)
        r = [ttnn.to_torch(t_).float().reshape(Tl, -1) for t_ in ttnn.get_device_tensors(out)]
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


class GroupBatch:
    """up to nd temporal groups of one video (same (h, w)), encoded together by encode_groups on first use"""

    def __init__(self, enc, pvs, hw):
        self.enc, self.pvs, self.hw = enc, list(pvs), tuple(int(v) for v in hw)
        self.rows = None
        self.ms = None

    def get(self, i):
        if self.rows is None:
            t0 = time.time()
            self.rows = self.enc.encode_groups([torch.as_tensor(p) for p in self.pvs], self.hw)
            self.ms = (time.time() - t0) * 1e3
            self.pvs = None
        return self.rows[i]


class PendingGroup:
    """one temporal group's rows, from its GroupBatch (same interface as Pending)"""

    def __init__(self, batch, i):
        self.batch, self.i = batch, i
        h, w = batch.hw
        self.n = (h // 2) * (w // 2)

    @property
    def shape(self):
        return (self.n, 2048)

    @property
    def ms(self):
        return self.batch.ms

    def get(self):
        return self.batch.get(self.i)


class LazyRows:
    """img_emb of one prefill row: parts (tensor or Pending, rows used); called once by the generator after parking"""

    def __init__(self, parts):
        self.parts = parts

    def __call__(self):
        out = [(p.get() if isinstance(p, (Pending, PendingGroup)) else p)[:n] for p, n in self.parts]
        return torch.cat(out) if out else torch.zeros(0, 2048)
