# SPDX-License-Identifier: Apache-2.0
"""Device test of the fused QSA decode layer, attention half (HC mix -> q/gate/k/v/indexer proj -> QSA core (indexer
scan, distributed top-512, sparse flash-decode) -> out-proj -> 2-chip all-reduce -> HC combine), one program per chip,
against torch fp32 with real layer weights.

The KV / indexer caches hold a synthetic context: random activations pushed through the layer's real k / v / indexer
weights, k_norm / k_layernorm and RoPE (same statistics of keys as the model produces from random input), stored in
the decode formats (bf16 paged caches; DESIGN.md). Users share the context pages below their tail page; each user's
tail page is a private copy (it is written by the decode step).
Env: B (users), LI (layer, default 3 = first QSA layer), CTX (context length incl. the new token), NREP (timed reruns).
"""
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from ttnn._ttnn.program_spec import KernelBuildOptLevel as OptLevel

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from qwen4_ref import apply_rope, rmsnorm_1p, rope_cos_sin  # noqa: E402
from tt.fused.common import LayoutAlloc, const_tiles, core, crs, f32_bits, ts_read, ts_tensor  # noqa: E402
from tt.fused.pack import balanced_banks, pack_blobs, tiles_of  # noqa: E402
from tt.weights import WeightLoader, load_hc  # noqa: E402

from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (  # noqa: E402
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/qsa_layer.cpp"
EPS = 1e-6
HC = list(range(64))
LEAD = list(range(0, 64, 8))
HUB = 109
NPROJ = 56
PROJ = list(range(NPROJ))
ATT0, NATT = 66, 43
ATT = list(range(ATT0, ATT0 + NATT))
HCR = list(range(66))  # rectangle (0,0)-(10,5)
XFR = list(range(66))  # rectangle (0,0)-(10,5)
ATR = list(range(66, 110))  # rectangle (0,6)-(10,9), includes the hub
BLOCK = 64
TOPK = 512


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def dev(t, md, fmt=ttnn.bfloat16, shard=False, layout=ttnn.TILE_LAYOUT):
    mapper = ttnn.ShardTensorToMesh(md, dim=0) if shard else ttnn.ReplicateTensorToMesh(md)
    x = ttnn.from_torch(t, dtype=fmt, layout=layout, mesh_mapper=mapper)
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def back(t, md):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0))


def bf(x):
    return x.bfloat16().float()


class QW:
    """fp32 QSA weights of one layer (full, both chips)."""

    def __init__(self, L, li):
        pf = f"layers.{li}.self_attn."
        r = lambda n: L.raw(pf + n).float()  # noqa: E731
        self.wq = r("q_proj.weight")  # [16*512, 2048]
        self.wk = r("k_proj.weight")  # [512, 2048]
        self.wv = r("v_proj.weight")
        self.wi = r("indexer.index_qk_proj.weight")  # [640, 2048]
        self.wo = r("o_proj.weight")  # [2048, 4096]
        self.qn, self.kn = r("q_norm.weight"), r("k_norm.weight")
        self.iqn, self.ikn = r("indexer.q_layernorm.weight"), r("indexer.k_layernorm.weight")


DBG = int(os.environ.get("DBG", "0"))
TIE_REL = 5e-3  # bf16 comp keys and iq: per-score relative error ~1e-3
# attention-core dump layout (kernel att_dump): (name, tiles, fp32?)
DUMP = [
    ("gq", 28, 1),
    ("q", 8, 1),
    ("iq", 4, 1),
    ("k", 24, 0),
    ("v", 24, 0),
    ("b", 3, 0),
    ("cs", 8, 1),
    ("ctl", 2, 0),
    ("m", 2, 1),
    ("l", 2, 1),
    ("o", 16, 1),
    ("mloc", 1, 1),
    ("M", 1, 1),
    ("ob", 9, 0),
    ("out", 8, 0),
    ("anw", 24, 0),
    ("sc", 4, 1),
    ("c", 32, 0),
    ("kn", 8, 0),
]
DUMP_N = sum(n for _, n, _ in DUMP)
assert DUMP_N == 208


def untile(raw, fp32):
    """one dumped tile slot (1024 fp32 words) -> [32, 32] float."""
    if fp32:
        v = raw.view(4, 16, 16)
    else:
        v = raw.view(torch.int32)[:512]
        lo = (v & 0xFFFF).to(torch.int32) << 16
        hi = v & ~0xFFFF
        v = torch.stack([lo, hi], -1).flatten().view(torch.float32).view(4, 16, 16)
    out = torch.zeros(32, 32)
    for f in range(4):
        out[(f // 2) * 16 : (f // 2) * 16 + 16, (f % 2) * 16 : (f % 2) * 16 + 16] = v[f]
    return out


def dump_core(d):
    """d: [DUMP_N, 1024] -> {name: [n, 32, 32]}"""
    r, i = {}, 0
    for name, n, f in DUMP:
        r[name] = torch.stack([untile(d[i + k], f) for k in range(n)])
        i += n
    return r


def rows_of(tiles, nrow):
    """[n, 32, 32] tiles -> [nrow, n*32] (row r of each tile, tiles side by side)"""
    return torch.cat([tiles[k, :nrow] for k in range(tiles.shape[0])], 1)


def debug_dump(D, gold, B, G, pos, extra=None):
    for c in range(2):
        for u in range(min(B, 2)):
            gi = gold["inter"][u]
            lead = u * G + G - 1
            dl = dump_core(D[c, lead])
            p = int(pos[u])
            tail = u * G + (p // 64) % G
            print(f"--- chip {c} user {u}: leader core {lead}, tail core {tail}")
            print(f"  q raw   pcc {pcc(rows_of(dl['gq'][0:8], 8), gi['q_raw'][c]):.6f}")
            print(f"  iq raw  pcc {pcc(rows_of(dl['gq'][8:12], 4), gi['iq_raw']):.6f}")
            print(
                f"  q normed/roped pcc {pcc(rows_of(dl['q'], 8), gi['qn'][c]):.6f}  "
                f"dev {rows_of(dl['q'], 8)[0, :4].tolist()} ref {gi['qn'][c][0, :4].tolist()}"
            )
            print(f"  iq normed/roped pcc {pcc(rows_of(dl['iq'], 4), gi['iqn']):.6f}")
            ng = 12 + (8 if lead == tail else 0)
            print(f"  gate pcc {pcc(rows_of(dl['gq'][ng:ng + 8], 8), gi['gate'][c]):.6f}")
            print(f"  out pcc {pcc(rows_of(dl['out'], 8).reshape(-1), gold['o'][c][u]):.6f}")
            print(
                f"  cs diag cos {[dl['cs'][0][e, e].item() for e in range(3)]} sin {[dl['cs'][1][e, e].item() for e in range(3)]}"
            )
            dt = dump_core(D[c, tail])
            kn, vn = gold["kv"][u][c]
            print(f"  tail: k new pcc {pcc(rows_of(dt['kn'], 1), kn):.6f}  ctl0 {dt['ctl'][0][0, :8].tolist()}")
            ms = torch.stack([dump_core(D[c, u * G + j])["mloc"][0][:8, 0] for j in range(G)])
            Ms = dl["M"][0][:8, 0]
            print(f"  m per core (head0) {ms[:6, 0].tolist()} ... M {Ms[:4].tolist()}")
            lsum = torch.stack([dump_core(D[c, u * G + j])["ob"][8][:8, 0] for j in range(G)]).sum(0)
            print(f"  sum of rescaled l (head 0..3) {lsum[:4].tolist()}")
            if extra is None:
                continue
            # per-core expected partials from the device selection and device M
            Kf, Vf, dsel = extra["K"][u][c], extra["V"][u][c], extra["sel"].get((c, u))
            nb = (p + 1) // 4
            allowed = torch.ones(p + 1, dtype=torch.bool)
            if dsel is not None:
                allowed[: 4 * nb] = False
                for b in dsel:
                    allowed[4 * b : 4 * b + 4] = True
            S = gi["qn"][c] @ Kf.T  # [8, p+1]
            Mh = Ms
            bad = []
            for j in range(G):
                dj = dump_core(D[c, u * G + j])
                own = torch.tensor([((tk // 64) % G) == j for tk in range(p + 1)]) & allowed
                e = torch.exp(S[:, own] - Mh[:, None])
                l_ref = e.sum(1)
                o_ref = e @ Vf[own]  # [8, 256]
                l_dev = dj["ob"][8][:8, 0]
                o_dev = rows_of(dj["ob"][:8], 8)
                err_l = ((l_dev - l_ref).abs() / (l_ref.abs() + 1e-3)).max().item()
                err_o = (o_dev - o_ref).abs().max().item() / (o_ref.abs().max().item() + 1e-6)
                nt_own = int(own.sum())
                if err_l > 0.02 or err_o > 0.02:
                    bad.append(
                        (
                            j,
                            nt_own,
                            round(err_l, 3),
                            round(err_o, 3),
                            round(l_ref[1].item(), 2),
                            round(l_dev[1].item(), 2),
                            dj["ctl"][1][0, :2].tolist(),
                        )
                    )
            print(
                f"  cores with wrong partials ({len(bad)}/{G}): (j, tokens, rel err l, rel err o, l_ref h1, l_dev h1, ctl1)"
            )
            for x in bad[:12]:
                print("    ", x)


def make_context(W, Lc, seed=1):
    """Synthetic context of Lc tokens: per chip K (normed+roped) / V, raw indexer keys, compressed keys (bf16)."""
    g = torch.Generator().manual_seed(seed)
    K = torch.zeros(2, Lc, 256, dtype=torch.bfloat16)
    V = torch.zeros(2, Lc, 256, dtype=torch.bfloat16)
    R = torch.zeros(Lc, 128, dtype=torch.bfloat16)
    for t0 in range(0, Lc, 8192):
        t1 = min(Lc, t0 + 8192)
        x = torch.randn(t1 - t0, 2048, generator=g)
        cos, sin = rope_cos_sin(torch.arange(t0, t1), 64, 1e7)
        for c in range(2):
            k = rmsnorm_1p(x @ W.wk[256 * c : 256 * c + 256].T, W.kn, EPS)
            K[c, t0:t1] = apply_rope(k[:, None], cos, sin)[:, 0].bfloat16()
            V[c, t0:t1] = (x @ W.wv[256 * c : 256 * c + 256].T).bfloat16()
        R[t0:t1] = (x @ W.wi[512:640].T).bfloat16()
    ng = Lc // 4
    m = R[: ng * 4].float().view(ng, 4, 128).mean(1)
    m = rmsnorm_1p(m, W.ikn, EPS)
    cos, sin = rope_cos_sin(torch.arange(ng) * 4, 64, 1e7)
    C = apply_rope(m[:, None], cos, sin)[:, 0].bfloat16()
    return K, V, R, C


def hc_mix(L, li, h):
    pa = f"layers.{li}.attn_hyper_connection."
    nw = L.raw(pa + "hc_norm.weight").float()
    wd = L.raw(pa + "input_mix_weight_down.weight").float()
    winj = L.raw(pa + "block_inject_weight.weight").float()
    wu = L.raw(pa + "input_mix_weight_up.weight").float()
    T = h.shape[0]
    xs = h.view(T, 4, 2048)
    xn = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + EPS)).reshape(T, 8192) * (1 + nw)
    gg = torch.sigmoid(F.silu(xn @ wd.T / 4) @ wu.T).view(T, 4, 2048)
    xa = (gg * xn.view(T, 4, 2048)).mean(1)
    inj = 2 * torch.sigmoid(xn @ winj.T / 4)
    return xa, inj


def golden(L, li, W, h, B, pos, ctx):
    """fp32 reference (Qwen4Ref.qsa math, one decode token per user, cache contents as stored)."""
    K, V, R, C = ctx
    xa, inj = hc_mix(L, li, h)
    y = torch.zeros(32, 2048)
    o_ch = [torch.zeros(32, 2048), torch.zeros(32, 2048)]
    sel, scores, kn_new, comp_new, inter = {}, {}, {}, {}, {}
    for u in range(B):
        p = int(pos[u])
        x = xa[u : u + 1]
        cos, sin = rope_cos_sin(torch.tensor([p]), 64, 1e7)
        iqk = x @ W.wi.T
        iq = apply_rope(rmsnorm_1p(iqk[:, :512].view(1, 4, 128), W.iqn, EPS), cos, sin)[0]  # [4,128]
        rk = iqk[0, 512:]
        nb = (p + 1) // 4
        Cu = C[: p // 4].float()
        if (p + 1) % 4 == 0:  # group completes: 3 cached raw keys (bf16) + the new one
            grp = torch.cat([R[p - 3 : p].float(), rk[None]], 0).mean(0, keepdim=True)
            cc, ss = rope_cos_sin(torch.tensor([4 * (nb - 1)]), 64, 1e7)
            cn = apply_rope(rmsnorm_1p(grp, W.ikn, EPS)[:, None], cc, ss)[:, 0]
            comp_new[u] = cn[0]
            Cu = torch.cat([Cu, cn], 0)
        allowed = torch.ones(p + 1, dtype=torch.bool)
        if nb > TOPK:
            sc = torch.relu(iq @ Cu[:nb].T).sum(0) / math.sqrt(128)
            top = sc.topk(TOPK).indices
            scores[u] = sc
            sel[u] = top.sort().values
            bm = torch.zeros(nb, dtype=torch.bool)
            bm[top] = True
            tm = torch.zeros(p + 1, dtype=torch.bool)
            tm[: nb * 4] = bm.repeat_interleave(4)
            tm[nb * 4 :] = True
            allowed = tm
        for c in range(2):
            qg = (x @ W.wq[4096 * c : 4096 * c + 4096].T).view(8, 512)
            q = apply_rope(rmsnorm_1p(qg[None, :, :256], W.qn, EPS), cos, sin)[0]
            gate = qg[:, 256:]
            k = apply_rope(rmsnorm_1p((x @ W.wk[256 * c : 256 * c + 256].T)[:, None], W.kn, EPS), cos, sin)[0]
            v = x @ W.wv[256 * c : 256 * c + 256].T
            if c == 0:
                kn_new[u] = [None, None]
                inter[u] = dict(iq_raw=iqk[0, :512].view(4, 128), iqn=iq / math.sqrt(128), q_raw=[], qn=[], gate=[])
            inter[u]["q_raw"].append(qg[:, :256])
            inter[u]["qn"].append(q / 16.0)
            inter[u]["gate"].append(gate)
            kn_new[u][c] = (k[0], v[0])
            Kc = torch.cat([K[c, :p].float(), k], 0)
            Vc = torch.cat([V[c, :p].float(), v], 0)
            s = (q @ Kc.T) / 16.0
            s = s.masked_fill(~allowed[None], float("-inf"))
            o = torch.softmax(s, -1) @ Vc  # [8, 256]
            o = (o * torch.sigmoid(gate)).reshape(2048)
            o_ch[c][u] = o
            y[u] += o @ W.wo[:, 2048 * c : 2048 * c + 2048].T
    hn = (h.view(32, 4, 2048) + y[:, None, :] * inj[:, :, None]).reshape(32, 8192)
    return dict(xa=xa, inj=inj, o=o_ch, y=y, hn=hn, sel=sel, scores=scores, kv=kn_new, comp=comp_new, inter=inter)


def packed_weights(L, li, W, md):
    pa = f"layers.{li}.attn_hyper_connection."
    wdT = torch.zeros(8192, 288)
    wdT[:, :256] = L.raw(pa + "input_mix_weight_down.weight").float().T
    wdT[:, 256:260] = L.raw(pa + "block_inject_weight.weight").float().T
    td = tiles_of(wdT)
    tu = tiles_of(L.raw(pa + "input_mix_weight_up.weight").float().T.contiguous())
    hb = []
    for j in HC:
        a = [td[s * 64 + j, n] for s in range(4) for n in range(9)]
        b = [tu[k, s * 64 + j] for s in range(4) for k in range(8)]
        hb.append(torch.stack(a + b))
    hw, p_hw = pack_blobs(hb, balanced_banks([x.shape[0] for x in hb]))
    wps, wos = [], []
    for ch in range(2):
        wch = torch.cat(
            [
                W.wq[4096 * ch : 4096 * ch + 4096],
                W.wk[256 * ch : 256 * ch + 256],
                W.wv[256 * ch : 256 * ch + 256],
                W.wi,
            ],
            0,
        )  # [5248, 2048]
        tp = tiles_of(wch.T.contiguous())  # [64, 164]
        pb = [torch.cat([tp[:, n] for n in range(p, 164, NPROJ)]) for p in PROJ]
        if ch == 0:
            bk_p = balanced_banks([x.shape[0] for x in pb])
        wp, p_wp = pack_blobs(pb, bk_p)
        to = tiles_of(W.wo[:, 2048 * ch : 2048 * ch + 2048].T.contiguous())  # [64, 64]
        ob = [to[:, j] for j in HC]
        if ch == 0:
            bk_o = balanced_banks([x.shape[0] for x in ob])
        wo, p_wo = pack_blobs(ob, bk_o)
        wps.append(wp)
        wos.append(wo)
    t = dict(
        hw=dev(hw, md, ttnn.bfloat8_b),
        wp=dev(torch.cat(wps), md, ttnn.bfloat8_b, shard=True),
        wo=dev(torch.cat(wos), md, ttnn.bfloat8_b, shard=True),
    )
    return t, dict(hw=p_hw, wp=p_wp, wo=p_wo)


def qsa_consts():
    t = torch.zeros(5, 32, 32)
    t[0, :, 0] = 1  # E0
    for i in range(8):
        for k in range(4):
            t[1, i, 8 * k + i] = 1  # fold
    t[2] = 1  # ones
    t[3, 0, :4] = 1  # SUM4
    t[4, 0, :4] = 0.25  # MEAN4
    return torch.cat(list(t), 1)  # [32, 160]


def build(md, t, B, G, p0, ptw, keys_tiles, par=0):
    la = LayoutAlloc()
    hcp = HC + [HUB]
    leaders = [ATT0 + u * G + G - 1 for u in range(B)]
    NT = (G + 3) // 4
    # DM scratch of attention cores (bytes, 64-aligned sub-buffers)
    doff, o = {}, 0
    for name, n in [
        ("pos", 256),
        ("rope", 512),
        ("res", 64),
        ("flag", 64),
        ("vk", 1536),
        ("rawrow", 1024),
        ("hist", 8192),
        ("keys", keys_tiles * 4096),
        ("pt", ptw),
        ("rmw", 8 * 2048),
    ]:
        doff[name] = o
        o += (n + 63) // 64 * 64
    dm_tiles = (o + 2047) // 2048
    xoff, o = {}, NT * 9 * 2048
    for name, n in [("mb", G * 1088), ("mg", G * 512)]:
        xoff[name] = o
        o += (n + 63) // 64 * 64
    xo_tiles = (o + 2047) // 2048
    for name, fmt, n, cores in [
        ("xf", "bf16", 64, XFR + [HUB]),
        ("of", "bf16", 64, HCR + [HUB]),
        ("r", "bf16", 4, HCR + [HUB]),
        ("h", "bf16", 8, HCR + [HUB]),
        ("inj", "bf16", 4, HCR + [HUB]),
        ("hcst", "bf16", 12, hcp),
        ("x", "fp32", 4, HC),
        ("xe", "fp32", 4, HC),
        ("nw", "bf16", 4, HC),
        ("wd", "bfp8", 36, HC),
        ("wu", "bfp8", 32, HC),
        ("sq", "fp32", 4, HC),
        ("ss", "fp32", 1, HC),
        ("xn", "bf16", 4, HC),
        ("dp", "fp32", 9, HC),
        ("g", "bf16", 4, HC),
        ("bin", "bf16", 1, HC),
        ("tmp", "bf16", 4, HC),
        ("wo", "bfp8", 64, HC),
        ("yp", "bf16", 1, HC),
        ("rr", "bf16", 1, HC),
        ("ys", "fp32", 1, HC),
        ("hn", "fp32", 4, HC),
        ("ssr", "fp32", 8, LEAD + [HUB]),
        ("dpr", "fp32", 72, LEAD + [HUB]),
        ("ssl", "fp32", 1, LEAD),
        ("dl", "fp32", 9, LEAD),
        ("hs", "fp32", 16, [HUB]),
        ("gg", "bf16", 64, [HUB]),
        ("wp", "bfp8", 192, PROJ),
        ("po", "fp32", 3, PROJ),
        # attention
        ("dm", "bf16", dm_tiles, ATT),
        ("qc", "bf16", 5, ATT),
        ("anw", "bf16", 24, ATT),
        ("cs", "fp32", 8, ATT),
        ("ctl", "bf16", 2, ATT),
        ("gq", "fp32", 28, ATT),
        ("raw4", "bf16", 4, ATT),
        ("kn", "bf16", 8, ATT),
        ("ct", "fp32", 4, ATT),
        ("cn", "bf16", 4, ATT),
        ("asq", "fp32", 12, ATT),
        ("w2", "fp32", 1, ATT),
        ("atmp", "fp32", 16, ATT),
        ("q", "fp32", 8, ATT),
        ("iq", "fp32", 4, ATT),
        ("c", "bf16", 32, ATT),
        ("w1", "fp32", 1, ATT),
        ("sc", "fp32", 4, ATT),
        ("k", "bf16", 24, ATT),
        ("b", "bf16", 3, ATT),
        ("v", "bf16", 24, ATT),
        ("p", "fp32", 1, ATT),
        ("al", "fp32", 1, ATT),
        ("m", "fp32", 2, ATT),
        ("l", "fp32", 2, ATT),
        ("o", "fp32", 16, ATT),
        ("mloc", "fp32", 1, ATT),
        ("M", "fp32", 1, ATT),
        ("ob", "bf16", 9, ATT),
        ("xo", "bf16", xo_tiles, leaders),
        ("out", "bf16", 8, ATT),
    ]:
        la.add(name, fmt, n, cores)
    print(f"CB ids {len(la.ids)}, peak L1 for CBs {la.peak_kb():.1f} KB (att core {la.top[ATT0]/1024:.1f} KB)")
    sems = dict(
        sem_ss=0,
        sem_dp=1,
        sem_r=2,
        sem_h=3,
        sem_xf=4,
        sem_of=5,
        sem_g=6,
        sem_xg=7,
        sem_wr=8,
        sem_go=9,
        sem_pj=10,
        sem_of2=11,
        sem_pr=12,
        sem_ld=13,
        sem_cr=14,
        sem_fpt=0,  # attention cores only (ids reused on disjoint cores)
        sem_ftail=1,
        sem_fsel=2,
    )
    named = (
        la.named_args()
        + list(sems.items())
        + [(f"doff_{k}", v) for k, v in doff.items()]
        + [(f"xoff_{k}", v) for k, v in xoff.items()]
    )
    allc = list(range(110))
    cores = crs([core(i) for i in allc])

    def noc(i):
        return md.worker_core_from_logical_core(core(i))

    r0, r1 = noc(0), noc(65)
    x0, x1 = noc(0), noc(65)
    a0, a1 = noc(66), noc(109)
    g0, g1 = noc(0), noc(109)
    hub = noc(HUB)
    common = [t[k].buffer_address() for k in ("hin", "cst", "hnw", "hwd", "wp", "wo", "hout", "dbgx", "dbgo", "ts")]
    common += [B, t["rb"].buffer_address() + 2048 * par, t["gsem_addr"][par]]
    common += [t[k].buffer_address() for k in ("pos", "pt", "kc", "vc", "cc", "raw", "rope", "qc", "nw")]
    common += [G, ptw, t["dbgs"].buffer_address(), t["dbgt"].buffer_address(), t["dbgsw"]]
    assert len(common) == 27
    common += [r0.x, r0.y, r1.x, r1.y, len(HCR), x0.x, x0.y, x1.x, x1.y, len(XFR), hub.x, hub.y]
    common += [a0.x, a0.y, a1.x, a1.y, len(ATR), g0.x, g0.y, g1.x, g1.y, 110]
    assert len(common) == 49
    for i in range(109):
        c = noc(i)
        common.append(c.x | (c.y << 16))
    assert len(common) == 158
    common.append(t["dbga"].buffer_address() if "dbga" in t else 0)
    rt = []
    for i in allc:
        lead = noc((i // 8) * 8) if i < 64 else noc(0)
        rt.append(
            (
                core(i),
                [
                    i,
                    lead.x,
                    lead.y,
                    p0["hw"][i] if i in HC else 0,
                    p0["wp"][i] if i in PROJ else 0,
                    p0["wo"][i] if i in HC else 0,
                ],
            )
        )
    trt = [(core(i), [i]) for i in allc]
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[la.ids["xe"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    roles = [
        UnifiedCompileTimeCoreDescriptor("is_hc", crs([core(i) for i in HC]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_leader", crs([core(i) for i in LEAD]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_hub", crs([core(HUB)]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_proj", crs([core(i) for i in PROJ]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_att", crs([core(i) for i in ATT]), 1, 0),
    ]
    mpd = ttnn.MeshProgramDescriptor()
    for col in range(2):
        coord, other = ttnn.MeshCoordinate(0, col), ttnn.MeshCoordinate(0, 1 - col)
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=cores,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=common,
            brisc_common_runtime_args=common,
            trisc_common_runtime_args=[f32_bits(EPS), B],
            trisc_compute_config=cfg,
            unified_compile_time_core_descriptors=roles,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rt, brisc_args=rt, trisc_args=trt
            ),
            noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC,
        )
        kr = ukd.get_kernel_descriptors()
        nohub = [i for i in allc if i != HUB]
        sem_cores = dict(
            sem_ss=LEAD + [HUB],
            sem_dp=LEAD + [HUB],
            sem_r=HCR,
            sem_h=HCR,
            sem_xf=XFR,
            sem_of=HCR,
            sem_g=[HUB],
            sem_xg=[HUB],
            sem_wr=[HUB],
            sem_go=nohub,
            sem_pj=[HUB],
            sem_of2=[HUB],
            sem_pr=ATT,
            sem_ld=ATT,
            sem_cr=ATT,
            sem_fpt=ATT,
            sem_ftail=ATT,
            sem_fsel=ATT,
        )
        sem_d = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=crs([core(c) for c in sem_cores[k]]), initial_value=0)
            for k, i in sems.items()
        ]
        # attention cores' code (5 RISCs) exceeds the 70 KB kernel config buffer at the defaults (DM O2, compute O3):
        # DM kernels at Os, compute at O2 (LLK does not build at Os: immediates must be compile-time constants)
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=k.kernel_source,
                source_type=k.source_type,
                core_ranges=k.core_ranges,
                compile_time_args=k.compile_time_args,
                named_compile_time_args=k.named_compile_time_args,
                defines=list(k.defines) + [("QSA_OPT", "2")],  # opt_level is not in the JIT hash
                runtime_args=k.runtime_args,
                common_runtime_args=k.common_runtime_args,
                opt_level=OptLevel.O2 if isinstance(k.config, ttnn.ComputeConfigDescriptor) else OptLevel.Os,
                config=k.config,
            )
            for k in kr.kernels
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, cbs=la.descs, semaphores=sem_d)
        g = kr.get_group_by_arg("is_hub", 1)
        src, dst = md.get_fabric_node_id(coord), md.get_fabric_node_id(other)
        hc_ = core(HUB)
        for kidx, link in ((g.ncrisc_kernel_index, 0), (g.brisc_kernel_index, 1)):
            args = prog.kernels[kidx].runtime_args[hc_.x][hc_.y]
            args.extend([int(dst.mesh_id), int(dst.chip_id)])
            args.extend(ttnn.setup_fabric_connection(md, src, dst, link, prog, hc_))
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    return mpd, la, leaders


def main():
    B = int(os.environ.get("B", "1"))
    li = int(os.environ.get("LI", "3"))
    CTX = int(os.environ.get("CTX", "4096"))
    nrep = int(os.environ.get("NREP", "10"))
    G = NATT // B
    torch.manual_seed(0)
    h = torch.zeros(32, 8192)
    h[:B] = torch.randn(B, 8192) * torch.linspace(0.2, 3.0, 8192)
    # positions: user u decodes token pos[u] (context = tokens 0..pos-1); spread over pos % 4 and pages
    pos = torch.zeros(32, dtype=torch.int32)
    for u in range(B):
        pos[u] = CTX - 1 - (u * 13) % 61
    Lc = int(pos[:B].max())  # shared context tokens

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    try:
        L = WeightLoader(md)
        assert L.cfg.layer_types[li] == "qsa", L.cfg.layer_types[li]
        W = QW(L, li)
        t0 = time.time()
        ctx = make_context(W, Lc)
        K, V, R, C = ctx
        print(f"context {Lc} tokens built in {time.time()-t0:.1f} s")
        gold = golden(L, li, W, h, B, pos, ctx)

        # ---- caches (paged): shared pages 0..NPS-1, private tail page NPS + u per user
        NPS = (Lc + BLOCK - 1) // BLOCK
        nblk = NPS + 32
        MB = (max(NPS, int(pos[:B].max()) // 64 + 1) + 15) // 16 * 16
        Kp = torch.zeros(2, nblk * BLOCK, 256, dtype=torch.bfloat16)
        Vp = torch.zeros(2, nblk * BLOCK, 256, dtype=torch.bfloat16)
        Kp[:, :Lc], Vp[:, :Lc] = K, V
        Cp = torch.zeros(nblk * 16, 128, dtype=torch.bfloat16)
        Cp[: C.shape[0]] = C
        pt = torch.zeros(32, MB, dtype=torch.int32)
        raw = torch.zeros(32, 4, 128, dtype=torch.bfloat16)
        for u in range(B):
            p = int(pos[u])
            tp = p // 64
            pt[u, :tp] = torch.arange(tp, dtype=torch.int32)
            pt[u, tp] = NPS + u
            src = slice(tp * 64, tp * 64 + 64)
            dstp = slice((NPS + u) * 64, (NPS + u) * 64 + 64)
            Kp[:, dstp], Vp[:, dstp] = Kp[:, src], Vp[:, src]
            Cp[(NPS + u) * 16 : (NPS + u) * 16 + 16] = Cp[tp * 16 : tp * 16 + 16]
            g0 = p // 4 * 4
            raw[u, : p - g0] = R[g0:p]
        rope = torch.zeros(CTX, 64)
        cs, sn = rope_cos_sin(torch.arange(CTX), 64, 1e7)
        rope[:, :32], rope[:, 32:] = cs[:, :32], sn[:, :32]
        pa = f"layers.{li}.self_attn."
        nwv = torch.zeros(32, 768)
        nwv[0] = torch.cat([1 + W.qn, 1 + W.kn, 1 + W.iqn, 1 + W.ikn])
        max_own = (MB + G - 1) // G
        keys_tiles = max(1, (max_own * 64 + 4095) // 4096)
        nbmax = MB * 16
        hcw = load_hc(L, f"layers.{li}.attn_hyper_connection.", f"L{li}.attn_hc")
        RM = ttnn.ROW_MAJOR_LAYOUT
        t = dict(
            hin=dev(torch.cat([h, h]), md, ttnn.float32, shard=True),
            cst=dev(const_tiles(), md),
            hnw=hcw.nw,
            hout=dev(torch.zeros(64, 8192), md, ttnn.float32, shard=True),
            dbgx=dev(torch.zeros(64, 2048), md, shard=True),
            dbgo=dev(torch.zeros(64, 2048), md, shard=True),
            ts=ts_tensor(md),
            pos=dev(pos.view(1, 32), md, ttnn.int32, layout=RM),
            pt=dev(pt, md, ttnn.int32, layout=RM),
            kc=dev(Kp.view(2 * nblk, 1, 64, 256), md, shard=True),
            vc=dev(Vp.view(2 * nblk, 1, 64, 256), md, shard=True),
            cc=dev(Cp.view(nblk, 1, 16, 128), md),
            raw=dev(raw.view(32, 512), md, layout=RM),
            rope=dev(rope, md, ttnn.float32, layout=RM),
            qc=dev(qsa_consts(), md),
            nw=dev(nwv, md),
            dbgs=dev(torch.zeros(32, nbmax), md, ttnn.float32, layout=RM),
            dbgt=dev(torch.zeros(32, 16, dtype=torch.int32), md, ttnn.int32, layout=RM),
            dbgsw=nbmax * 4,
        )
        if DBG:
            t["dbga"] = dev(torch.zeros(NATT * DUMP_N, 1024), md, ttnn.float32, shard=False, layout=RM)
        rb_cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs([core(j) for j in HC]), [64, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        t["rb"] = ttnn.from_torch(
            torch.zeros(64 * 64, 32, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            memory_config=rb_cfg,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        gsems = [ttnn.create_global_semaphore(md, crs([core(j) for j in HC]), 0) for _ in range(2)]
        t["gsem_addr"] = [ttnn.get_global_semaphore_address(g) for g in gsems]
        pw, p0 = packed_weights(L, li, W, md)
        t.update(hwd=pw["hw"], wp=pw["wp"], wo=pw["wo"])
        ptw = MB * 4
        mpd, la, leaders = build(md, t, B, G, p0, ptw, keys_tiles, 0)
        mpd1, _, _ = build(md, t, B, G, p0, ptw, keys_tiles, 1)
        io = [
            t[k]
            for k in (
                "hin",
                "cst",
                "hnw",
                "hwd",
                "wp",
                "wo",
                "hout",
                "dbgx",
                "dbgo",
                "ts",
                "rb",
                "pos",
                "pt",
                "kc",
                "vc",
                "cc",
                "raw",
                "rope",
                "qc",
                "nw",
                "dbgs",
                "dbgt",
            )
        ]
        t0 = time.time()
        ttnn.generic_op(io, mpd)
        ttnn.synchronize_device(md)
        print(f"first run (incl. compile) {time.time()-t0:.1f} s")
        ts = ts_read(t["ts"], md)
        bad = la.check(ts[0, :, 0, 192:256])
        print("CB placement:", "OK" if not bad else f"{len(bad)} mismatches, e.g. {bad[:5]}")

        hout = back(t["hout"], md).float().view(2, 32, 8192)
        dbgx = back(t["dbgx"], md).float().view(2, 32, 2048)
        dbgo = back(t["dbgo"], md).float().view(2, 32, 2048)
        ok = True
        for c in range(2):
            px = pcc(dbgx[c, :B], gold["xa"][:B])
            po = pcc(dbgo[c, :B], gold["o"][c][:B])
            ph = pcc(hout[c, :B] - h[:B], gold["hn"][:B] - h[:B])
            print(
                f"chip{c}: mixed x pcc {px:.6f} | attn out (gated) pcc {po:.6f} | hyper delta pcc {ph:.6f} "
                f"maxabs {(hout[c,:B]-gold['hn'][:B]).abs().max():.4f}"
            )
            for u in range(min(B, 4)):
                print(f"   user {u} pos {int(pos[u])}: attn out pcc {pcc(dbgo[c, u], gold['o'][c][u]):.6f}")
            ok &= px > 0.9999 and po > 0.999 and ph > 0.999
        same = (hout[0, :B] - hout[1, :B]).abs().max().item()
        print(f"chips identical hyper out: maxabs diff {same}")
        # cache writes
        kc = back(t["kc"], md).float().view(2, nblk * 64, 256)
        vcb = back(t["vc"], md).float().view(2, nblk * 64, 256)
        ccb = back(t["cc"], md).float().view(2, nblk * 16, 128)
        rawb = back(t["raw"], md).float().view(2, 32, 4, 128)
        kerr = verr = cerr = rerr = 0.0
        for u in range(B):
            p = int(pos[u])
            row = (NPS + u) * 64 + p % 64
            for c in range(2):
                kn, vn = gold["kv"][u][c]
                kerr = max(kerr, (kc[c, row] - kn).abs().max().item())
                verr = max(verr, (vcb[c, row] - vn).abs().max().item())
                rerr = max(rerr, (rawb[c, u, p % 4] - bf(W.wi[512:640] @ gold["xa"][u])).abs().max().item())
                if u in gold["comp"]:
                    g = (p // 4) % 16
                    cerr = max(cerr, (ccb[c, (NPS + u) * 16 + g] - gold["comp"][u]).abs().max().item())
        print(f"cache writes maxabs: K {kerr:.4f} V {verr:.4f} raw {rerr:.4f} comp {cerr:.4f} (bf16 rounding ~1e-2)")
        # selection
        dbgs = back(t["dbgs"], md).view(2, 32, nbmax).view(torch.int32)
        dbgt = back(t["dbgt"], md).view(2, 32, 16)
        nmis = nties = 0
        dsel_all = {}
        for u in gold["sel"]:
            p = int(pos[u])
            nb = (p + 1) // 4
            for c in range(2):
                keys = dbgs[c, u, :nb].to(torch.int64) & 0x7FFFFFFF
                T = int(dbgt[c, u, 0]) & 0xFFFFFFFF
                dsel = set(torch.nonzero(keys >= T).flatten().tolist())
                dsel_all[(c, u)] = dsel
                rsel = set(gold["sel"][u].tolist())
                diff = dsel ^ rsel
                sc = gold["scores"][u]
                thr = sc.sort(descending=True).values[TOPK - 1]
                # near-tie: reference score within TIE_REL of the 512th score (device scores use bf16 / tf32 operands)
                gaps = sorted(abs(sc[b] - thr).item() / abs(thr).item() for b in diff)
                ties = [b for b in diff if abs(sc[b] - thr) <= TIE_REL * abs(thr) + 1e-6]
                dscore = keys.to(torch.int32).view(torch.float32)
                if c == 0 and u < 4:
                    print(
                        f"   user {u}: selected {len(dsel)} (ref {len(rsel)}), differ {len(diff)} "
                        f"(near-ties {len(ties)}, rel gaps {[round(g, 5) for g in gaps[:8]]}), score pcc {pcc(dscore, sc):.6f}, rounds {int(dbgt[c, u, 1])}"
                    )
                nmis += len(diff) - len(ties)
                nties += len(ties)
            same_sel = torch.equal(dbgs[0, u, :nb], dbgs[1, u, :nb]) and int(dbgt[0, u, 0]) == int(dbgt[1, u, 0])
            ok &= same_sel
        print(f"selection: {nmis} non-tie differences, {nties} near-tie differences (both chips)")
        ok &= nmis == 0
        print("PASS" if ok and same == 0 else "FAIL")
        if DBG:
            extra = dict(K={}, V={}, sel=dsel_all)
            for u in range(min(B, 2)):
                p = int(pos[u])
                extra["K"][u] = [torch.cat([K[c, :p].float(), gold["kv"][u][c][0][None]]) for c in range(2)]
                extra["V"][u] = [torch.cat([V[c, :p].float(), gold["kv"][u][c][1][None]]) for c in range(2)]
            debug_dump(back(t["dbga"], md).view(2, NATT, DUMP_N, 1024), gold, B, G, pos, extra)

        if nrep:
            t0 = time.time()
            for i in range(nrep):
                ttnn.generic_op(io, mpd1 if i % 2 == 0 else mpd)
            ttnn.synchronize_device(md)
            print(f"avg wall {(time.time()-t0)/nrep*1e6:.1f} us (untraced, incl. dispatch; caches re-written)")
            ts = ts_read(t["ts"], md)
            for c in range(2):
                st = ts[c]
                t0c = st[:, 0, 0].min()
                r = lambda v: int(v - t0c)  # noqa: E731
                A = ATT[: B * G]
                LDR = leaders
                print(
                    f"chip{c} ticks: HC mix weights {r(st[HC,0,1].max())}, bin sent {r(st[HC,1,1].max())}, "
                    f"hub xf mcast {r(st[HUB,1,3])}, proj w ready {r(st[PROJ,0,2].max())}, "
                    f"proj done {r(st[PROJ,1,2].max())}, hub PR {r(st[HUB,1,5])}, att rows {r(st[A,0,22].max())}, "
                    f"tail rmw {r(st[A,0,23].max())}, scan reads {r(st[A,0,24].max())}, keys {r(st[A,1,20].max())}, "
                    f"selected {r(st[A,1,21].max())}, K chunks {r(st[A,0,26].max())}, V chunks {r(st[A,1,22].max())}, "
                    f"M {r(st[A,1,23].max())}, partials {r(st[A,1,24].max())}, leader rows {r(st[LDR,1,25].max())}, "
                    f"hub of mcast {r(st[HUB,1,4])}, yp sent {r(st[HC,1,3].max())}, rr {r(st[HC,0,5].max())}, "
                    f"hn written {r(st[HC,1,4].max())}"
                )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
