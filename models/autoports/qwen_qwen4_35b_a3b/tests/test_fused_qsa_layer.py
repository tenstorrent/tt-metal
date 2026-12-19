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

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from qwen4_ref import apply_rope, rmsnorm_1p, rope_cos_sin  # noqa: E402
from tt.fused.common import const_tiles, core, crs, open_q4_mesh, ts_read, ts_tensor  # noqa: E402
from tt.fused.qsa_layer import (  # noqa: E402
    ATT,
    ATT0,
    BLOCK,
    HC,
    HUB,
    NATT,
    PROJ,
    TOPK,
    build,
    io_tensors,
    packed_weights,
    qsa_consts,
)
from tt.weights import WeightLoader, load_hc  # noqa: E402

sys.path.insert(0, HERE)
from l1_poison import NAN2, run_poison  # noqa: E402

EPS = 1e-6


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
GQ = int(os.environ.get("GQ", "0"))
XDEV = int(os.environ.get("XDEV", "0"))
RANDCTX = int(os.environ.get("RANDCTX", "0"))  # random context (for 1M)
DEVQ = int(
    os.environ.get("DEVQ", "1")
)  # debug partial check: S from the device q  # golden in the device weight formats (bfp8 weights, bf16 x)
POISON = int(os.environ.get("POISON", "1"))  # read-before-write check (default on; keep it on)
# DETREP rerun L1 patterns (bf16 pairs): NaN, zero, 1.0, large negative / -0.47, +inf, denormal
POISON_PATS = [
    int(x, 16)
    for x in os.environ.get("POISON_PATS", "7FC07FC0,00000000,3F803F80,DEADBEEF,7F807F80,00010001").split(",")
]
DBGDETAIL = os.environ.get("DBGDETAIL", "gq,q,iq,cs,anw,m,mloc,M,ob,out").split(",")
POISONKV = int(os.environ.get("POISONKV", str(POISON)))  # NaN in cache rows / raw slots past the decoded position
DETREP = int(os.environ.get("DETREP", "0"))  # determinism: rerun the step N times from restored inputs, compare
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
            qd = rows_of(dl["q"], 8)
            print(
                f"  device q vs golden q: pcc {pcc(qd, gi['qn'][c]):.7f} max rel {((qd - gi['qn'][c]).abs().max() / gi['qn'][c].abs().max()).item():.2e}"
            )
            Sg, Sd = gi["qn"][c] @ Kf.T, qd @ Kf.T
            print(
                f"  S from device q vs golden q: max abs diff {(Sg - Sd)[:, allowed].abs().max().item():.4f}, max |S| {Sg[:, allowed].abs().max().item():.2f}"
            )
            S = Sd if DEVQ else Sg  # [8, p+1]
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
    if RANDCTX:  # long contexts: random K / V / raw keys at the scale the weights produce (k_norm'd K ~ (1+w))
        for t0 in range(0, Lc, 1 << 18):
            t1 = min(Lc, t0 + (1 << 18))
            for c in range(2):
                K[c, t0:t1] = (torch.randn(t1 - t0, 256, generator=g) * (1 + W.kn)).bfloat16()
                V[c, t0:t1] = (torch.randn(t1 - t0, 256, generator=g) * 0.5).bfloat16()
            R[t0:t1] = (torch.randn(t1 - t0, 128, generator=g) * 2.0).bfloat16()
    for t0 in range(0, 0 if RANDCTX else Lc, 8192):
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


def golden(L, li, W, h, B, pos, ctx, xa_dev=None, sel_dev=None):
    """xa_dev: mixed x from the device (XDEV=1: checks the attention half alone, without the HC mix error).
    sel_dev: {(chip, user): set of selected blocks} from the device: attention over the device's selection (separates
    selection differences from compute error)."""
    """fp32 reference (Qwen4Ref.qsa math, one decode token per user, cache contents as stored)."""
    K, V, R, C = ctx
    xa, inj = hc_mix(L, li, h)
    if xa_dev is not None:
        xa = xa_dev
    y = torch.zeros(32, 2048)
    o_ch = [torch.zeros(32, 2048), torch.zeros(32, 2048)]
    sel, scores, kn_new, comp_new, inter = {}, {}, {}, {}, {}
    for u in range(B):
        p = int(pos[u])
        x = xa[u : u + 1].bfloat16().float() if GQ else xa[u : u + 1]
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
        allowed_ref = allowed
        for c in range(2):
            allowed = allowed_ref
            if sel_dev is not None and (c, u) in sel_dev:
                allowed = torch.zeros(p + 1, dtype=torch.bool)
                allowed[nb * 4 :] = True
                for b in sel_dev[(c, u)]:
                    allowed[4 * b : 4 * b + 4] = True
            qg = (x @ W.wq[4096 * c : 4096 * c + 4096].T).view(8, 512)
            q = apply_rope(rmsnorm_1p(qg[None, :, :256], W.qn, EPS), cos, sin)[0]
            gate = qg[:, 256:]
            k = apply_rope(rmsnorm_1p((x @ W.wk[256 * c : 256 * c + 256].T)[:, None], W.kn, EPS), cos, sin)[0]
            v = x @ W.wv[256 * c : 256 * c + 256].T
            k, v = bf(k), bf(v)  # the new token attends to its own K / V as stored in the bf16 cache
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

    md = open_q4_mesh(64 << 20)  # fabric 1D, enlarged kernel-config ring (CBs start 72 KB higher)
    try:
        L = WeightLoader(md)
        assert L.cfg.layer_types[li] == "qsa", L.cfg.layer_types[li]
        W = QW(L, li)
        t0 = time.time()
        ctx = make_context(W, Lc)
        if os.environ.get("ZEROCTX"):  # timing of the whole-model setup with zero caches (all indexer scores tie)
            ctx = tuple(torch.zeros_like(x) for x in ctx)
            print("ZEROCTX: zero K / V / raw / compressed keys")
        if os.environ.get("CTXPT"):  # prefill-written caches (layer LI): K both chips from the fp32 reference dump
            # (CTXREF), raw / compressed indexer keys from the device dump; V stays synthetic
            K, V, R, C = ctx
            dv, rf = torch.load(os.environ["CTXPT"]), torch.load(os.environ["CTXREF"])
            n = min(Lc, dv["k"].shape[0])
            for c in range(2):
                K[c, :n] = rf["k"][:n, c].bfloat16()
            K[0, :n] = dv["k"][:n]
            R[:n] = dv["idx_raw"][:n]
            C[: n // 4] = dv["idx_comp"][: n // 4]
            ctx = (K, V, R, C)
            print(f"CTXPT: context rows [0, {n}) from {os.environ['CTXPT']}")
        K, V, R, C = ctx
        print(f"context {Lc} tokens built in {time.time()-t0:.1f} s")
        if GQ:  # emulate the device formats in the golden: bfp8 projection / out-proj weights ([K, N] tiles), bf16 x

            def q8(w):
                x = ttnn.from_torch(w.T.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
                return ttnn.to_torch(x).float().T.contiguous()

            W.wq, W.wk, W.wv, W.wi, W.wo = (q8(w) for w in (W.wq, W.wk, W.wv, W.wi, W.wo))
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
            if POISONKV:  # what a reused page / slot may hold past the decoded position: garbage (NaN here)
                Kp[:, (NPS + u) * 64 + p % 64 : (NPS + u) * 64 + 64] = float("nan")
                Vp[:, (NPS + u) * 64 + p % 64 : (NPS + u) * 64 + 64] = float("nan")
                Cp[(NPS + u) * 16 + (p // 4) % 16 : (NPS + u) * 16 + 16] = float("nan")
                raw[u, p - g0 :] = float("nan")
        if POISONKV:
            raw[B:] = float("nan")
        rope = torch.zeros(CTX, 64)
        cs, sn = rope_cos_sin(torch.arange(CTX), 64, 1e7)
        rope[:, :32], rope[:, 32:] = cs[:, :32], sn[:, :32]
        pa = f"layers.{li}.self_attn."
        nwv = torch.zeros(32, 768)
        nwv[:] = torch.cat([1 + W.qn, 1 + W.kn, 1 + W.iqn, 1 + W.ikn])  # full tiles (weights in every row)
        max_own = (MB + G - 1) // G
        keys_tiles = max(1, (max_own * 64 + 4095) // 4096)
        nbmax = MB * 16
        hcw = load_hc(L, f"layers.{li}.attn_hyper_connection.", f"L{li}.attn_hc")
        RM = ttnn.ROW_MAJOR_LAYOUT
        t = dict(
            hin=dev(torch.cat([h, h]), md, ttnn.float32, shard=True),
            cst=dev(const_tiles(), md),
            hnw=hcw.nw,
            hout=dev(torch.full((64, 8192), float("nan") if POISON else 0.0), md, ttnn.float32, shard=True),
            dbgx=dev(torch.full((64, 2048), float("nan") if POISON else 0.0), md, shard=True),
            dbgo=dev(torch.full((64, 2048), float("nan") if POISON else 0.0), md, shard=True),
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
            dbgm=dev(torch.zeros(32, nbmax, dtype=torch.int32), md, ttnn.int32, layout=RM),
            dbgsw=nbmax * 4,
        )
        if os.environ.get("NOSELDBG", "0") == "1":  # timing only: no score dump / selection mask (no selection check)
            del t["dbgs"], t["dbgm"]
        if DBG:
            t["dbga"] = dev(torch.zeros(NATT * DUMP_N, 1024), md, ttnn.float32, shard=False, layout=RM)
        rb_cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs([core(j) for j in HC]), [64, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        t["rb"] = ttnn.from_torch(
            torch.full((64 * 64, 32), float("nan") if POISON else 0.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            memory_config=rb_cfg,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        gsems = [ttnn.create_global_semaphore(md, crs([core(j) for j in HC]), 0) for _ in range(2)]
        t["gsem_addr"] = [ttnn.get_global_semaphore_address(g) for g in gsems]
        pw, p0 = packed_weights(L, li, md)
        t.update(hwd=pw["hw"], wp=pw["wp"], wo=pw["wo"])
        ptw = MB * 4
        # RES_SELF=1: resident HC blob linked to itself (gdn_layer.link_resident); a warm-up run leaves the blob in L1
        # and every later run (the checked one included) reads it from there
        res_self = os.environ.get("RES_SELF", "0") == "1"
        from tt.fused.gdn_layer import res_new_tag

        rtag = res_new_tag()
        res = (rtag, rtag, pw["hw"].buffer_address()) if res_self else (0, 0, 0)
        mpd, la, leaders = build(md, t, B, G, p0, ptw, keys_tiles, 0, res=res)
        mpd1, _, _ = build(md, t, B, G, p0, ptw, keys_tiles, 1, res=res)
        io = io_tensors(t)
        l1_lim = min([t["rb"].buffer_address()] + list(t["gsem_addr"]))
        if POISON:
            run_poison(md, [t["cst"], t["ts"]], l1_lim, NAN2)
        if res_self:
            ttnn.generic_op(io, mpd1)
            ttnn.synchronize_device(md)
        t0 = time.time()
        ttnn.generic_op(io, mpd)
        ttnn.synchronize_device(md)
        print(f"first run (incl. compile) {time.time()-t0:.1f} s")
        ts = ts_read(t["ts"], md)
        bad = la.check(ts[0, :, 0, 192:256])
        print("CB placement:", "OK" if not bad else f"{len(bad)} mismatches, e.g. {bad[:5]}")
        # (no resident-blob hit count here: stamps 40/42 read back stale on the HC cores, 64/64 even with
        # QWEN4_HC_RES=0 in r66; the RES_SELF timing shows the hit)

        hout = back(t["hout"], md).float().view(2, 32, 8192)
        dbgx = back(t["dbgx"], md).float().view(2, 32, 2048)
        if XDEV:
            gold = golden(L, li, W, h, B, pos, ctx, xa_dev=dbgx[0])
            print("golden recomputed from the device's mixed x (XDEV=1)")
        dbgo = back(t["dbgo"], md).float().view(2, 32, 2048)
        if os.environ.get("DUMPO"):  # attention outputs of run 0, for a bitwise comparison between builds
            torch.save(dbgo.clone(), os.environ["DUMPO"])
        ok = True
        for c in range(2):
            px = pcc(dbgx[c, :B], gold["xa"][:B])
            po = pcc(dbgo[c, :B], gold["o"][c][:B])
            ph = pcc(hout[c, :B] - h[:B], gold["hn"][:B] - h[:B])
            print(
                f"chip{c}: mixed x pcc {px:.6f} | attn out (gated) pcc {po:.6f} | hyper delta pcc {ph:.6f} "
                f"maxabs {(hout[c,:B]-gold['hn'][:B]).abs().max():.4f}"
            )
            pu = sorted((pcc(dbgo[c, u], gold["o"][c][u]), u) for u in range(B))
            for v, u in pu[:4]:
                print(f"   user {u} pos {int(pos[u])} (pos%4 {int(pos[u]) % 4}): attn out pcc {v:.6f}")
            ok &= px > 0.9999 and po > 0.999 and ph > 0.999
        nan_rows = [u for u in range(32) if not torch.isfinite(hout[:, u]).all()]
        print(f"hyper out rows with non-finite values: {nan_rows if nan_rows else 'none'}")
        ok &= not any(u < B for u in nan_rows)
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
        seldbg = "dbgs" in t
        dbgs = back(t["dbgs"], md).view(2, 32, nbmax).view(torch.int32) if seldbg else None
        dbgt = back(t["dbgt"], md).view(2, 32, 16)
        dbgm = back(t["dbgm"], md).view(2, 32, nbmax) if seldbg else None
        nmis = nties = 0
        dsel_all = {}
        for u in gold["sel"] if seldbg else []:
            p = int(pos[u])
            nb = (p + 1) // 4
            for c in range(2):
                kraw = dbgs[c, u, :nb]
                keys = kraw.to(torch.int64) & 0x7FFFFFFF
                T = int(dbgt[c, u, 0]) & 0xFFFFFFFF
                if int(dbgt[c, u, 2]) == 1:  # QSA_STREAM: raw scores in dbgs, the selection in the dbgm mask
                    kval = torch.ones_like(kraw, dtype=torch.bool)
                    dsel = set(torch.nonzero(dbgm[c, u, :nb] != 0).flatten().tolist())
                else:
                    kval = kraw != -1  # INVALID_KEY: past nb, or a tie past the TOPK cap (QSA_TIECAP)
                    dsel = set(torch.nonzero((keys >= T) & kval).flatten().tolist())
                dsel_all[(c, u)] = dsel
                rsel = set(gold["sel"][u].tolist())
                diff = dsel ^ rsel
                sc = gold["scores"][u]
                thr = sc.sort(descending=True).values[TOPK - 1]
                # near-tie: reference score within TIE_REL of the 512th score (device scores use bf16 / tf32 operands)
                gaps = sorted(abs(sc[b] - thr).item() / max(abs(thr).item(), 1e-30) for b in diff)
                ties = [b for b in diff if abs(sc[b] - thr) <= TIE_REL * abs(thr) + 1e-6]
                dscore = keys.to(torch.int32).view(torch.float32)
                if c == 0 and u < 4:
                    print(
                        f"   user {u}: selected {len(dsel)} (ref {len(rsel)}), differ {len(diff)} "
                        f"(near-ties {len(ties)}, rel gaps {[round(g, 5) for g in gaps[:8]]}), score pcc {pcc(dscore[kval], sc[kval]):.6f}, rounds {int(dbgt[c, u, 1])}, compactions {int(dbgt[c, u, 3])}"
                    )
                nmis += len(diff) - len(ties)
                nties += len(ties)
            same_sel = (
                torch.equal(dbgs[0, u, :nb], dbgs[1, u, :nb])
                and int(dbgt[0, u, 0]) == int(dbgt[1, u, 0])
                and torch.equal(dbgm[0, u, :nb], dbgm[1, u, :nb])
            )
            ok &= same_sel
        if dsel_all:  # K/V read-cost bound for the chip (chip 0 selections): 3 ns per request + 4.3 us per MB
            RQ, BY = 3.0e-3, 4.3e-6  # us per request, us per byte

            def cost(nreq, nbytes):
                return 2 * (nreq * RQ + nbytes * BY)  # K and V

            cur = runs = best = 0.0
            nrun = npart = 0
            for (c, u), sel in dsel_all.items():
                if c:
                    continue
                rows = {}
                for b in sel:
                    rows.setdefault(b // 8, []).append(b % 8)
                for r, bl in rows.items():
                    bl = sorted(bl)
                    if len(bl) == 8:  # whole tile row: 8 x 2 KB today
                        cur += cost(8, 8 * 2048)
                        runs += cost(8, 8 * 2048)
                        best += cost(8, 8 * 2048)
                        continue
                    npart += len(bl)
                    cur += cost(16 * len(bl), 16 * 128 * len(bl))
                    nr = sum(1 for k, b in enumerate(bl) if k == 0 or b != bl[k - 1] + 1 or b % 4 == 0)
                    nrun += nr
                    rc = cost(16 * nr, 16 * 128 * len(bl))
                    runs += rc
                    best += min(rc, cost(8, 8 * 2048))
            print(
                f"K/V read bound (chip 0, model 3 ns/request + 4.3 us/MB): row reads {cur:.0f} us, face-run coalesced "
                f"{runs:.0f} us ({npart} partial blocks in {nrun} runs), + whole tiles where cheaper {best:.0f} us"
            )
        print(f"selection: {nmis} non-tie differences, {nties} near-tie differences (both chips)")
        # second pass rule: attention over the device's own selection (what is left is compute error; the
        # near-tie selection effect is judged at the logits level, not here)
        gs = golden(L, li, W, h, B, pos, ctx, xa_dev=dbgx[0] if XDEV else None, sel_dev=dsel_all) if dsel_all else gold
        wdev = min(pcc(dbgo[c, u], gs["o"][c][u]) for c in range(2) for u in range(B))
        print(
            f"device-selection rule (every user >= 0.9998): worst {wdev:.6f} -> {'PASS' if wdev >= 0.9998 else 'FAIL'}"
        )
        if dsel_all:
            for c in range(2):
                pu = sorted((pcc(dbgo[c, u], gs["o"][c][u]), u) for u in range(B))
                pr = {u: pcc(gold["o"][c][u], gs["o"][c][u]) for _, u in pu}
                print(
                    f"chip{c}: attn out vs golden over the device selection: pcc {pcc(dbgo[c, :B], gs['o'][c][:B]):.6f}; "
                    f"worst users " + ", ".join(f"u{u} {v:.5f} (ref sel vs dev sel {pr[u]:.5f})" for v, u in pu[:4])
                )
        ok &= nmis == 0
        print("PASS" if ok and same == 0 else "FAIL")
        if DETREP:  # same step again from restored caches (the step rewrites row pos), L1 re-poisoned each time

            def hst(x, fmt=ttnn.bfloat16, shard=False, layout=ttnn.TILE_LAYOUT):
                mp = ttnn.ShardTensorToMesh(md, dim=0) if shard else ttnn.ReplicateTensorToMesh(md)
                return ttnn.from_torch(x, dtype=fmt, layout=layout, mesh_mapper=mp)

            hosts = [
                (hst(Kp.view(2 * nblk, 1, 64, 256), shard=True), t["kc"]),
                (hst(Vp.view(2 * nblk, 1, 64, 256), shard=True), t["vc"]),
                (hst(Cp.view(nblk, 1, 16, 128)), t["cc"]),
                (hst(raw.view(32, 512), layout=RM), t["raw"]),
                (hst(torch.full((64, 2048), float("nan")), shard=True), t["dbgo"]),
            ]
            nd = 0
            D0 = back(t["dbga"], md).view(2, NATT, DUMP_N, 1024).clone() if DBG else None
            for i in range(DETREP):
                for hh, dd in hosts:
                    ttnn.copy_host_to_device_tensor(hh, dd)
                if POISON:  # a different L1 pattern per rerun: any output change = a read before write
                    run_poison(md, [t["cst"], t["ts"]], l1_lim, POISON_PATS[i % len(POISON_PATS)])
                ttnn.generic_op(io, mpd)
                ttnn.synchronize_device(md)
                o = back(t["dbgo"], md).float().view(2, 32, 2048)
                diff = [(c, u) for c in range(2) for u in range(B) if not torch.equal(o[c, u], dbgo[c, u])]
                nd += len(diff) > 0
                worst = min(pcc(o[c, u], gold["o"][c][u]) for c in range(2) for u in range(B))
                print(
                    f"rerun {i}: {len(diff)} (chip, user) outputs differ from run 0 {diff[:6]}, max abs diff "
                    f"{(o[:, :B] - dbgo[:, :B]).abs().max().item():.3e}, finite {bool(torch.isfinite(o[:, :B]).all())}, "
                    f"worst user pcc {worst:.5f}"
                )
                if DBG:  # which dumped buffers (per chip, attention core) differ from run 0
                    D1 = back(t["dbga"], md).view(2, NATT, DUMP_N, 1024)
                    dd = []
                    for c in range(2):
                        for a in range(B * G):
                            k0 = 0
                            for name, n, _ in DUMP:
                                x0, x1 = D0[c, a, k0 : k0 + n], D1[c, a, k0 : k0 + n]
                                if not torch.equal(x0.view(torch.int32), x1.view(torch.int32)):
                                    nt = [
                                        k
                                        for k in range(n)
                                        if not torch.equal(x0[k].view(torch.int32), x1[k].view(torch.int32))
                                    ]
                                    dd.append(f"c{c} a{a} {name} tiles {nt[:4]}")
                                    if c == 0 and a == B * G - 1 and name in DBGDETAIL:  # element detail
                                        f32 = dict((nm, f) for nm, _, f in DUMP)[name]
                                        for k in nt[:4]:
                                            u0, u1 = untile(x0[k], f32), untile(x1[k], f32)
                                            dif = (u0 != u1) & ~(torch.isnan(u0) & torch.isnan(u1))
                                            rc = dif.nonzero().tolist()
                                            print(
                                                f"     c0 a{a} {name} tile {k}: {len(rc)} elems differ, rows "
                                                f"{sorted(set(r for r, _ in rc))[:12]}, e.g. "
                                                + ", ".join(
                                                    f"({r},{cc}) {u0[r, cc]:.5g}->{u1[r, cc]:.5g}" for r, cc in rc[:4]
                                                )
                                            )
                                k0 += n
                    print(f"   dump differences ({len(dd)}): {dd[:24]}")
            print(f"determinism: {nd}/{DETREP} reruns differ from run 0")
            ok &= nd == 0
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
            NL = 8
            tid = ttnn.begin_trace_capture(md, cq_id=0)
            for i in range(NL):
                ttnn.generic_op(io, mpd1 if i % 2 == 0 else mpd)
            ttnn.end_trace_capture(md, tid, cq_id=0)
            ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
            t1 = time.time()
            for _ in range(nrep):
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)
            print(f"traced: {(time.time()-t1)/nrep/NL*1e6:.1f} us per program (trace of {NL})")
            ttnn.release_trace(md, tid)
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
                    f"selected {r(st[A,1,21].max())}, K plan start {r(st[A,0,25].max())}, K dry plan {r(st[A,0,27].max())}, "
                    f"K chunks {r(st[A,0,26].max())}, V chunks {r(st[A,1,22].max())}, "
                    f"M {r(st[A,1,23].max())}, partials {r(st[A,1,24].max())}, leader rows {r(st[LDR,1,25].max())}, "
                    f"hub of mcast {r(st[HUB,1,4])}, yp sent {r(st[HC,1,3].max())}, rr {r(st[HC,0,5].max())}, "
                    f"hn written {r(st[HC,1,4].max())}"
                )
                RD = list(range(99, 108))
                print(
                    f"chip{c} mix ticks: hub const mcast {r(st[HUB,0,15])}, hub ss in {r(st[HUB,0,10])}, GO {r(st[HUB,0,14])}, "
                    f"HC ss sent {r(st[HC,1,10].max())}, HC r in {r(st[HC,0,11].max())}, dp sent {r(st[HC,1,11].max())}, "
                    f"reducers in {r(st[RD,0,12].max())}, h sent {r(st[RD,1,5].max())}, hub h mcast {r(st[HUB,1,1])}, "
                    f"HC h in {r(st[HC,0,13].max())}"
                )
                if B == 1:  # per-core spread of the attention-core stages (att rows 22, scan 24, keys 20, selected 21)

                    def spread(risc, k):
                        import numpy as np

                        v = (st[A, risc, k].astype("int64") - int(t0c)) / 1350
                        return f"min {v.min():.1f} med {float(np.median(v)):.1f} max {v.max():.1f} (core {A[int(v.argmax())]})"

                    print(
                        f"chip{c} per-core us: att rows {spread(0, 22)} | scan {spread(0, 24)} | keys {spread(1, 20)} | "
                        f"selected {spread(1, 21)} | K chunks {spread(0, 26)} | V chunks {spread(1, 22)}"
                    )
                if os.environ.get("QSA_KVPROF", "0") == "1":  # K (NCRISC) / V (BRISC) chunk loop split, us
                    for r, nm in ((0, "K"), (1, "V")):
                        pv = [round(float(st[A, r, 200 + i].max()) / 1350, 1) for i in range(5)]
                        print(
                            f"chip{c} {nm} loop us (max over cores): reserve waits {pv[0]}, read barriers {pv[1]}, "
                            f"block emit {pv[2]}, chunk end {pv[3]}, loop {pv[4]}"
                        )
                if G == 1:  # per-core selection split (local select stamps 28 sample, 29 collected, 31 done), us
                    sel_us = lambda a, b: round(float((st[A, 1, b] - st[A, 1, a]).max()) / 1350, 1)  # noqa: E731
                    print(
                        f"chip{c} selection per core (max over cores) us: total {sel_us(20, 21)}, sample {sel_us(20, 28)}, "
                        f"collect {sel_us(28, 29)}, quickselect {sel_us(29, 31)}"
                    )
                    if int(back(t["dbgt"], md).view(2, 32, 16)[c, 0, 2]) == 1:  # QSA_STREAM window select stamps
                        print(
                            f"chip{c} stream selection us: sample {sel_us(20, 28)}, collect {sel_us(28, 30)}, "
                            f"quickselect {sel_us(30, 29)}, take {sel_us(29, 31)}, list+debug {sel_us(31, 21)}"
                        )
                if B == 1:  # radix rounds (BRISC stamps 28 + 4 r: sent, leader all in, merged, result back), us
                    ld, k0 = LDR[0], st[A, 1, 20].max()
                    us = lambda v: round(float(v - k0) / 1350, 1)  # noqa: E731
                    rr = []
                    for q in range(4):
                        if st[ld, 1, 31 + 4 * q] > k0:
                            rr.append(
                                (
                                    us(st[A, 1, 28 + 4 * q].max()),
                                    us(st[ld, 1, 29 + 4 * q]),
                                    us(st[ld, 1, 30 + 4 * q]),
                                    us(st[A, 1, 31 + 4 * q].max()),
                                )
                            )
                    print(f"chip{c} radix rounds after keys (sent, all in, merged, back) us: {rr}")
                    print(
                        f"chip{c} gather/sampled select us after keys: leader s50 {us(st[ld, 1, 50])}, "
                        f"s51 {us(st[ld, 1, 51])}, member s52 max {us(st[A, 1, 52].max())}, fr miss s53 {us(st[ld, 1, 53])}, partials sent s24 med {us(sorted(st[A, 1, 24].tolist())[len(A) // 2])} max {us(st[A, 1, 24].max())}, leader all in s54 {us(st[ld, 1, 54])}, M s23 max {us(st[A, 1, 23].max())}"
                    )
        if int(os.environ.get("MASKCHK", "0")):  # active-slot mask: random half of the users inactive
            from tt.fused.common import active_tensor, write_active

            def hstm(x, fmt=ttnn.bfloat16, shard=False, layout=ttnn.TILE_LAYOUT):
                mp = ttnn.ShardTensorToMesh(md, dim=0) if shard else ttnn.ReplicateTensorToMesh(md)
                return ttnn.from_torch(x, dtype=fmt, layout=layout, mesh_mapper=mp)

            gm = torch.Generator().manual_seed(7)
            mask = (torch.rand(32, generator=gm) < 0.5).int()
            if B == 1:
                mask[0] = int(os.environ.get("MASK_U0", "0"))  # B=1: the one user inactive (or active with 1)
            if B > 1:
                mask[0], mask[B - 1] = 1, 0  # at least one active and one inactive user
            act = active_tensor(md)
            write_active(act, mask.tolist(), md)
            t["act"] = act
            for hh, dd in [
                (hstm(Kp.view(2 * nblk, 1, 64, 256), shard=True), t["kc"]),
                (hstm(Vp.view(2 * nblk, 1, 64, 256), shard=True), t["vc"]),
                (hstm(Cp.view(nblk, 1, 16, 128)), t["cc"]),
                (hstm(raw.view(32, 512), layout=RM), t["raw"]),
                (hstm(torch.full((64, 2048), float("nan")), shard=True), t["dbgo"]),
                (hstm(pos.view(1, 32), fmt=ttnn.int32, layout=RM), t["pos"]),
            ]:
                ttnn.copy_host_to_device_tensor(hh, dd)
            mpm, _, _ = build(md, t, B, G, p0, ptw, keys_tiles, 0, adv=1)
            iom = io_tensors(t)
            ttnn.generic_op(iom, mpm)
            ttnn.synchronize_device(md)
            del t["act"]
            bits = lambda x: x.contiguous().view(torch.int16)  # noqa: E731  (NaN-exact compare)
            k2 = back(t["kc"], md).view(2, nblk * 64, 256)
            v2 = back(t["vc"], md).view(2, nblk * 64, 256)
            c2 = back(t["cc"], md).view(2, nblk * 16, 128)
            r2 = back(t["raw"], md).view(2, 32, 4, 128)
            pn = back(t["pos"], md).view(2, 32)
            o2 = back(t["dbgo"], md).float().view(2, 32, 2048)
            bad = []
            for u in range(B):
                p = int(pos[u])
                pg = slice((NPS + u) * 64, (NPS + u) * 64 + 64)
                cg = slice((NPS + u) * 16, (NPS + u) * 16 + 16)
                for c in range(2):
                    if mask[u]:
                        if int(pn[c, u]) != p + 1:
                            bad.append((c, u, "pos not advanced"))
                        if not torch.isfinite(k2[c, (NPS + u) * 64 + p % 64].float()).all():
                            bad.append((c, u, "K row not written"))
                        if not torch.equal(o2[c, u], dbgo[c, u]):  # same step as run 0 (caches restored)
                            bad.append(
                                (c, u, f"attn out differs from the unmasked run, pcc {pcc(o2[c, u], dbgo[c, u]):.6f}")
                            )
                    else:
                        if int(pn[c, u]) != p:
                            bad.append((c, u, "pos changed"))
                        if not torch.equal(bits(k2[c, pg]), bits(Kp[c, pg])):
                            bad.append((c, u, "K written"))
                        if not torch.equal(bits(v2[c, pg]), bits(Vp[c, pg])):
                            bad.append((c, u, "V written"))
                        if not torch.equal(bits(c2[c, cg]), bits(Cp[cg])):
                            bad.append((c, u, "comp written"))
                        if not torch.equal(bits(r2[c, u]), bits(raw[u])):
                            bad.append((c, u, "raw written"))
            na = int(mask[:B].sum())
            print(f"active mask ({na} of {B} users active): " + ("OK" if not bad else f"WRONG {len(bad)}: {bad[:8]}"))
            ttnn.copy_host_to_device_tensor(hstm(pos.view(1, 32), fmt=ttnn.int32, layout=RM), t["pos"])
        if int(os.environ.get("ADVCHK", "1")):
            mpa, _, _ = build(md, t, B, G, p0, ptw, keys_tiles, 0, adv=1)
            ttnn.generic_op(io, mpa)
            ttnn.synchronize_device(md)
            pn = back(t["pos"], md).view(2, 32)
            want = pos.clone()
            want[:B] += 1
            print(
                f"position advance on device: {'OK' if torch.equal(pn[0], want) and torch.equal(pn[1], want) else 'WRONG'}"
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
