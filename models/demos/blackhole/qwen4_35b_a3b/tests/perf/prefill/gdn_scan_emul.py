# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU ONLY: emulation of the math of the stock ``chunk_gated_delta_rule`` (flat form, chunk 32, kernels/compute/chunk_gdn_math.hpp) with a selectable
operand precision for the FPU ops (matmul, bcast mul: fp32 CBs are unpacked to TF32 = 10 mantissa bits, the unpacker truncates; SFPU ops stay fp32),
on the layer-0 inputs of the real-text prompt (the same front end as gdn_state_gain_ref.py).  Gains of the emulated final states against the fp64
reference states (``gdn_state_ref_L*.pt``) and against the device prefill / decode snapshots.

  env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd>/blackhole_P150.yaml python gdn_scan_emul.py --layer 0 --mixer-in <mixer_in_L0_n8192.pt>
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

CHUNK, DK, DV = 32, 128, 128
LOGS = Path("/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs")
B6 = Path("/home/ttuser/ssinghal/qwen4_program/b6/integ")


def tf32(x, mode):
    """Operand of an FPU op: ``trunc`` (drop the 13 low mantissa bits, toward zero), ``trunc9`` (14 bits, a probe), ``rne`` (round to nearest even), ``none`` (exact fp32)."""
    if mode == "none":
        return x
    xi = x.float().contiguous().view(torch.int32)
    if mode == "rne":
        xi = xi + 0x0FFF + ((xi >> 13) & 1)
    if mode == "trunc9":  # probe: one mantissa bit fewer than TF32
        return (xi & ~0x3FFF).view(torch.float32)
    return (xi & ~0x1FFF).view(torch.float32)


def emulate(q, k, v, g, beta, modes, snaps, eps=1e-6, g_offset=0.0, chunk=CHUNK, dl_eps=0.0, dst_trunc=False):
    """q, k [H, T, 128] (bf16 values), v [H, T, 128], g / beta [H, T] fp32 -> {n: state [H, 128, 128]} at the chunk boundaries ``snaps``.
    ``modes``: operand precision per op group (none | trunc | rne | split3 for the decay matmul): norm (D of the in-kernel L2 norm), prep (all other prep
    FPU ops), scan_in (nkd, v_beta, T_inv, k_dec_t, v_new operands of the scan matmuls), sdecay (S and dl in the (dl*I) @ S matmul), sread (S in
    nkd @ S), kdect (the transpose copy of k_dec).  ``g_offset``: added to g before the op (the proposed stock-op compensation).
    ``dst_trunc``: truncate dl*S to TF32 again before the second matmul accumulates onto it (the DST read-back probe).
    ``dl_eps``: extra relative shrink of the carried state per chunk step (a calibration probe for what the TF32 model does not explain).
    """
    H, T, _ = q.shape
    CHUNK = chunk
    NC = T // CHUNK
    m = {**dict(norm="none", prep="none", scan_in="none", sdecay="none", sread="none", kdect="none"), **modes}
    if "state" in modes:
        m["sdecay"] = m["sread"] = modes["state"]
    qc, kc, vc = (
        q.reshape(H, NC, CHUNK, DK).float(),
        k.reshape(H, NC, CHUNK, DK).float(),
        v.reshape(H, NC, CHUNK, DV).float(),
    )
    gc, bc = (g + g_offset).reshape(H, NC, CHUNK).float(), beta.reshape(H, NC, CHUNK).float()
    scale = DK**-0.5
    tri, eye = torch.tril(torch.ones(CHUNK, CHUNK)), torch.eye(CHUNK)
    # P0: in-kernel L2 norm: D @ x with D = diag(rsqrt(rowsum(x^2) + eps) [* scale]), D truncated as the matmul operand
    qn = tf32(torch.rsqrt(qc.square().sum(-1, keepdim=True) + eps) * scale, m["norm"]) * qc
    kn = tf32(torch.rsqrt(kc.square().sum(-1, keepdim=True) + eps), m["norm"]) * kc
    P = m["prep"]
    vb = vc * tf32(bc, P).unsqueeze(-1)  # P1
    kb = tf32(kn, P) * tf32(bc, P).unsqueeze(-1)
    decay = torch.einsum("ij,hcj->hci", tri, tf32(gc, P))  # P2: decay = tril @ g (g truncated), the exps are SFPU
    gsum = decay[..., -1:]
    dec_exp, decayfac, dl = decay.exp(), (gsum - decay).exp(), gsum.exp()
    lm = torch.tril((decay.unsqueeze(-1) - decay.unsqueeze(-2)).exp())
    # N = strict_lower(k_beta @ k^T * L_mask); T_inv = (I + N)^-1 (SFPU forward substitution: exact fp32)
    n_strict = torch.tril((tf32(kb, P) @ tf32(kn, P).transpose(-1, -2)) * lm, -1)
    t_inv = torch.linalg.solve_triangular(
        (eye + n_strict).double(), eye.double().expand_as(n_strict), upper=False
    ).float()
    nkd = -(tf32(kb, P) * tf32(dec_exp, P).unsqueeze(-1))
    kdec = tf32(kn, P) * tf32(decayfac, P).unsqueeze(-1)
    kdec_t = tf32(kdec, m["kdect"]).transpose(-1, -2)  # [H, NC, K, C]
    dl_op = (
        dl if m["sdecay"] == "split3" else tf32(dl, m["sdecay"] if m["sdecay"] != "none" else P if False else "none")
    )
    S = torch.zeros(H, DK, DV)
    out = {}
    sc = m["scan_in"]
    for c in range(NC):
        diff = tf32(nkd[:, c], sc) @ tf32(S, m["sread"]) + tf32(vb[:, c], sc)  # nkd @ S + I @ v_beta
        vnew = tf32(t_inv[:, c], sc) @ tf32(diff, sc)
        if (
            m["sdecay"] == "split3"
        ):  # hi / lo split of both operands: ~fp32 accuracy for dl * S (three TF32 products in the same DST pass)
            s_hi, d_hi = tf32(S, "trunc"), tf32(dl[:, c], "trunc")
            decayed = (
                d_hi.unsqueeze(-1) * s_hi
                + d_hi.unsqueeze(-1) * tf32(S - s_hi, "trunc")
                + tf32(dl[:, c] - d_hi, "trunc").unsqueeze(-1) * s_hi
            )
        else:
            decayed = tf32(dl[:, c], m["sdecay"]).unsqueeze(-1) * tf32(S, m["sdecay"])
        if dst_trunc:
            decayed = tf32(decayed, "trunc")
        S = decayed * (1.0 - dl_eps) + tf32(kdec_t[:, c], sc) @ tf32(vnew, sc)
        if (c + 1) * CHUNK in snaps:
            out[(c + 1) * CHUNK] = S.clone()
    return out


def serial64(k, v, beta, g, snaps):
    """The exact serial gated delta rule in fp64 on the op-visible inputs (k raw, L2-normalised here): {n: state}."""
    k, v, beta, g = k.double(), v.double(), beta.double(), g.double()
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    state = torch.zeros(k.shape[0], DK, DV, dtype=torch.float64)
    decay = g.exp()
    out = {}
    for t in range(k.shape[1]):
        state *= decay[:, t][:, None, None]
        rem = torch.einsum("hkd,hk->hd", state, k[:, t])
        state += k[:, t][:, :, None] * ((v[:, t] - rem) * beta[:, t][:, None])[:, None, :]
        if t + 1 in snaps:
            out[t + 1] = state.clone()
    return out


def gain(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(a @ b / (b @ b))


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()))


def front(args, nmax):
    """q, k, v [32, T, 128] (bf16 values, as the conv op outputs them), g, beta [32, T] fp32 (as the gates produce them) of the 4 shards."""
    from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

    if args.mixer_in:
        x = torch.load(args.mixer_in, weights_only=False)["mixer_in_L0"][
            :nmax
        ].double()  # the exact SP4 mixer input rows (bf16)
    else:  # embeddings -> HC read (fp64, original weights); see gdn_state_gain_ref.py
        raise SystemExit("pass --mixer-in")
    unit = L.Unit(args.layer, Path(args.store))
    hid, HV, HK = D.HIDDEN, D.HEADS, D.QK_HEADS
    a_col, b_col = D.QKV_WIDTH + D.VALUE_WIDTH, D.QKV_WIDTH + D.VALUE_WIDTH + 32
    qs, ks, vs, gs, bs = [], [], [], [], []
    for c in range(4):
        gin = unit.torch("gdn_in", c).double().reshape(hid, -1)
        taps = unit.torch("gdn_conv_taps", c).double().reshape(4, -1)
        dt, nea = unit.torch("gdn_dt_bias", c).double().reshape(-1), unit.torch("gdn_neg_exp_A", c).double().reshape(-1)
        proj = (x @ gin).bfloat16().double()  # the prefill in-proj output is bf16
        pad = torch.cat([torch.zeros(3, D.QKV_WIDTH, dtype=torch.float64), proj[:, : D.QKV_WIDTH]])
        conv = F.silu(sum(pad[j : j + nmax] * taps[j] for j in range(4))).bfloat16()  # the conv op output is bf16
        qs.append(conv[:, : D.QK_WIDTH].reshape(nmax, HK, DK).repeat_interleave(HV // HK, dim=1))
        ks.append(conv[:, D.QK_WIDTH : 2 * D.QK_WIDTH].reshape(nmax, HK, DK).repeat_interleave(HV // HK, dim=1))
        vs.append(conv[:, 2 * D.QK_WIDTH :].reshape(nmax, HV, DV))
        gs.append((nea * F.softplus(proj[:, a_col : a_col + HV] + dt)).float())
        bs.append(torch.sigmoid(proj[:, b_col : b_col + HV]).float())
    q, k, v = (torch.cat(t, dim=1).permute(1, 0, 2).float().contiguous() for t in (qs, ks, vs))
    g, beta = (torch.cat(t, dim=1).permute(1, 0).contiguous() for t in (gs, bs))
    return q, k, v, g, beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--mixer-in", default=None, help="mixer_in_L0_n8192.pt of b6 (exact device layer-0 GDN input)")
    ap.add_argument("--ns", default="1024,2048,8192")
    ap.add_argument("--variants", default="")
    ap.add_argument(
        "--chunks", default="", help="comma list of chunk sizes to emulate with all_trunc (the stock op runs 32 only)"
    )
    ap.add_argument("--offsets", default="", help="comma list of g offsets to try with the all_trunc emulation")
    ap.add_argument("--store", default="/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")
    args = ap.parse_args()
    ns = sorted(int(x) for x in args.ns.split(","))
    nmax = ns[-1]
    t0 = time.time()
    cache = LOGS / f"gdn_emul_inputs_L{args.layer}_mixer_n{nmax}.pt"
    if cache.exists():
        q, k, v, g, beta = torch.load(cache)
    else:
        q, k, v, g, beta = front(args, nmax)
        torch.save((q, k, v, g, beta), cache)
    print("inputs", tuple(q.shape), round(time.time() - t0, 1), flush=True)
    ref = serial64(k, v, beta, g, set(ns))
    G0 = B6 / "integ/gdn_l0" if False else B6 / "gdn_l0"
    dev_pre = {
        n: torch.cat(
            [
                torch.load(G0 / f"state_n{n}_prefill_c4096.pt", weights_only=False)[f"gdn_state[{args.layer}]@{c}"]
                for c in range(4)
            ]
        )
        for n in ns
    }
    dev_orc = {
        n: torch.cat(
            [
                torch.load(G0 / f"state_n{n}_oracle.pt", weights_only=False)[f"gdn_state[{args.layer}]@{c}"]
                for c in range(4)
            ]
        )
        for n in ns
    }

    def per_chip(a, b):
        return [round(gain(a[c * 8 : (c + 1) * 8], b[c * 8 : (c + 1) * 8]), 4) for c in range(4)]

    def per_head(a, b):
        return torch.tensor([gain(a[h], b[h]) for h in range(a.shape[0])])

    print(
        "\n== device vs fp64 serial reference on the op-visible inputs (gain = <a,b>/<b,b>, per chip; per-head min / mean)"
    )
    for n in ns:
        for who, d in (("prefill", dev_pre[n]), ("oracle ", dev_orc[n])):
            hg = per_head(d, ref[n])
            print(
                f"n={n:5d} {who} chips {per_chip(d, ref[n])} head min {float(hg.min()):.4f} mean {float(hg.mean()):.4f} pcc {pcc(d, ref[n]):.5f}"
            )
        print(f"n={n:5d} prefill/oracle chips {per_chip(dev_pre[n], dev_orc[n])}")
    variants = {
        "exact": {},
        "all_trunc": dict(norm="trunc", prep="trunc", scan_in="trunc", state="trunc", kdect="trunc"),
        "all_rne": dict(norm="rne", prep="rne", scan_in="rne", state="rne", kdect="rne"),
        "decay_only_trunc": dict(sdecay="trunc"),
        "read_only_trunc": dict(sread="trunc"),
        "prep_only_trunc": dict(norm="trunc", prep="trunc", kdect="trunc"),
        "scan_in_only_trunc": dict(scan_in="trunc"),
        "all_trunc_but_decay_split3": dict(
            norm="trunc", prep="trunc", scan_in="trunc", sread="trunc", kdect="trunc", sdecay="split3"
        ),
        "decay_split3_only": dict(sdecay="split3"),
    }
    if args.variants:
        variants = {k_: variants[k_] for k_ in args.variants.split(",")}
    print(
        "\n== emulation vs fp64 reference (chip gains; head min/mean) and vs the DEVICE prefill (per-head gain correlation, max |diff|)"
    )
    for name, modes in variants.items():
        e = emulate(q, k, v, g, beta, modes, set(ns))
        for n in ns:
            hg, dg = per_head(e[n], ref[n]), per_head(dev_pre[n], ref[n])
            print(
                f"{name:28s} n={n:5d} chips {per_chip(e[n], ref[n])} head min {float(hg.min()):.4f} mean {float(hg.mean()):.4f} | corr(dev) {float(torch.corrcoef(torch.stack([hg, dg]))[0, 1]):.3f} max|d| {float((hg - dg).abs().max()):.4f} pcc(emu,dev) {pcc(e[n], dev_pre[n]):.5f}"
            )
    if args.offsets:
        print("\n== all_trunc emulation with g += c (the stock-op compensation): gain vs fp64 reference")
        modes = variants.get(
            "all_trunc", dict(norm="trunc", prep="trunc", scan_in="trunc", state="trunc", kdect="trunc")
        )
        for c_ in (float(x) for x in args.offsets.split(",")):
            e = emulate(q, k, v, g, beta, modes, set(ns), g_offset=c_)
            for n in ns:
                hg = per_head(e[n], ref[n])
                print(
                    f"g += {c_:.1e} n={n:5d} chips {per_chip(e[n], ref[n])} head min {float(hg.min()):.4f} mean {float(hg.mean()):.4f} max {float(hg.max()):.4f} pcc {pcc(e[n], ref[n]):.6f}"
                )
    for c_ in (int(x) for x in args.chunks.split(",") if x):
        e = emulate(
            q,
            k,
            v,
            g,
            beta,
            dict(norm="trunc", prep="trunc", scan_in="trunc", state="trunc", kdect="trunc"),
            set(ns),
            chunk=c_,
        )
        for n in ns:
            hg = per_head(e[n], ref[n])
            print(
                f"all_trunc chunk {c_:4d} n={n:5d} chips {per_chip(e[n], ref[n])} head min {float(hg.min()):.4f} mean {float(hg.mean()):.4f}"
            )
    # which heads: the deficit against the memory length
    hg8 = per_head(dev_pre[nmax], ref[nmax])
    mem = (-g.double().mean(1)).clamp_min(1e-9).reciprocal()  # tokens: 1 / mean(-g)
    order = torch.argsort(hg8)[:6]
    print(
        "\nworst device-prefill heads at n =",
        nmax,
        [(int(h), round(float(hg8[h]), 3), round(float(mem[h]), 0)) for h in order],
        "(head, gain, 1/mean|g| in tokens)",
    )
    print("corr(gain, log memory):", round(float(torch.corrcoef(torch.stack([hg8, mem.log()]))[0, 1]), 3))


if __name__ == "__main__":
    main()
