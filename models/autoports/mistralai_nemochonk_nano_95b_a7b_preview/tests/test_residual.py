"""Device test of the fused wide-residual kernels (tt/residual.py) against an fp64 torch golden (ARCH.md §1), and
their time at T=8192 against the DRAM floors and the ttnn-op path.

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_residual [T,T,...] [--no-ttnn]

Cases (block 3's real coefficients and norm weights; X, u random):
  read1   h = read_mix(X)                       read2   h, u_sc = read_mix(X), read_sc(X)
  wr1     X <- write(X, u); g = read_ffn(X)     wr2     X <- write(X, u); h, u_sc = reads of the next block
  w       X <- write(X, u)
Bars: X rel err (L2, per stream) <= 1e-6; h PCC >= 0.99999, |gain - 1| < 1e-4 against the unrounded fp64 golden;
h vs the golden rounded to bf16 (nearest even): mismatches and max ulp reported; chip 1 == chip 0.
"""
import os
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import close_mesh, open_mesh, replicate
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.glue import read_factors, write_factors
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.residual import Norm, Streams, kernels

D = ckpt.D
BW = 480e9  # sustained DRAM bytes/s per chip (speed skill hardware.md)
FAIL = []


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-300))


def chips(t):
    return [ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(t)]


def golden_read(X, f, w):
    a = sum(c * x for c, x in zip(f, X))
    return a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + ckpt.EPS) * w


def check(name, cond, msg):
    print(f"  [{'ok' if cond else 'FAIL'}] {name}: {msg}", flush=True)
    if not cond:
        FAIL.append(f"{name}: {msg}")


def check_h(tag, dev, gold, T):
    """dev: per-chip [.., Tp, D] tensors; gold: fp64 [T, D]."""
    h = dev[0].reshape(-1, D)[:T].double()
    p = pcc(h, gold)
    gain = float((h * gold).sum() / (gold * gold).sum())
    ref16 = gold.float().to(torch.bfloat16)
    d16 = dev[0].reshape(-1, D)[:T].to(torch.bfloat16)
    ulp = (d16.view(torch.int16).int() - ref16.view(torch.int16).int()).abs()
    mism = int((ulp != 0).sum())
    same = all(torch.equal(dev[0], d) for d in dev[1:])
    rn = h.norm(dim=-1) / gold.norm(dim=-1)  # per-row scale (the norm's rsqrt): bias and spread
    check(f"{tag} h", p >= 0.99999 and abs(gain - 1) < 1e-4 and same and torch.isfinite(h).all(),
          f"pcc {p:.7f} gain-1 {gain - 1:+.2e} vs bf16-RNE golden: {mism}/{ulp.numel()} differ, max {int(ulp.max())} ulp; "
          f"row scale mean-1 {float(rn.mean()) - 1:+.1e} std {float(rn.std()) if T > 1 else 0:.1e}; chips equal {same}")


def check_x(tag, xs, gold, T):
    worst = 0.0
    same = True
    for s in range(3):
        dv = chips(xs[s])
        x = dv[0].reshape(-1, D)[:T].double()
        rel = float((x - gold[s]).norm() / gold[s].norm())
        worst = max(worst, rel)
        same = same and all(torch.equal(dv[0], d) for d in dv[1:])
    check(f"{tag} X", worst <= 1e-6 and same, f"max rel err (L2) {worst:.2e}; chips equal {same}")


def floor_bytes(T, nr, write, ub=2):
    x = T * D * 4
    return 3 * x * (2 if write else 1) + (T * D * ub if write else 0) + nr * T * D * 2


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    Ts = [int(t) for t in (args[0] if args else "32,77,8192").split(",")]
    with_ttnn = "--no-ttnn" not in sys.argv
    blk = ckpt.blocks()[3]
    assert blk.ffn == "moe"
    m = f"layers.{blk.mixer_sub}."
    nxt = f"layers.{ckpt.blocks()[4].mixer_sub}."
    f_mix = read_factors(m + "attention_connection.reader.read_logit")
    f_sc = read_factors(m + "shortcut_moe_reader.read_logit")
    f_ffn = read_factors(m + "ffn_connection.reader.read_logit")
    f_nmix = read_factors(nxt + "attention_connection.reader.read_logit")
    f_nsc = read_factors(nxt + "shortcut_moe_reader.read_logit")
    wmix = write_factors(m + "attention_connection.")
    g = {k: ckpt.vec(n).double() for k, n in (("mix", m + "attention_norm.weight"), ("sc", m + "shortcut_moe_pre_norm.weight"),
                                               ("ffn", m + "ffn_norm.weight"), ("nmix", nxt + "attention_norm.weight"),
                                               ("nsc", nxt + "shortcut_moe_pre_norm.weight"))}
    print("factors mix", f_mix, "sc", f_sc, "ffn", f_ffn, "write", wmix, flush=True)
    mesh = open_mesh()
    try:
        N = {k: Norm(mesh, n) for k, n in (("mix", m + "attention_norm.weight"), ("sc", m + "shortcut_moe_pre_norm.weight"),
                                            ("ffn", m + "ffn_norm.weight"), ("nmix", nxt + "attention_norm.weight"),
                                            ("nsc", nxt + "shortcut_moe_pre_norm.weight"))}
        if "--tune" in sys.argv:  # T=8192 time per (cores per bank, chunk, buffers) for wr2 / read1
            from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.residual import ResidualKernels

            T = 8192
            gen = torch.Generator().manual_seed(2)
            xs = [replicate(mesh, (torch.randn(T, D, generator=gen) * 0.5).reshape(1, 1, T, D), dtype=ttnn.float32)
                  for _ in range(3)]
            ut = replicate(mesh, torch.randn(1, 1, T, D, generator=gen), dtype=ttnn.bfloat16)
            rd2 = [(f_nmix, N["nmix"]), (f_nsc, N["nsc"])]
            for cfg in [c.split("/") for c in os.environ.get("NEMO_TUNE", "13/4/3,8/4/3,6/4/3,4/4/3,13/2/3,13/6/2,13/4/4").split(",")]:
                pb, ch, nbuf = (int(v) for v in cfg[:3])
                noc = cfg[3] if len(cfg) > 3 else "auto"
                abl = int(cfg[4]) if len(cfg) > 4 else 0  # ablation bits (resid_common.h ABL)
                wlag = int(cfg[5]) if len(cfg) > 5 else None
                kk = ResidualKernels(mesh, per_bank=pb, chunk=ch, nbuf=nbuf, read_noc=noc, abl=abl, wlag=wlag)
                line = []
                for name, call, nr, wr in (("wr2", lambda: kk(xs, u=ut, w=wmix, reads=rd2), 2, True),
                                           ("read1", lambda: kk(xs, reads=rd2[:1]), 1, False),
                                           ("w", lambda: kk(xs, u=ut, w=wmix), 0, True)):
                    for o in call():
                        ttnn.deallocate(o)
                    ttnn.synchronize_device(mesh)
                    t0 = time.time()
                    keep = [call() for _ in range(10)]
                    ttnn.synchronize_device(mesh)
                    dt = (time.time() - t0) / 10
                    for ks in keep:
                        for o in ks:
                            ttnn.deallocate(o)
                    fl = floor_bytes(T, nr, wr) / BW
                    line.append(f"{name} {dt * 1e3:.3f} ms ({fl / dt:.2f} of floor)")
                print(f"TUNE per_bank {pb} chunk {ch} nbuf {nbuf} read noc {noc} abl {abl} wlag {kk.wlag} ({len(kk.cores)} cores): " + "; ".join(line), flush=True)
            return
        K = kernels(mesh)
        from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.residual import DECODE_RESERVED, L1_TOP
        lim = L1_TOP - DECODE_RESERVED
        for nr in (0, 1, 2):
            for wr in (False, True):
                for uf in ((False, True) if wr else (False,)):
                    if nr == 0 and not wr:
                        continue
                    end = K.cb_end(nr, wr, uf)
                    check(f"L1 nr={nr} write={int(wr)} u_fp32={int(uf)}", end <= lim,
                          f"static CBs end at {end} B ({end / 1024:.0f} KB), limit L1_top - 320 KB = {lim} B "
                          f"(margin {(lim - end) / 1024:.0f} KB)")
        print(f"kernels: {len(K.cores)} cores, {K.NG} groups x {K.G} banks, {K.ncol} column tiles per core, "
              f"chunk {K.B} x {K.nbuf}", flush=True)
        cases = {
            "read1": (None, [(f_mix, "mix")]),
            "read2": (None, [(f_mix, "mix"), (f_sc, "sc")]),
            "wr1": (wmix, [(f_ffn, "ffn")]),
            "wr2": (wmix, [(f_nmix, "nmix"), (f_nsc, "nsc")]),
            "w": (wmix, []),
        }
        for T in Ts:
            print(f"T={T}", flush=True)
            gen = torch.Generator().manual_seed(T)
            X = [torch.randn(T, D, generator=gen) * sc for sc in (1.0, 4.0, 0.25)]
            X[1][:, ::7] *= 30.0  # outlier channels, as in a real residual
            u = (torch.randn(T, D, generator=gen) * 2.0).bfloat16().float()
            Xd = [x.double() for x in X]
            ud = u.double()
            res = {}
            for name, (w, reads) in cases.items():
                xs = [replicate(mesh, x.reshape(1, 1, T, D), dtype=ttnn.float32) for x in X]
                ut = replicate(mesh, u.reshape(1, 1, T, D), dtype=ttnn.bfloat16) if w is not None else None
                st = Streams(xs, backend="fused")
                rd = [(f, N[n]) for f, n in reads]
                if w is not None:
                    outs = st.write_read(w, ut, rd)
                    Xg = [x * w.ret[s] + ud * w.wr[s] for s, x in enumerate(Xd)]
                else:
                    outs = st.reads(rd)
                    Xg = Xd
                ttnn.synchronize_device(mesh)
                for (f, n), o in zip(reads, outs):
                    check_h(f"{name}/{n}", chips(o), golden_read(Xg, f, g[n]), T)
                if w is not None:
                    check_x(name, st.xs, Xg, T)
                if T > 64 and T <= 128 and reads:  # row invariance: rows 64.. as their own (chunked) call
                    lo = 64
                    xs3 = [replicate(mesh, x[lo:].reshape(1, 1, T - lo, D), dtype=ttnn.float32) for x in X]
                    ut3 = (replicate(mesh, u[lo:].reshape(1, 1, T - lo, D), dtype=ttnn.bfloat16)
                           if w is not None else None)
                    st3 = Streams(xs3, backend="fused")
                    outs3 = st3.write_read(w, ut3, rd) if w is not None else st3.reads(rd)
                    same = all(torch.equal(chips(o3)[0].reshape(-1, D)[: T - lo], chips(o)[0].reshape(-1, D)[lo:T])
                               for o, o3 in zip(outs, outs3))
                    if w is not None:
                        same = same and all(torch.equal(chips(a)[0].reshape(-1, D)[: T - lo],
                                                        chips(b_)[0].reshape(-1, D)[lo:T])
                                            for a, b_ in zip(st3.xs, st.xs))
                    check(f"{name} chunk", same, f"rows {lo}..{T} computed alone == the same rows of the T={T} call "
                          "(bitwise; chunked prefill sees the same residual math)")
                    for t in st3.xs + outs3 + ([ut3] if ut3 is not None else []):
                        ttnn.deallocate(t)
                if with_ttnn and T <= 128:  # the op-by-op path on the same inputs, same metrics (reference only)
                    xs2 = [replicate(mesh, x.reshape(1, 1, T, D), dtype=ttnn.float32) for x in X]
                    st2 = Streams(xs2, backend="ttnn")
                    outs2 = st2.write_read(w, ut, rd) if w is not None else st2.reads(rd)
                    for (f, n), o in zip(reads, outs2):
                        h = chips(o)[0].reshape(-1, D)[:T].double()
                        gg = golden_read(Xg, f, g[n])
                        print(f"    (ttnn path {name}/{n}: pcc {pcc(h, gg):.7f} gain-1 "
                              f"{float((h * gg).sum() / (gg * gg).sum()) - 1:+.2e})", flush=True)
                # timing
                if T >= 1024:
                    it = 10
                    run = (lambda: st.write_read(w, ut, rd)) if w is not None else (lambda: st.reads(rd))
                    for o in run():
                        ttnn.deallocate(o)
                    ttnn.synchronize_device(mesh)
                    t0 = time.time()
                    keep = [run() for _ in range(it)]
                    t1 = time.time()
                    ttnn.synchronize_device(mesh)
                    t2 = time.time()
                    for ks in keep:
                        for o in ks:
                            ttnn.deallocate(o)
                    dt = (t2 - t0) / it
                    fl = floor_bytes(T, len(reads), w is not None) / BW
                    line = f"{dt * 1e3:.3f} ms (floor {fl * 1e3:.3f} ms, {fl / dt:.2f} of floor; host {(t1 - t0) / it * 1e3:.3f} ms/call)"
                    if with_ttnn:
                        xs2 = [replicate(mesh, x.reshape(1, 1, T, D), dtype=ttnn.float32) for x in X]
                        st2 = Streams(xs2, backend="ttnn")
                        run2 = (lambda: st2.write_read(w, ut, rd)) if w is not None else (lambda: st2.reads(rd))
                        for o in run2():
                            ttnn.deallocate(o)
                        ttnn.synchronize_device(mesh)
                        t0 = time.time()
                        for _ in range(it):
                            for o in run2():
                                ttnn.deallocate(o)
                        ttnn.synchronize_device(mesh)
                        dt2 = (time.time() - t0) / it
                        line += f"; ttnn path {dt2 * 1e3:.3f} ms ({dt2 / dt:.1f}x)"
                        for x in st2.xs:
                            ttnn.deallocate(x)
                    res[name] = dt
                    print(f"  TIME T={T} {name}: {line}", flush=True)
                for x in st.xs:
                    ttnn.deallocate(x)
                for o in outs:
                    ttnn.deallocate(o)
                if ut is not None:
                    ttnn.deallocate(ut)
        print("RESULT", "PASS" if not FAIL else f"FAIL ({len(FAIL)}): " + "; ".join(FAIL), flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
