#!/usr/bin/env python3
"""Per-program device time of the fused prefill HC mix (tt/prefill_hc.py) vs the default ttnn chain, per Tp:
norm(+combine) program, Wd' matmul, prod program; and the base hc_mix + hc_combine. Synchronized, best of N.
Run through tools/devjob.sh: python -u tests/bench_hc.py [--tp 128,4096]"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill import Qwen4Prefill, Qwen4State  # noqa: E402
from prefill_hc import PrefillHC  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402


def timeit(md, f, n=5):
    best = 1e9
    for _ in range(n):
        ttnn.synchronize_device(md)
        t = time.perf_counter()
        r = f()
        ttnn.synchronize_device(md)
        best = min(best, time.perf_counter() - t)
    return best * 1e3, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", default="128,4096")
    a = ap.parse_args()
    md = open_q4_mesh()
    try:
        W = Qwen4Weights(md)
        W.load_all(verbose=False)
        st = Qwen4State(md, W.cfg, num_blocks=8, max_blocks_per_user=8)
        P = Qwen4Prefill(md, W, st)
        hcp = PrefillHC(md, W.cfg, W.cfg.eps)
        hc = W.layers[0].attn_hc
        rep = ttnn.ReplicateTensorToMesh(md)
        for Tp in [int(x) for x in a.tp.split(",")]:
            up = lambda t, dt: ttnn.from_torch(  # noqa: E731
                t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            h = up(torch.randn(1, 1, Tp, 8192), ttnn.float32)
            y = up(torch.randn(1, 1, Tp, 2048) * 0.1, ttnn.float32)
            nwf, wdp = hcp.weights(hc)
            xn = hcp.norm(h, nwf)
            d = ttnn.matmul(
                xn, wdp, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=hcp.cc_mm
            )
            t_norm, _ = timeit(md, lambda: hcp.norm(h, nwf))
            t_normc, _ = timeit(md, lambda: hcp.norm(h, nwf, y, d))
            t_mm, _ = timeit(
                md,
                lambda: ttnn.matmul(
                    xn, wdp, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=hcp.cc_mm
                ),
            )
            t_prod, _ = timeit(md, lambda: hcp.prod(d, hc.Wu, xn))
            t_mix, _ = timeit(md, lambda: hcp.mix(hc, h, y, d))
            t_base_mix, (_, inj) = timeit(md, lambda: P.hc_mix(hc, h))
            t_base_comb, _ = timeit(md, lambda: P.hc_combine(h, y, inj))
            # numerics vs the ttnn chain on the same h (no pending combine)
            host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
            m_hc, d_hc = hcp.mix(hc, h)
            m_b, inj_b = P.hc_mix(hc, h)
            mh, mb_ = host(m_hc), host(m_b)
            rel = ((mh - mb_).norm() / mb_.norm()).item()
            ib = host(inj_b)[..., :4]
            ih = 2 * torch.sigmoid(host(d_hc)[..., 256::32][..., :4] / 4)
            reli = ((ih - ib).norm() / ib.norm()).item()
            bfr = ((mb_.bfloat16().float() - mb_).norm() / mb_.norm()).item()
            print(
                f"[hc-num] Tp={Tp} xn {hcp.xn_dt} sq {hcp.sq_dt}: mixed rel err vs ttnn chain {rel:.3e} "
                f"(bf16 rounding of the chain's own output: {bfr:.3e}), inj rel err {reli:.3e}",
                flush=True,
            )
            # both vs an exact (fp64) mix on the same inputs and the same stored weights
            c = W.cfg
            H = c.hidden
            hh = host(h)[0, 0].double()
            nw = torch.cat([host(hc.nw_s[k]).reshape(-1)[:H].double() for k in range(c.hc)])
            hs = hh.view(Tp, c.hc, H)
            xr = (hs * torch.rsqrt((hs * hs).mean(-1, keepdim=True) + c.eps)).reshape(Tp, -1) * nw
            dr = xr @ host(hc.Wd)[0, 0].double() if host(hc.Wd).dim() == 4 else xr @ host(hc.Wd).double()
            wu = host(hc.Wu)
            wu = (wu[0, 0] if wu.dim() == 4 else wu).double()
            gr = torch.sigmoid(torch.nn.functional.silu(dr[:, : c.hc_lowrank] / c.hc) @ wu)
            mr = (gr * xr).view(Tp, c.hc, H).sum(1) / c.hc
            hcp.rne = not hcp.rne
            m_alt = host(hcp.mix(hc, h)[0])
            t_alt, _ = timeit(md, lambda: hcp.mix(hc, h, y, d))
            hcp.rne = not hcp.rne
            print(
                f"[hc] Tp={Tp}: mix(+combine) rne={hcp.rne} {t_mix:.3f} ms, rne={not hcp.rne} {t_alt:.3f} ms",
                flush=True,
            )
            for nm, mm_ in (
                (f"fused rne={hcp.rne}", mh),
                (f"fused rne={not hcp.rne}", m_alt),
                ("chain", mb_),
                ("chain bf16 (as consumed: typecast before the matmul)", host(ttnn.typecast(m_b, ttnn.bfloat16))),
            ):
                e = mm_[0, 0].double().reshape(Tp, H) - mr
                print(
                    f"[hc-fp64] Tp={Tp} {nm}: rel err vs fp64 mix {(e.norm() / mr.norm()).item():.3e}, "
                    f"max |err| {e.abs().max().item():.3e} (max |ref| {mr.abs().max().item():.3e})",
                    flush=True,
                )
            ir = 2 * torch.sigmoid(dr[:, 256:260] / c.hc)
            for nm, ii in (("fused", ih), ("chain", ib)):
                e = ii[0, 0].double().reshape(Tp, -1) - ir
                print(f"[hc-fp64] Tp={Tp} {nm} inj: rel err {(e.norm() / ir.norm()).item():.3e}", flush=True)
            mb = Tp * 8192 * 4 / 2**20
            print(
                f"[hc] Tp={Tp}: fused norm {t_norm:.3f} ms, norm+combine {t_normc:.3f}, Wd' matmul {t_mm:.3f}, "
                f"prod {t_prod:.3f}, mix(+combine) {t_mix:.3f} | base hc_mix {t_base_mix:.3f}, hc_combine "
                f"{t_base_comb:.3f} | h {mb:.0f} MiB fp32 (read at 512 GB/s: {mb * 2**20 / 512e9 * 1e3:.3f} ms)",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
