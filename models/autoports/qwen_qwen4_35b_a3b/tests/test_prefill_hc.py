#!/usr/bin/env python3
"""tt/prefill_hc.py vs torch fp32 (layer-0 attn HC weights) and vs the current ttnn-op HC of tt/prefill.py; then
times at Tp=4096.  Run through tools/devjob.sh:  python -u tests/test_prefill_hc.py [--T 300] [--time 4096]"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, os.path.join(MODEL, "tt"))
sys.path.insert(0, MODEL)

from prefill_hc import PrefillHC  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import WeightLoader, load_hc  # noqa: E402

import ttnn  # noqa: E402


def stats(tt, ref):
    tt, ref = tt.double().flatten(), ref.double().flatten()
    a, b = tt - tt.mean(), ref - ref.mean()
    return dict(
        pcc=round(float(a @ b / (a.norm() * b.norm())), 6),
        gain=round(float(tt @ ref / (ref @ ref)), 5),
        rel=round(float((tt - ref).norm() / ref.norm()), 5),
        maxabs=float((tt - ref).abs().max()),
    )


def golden(L, pfx, h, y=None, inj=None, eps=1e-6):
    w = lambda n: L.raw(pfx + n).float()  # noqa: E731
    T = h.shape[0]
    if y is not None:
        h = (h.view(T, 4, 2048) + y[:, None, :] * inj[:, :, None]).reshape(T, 8192)
    xs = h.view(T, 4, 2048)
    xn = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)).reshape(T, 8192) * (1 + w("hc_norm.weight"))
    g = torch.nn.functional.silu(xn @ w("input_mix_weight_down.weight").T / 4)
    g = torch.sigmoid(g @ w("input_mix_weight_up.weight").T).view(T, 4, 2048)
    mixed = (g * xn.view(T, 4, 2048)).mean(1)
    injn = 2 * torch.sigmoid(xn @ w("block_inject_weight.weight").T / 4)
    return h, mixed, injn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--time", type=int, default=4096)
    a = ap.parse_args()
    md = open_q4_mesh()
    try:
        L = WeightLoader(md)
        c = L.cfg
        hc = load_hc(L, "layers.0.attn_hyper_connection.", "L0.attn_hc")
        P = PrefillHC(md, c, c.eps)
        rep = ttnn.ReplicateTensorToMesh(md)
        up = lambda t, dt: ttnn.from_torch(
            t.contiguous(),
            dtype=dt,
            layout=ttnn.TILE_LAYOUT,
            device=md,  # noqa
            mesh_mapper=rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
        T = a.T
        Tp = -(-T // 32) * 32
        torch.manual_seed(0)
        h = torch.randn(Tp, 8192) * torch.linspace(0.3, 4.0, 8192)
        y = torch.randn(Tp, 2048) * 2
        inj = torch.rand(Tp, 4) * 2
        inj4 = inj.repeat_interleave(32, dim=1)  # [Tp, 128]
        pfx = "layers.0.attn_hyper_connection."
        # 1) mix without combine
        hd = up(h.reshape(1, 1, Tp, 8192), ttnn.float32)
        mixed, injd = P.mix(hc, hd)
        _, gm, ginj = golden(L, pfx, h)
        r1 = stats(host(mixed)[0, 0], gm)
        r1i = stats(host(injd)[0, 0].reshape(Tp, 4, 32)[:, :, 0], ginj)
        print("mix:", r1, "inj:", r1i, flush=True)
        # 2) combine + mix (in place in h)
        hd = up(h.reshape(1, 1, Tp, 8192), ttnn.float32)
        mixed, injd = P.mix(
            hc, hd, up(y.reshape(1, 1, Tp, 2048), ttnn.float32), up(inj4.reshape(1, 1, Tp, 128), ttnn.float32)
        )
        gh, gm, ginj = golden(L, pfx, h, y, inj)
        hh = host(hd)[0, 0]
        exact = float((hh - gh).abs().max())
        r2 = stats(host(mixed)[0, 0], gm)
        print(f"combine h' maxabs vs fp32 torch {exact:.3e};", "mix:", r2, flush=True)
        # 3) combine only
        hd = up(h.reshape(1, 1, Tp, 8192), ttnn.float32)
        P.combine(hd, up(y.reshape(1, 1, Tp, 2048), ttnn.float32), up(inj4.reshape(1, 1, Tp, 128), ttnn.float32))
        print(f"combine-only maxabs {float((host(hd)[0, 0] - gh).abs().max()):.3e}", flush=True)
        ok = r1["pcc"] > 0.9999 and r2["pcc"] > 0.9999 and exact < 1e-4 and r1i["pcc"] > 0.9999
        print("PASS" if ok else "FAIL", flush=True)
        # timing
        Tt = a.time
        hd = up(torch.randn(1, 1, Tt, 8192), ttnn.float32)
        yd = up(torch.randn(1, 1, Tt, 2048), ttnn.float32)
        i4 = up(torch.rand(1, 1, Tt, 128), ttnn.float32)
        nwf, wdp = P.weights(hc)
        for it in range(3):
            ts = {}
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            xn = P.norm(hd, nwf, yd, i4)
            ttnn.synchronize_device(md)
            ts["norm"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            d = ttnn.matmul(xn, wdp, dtype=ttnn.float32, compute_kernel_config=P.cc_mm)
            ttnn.synchronize_device(md)
            ts["Wd"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            gin = ttnn.typecast(
                ttnn.silu(ttnn.multiply(ttnn.slice(d, [0, 0, 0, 0], [1, 1, Tt, 256]), 0.25)), ttnn.bfloat16
            )
            ttnn.synchronize_device(md)
            ts["silu"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            g = ttnn.matmul(gin, hc.Wu, dtype=ttnn.bfloat16, compute_kernel_config=P.cc_mm, activation="sigmoid")
            ttnn.synchronize_device(md)
            ts["Wu"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            P.prod(g, xn)
            ttnn.synchronize_device(md)
            ts["prod"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            P.combine(hd, yd, i4)
            ttnn.synchronize_device(md)
            ts["combine_only"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            P.mix(hc, hd, yd, i4)
            ttnn.synchronize_device(md)
            ts["mix_total"] = time.perf_counter() - t0
            print(f"[time T={Tt}] " + " ".join(f"{k} {v * 1e3:.3f}ms" for k, v in ts.items()), flush=True)
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
