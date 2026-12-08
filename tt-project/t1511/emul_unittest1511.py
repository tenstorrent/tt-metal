#!/usr/bin/env python3
"""Task 1511: the device unit test of job 188 (test_lazy_ring_sdpa.py, shape sq1_q32_k128, data accept) replayed in
the CPU emulation, to read which rounding of the accepted step's in-place add the device result fits:
  device log: pcc(exact,lazy)=0.999614 max_abs_diff=0.00634766 max|exact|=0.283203 differing 3888844/4194304
              pcc(torch,exact)=0.999713 pcc(torch,lazy)=0.999739
Same seed and draw order as the test, so Q/K/V are the test's own tensors."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emul1511 as E  # noqa: E402
import temporal1511 as T  # noqa: E402

NHQ, LOCAL, QC, KC, RING, D, SEED = 8, 512, 32, 128, 8, 128, 1234
NAMES = ["exact", "lazy as built", "lazy, in-place add truncates", "lazy f32 slots, bf16 reads"]


def pcc(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / torch.sqrt((a * a).sum() * (b * b).sum()))


def main():
    sq = LOCAL * RING
    torch.manual_seed(SEED)
    q = torch.randn(1, NHQ, sq, D, dtype=torch.bfloat16)[0].float()
    k = torch.randn(1, NHQ, sq, D, dtype=torch.bfloat16)[0].float()
    v = torch.randn(1, NHQ, sq, D, dtype=torch.bfloat16)[0].float()
    scale = 1.0 / D**0.5
    cfg = {
        "scale": scale,
        "scale_alpha": E.f32_upper16(scale),
        "fast_a_scaled": E.f32(E.f32(E.FAST_A) * scale),
        "thr": E.f32_upper16(E.f32(E.f32(16.0 * E.LN2) / scale)),
        "thr28": 28.0 * E.LN2 / scale,
        "exp": "fast",
        "round": "nearest",
        "mm_acc": "tile",
        "oct": scale / E.LN2,
    }
    k_all = k.reshape(NHQ, RING, LOCAL, D)
    v_all = v.reshape(NHQ, RING, LOCAL, D)
    outs = {n: [] for n in NAMES}
    for dev in range(RING):
        steps = E.k_steps(E.ring_order(dev, RING, "ring"), LOCAL, KC, sq)
        o, _ = T.run_grid(q[:, dev * LOCAL : (dev + 1) * LOCAL], k_all, v_all, steps, cfg, NAMES, QC, f"dev {dev}")
        for n in NAMES:
            outs[n].append(o[n])
    outs = {n: torch.cat(x, dim=1) for n, x in outs.items()}
    ref = torch.softmax((q.double() @ k.double().transpose(-1, -2)) * scale, dim=-1) @ v.double()
    ex = outs["exact"]
    print(f"max|exact| = {float(ex.abs().max()):.6g} (device 0.283203)")
    for n in NAMES:
        o = outs[n]
        d = (ex - o).abs()
        gain = float((o.double() * ref).sum() / ref.pow(2).sum())
        print(
            f"{n}: pcc(exact,this)={pcc(ex, o):.6f} max_abs_diff={float(d.max()):.6g} "
            f"differing={int((d > 0).sum())}/{d.numel()} pcc(float64,this)={pcc(ref, o):.6f} gain on float64={gain:.4f} "
            f"rel rms err={float((o.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()):.4f}"
        )


if __name__ == "__main__":
    main()
