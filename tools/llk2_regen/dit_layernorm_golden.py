# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Judge saved dit_layernorm compare outputs (compare.py kernel --save) against a float64 torch golden.

Usage: python tools/llk2_regen/dit_layernorm_golden.py <case> <saved.pt> [<other saved.pt> ...]

Rebuilds the case's inputs (tools/llk2_regen/compare/cases/dit_layernorm.py, seed 42) and prints, for side a (1.0)
and side b (2.0) of every file, pcc / max_rel against the golden, and a vs b across files (e.g. 1.0 Ivan vs 1.0
stock). Used to tell whether 1.0 built with one compiler is itself right before judging 2.0 against it.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "compare"))
from cmp_inputs import generate  # noqa: E402
from cmp_metrics import compute_metrics  # noqa: E402

H, EPS, SEED = 2560, 1e-6, 42


def golden(case):
    parts = case.split("_")
    form, n = parts[-2], parts[-1]
    shift = parts[2] if parts[1] == "shift" else None
    ring = case.startswith("ring")
    n = int(n)
    cols = 2 if ring else 1
    ht = H * cols
    fp32_aff = form in ("f32aff", "f32out")
    aff_shape = [1, 1, 1, ht] if fp32_aff else [1, ht]
    x = generate({"shape": [1, 1, n, ht], "dist": "activation"}, SEED, 0)
    w = 1.0 + generate({"shape": aff_shape, "dist": "normal", "params": {"mean": 0.0, "std": 0.1}}, SEED, 1)
    b = generate({"shape": aff_shape, "dist": "normal", "params": {"mean": 0.0, "std": 0.1}}, SEED, 2)
    if shift == "flat":  # as the case file: float32 on the host, then bf16 on the device
        x = 1.0 + 0.01 * x
        x[..., H:] += 1.0
    elif shift == "rows":
        m_r = 3.0 * generate({"shape": [1, 1, n, 1], "dist": "normal", "params": {"mean": 0.0, "std": 1.0}}, SEED, 3)
        d_r = 2.0 * generate({"shape": [1, 1, n, 1], "dist": "normal", "params": {"mean": 0.0, "std": 1.0}}, SEED, 4)
        x = x + m_r
        x[..., H:] = 2.0 * x[..., H:] - m_r + d_r
    x = x.to(torch.bfloat16).double().reshape(n, ht)
    aff = torch.float32 if fp32_aff else torch.bfloat16
    w = w.to(aff).double().reshape(1, ht)
    b = b.to(aff).double().reshape(1, ht)
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    y = (x - mean) * torch.rsqrt(var + EPS) * w + b
    if not ring:
        return y.reshape(1, 1, n, ht)
    # Mesh 2x2, the hidden dim sharded over mesh columns: device (r, c) holds columns [c*H, (c+1)*H).
    per = [y[:, c * H : (c + 1) * H].reshape(1, 1, n, H) for c in range(cols)]
    return torch.stack([per[d % cols] for d in range(4)])


def main():
    case, files = sys.argv[1], sys.argv[2:]
    g = golden(case)
    sides = {}
    for f in files:
        d = torch.load(f)
        for s in ("a", "b"):
            t = dict(d[s])["out0"].double().reshape(g.shape)
            sides[f"{Path(f).parent.name}:{s}"] = t
            m = compute_metrics(g, t)
            print(
                f"{Path(f).parent.name} {s} vs golden: pcc={m['pcc']:.7f} max_rel={m['max_rel']:.4g} max_abs={m['max_abs']:.4g}"
            )
    keys = list(sides)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            print(
                f"{keys[i]} vs {keys[j]}: bit_exact={bool(torch.equal(sides[keys[i]], sides[keys[j]]))} "
                f"max_abs={(sides[keys[i]] - sides[keys[j]]).abs().max().item():.4g}"
            )


if __name__ == "__main__":
    main()
