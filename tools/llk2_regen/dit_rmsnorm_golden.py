# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Judge saved dit_rmsnorm compare outputs (compare.py kernel --save) against a float64 torch golden.

Usage: python tools/llk2_regen/dit_rmsnorm_golden.py <case> <saved.pt> [<other saved.pt> ...]

Rebuilds the case's inputs (tools/llk2_regen/compare/cases/dit_rmsnorm.py, seed 42) and prints, for side a (1.0) and
side b (2.0) of every file, pcc / max_rel against the golden, and a vs b across files (e.g. 1.0 Ivan vs 1.0 stock).
Used to tell whether 1.0 built with one compiler is itself right before judging 2.0 against it.
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "compare"))
from cmp_inputs import generate  # noqa: E402
from cmp_metrics import compute_metrics  # noqa: E402

H, HEADS, EPS, SEED = 2560, 20, 1e-6, 42


def golden(case):
    ring = case.startswith("ring")
    rope = "_rope_" in case
    n = int(case.rsplit("_", 1)[1])
    cols = 2 if ring else 1
    ht = H * cols
    x = generate({"shape": [1, 1, n, ht], "dist": "activation"}, SEED, 0)
    w = 1.0 + generate({"shape": [1, ht], "dist": "normal", "params": {"mean": 0.0, "std": 0.1}}, SEED, 1)
    x = x.to(torch.bfloat16).double()
    w = w.to(torch.bfloat16).double()
    y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * w
    hd = ht // (HEADS * cols)
    y = y.reshape(1, n, HEADS * cols, hd).permute(0, 2, 1, 3)  # [1, heads, n, hd]
    if rope:
        ang = generate({"shape": [1, 1, n, 128], "dist": "uniform", "params": {"lo": -math.pi, "hi": math.pi}}, SEED, 2)
        cos, sin = torch.cos(ang).double(), torch.sin(ang).double()
        rot = torch.empty_like(y)
        rot[..., 0::2] = -y[..., 1::2]
        rot[..., 1::2] = y[..., 0::2]
        y = y * cos + rot * sin
    if not ring:
        return y.unsqueeze(0)
    # Mesh 2x2, the hidden dim sharded over mesh columns: device (r, c) holds heads [c*20, c*20+20).
    per = [y[:, c * HEADS : (c + 1) * HEADS] for c in range(cols)]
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
    keys = [k for k in sides if k.endswith(":a")]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            m = compute_metrics(sides[keys[i]], sides[keys[j]])
            print(
                f"{keys[i]} vs {keys[j]}: pcc={m['pcc']:.7f} max_rel={m['max_rel']:.4g} bit_exact={bool(torch.equal(sides[keys[i]], sides[keys[j]]))}"
            )


if __name__ == "__main__":
    main()
