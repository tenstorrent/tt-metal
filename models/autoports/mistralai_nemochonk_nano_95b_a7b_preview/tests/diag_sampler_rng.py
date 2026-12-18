"""Device diagnostic (device job): are the sampler's draws iid when each row's seed advances by 1 per step (as the
generator does: request seed + position)? 32 rows share one distribution (48 tokens with logits 0..-5 over all four
vocab shards, T=1, k=32 -> the top 32), 200 steps per mode:
  sequential  seeds 1000+7919*r, +1 per step (ttnn.plus_one, as in test_sampler_card / the generator)
  random      fresh random seeds every step
Reports chi-square of the pooled histogram vs the host distribution (31 dof) and the worst per-token z.
  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.diag_sampler_rng
"""
from __future__ import annotations

import math

import torch

import ttnn

from ..tt.common import close_mesh, open_mesh
from .test_sampler_card import ROWS, V, Harness, host_dist, pack


def run(h, mode, steps=200, flat=False, min_p=0.0, k=32):
    x = torch.full((ROWS, V), -30.0)
    idx = torch.arange(48) * (V // 48) + 11
    x[:, idx] = torch.zeros(48) if flat else torch.linspace(0.0, -5.0, 48)
    if flat:
        x[:, idx[32:]] = -30.0  # exactly 32 equal candidates: uniform
    h.set_logits(x)
    h.s.update_grammar_bitmask(pack(torch.ones(ROWS, V, dtype=torch.bool)))
    h.set_params([k] * ROWS, [1.0] * ROWS, [1.0] * ROWS, [min_p] * ROWS, [1000 + 7919 * r for r in range(ROWS)])
    dist = host_dist(x[0].to(torch.bfloat16).float(), 1.0, min(k, 32), 1.0, min_p, None)
    g = torch.Generator().manual_seed(5)
    draws = []
    for _ in range(steps):
        if mode == "random":
            seeds = torch.randint(0, 2**31 - 1, (ROWS,), generator=g, dtype=torch.int64).to(torch.int32)
            host = ttnn.from_torch(seeds, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(h.mesh))
            ttnn.copy_host_to_device_tensor(host, h.s.seeds_tt_tensor)
        t = h.sample(grammar=True)
        draws.append(t[:ROWS].clone())
    d = torch.stack(draws)  # [steps, rows]
    n = d.numel()
    chi2, worst = 0.0, 0.0
    rank = {int(t): i for i, t in enumerate(idx)}
    rows = []
    for tok, q in dist.items():
        c = int((d == tok).sum())
        chi2 += (c - n * q) ** 2 / (n * q)
        z = (c - n * q) / math.sqrt(n * q * (1 - q))
        worst = max(worst, abs(z))
        rows.append((rank[tok], round(n * q, 1), c, round(z, 2)))
    tag = f"{mode}{' flat' if flat else ''} min_p={min_p} k={k}"
    print(f"TOKENS {tag} (rank, expected, observed, z): {sorted(rows)}", flush=True)
    same_next = float((d[1:] == d[:-1]).float().mean())
    exp_same = sum(q * q for q in dist.values())
    # rows started from different seeds: do two rows repeat each other shifted in time?
    print(f"RESULT {tag}: n={n} chi2={chi2:.1f} (31 dof: mean 31, p=0.001 at 61.1) worst z={worst:.2f}; "
          f"P(next draw == this draw)={same_next:.4f} (iid {exp_same:.4f})", flush=True)


def raw_p(h):
    """Harness.set_params maps top_p >= 1 to 2.0 (as tt/generator.py); --raw-p sends p unchanged to TTSampling, to check
    TTSampling.reset_params' own mapping (TT_SAMPLING_TOP_P_ONE_NO_CUT)."""
    s = h.s
    orig = s.reset_params

    def reset_params(k, p, temp, **kw):
        return orig(k=k, p=torch.where(torch.as_tensor(p) == 2.0, 1.0, torch.as_tensor(p)), temp=temp, **kw)

    s.reset_params = reset_params


def main():
    import sys

    mesh = open_mesh()
    try:
        h = Harness(mesh, cand=32)
        if "--raw-p" in sys.argv:
            raw_p(h)
        run(h, "random")
        run(h, "random", min_p=0.005)
        run(h, "random", min_p=0.005, k=V)
        run(h, "sequential", min_p=0.005)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
