# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Active routed experts per chip (EP4, 64 whole experts per chip) for 1 vs 2 rows per user, from the DEVICE router's real top-8
(``route_idx`` in the b5 accuracy files, real text, teacher forced). CPU only, a few seconds.

rows per MoE call:  B x r  with r = 1 (plain) or 2 (consecutive positions t, t+1 of the same user = verify rows [x_n, draft]).
The moe_compute op costs 29.2 us + 3.97 us x A (b2-experts, EP4, A = active local experts), so E[A] is the whole MoE delta.
"""

import json
from pathlib import Path

import torch

ACC = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc")
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b6/mtp_routing.json")
FILES = [f"sw_base_{b}_28_40.pt" for b in ["main"] + [f"docs{i}" for i in range(8)]]
FILES += [f"sw_base_{b}_{s}.pt" for b in ("main", "docs0", "docs1") for s in ("0_17", "17_28")]
EXPERTS, CHIPS, PER = 256, 4, 64


def a_per_chip(idx):  # idx [T, 8] expert ids -> unique local experts per chip [4]
    seen = torch.zeros(EXPERTS, dtype=torch.bool)
    seen[idx.reshape(-1)] = True
    return seen.view(CHIPS, PER).sum(-1).float()


def main():
    cases = {"B32_r1": (32, 1), "B16_r1": (16, 1), "B16_r2": (16, 2), "B32_r2": (32, 2)}  # name -> (users, rows)
    acc = {c: dict(mean=[], busiest=[]) for c in cases}
    nlay = 0
    for f in FILES:
        d = torch.load(ACC / f, map_location="cpu", mmap=True, weights_only=False)
        for layer, ri in d["route_idx"].items():  # [S, 32, 8]
            nlay += 1
            for t in range(8, 62):
                for name, (u, r) in cases.items():
                    halves = [slice(0, u)] if u == 32 else [slice(0, 16), slice(16, 32)]  # both 16-user halves
                    for h in halves:
                        a = a_per_chip(ri[t : t + r, h].reshape(-1, 8))
                        acc[name]["mean"].append(a.mean().item())
                        acc[name]["busiest"].append(a.max().item())
    res = {"layers_x_files": nlay}
    for name, v in acc.items():
        m, b = torch.tensor(v["mean"]), torch.tensor(v["busiest"])
        res[name] = dict(
            tokens=cases[name][0] * cases[name][1], A_mean=m.mean().item(), A_busiest=b.mean().item(), n=len(m)
        )
    res["uniform_A_mean"] = {T: 256 * (1 - (1 - 8 / 256) ** T) / 4 for T in (16, 32, 64)}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
