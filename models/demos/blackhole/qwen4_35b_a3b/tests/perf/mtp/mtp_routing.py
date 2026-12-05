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
    """Cases (users, rows) -> E[A] mean/busiest chip.  Users are the 32 chains split into disjoint groups of ``u`` (<= 8 groups);
    rows r = consecutive positions t..t+r-1 of the same user (verify rows; r = 3 is the k = 2 case).  ``dead`` cases = u live users + ONE
    extra independent token (dead rows that all repeat one token route identically, so they add one token's experts)."""
    cases = {}
    for u in (1, 2, 4, 8, 16, 32):
        for r in {4: range(1, 9), 8: range(1, 5), 16: range(1, 3)}.get(
            u, (1, 2, 3)
        ):  # rows per user up to 32 / u (one tile)
            cases[f"B{u}_r{r}"] = (u, r, 0)
    for u in (3, 5, 6, 10, 12, 20, 24, 28):  # independent tokens (tree siblings / extra rows of different users)
        cases[f"B{u}_r1"] = (u, 1, 0)
        if u < 32:
            cases[f"B{u}_r1_deadtok"] = (u + 1, 1, 0)
            cases[f"B{u}_r2_deadtok"] = (u + 1, 1, 0)  # placeholder key, replaced below
    cases = {k: v for k, v in cases.items() if not k.endswith("r2_deadtok")}
    acc = {c: dict(mean=[], busiest=[]) for c in cases}
    nlay = 0
    for f in FILES:
        d = torch.load(ACC / f, map_location="cpu", mmap=True, weights_only=False)
        for layer, ri in d["route_idx"].items():  # [S, 32, 8]
            nlay += 1
            for t in range(8, 60):
                for name, (u, r, _) in cases.items():
                    groups = [slice(g * u, (g + 1) * u) for g in range(min(32 // u, 8))] if u <= 32 else [slice(0, 32)]
                    if name.endswith("deadtok") and u <= 32:
                        groups = [slice(g * u, (g + 1) * u) for g in range(min(32 // u, 8))]
                    for h in groups:
                        a = a_per_chip(ri[t : t + r, h].reshape(-1, 8))
                        acc[name]["mean"].append(a.mean().item())
                        acc[name]["busiest"].append(a.max().item())
    res = {"layers_x_files": nlay}
    for name, v in acc.items():
        m, b = torch.tensor(v["mean"]), torch.tensor(v["busiest"])
        u, r, _ = cases[name]
        res[name] = dict(tokens=u * r, A_mean=m.mean().item(), A_busiest=b.mean().item(), n=len(m))
    res["uniform_A_mean"] = {T: 256 * (1 - (1 - 8 / 256) ** T) / 4 for T in (1, 2, 4, 8, 16, 32, 64, 96)}
    OUT.write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {k: (round(v["A_busiest"], 2) if isinstance(v, dict) and "A_busiest" in v else v) for k, v in res.items()}
        )
    )


if __name__ == "__main__":
    main()
