# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Real-text expert coverage for PREFILL chunks (CPU only, seconds): how many of the 256 experts a chunk of N tokens activates, how many
of the 64 local experts the busiest EP4 chip activates, and how unbalanced the routed rows are across the 4 chips.

Source: the DEVICE router's top-8 (``route_idx`` [S=64 positions, 32 users, 8]) in the b5 accuracy files (real text, teacher forced), the same
files ``b6/mtp_routing.py`` used. A chunk is N tokens drawn (a) at random from the pool of 54 positions x 32 users of one layer ("mixed": decode-like
tokens from different documents) or (b) consecutively from ONE user (54 tokens max, "consecutive": what one prompt chunk looks like). The data
cannot show N > 1728 and the consecutive case stops at 54: larger N is extrapolated in prefill_cost_model.py with the fitted saturation curve.
Output: b6/prefill_routing.json
"""
import json
from pathlib import Path

import torch

ACC = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc")
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b6/prefill_routing.json")
FILES = [f"sw_base_{b}_28_40.pt" for b in ["main"] + [f"docs{i}" for i in range(8)]]
FILES += [f"sw_base_{b}_{s}.pt" for b in ("main", "docs0", "docs1") for s in ("0_17", "17_28")]
E, CHIPS, PER, K = 256, 4, 64, 8
NS = (16, 32, 54, 64, 128, 256, 512, 1024, 1728)
DRAWS = 3  # random draws per (layer, N)


def stats(idx):  # idx [n, 8] -> (unique total, unique per chip max, unique per chip mean, rows per chip max / mean)
    flat = idx.reshape(-1)
    seen = torch.zeros(E, dtype=torch.bool)
    seen[flat] = True
    uniq = seen.view(CHIPS, PER).sum(-1).float()
    rows = torch.bincount(flat // PER, minlength=CHIPS).float()
    return seen.sum().item(), uniq.max().item(), uniq.mean().item(), (rows.max() / rows.mean()).item()


def main():
    torch.manual_seed(0)
    acc = {f"mixed_{n}": [] for n in NS}
    acc["consecutive_54"] = []
    nlay = 0
    for f in FILES:
        d = torch.load(ACC / f, map_location="cpu", mmap=True, weights_only=False)
        for layer, ri in d["route_idx"].items():  # [S, 32, 8]
            nlay += 1
            pool = ri[8:62].reshape(-1, K).long()  # 54 x 32 = 1728 tokens
            for n in NS:
                for _ in range(DRAWS):
                    sel = torch.randperm(pool.shape[0])[:n]
                    acc[f"mixed_{n}"].append(stats(pool[sel]))
            for u in range(0, 32, 8):  # 4 users per layer, 54 consecutive positions each
                acc["consecutive_54"].append(stats(ri[8:62, u].long()))
    res = {
        "layers": nlay,
        "source": str(ACC),
        "note": "per layer-instance means; tuple = (unique of 256, busiest chip unique of 64, mean chip unique, busiest/mean rows)",
    }
    for k, v in acc.items():
        t = torch.tensor(v)
        res[k] = dict(
            n=len(v),
            uniq256=t[:, 0].mean().item(),
            A_busiest=t[:, 1].mean().item(),
            A_mean=t[:, 2].mean().item(),
            row_imb=t[:, 3].mean().item(),
        )
    res["uniform"] = {str(n): dict(uniq256=E * (1 - (1 - K / E) ** n)) for n in NS}
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict) and "A_busiest" in v:
            print(
                f"{k:16s} uniq256 {v['uniq256']:6.1f}  A_busiest {v['A_busiest']:5.1f}  A_mean {v['A_mean']:5.1f}  row_imb {v['row_imb']:.3f}"
            )


if __name__ == "__main__":
    main()
