#!/usr/bin/env python3
"""Task 1254: why the device's 8-bit join adds at 17k+3 (a check of the arithmetic on L's saved decodes).

At each join of L (the tail of decode j, frames 23:28, against the head of decode j+1, frames 3:8): the
share of luma pixels where the two 8-bit decodes are equal, one level apart, or further apart; and the
mean change into the joined frames 17k+1..17k+5 for the device's 8-bit cross-fade and for the authors'
float cross-fade. Prints summary numbers only.

    fasth3-cpu <venv-ref>/bin/python -I -B tt-project/t1254/check3.py
"""
import importlib.util
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("read1254", os.path.join(HERE, "read1254.py"))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
v17 = r.v17


def luma(video):
    return v17.bt601(v17.to_unit(video))[0].astype(np.float32)  # [T, H, W], 8-bit values


def main():
    torch.set_num_threads(4)
    fade_out = 1.0 - np.arange(5, dtype=np.float32) / 5
    previous, rows = None, []
    for j, clip in enumerate(r.decodes("L")):
        if previous is not None:
            tail, head = previous[:, :, 23:28], clip[:, :, 3:9]  # head: the 5 joined frames and 17k+5
            a, b = luma(tail), luma(head)
            d = np.abs(a - b[:5])[1:]  # k = 1..4, where both decodes carry weight
            w = torch.tensor(fade_out).view(1, 1, 5, 1, 1)
            flo = np.concatenate([luma(tail * w + head[:, :, :5] * (1 - w)), b[5:]])  # 17k .. 17k+5
            dev = np.concatenate([np.clip(np.rint(a * fade_out[:, None, None] + b[:5] * (1 - fade_out)[:, None, None]), 0, 255), b[5:]])
            one = np.abs(a - b[:5]) == 1
            follows = [float((dev[k][one[k]] == (a if k < 3 else b)[k][one[k]]).mean()) for k in (1, 2, 3, 4)]
            rows.append({
                "join": j,
                "equal": float((d == 0).mean()), "one": float((d == 1).mean()), "more": float((d > 1).mean()),
                "dev": [float(np.abs(dev[k] - dev[k - 1]).mean()) for k in range(1, 6)],
                "flo": [float(np.abs(flo[k] - flo[k - 1]).mean()) for k in range(1, 6)],
                "follows": follows,
            })
        previous = clip
    for x in rows:
        print(f"join {x['join']}: 8-bit decodes equal {x['equal']:.3f}, one level apart {x['one']:.3f}, further {x['more']:.3f}")
        print("  mean change into 17k+1..+5, 8-bit join: " + " ".join(f"{v:.3f}" for v in x["dev"]))
        print("  mean change into 17k+1..+5, float join: " + " ".join(f"{v:.3f}" for v in x["flo"]))
        print("  one level apart: joined = tail at +1, +2 and = head at +3, +4: " + " ".join(f"{v:.3f}" for v in x["follows"]))
    for name in ("dev", "flo"):
        print(f"mean over joins, {name}: " + " ".join(f"{np.mean([x[name][k] for x in rows]):.3f}" for k in range(5)))


if __name__ == "__main__":
    main()
