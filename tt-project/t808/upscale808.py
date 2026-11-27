# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t808 host step: the learned x2 upscale of the low-res latents a "t" gen of test_t808_drive.py saved, timed.

    python -I upscale808.py <weights.safetensors> <latent dir> [--threads 8] [--shard i/n] [--limit n]
    python -I upscale808.py <weights.safetensors> <latent dir> --time-frames 72 [--threads 8]

Every lowres_<stem>.npy without an up_<stem>.npy gets one (float32, (1, 24, T, 2h, 2w)); --shard i/n takes every
n-th missing file from the i-th on, so n processes share the work. --time-frames T only times a random latent of T
frames at 24x42 (the 10 s clip has 72) and saves nothing. Each run appends a line to <latent dir>/upscale.jsonl:
the stem, latent frames, torch threads, seconds of the forward alone, the 1-minute load average before it, and
how many of these processes ran at once. Threads default to 8, the cap the H3 pipeline puts on its own torch work
(_CALL_TORCH_THREADS).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off the path
from h3_latent_upscaler import LATENT_CHANNELS, load_upscaler  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("lat", type=Path)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--time-frames", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    first, of = (int(v) for v in a.shard.split("/"))
    model = load_upscaler(a.weights)

    def run(stem: str, x: torch.Tensor) -> torch.Tensor:
        load = os.getloadavg()[0]
        t0 = time.perf_counter()
        y = model(x)
        rec = {
            "stem": stem,
            "frames": x.shape[2],
            "in": list(x.shape[3:]),
            "threads": torch.get_num_threads(),
            "seconds": round(time.perf_counter() - t0, 2),
            "load1_before": round(load, 1),
            "at_once": of,
            "utc": time.strftime("%F %T", time.gmtime()),
        }
        with (a.lat / "upscale.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        return y

    if a.time_frames:
        run(f"random_n{a.time_frames}", torch.randn(1, LATENT_CHANNELS, a.time_frames, 24, 42))
        return
    missing = sorted(f for f in a.lat.glob("lowres_*.npy") if not (a.lat / f"up_{f.name[len('lowres_'):]}").exists())
    mine = missing[first::of]
    for f in mine[: a.limit] if a.limit else mine:
        stem = f.name[len("lowres_") : -len(".npy")]
        y = run(stem, torch.from_numpy(np.load(f)).float())
        tmp = a.lat / f"tmp_{stem}.{os.getpid()}.npy"
        np.save(tmp, y.numpy())
        tmp.rename(a.lat / f"up_{stem}.npy")  # a "u" gen never sees a half-written file


if __name__ == "__main__":
    main()
