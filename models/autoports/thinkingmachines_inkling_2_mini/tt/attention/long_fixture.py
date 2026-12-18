# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only repeatable inputs for an isolated 32K prefix plus a 2048-token suffix."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from ...reference.model import self_attention
from ...reference.weights import Checkpoint


@torch.no_grad()
def main(snapshot):
    checkpoint = Checkpoint(snapshot)
    directory = Path(__file__).resolve().parents[2] / "reference/artifacts"
    dest = directory / "prefill_34816"
    dest.mkdir(exist_ok=False)
    for visit in (0, 5):
        print("building reference for visit", visit, flush=True)
        g = torch.load(directory / "short" / f"layer_{visit:02d}.pt", weights_only=True)
        ids = torch.arange(34816) % len(g["q"])
        inputs = [g[k + "_input"][ids] for k in "qkv"]
        del g
        data = {}
        self_attention(
            inputs, checkpoint.layer(visit, experts=None), SimpleNamespace(**checkpoint.config), visit == 0, data
        )
        keep = ("q_input", "k_input", "v_input", "q", "k", "v", "k_raw", "v_raw", "context", "gate")
        torch.save({k: data[k] for k in keep}, dest / f"layer_{visit:02d}.pt")
        print("saved", visit, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
