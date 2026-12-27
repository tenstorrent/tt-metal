# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run a million-token CPU context study on a new tt.max_suffix --count 1024 capture."""

import argparse
from pathlib import Path

import torch

from .goldens import Checkpoint
from .max_context import ATTENTION, Inputs
from .max_history import Reconstruction
from .max_later import ROWS, TOTAL, emit
from .max_mamba import unpack
from .max_reconstruct import load
from .max_reconstruct import run as unchanged

STEPS = ("prepare", "baseline", "local", "all-kv")


def prepare(a, mixers):
    assert load(a.captures / "observed.pt").shape == (385, 131072)
    for i in ATTENTION:
        assert load(a.captures / f"attn-{i}.pt")["start"] == TOTAL - ROWS
    a.boundaries.mkdir(exist_ok=False)
    for i in mixers:
        pair = load(a.captures / f"state-{i}.pt")
        assert len(pair) == 2 and all(t.isfinite().all() for t in pair)
        history, state = unpack(pair)
        assert history.shape == (1, 6144, 3) and state.shape == (1, 64, 64, 128)
        with (a.boundaries / f"boundary-{i}.pt").open("xb") as f:
            torch.save(dict(count=ROWS, history=history, state=state), f)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    kinds = Checkpoint(a.weights).config.layers_block_type
    mixers = [i for i, kind in enumerate(kinds) if kind == "linear_attention"]
    for step in a.steps:
        emit("study", step=step, captures=str(a.captures))
        if step == "prepare":
            prepare(a, mixers)
        elif step == "baseline":
            for name in ("reconstructed-42.pt", "reconstructed.pt"):
                if (a.boundaries / name).exists():
                    raise FileExistsError(a.boundaries / name)
            a.golden = a.directory / "max.pt"
            a.resume = a.directory / "resume.pt"
            a.early_kv = None
            unchanged(a)
        elif step == "local":
            Inputs(a).local(a.local_layers or [*ATTENTION, *mixers])
        else:
            assert step == "all-kv"
            a.after = -1
            a.save_as = None
            a.exact_kv = ATTENTION
            a.exact_key, a.exact_value, a.exact_state = (), (), ()
            Reconstruction(a).run()
        emit("complete", step=step)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path, help="Original FP32 reference root containing max.pt")
    p.add_argument("later", type=Path, help="Output of max_later, containing kv-19.pt through kv-42.pt")
    p.add_argument("captures", type=Path, help="New tt.max_suffix capture directory")
    p.add_argument("boundaries", type=Path, help="Use a new directory for each capture")
    p.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    p.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    p.add_argument("--local-layers", type=int, nargs="+", help="Order or subset of mixers to isolate in the local step")
    run(p.parse_args())
