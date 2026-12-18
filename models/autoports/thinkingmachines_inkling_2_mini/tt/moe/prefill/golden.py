# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Produce actual 2048-row MoE test data from the long teacher-forced reference prompt."""

from pathlib import Path

import torch

from ....reference.model import Reference, rms
from ....reference.weights import Checkpoint


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model = Path(__file__).resolve().parents[3]
    root = model.parents[2]
    dest = model / ".local/moe_2048"
    dest.mkdir(parents=True, exist_ok=True)
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    reference = Reference(ckpt)
    ids = torch.load(model / "reference/artifacts/long/ids.pt", weights_only=True)[:2048]
    assert ids.shape == (2048,)
    x = rms(ckpt.raw("embed.weight")[ids].float(), reference.cfg.rms_norm_eps, ckpt.tensor("embed_norm.weight"))
    blocks = ()
    for visit, (index, cycle) in enumerate(reference.visits()):
        assert not cycle
        save = {} if visit in (0, 5) else None
        x, blocks = reference.layer(index, ckpt.layer(index), x, blocks, save=save)
        print("completed visit", visit, flush=True)
        if save is not None:
            subset = {k: save[k] for k in ("mlp_input", "router_ids", "moe")}
            assert all(v.shape[0] == 2048 and torch.isfinite(v).all() for v in subset.values())
            torch.save(subset, dest / f"layer_{visit:02d}.pt")
        if visit == 5:
            return


if __name__ == "__main__":
    main()
