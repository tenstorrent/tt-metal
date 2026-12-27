# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Calibrate dominant RMS coordinates on an independent passage or synthetic random IDs."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ..reference.goldens import Checkpoint


def natural(path, n):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    message = [
        dict(
            role="user",
            content="How can I tell from a drawing whether a row of houses will have enough light in the afternoon?",
        ),
        dict(
            role="assistant",
            content="""<think>The drawing needs a north arrow, a scale and a rough location. Some drawings omit terrain. Account for neighboring trees and parked objects where they matter.</think>

First locate true north and estimate the latitude. Choose a representative date in each season. On a copy of the drawing add nearby trees and buildings with approximate roof heights. For each hour in the afternoon, look up the direction and elevation of the sun. Draw each rooftop shadow with length height divided by the tangent of elevation. Check both the windows and the walkways for shade from the resulting footprints.""",
        ),
        dict(role="user", content="Show me a short pseudocode example for finding the length of a mast's shadow."),
        dict(
            role="assistant",
            content="""<think>The mast is vertical and the ground is level. Elevation must be above zero.</think>

If the elevation is positive, with a vertical mast, in the same units as the mast height, use

```python
from math import tan, radians

def shadow(height, elevation):
    if not 0 < elevation <= 90:
        raise ValueError("Sun should be above the horizon")
    return height / tan(radians(elevation))
```""",
        ),
    ]

    text = message if n == 256 else message * 10
    ids = torch.tensor(tok.apply_chat_template(text, tokenize=True, return_dict=False)[:n])
    assert len(ids) == n
    return ids


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, choices=(64, 256, 2048), default=2048)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(914)
    model = Checkpoint(args.weights)
    emb = model.weight("backbone.embeddings.weight")
    ids = torch.randint(len(emb), (64,)) if args.n == 64 else natural(args.weights, args.n)
    x = emb[ids]
    out = {}
    for i in range(43):
        if i in [5, 12, 19, 26, 33, 42]:
            gamma = model.weight(f"backbone.layers.{i}.norm.weight")
            out[i] = torch.nn.functional.rms_norm(x, (2688,), gamma, 1e-5)[-256:].median(0).values.bfloat16().float()
            print(i, out[i][[2550, 1428]].tolist(), flush=True)
            torch.save(out, args.output)
        if i == 42:
            break
        layer = model.block(i)
        x = layer(x[None], is_causal=True)[0]
        del layer


if __name__ == "__main__":
    main()
