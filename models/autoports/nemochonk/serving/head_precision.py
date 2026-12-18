# SPDX-License-Identifier: Apache-2.0
"""CPU approximation of TP4 output weight compression on fixed final residuals."""

import argparse
import json
from pathlib import Path

import torch

from ..reference.fp32 import Checkpoint, read, snapshot_path


def grouped(weight):
    # layout() transposes every 32 output tokens, so the 16-value face
    # grouping is across neighboring vocabulary entries at each input channel.
    values = weight.float().reshape(-1, 16, 3072)
    step = torch.exp2(torch.frexp(values.abs().amax(1, keepdim=True))[1].float() - 7)
    return values.div_(step).round_().clamp_(-127, 127).mul_(step).flatten(0, 1)


@torch.inference_mode()
def run(folder):
    def load(key):
        return torch.load(folder / f"{key}.pt", mmap=True, map_location="cpu", weights_only=True)

    ckpt = Checkpoint(snapshot_path())
    ref = load("logits")
    positions = ref["positions"]
    active = load("tokens")["score_mask"][positions]
    last = load("layer_70")["output"][positions[active]].bfloat16().float()
    x = read(last, ckpt("wide_residual_readout.read_logit"), ckpt("norm.weight")).bfloat16().float()
    w = ckpt.raw("output.weight")
    assert w.dtype == torch.bfloat16 and w.shape == (262144, 3072)
    bf = torch.empty(len(x), len(w))
    packed = torch.empty_like(bf)
    for i, part in enumerate(w.split(2048)):
        target = slice(2048 * i, 2048 * (i + 1))
        bf[:, target] = x @ part.float().T
        packed[:, target] = x @ grouped(part).T
    print("rows", len(x), flush=True)
    expected = ref["logits"][active]
    for n in (8192, 0, 1280, 2816, 5120):
        m = packed.clone()
        m.view(len(x), 32, 8192)[:, :, :n] = bf.view(len(x), 32, 8192)[:, :, :n]
        row = {"bf16_per_bank": n, "floor_us": 786.432 * (n + (8192 - n) * 17 / 32) / 8192}
        for name, ref_logits in (("fp32", expected), ("bf16", bf)):
            values = []
            for a, b in zip(ref_logits.split(16), m.split(16), strict=True):
                p = a.double().log_softmax(-1)
                q = b.double().log_softmax(-1)
                values.append((p.exp() * (p - q)).sum(1))
            kl = torch.cat(values)
            row[name] = dict(
                mean=float(kl.mean()),
                p95=float(kl.quantile(0.95)),
                peak=float(kl.max()),
                top1=float((ref_logits.argmax(1) == m.argmax(1)).double().mean()),
            )
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goldens", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args.goldens)
