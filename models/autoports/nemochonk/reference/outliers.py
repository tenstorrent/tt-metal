# SPDX-License-Identifier: Apache-2.0
"""Paired per-position error against the same fp32 teacher."""

import argparse
from pathlib import Path

import torch

from .corpus import tekken
from .fp32 import snapshot_path


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("teachers", type=Path, nargs="+")
    p.add_argument("--count", type=int, default=12)
    args = p.parse_args()
    torch.set_num_threads(6)
    data = load(args.reference / "tokens.pt")
    ref = load(args.reference / "logits.pt")
    teachers = [load(f) for f in args.teachers]
    positions = teachers[0]["positions"]
    rows = positions - int(ref["positions"][0])
    assert torch.equal(ref["positions"][rows], positions)
    assert all(torch.equal(t["positions"], positions) for t in teachers)
    indices = torch.nonzero(data["score_mask"][positions]).flatten()
    kl = []
    differences = []
    for ix in indices.split(12):
        target = ref["logits"][rows[ix]].double().log_softmax(-1)
        q = [t["logits"][ix].double().log_softmax(-1) for t in teachers]
        kl.append(torch.stack([(target.exp() * (target - x)).sum(-1) for x in q], -1))
        differences.append(torch.stack([(q[0].exp() * (q[0] - x)).sum(-1) for x in q], -1))
    kls = torch.cat(kl)
    diff = torch.cat(differences)
    for name, mat in (("teacher", kls), ("first", diff)):
        print(name, "mean", mat.mean(0).tolist(), "max", mat.amax(0).tolist(), flush=True)
    enc = tekken(snapshot_path())
    for name, vec in [("largest", kls[:, -1]), ("increase", kls[:, -1] - kls[:, 0])]:
        print(name)
        for j in vec.argsort(descending=True)[: args.count]:
            i = indices[j]
            pos = int(positions[i])
            prefix = enc.decode(data["input_ids"][max(0, pos - 6) : pos + 1].tolist())
            best = [
                enc.decode([int(x.argmax())]) for x in [ref["logits"][rows[i]], *[t["logits"][i] for t in teachers]]
            ]
            print(
                pos,
                repr(prefix),
                best,
                [round(float(x), 7) for x in kls[j]],
                "delta",
                round(float(vec[j]), 7),
                flush=True,
            )


if __name__ == "__main__":
    main()
