# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Were the served tokens drawn from the fp32 distribution? Needs text the served model sampled (own_texts.py) and its goldens.

  python sampled.py own_chem own_quantum ... [--temperature 0.9] [--split 2048]

If they were, the mean of -log p(token) equals the mean entropy, both of the fp32 softmax at the serving temperature (top_p 1). Prints the
excess in nats per token with its standard error, for all tokens and on both sides of --split, then the same at other temperatures: the one
where the excess is 0 is the temperature the tokens look like. Weight formats add some excess (about their KL). So does text that was
tokenised again instead of logged as ids, so only replies with served ids can show a fault of the sampler.
"""
import argparse

import numpy as np
import torch

import metrics
from goldens import Golden


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="+")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--split", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    temps = [a.temperature] + [round(a.temperature + d, 3) for d in (-0.05, 0.05, 0.1)]
    rows, at, name = [], [], []
    for t in a.texts:
        g = Golden(t)
        lg, pos = g.logits(), g.logit_positions()
        keep = np.flatnonzero(metrics.target_mask(g.model_mask, pos))
        tg = np.append(g.tokens[1:], 0)[pos]
        for i in range(0, len(keep), 256):
            k = keep[i : i + 256]
            x, y = torch.from_numpy(np.array(lg[k])).double(), torch.from_numpy(tg[k])[:, None]
            r = []
            for T in temps:
                lp = (x / T).log_softmax(-1)
                p = lp.exp()
                h = -(p * lp).sum(-1)
                r += [-lp.gather(1, y)[:, 0] - h, (p * lp**2).sum(-1) - h**2]
            rows.append(torch.stack(r, 1).numpy())
        at.append(pos[keep])
        name += [t] * len(keep)
    rows, at, name = np.concatenate(rows), np.concatenate(at), np.array(name)

    def show(tag, k, j=0):
        if k.any():
            d, v = rows[k, 2 * j], rows[k, 2 * j + 1]
            print(f"{tag:28s} n {len(d):6d}  excess {d.mean():+.4f} +- {v.sum() ** 0.5 / len(d):.4f}  z {d.sum() / v.sum() ** 0.5:+.2f}")

    every = np.ones(len(at), bool)
    for t in a.texts:
        show(t, name == t)
    show("all", every)
    show(f"all before {a.split}", at < a.split)
    show(f"all from {a.split}", at >= a.split)
    for j in np.argsort(temps):
        show(f"all, temperature {temps[j]}", every, j)


if __name__ == "__main__":
    main()
