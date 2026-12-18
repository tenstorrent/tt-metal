# SPDX-License-Identifier: Apache-2.0
"""Isolate one GDP weight rounding change at a time, with fixed fp32 layer inputs."""

import torch
from fp32 import LOCAL, Checkpoint, gdp, snapshot_path
from precision import Approximate


def err(x, y):
    return float((x - y).norm() / y.norm())


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    w = Checkpoint(snapshot_path())
    a = Approximate(snapshot_path(), 0, False)
    for layer, kind in enumerate(w.config["hybrid_layer_pattern"]):
        if kind != "M":
            continue
        prefix = f"layers.{layer}."
        gold = torch.load(LOCAL / "short" / f"layer_{layer:02d}.pt", mmap=True, weights_only=True)
        x = gold["attention_input"]
        keys = ["attention." + k for k in a.up]
        full = {k: w(prefix + k) for k in keys}
        approx = {k: a(prefix + k) for k in keys}

        def read(k):
            if k not in full:
                full[k] = w(prefix + k)
            return full[k]

        for k in [*keys, "all"]:
            on = {k} if k != "all" else set(keys)
            trace = {}
            y = gdp(x, lambda p: approx[p] if p in on else read(p), trace)
            print(
                layer,
                k,
                err(y, gold["attention_output"]),
                err(trace["state"], gold["state"]),
                err(approx[k], full[k]) if k != "all" else 0,
                flush=True,
            )


if __name__ == "__main__":
    main()
