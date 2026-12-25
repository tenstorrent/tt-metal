# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A/B of module constants of the image path in one process, in alternating rounds:
python image_bytes_ab.py [--batches 1,4] fast.BYTE_PIXELS=0,1 (default) | fast.PIECES=4,8,16 | ..."""

import argparse
import importlib
import statistics
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf.image_set import image_set


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", nargs="*", default=["fast.BYTE_PIXELS=0,1"])
    p.add_argument("--batches", default="1,4")
    p.add_argument("--rounds", type=int, default=3)
    a = p.parse_args()
    ims = list(image_set("dev").values())
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    base = "models.demos.pplx_embed_v2_context.tt."
    try:
        m = em.TtPplxContextualEmbedder(dev)
        for what in a.what:
            name, vals = what.split("=")
            mod, attr = name.rsplit(".", 1)
            mods = [
                importlib.import_module(base + ("vision." if mod == "fast" else "") + mod),
                importlib.import_module(base + "model"),
            ]
            old = getattr(mods[0], attr)
            for b in map(int, a.batches.split(",")):
                fs = [
                    m.inputs.prepare_images(ims[i : i + b], chunks=8, min_pixels=16384, max_pixels=1800000)
                    for i in range(0, len(ims), b)
                ]
                times, first = {}, None
                for r in range(a.rounds):
                    for v in vals.split(","):
                        for x in mods:
                            if hasattr(x, attr):
                                setattr(x, attr, type(old)(int(v)))
                        if attr not in ("PAIRED_READS", "SERIAL_ROWS"):  # a host-only switch keeps the trace
                            m.model.release_traces()
                        out = [m.run_features(f, "image") for f in fs]
                        first = first or out
                        eq = all(torch.equal(x, y) for g, h in zip(out, first) for x, y in zip(g, h))
                        for k in range(24 // b + 4):
                            ttnn.synchronize_device(dev)
                            t = time.perf_counter()
                            m.run_features(fs[k % len(fs)], "image")
                            times.setdefault(v, []).append(time.perf_counter() - t)
                        if not eq:
                            print(f"AB   {attr}={v} round {r}: results differ from {vals.split(',')[0]}", flush=True)
                for v, ts in times.items():
                    ts.sort()
                    print(
                        f"AB B{b} {attr}={v}: median {statistics.median(ts) * 1e3:.3f}  p90 {ts[int(len(ts) * 0.9)] * 1e3:.3f}  p20 {ts[len(ts) // 5] * 1e3:.3f}  min {ts[0] * 1e3:.3f} ms",
                        flush=True,
                    )
            for x in mods:
                if hasattr(x, attr):
                    setattr(x, attr, old)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
