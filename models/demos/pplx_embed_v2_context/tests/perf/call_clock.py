# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time, mean clock and cycles of whole image calls for settings of tt/ modules, in turn and in several rounds.

    python call_clock.py --batches 1,4 --rounds 3 old:fused_norm.SPLIT_SUM=0 new:fused_norm.SPLIT_SUM=1

Shows whether a shorter op made the call shorter, or only took the clock down (the chip runs at its power cap). `--gap`
adds idle time before every call."""

import argparse
import importlib
import statistics
import time

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf import image_set
from models.demos.pplx_embed_v2_context.tests.perf.chip_clock import Clock


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="1,4")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seconds", type=float, default=1.5)
    p.add_argument("--gap", default="0,0.05")
    p.add_argument("variants", nargs="+")
    a = p.parse_args()
    ims = list(image_set.image_set("dev").values())
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        m = em.TtPplxContextualEmbedder(dev)
        clock = Clock(dev)
        for b in [int(x) for x in a.batches.split(",")]:
            feats = [
                m.inputs.prepare_images(ims[i : i + b], chunks=8, min_pixels=16384, max_pixels=1800000)
                for i in range(0, len(ims) - b + 1, b)
            ]
            for r in range(a.rounds):
                for v in a.variants:
                    name, _, kv = v.partition(":")
                    for s in filter(None, kv.split(",")):
                        k, val = s.split("=")
                        mod, k = k.rsplit(".", 1)
                        mod = importlib.import_module(f"models.demos.pplx_embed_v2_context.tt.{mod}")
                        setattr(mod, k, type(getattr(mod, k))(int(val)))
                    m.model.release_traces()
                    for f in feats[:2] * 2:
                        m.run_features(f, "image")
                    for gap in [float(x) for x in a.gap.split(",")]:
                        n = max(8, int(a.seconds / (gap + 0.0085 * b)))
                        for i in range(n // 4):
                            m.run_features(feats[i % len(feats)], "image")
                        ts, (t0, c0) = [], clock()
                        for i in range(n):
                            time.sleep(gap)
                            t = time.perf_counter()
                            m.run_features(feats[i % len(feats)], "image")
                            ts.append(time.perf_counter() - t)
                        t1, c1 = clock()
                        ms, mhz = statistics.median(ts) * 1e3, (c1 - c0) / (t1 - t0) / 1e6
                        print(
                            f"CALL B{b} round {r} {name:8s} gap {gap * 1e3:3.0f} ms: {ms:7.3f} ms  {mhz:6.0f} MHz  "
                            f"{ms * mhz / 1e3:7.2f} Mcycles",
                            flush=True,
                        )
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
