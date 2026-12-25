# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the host does after the device has finished an image call, step by step (us, medians)."""

import statistics
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf.image_set import image_set


def main():
    ims = list(image_set("dev").values())
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        m = em.TtPplxContextualEmbedder(dev)
        for b in (1, 4):
            fs = [
                m.inputs.prepare_images(ims[i : i + b], chunks=8, min_pixels=16384, max_pixels=1800000)
                for i in range(0, len(ims), b)
            ]
            for f in fs[:2]:
                m.run_features(f, "image")
            for how in ("sync first", "blocking read", "event, sync polled"):
                rows = {}
                host = None
                for i in range(30):
                    inp = m.model.prepare(fs[i % len(fs)], "image")
                    out = m.model(inp, borrow=True)
                    marks = [("", time.perf_counter())]
                    mark = lambda n: marks.append((n, time.perf_counter()))  # noqa: E731
                    if how == "sync first":
                        ttnn.synchronize_device(dev)
                        mark("wait")
                        h = ttnn.from_device(out)
                    elif how == "blocking read":
                        h = ttnn.from_device(out)
                    else:
                        if host is None:
                            host = ttnn.from_device(out)
                        ttnn.copy_device_to_host_tensor(out, host, blocking=False)
                        e = ttnn.record_event(dev, 0)
                        while not ttnn.query_event(e) if hasattr(ttnn, "query_event") else False:
                            pass
                        ttnn.synchronize_device(dev)
                        h = host
                    mark("read")
                    x = h.to_torch()
                    mark("to_torch")
                    x = x.float()[0]
                    mark("float")
                    cm = inp.chunk_mask
                    ok = bool(cm.all())
                    mark("mask all")
                    r = [x[k, : cm.shape[1]].clone() for k in range(x.shape[0])]
                    mark("rows")
                    m.model.free_output(out)
                    mark("free")
                    del x, h, r, ok
                    mark("del")
                    for (n, t), (_, p) in zip(marks[1:], marks):
                        rows.setdefault(n, []).append((t - p) * 1e6)
                print(
                    f"TAIL B{b} {how:<20} " + "  ".join(f"{n} {statistics.median(v):.0f}" for n, v in rows.items()),
                    flush=True,
                )
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
