# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""When each core starts and finishes in every op of the traced text layers of an image call.

    TT_METAL_DEVICE_PROFILER=1 python text_core_map.py --batch 1

The text forward runs from one trace; per program: gap to the previous one, span, and per RISC the median and maximum
kernel duration over the cores and the spread of the kernels' ends (us at the profiler's clock)."""

import argparse
import collections
import csv
import itertools
import os
import statistics

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf import image_set
from models.demos.pplx_embed_v2_context.tt import attention as attn_mod
from models.demos.pplx_embed_v2_context.tt import mlp as mlp_mod


def report(path, grid=()):
    ops = collections.OrderedDict()
    with open(path) as f:
        mhz = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        head = f.readline()
        rows = csv.DictReader(itertools.chain([head], (x for x in f if "-KERNEL" in x)), skipinitialspace=True)
        for r in rows:
            r = {k.strip(): v for k, v in r.items() if k}
            if not r["zone name"].endswith("-KERNEL"):
                continue
            key = (r.get("trace id", ""), r.get("trace id counter", ""), r["run host ID"])
            t = int(r["time[cycles since reset]"]) / mhz
            z = ops.setdefault(key, {}).setdefault((r["RISC processor type"], r["core_x"], r["core_y"]), [None, None])
            z[0 if r["type"] == "ZONE_START" else 1] = t
    print(f"clock column {mhz} MHz, {len(ops)} programs")
    last = None
    traced = [k for k in ops if k[0] not in ("", "-1")] or list(ops)
    runs = {k[1] for k in traced}
    keep = max(runs, key=lambda x: int(x or 0))
    traced = [k for k in traced if k[1] == keep]
    traced.sort(key=lambda k: min(v[0] for v in ops[k].values() if v[0]))
    total_gap = 0
    for i, k in enumerate(traced):
        z = {c: v for c, v in ops[k].items() if v[0] and v[1]}
        s, e = min(v[0] for v in z.values()), max(v[1] for v in z.values())
        gap = 0 if last is None else s - last
        total_gap += gap
        last = e
        out = []
        for risc in ("BRISC", "NCRISC", "TRISC_0", "TRISC_1", "TRISC_2"):
            d = [v[1] - v[0] for c, v in z.items() if c[0] == risc]
            if d:
                en = sorted(v[1] - s for c, v in z.items() if c[0] == risc)
                out.append(
                    f"{risc[0] + risc[-1]} n{len(d)} {statistics.median(d):.1f}/{max(d):.1f} end {en[0]:.1f}..{en[len(en) // 2]:.1f}..{en[-1]:.1f}"
                )
        print(f"MAP {i:3d} id {k[2]} gap {gap:5.1f} span {e - s:6.1f} | " + " | ".join(out))
        if i in grid:
            for risc in ("NCRISC", "TRISC_1", "BRISC"):
                xs, ys = sorted({int(c[1]) for c in z}), sorted({int(c[2]) for c in z})
                for yy in ys:
                    cells = [z.get((risc, str(xx), str(yy))) for xx in xs]
                    print(
                        f"GRID {i:3d} {risc:7s} y{yy:2d} "
                        + " ".join(f"{v[1] - s:5.0f}" if v else "    -" for v in cells)
                    )
    print(f"SUM gaps {total_gap:.1f} us, programs {len(traced)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--grid", default="", help="programs whose kernel ends are printed per core")
    p.add_argument("--logs", default="", help="another directory to search for the profiler's log")
    a = p.parse_args()
    ims = list(image_set.image_set("dev").values())
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        m = em.TtPplxContextualEmbedder(dev)
        model = m.model
        feats = m.inputs.prepare_images(ims[: a.batch], chunks=8, min_pixels=16384, max_pixels=1800000)
        model.use_trace = False
        inp = model._prepare_full(feats, "image")

        def text():
            mlp_mod.DOWN_HP[0] = attn_mod.SDPA_HP[0] = True
            try:
                return model.text_model(inp.text)
            finally:
                mlp_mod.DOWN_HP[0] = attn_mod.SDPA_HP[0] = False

        for _ in range(2):
            ttnn.deallocate(text())
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        ttnn.deallocate(text())
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        for _ in range(2):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ttnn.ReadDeviceProfiler(dev)
    finally:
        ttnn.close_device(dev)
    roots = [
        os.environ.get("TT_METAL_PROFILER_DIR"),
        os.path.join(os.environ.get("TT_METAL_HOME", "."), "generated"),
        a.logs,
    ]
    files = [
        os.path.join(d, f) for r in roots if r for d, _, fs in os.walk(r) for f in fs if f == "profile_log_device.csv"
    ]
    report(max(files, key=os.path.getmtime), {int(x) for x in a.grid.split(",") if x})


if __name__ == "__main__":
    main()
