# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device-profile one GLM-5.3 attention sublayer per op at TP4 (1 x 4 row, ``GLM_ATTN_TP=4``) or TP8 (8 x 1 column,
``GLM_ATTN_TP=8``): a ``full`` layer (2) and a ``shared`` layer (3), each followed by its width-sharded all-reduce,
at position ``GLM_ATTN_POS`` (default 4095), run eagerly for ``GLM_ATTN_STEPS`` steps.

Markers: NEG starts a step, ABS the full layer, LOG the shared layer, SIN each all-reduce.

    TT_METAL_HOME=$PWD GLM_ATTN_TP=8 ./python_env/bin/python -m tracy -r -v --op-support-count=20000 \\
        --dump-device-data-mid-run --no-web-server models/experimental/glm53/tests/decode/profile_attention.py
    ./python_env/bin/python models/experimental/glm53/tests/decode/profile_attention.py summarize [csv]
    tt-smi -glx_reset
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

TP = int(os.environ.get("GLM_ATTN_TP", 4))
POS = int(os.environ.get("GLM_ATTN_POS", 4095))
STEPS = int(os.environ.get("GLM_ATTN_STEPS", 4))
MAX_SEQ = int(os.environ.get("GLM_ATTN_MAX_SEQ", 8192))
MARKS = {"NEG": "step", "ABS": "full", "LOG": "shared", "SIN": "all-reduce"}


def main():
    import torch

    import ttnn
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tests.helpers import PP_CACHE, SNAPSHOT, fill_random_caches
    from models.experimental.glm53.tt.common import RM, TPContext, WeightLoader, row_all_reduce
    from models.experimental.glm53.tt.config import Glm53Config
    from models.experimental.glm53.tt.decode.attention import DecodeStep, GLM53MLADecode
    from models.experimental.glm53.tt.weights import LayerSource

    cfg = Glm53Config.from_json(SNAPSHOT)
    headers = shard_headers(SNAPSHOT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(8, 4))
    shape = ttnn.MeshShape(1, 4) if TP == 4 else ttnn.MeshShape(8, 1)
    dev = mesh.create_submesh(shape, ttnn.MeshCoordinate(0, 0))
    ctx = TPContext(dev)
    full = GLM53MLADecode(
        ctx, cfg, LayerSource(2, SNAPSHOT, headers), WeightLoader(ctx, PP_CACHE, "L2"), max_seq=MAX_SEQ
    )
    shared = GLM53MLADecode(
        ctx,
        cfg,
        LayerSource(3, SNAPSHOT, headers),
        WeightLoader(ctx, PP_CACHE, "L3"),
        max_seq=MAX_SEQ,
        indexer_source=full,
    )
    for layer in (full, shared):
        if os.environ.get("GLM_ATTN_ZERO_CACHE", "0") != "1":
            fill_random_caches(layer, ctx)
    step = DecodeStep.make(ctx, cfg, POS)
    x = ttnn.from_torch(
        torch.randn(1, 1, 1, cfg.hidden_size),
        dtype=ttnn.bfloat16,
        layout=RM,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ctx.replicate(),
    )
    marker_src = ttnn.to_layout(ctx.upload(torch.zeros(32, 32)), ttnn.TILE_LAYOUT)
    mark = lambda op: ttnn.deallocate(op(marker_src))
    for _ in range(STEPS):
        mark(ttnn.neg)
        for m, layer in ((ttnn.abs, full), (ttnn.log, shared)):
            mark(m)
            out = layer.forward(x, step, reduce=False)
            mark(ttnn.sin)
            ttnn.deallocate(row_all_reduce(ctx, out))
        ttnn.synchronize_device(dev)
    print(f"profiled TP{TP}, {STEPS} steps at position {POS}")
    ttnn.ReadDeviceProfiler(dev)
    time.sleep(2)
    os._exit(0)  # closing the mesh with the device profiler on hangs; the data is on disk (mid-run dump)


def summarize(path: Path | None):
    import pandas as pd

    kernel = "DEVICE KERNEL DURATION [ns]"
    path = path or sorted(Path("generated/profiler/reports").glob("*/ops_perf_results_*.csv"))[-1]
    cols = ["OP CODE", "DEVICE ID", "ATTRIBUTES", "DEVICE FW START CYCLE", kernel, "CORE COUNT"]
    raw = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
    d = raw[raw["DEVICE ID"] == raw["DEVICE ID"].min()].sort_values("DEVICE FW START CYCLE").reset_index(drop=True)
    step, part, rows = -1, None, []
    for _, r in d.iterrows():
        m = None
        if r["OP CODE"] == "UnaryDeviceOperation" and isinstance(r["ATTRIBUTES"], str):
            m = next((k for k in MARKS if f"UnaryOpType::{k}" in r["ATTRIBUTES"]), None)
        if m == "NEG":
            step += 1
        elif m == "SIN":
            part = f"{part.split(' ')[0]} all-reduce"
        elif m is not None:
            part = MARKS[m]
        elif step >= 1:  # step 0 compiles
            rows.append((step, part, r["OP CODE"].replace("DeviceOperation", ""), r[kernel] / 1e3, r["CORE COUNT"]))
    t = pd.DataFrame(rows, columns=["step", "part", "op", "us", "cores"])
    n = t["step"].nunique()
    t["seq"] = t.groupby("step").cumcount()
    g = t.groupby("seq").agg(part=("part", "first"), op=("op", "first"), us=("us", "mean"), cores=("cores", "first"))
    print(f"report: {path}\nmean of {n} steps, device kernel time [us]:")
    print(g.groupby("part", sort=False)["us"].sum().round(1).to_string())
    for part, p in g.groupby("part", sort=False):
        print(f"\n-- {part}: {p['us'].sum():.1f} us")
        for s, r in p.iterrows():
            print(f"  {s:4d} {r['us']:8.1f}  {r['op']:44s} cores={r['cores']:.0f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        summarize(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        main()
