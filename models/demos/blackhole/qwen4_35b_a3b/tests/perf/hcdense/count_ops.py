# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE: device-program count of one HC read / write, from a ttnn graph capture (ONE chip, via chips.sh).
Counts the primitive device operations (function_start nodes named ttnn::prim::* / DeviceOperation) and prints the name histogram."""
import collections
import json
import sys

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import load_hc_weights, make_residual, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import HCOpts, HCStock, prepare_from

OUT = sys.argv[1]
VAR = {
    "p0": HCOpts(),
    "kb_p1n": HCOpts(
        kbatch=True,
        wdtype="bf8",
        down_out_fp32=False,
        kb_bf16_part=True,
        mid_l1=True,
        readers=3,
        gamma_bf16=True,
        norm_sharded=True,
    ),
    "mixer_p1": HCOpts(
        inject=False,
        up_nc=8,
        wdtype="bf8",
        down_out_fp32=False,
        mid_l1=True,
        readers=3,
        gamma_bf16=True,
        norm_sharded=True,
    ),
}
dev = open_dev(16)
fo = open(OUT, "a")
for name, o in VAR.items():
    ws = load_hc_weights(20, "mixer" if not o.inject else "mlp")
    hc = HCStock(dev, prepare_from(ws), o)
    R = ttnn.from_torch(
        make_residual(1).reshape(1, 4, 32, 2048),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=hc.r_mc,
    )
    hc.read(R)  # warm (program cache) so the capture sees only dispatches
    ttnn.synchronize_device(dev)
    for what in ("read", "write") if o.inject else ("read",):
        if what == "write":
            blk, inj = hc.read(R)
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        res = hc.read(R) if what == "read" else hc.write(blk, inj, R)
        cap = ttnn.graph.end_graph_capture()
        names = [n["params"].get("name", "") for n in cap if n.get("node_type") == "function_start"]
        prim = [
            x
            for x in names
            if x.startswith("ttnn::prim::") or "DeviceOperation" in x or x.startswith("tt::tt_metal::operation")
        ]
        hist = collections.Counter(prim)
        rec = dict(variant=name, what=what, n_device_ops=len(prim), hist=dict(hist), n_function_nodes=len(names))
        print(json.dumps(rec), flush=True)
        fo.write(json.dumps(rec) + "\n")
        fo.flush()
        for t in res if isinstance(res, (tuple, list)) else (res,):
            if t is not None and hasattr(t, "deallocate"):
                ttnn.deallocate(t)
    hc.deallocate()
ttnn.close_mesh_device(dev)
