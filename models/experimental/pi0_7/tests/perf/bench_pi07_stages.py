# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced latency per stage of the single-chip pi0.7 model (vision+embed, prefix, one denoise step, full forward).

    HF_MODEL=/path/to/gemma-3-4b-it TT_VISIBLE_DEVICES=0 python models/experimental/pi0_7/tests/perf/bench_pi07_stages.py
    PI07_TP=4 TT_VISIBLE_DEVICES=0,1,2,3 python models/experimental/pi0_7/tests/perf/bench_pi07_stages.py
"""
import os
import statistics
import time

import ttnn

from models.experimental.pi0_7.reference.inputs import example_inputs
from models.experimental.pi0_7.reference.torch_pi07 import Pi07Config, init_pi07_heads, load_gemma3_weights
from models.experimental.pi0_7.tt.ttnn_pi07 import TtPi07

CKPT = os.environ.get("HF_MODEL", "/home/user/hf_models/gemma-3-4b-it")


def traced_ms(dev, fn, n=10):
    fn()  # compile
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(n):
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        ts.append((time.perf_counter() - t) * 1000)
    ttnn.release_trace(dev, tid)
    return statistics.median(ts)


def main():
    cfg = Pi07Config()
    w = {**load_gemma3_weights(CKPT), **init_pi07_heads(cfg)}
    tp = int(os.environ.get("PI07_TP", "1"))
    if tp > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, tp), l1_small_size=24576, trace_region_size=400_000_000)
    tt = TtPi07(dev, cfg, w)
    inp = tt.prepare_inputs(*example_inputs(cfg, CKPT))
    emb = tt.embed_prefix(inp)
    kvs, _ = tt.prefix_forward(emb, inp)
    rows = {
        "vision tower (4 cams)": lambda: tt.tower.forward(inp["pixels"]),
        "vision + embed prefix": lambda: tt.embed_prefix(inp),
        f"prefix (34 layers, {tt.prefix_len} tok)": lambda: tt.prefix_forward(emb, inp),
        "one denoise step": lambda: tt.velocity(inp["noise"], 0, kvs, inp),
        "full forward": lambda: tt.forward(inp),
    }
    for k, fn in rows.items():
        print(f"{k:30s} {traced_ms(dev, fn):7.2f} ms")
    ttnn.close_mesh_device(dev)
    if tp > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
