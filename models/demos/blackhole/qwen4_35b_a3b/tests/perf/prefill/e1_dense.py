# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B6 prefill shootout, E1 item 2: Qwen4 dense prefill matmuls on ONE chip, full width vs the TP shards, trace replay.
Run ONLY as  chips.sh run b6-prefill -- env PYTHONPATH=<worktree> python e1_dense.py --out F.jsonl [--ms 512,..] [--shapes name,..] [--cfgs prefill,auto]
One process per sweep (the first call is a lone smoke: --ms 512 --shapes gdn_in_tp4).  bf16 activation x bfp8 weight, HiFi2, no fp32 accumulation,
DRAM-interleaved in/out: the decode_matmul.prefill_matmul_program_config recipe that b1 measured at 162 TFLOP/s (M=4096 K=N=4096).
Shapes are the Qwen4 linears [K, N]: GDN in-projection (q|k|v|z|a|b = 12544 columns full, /4 per TP4 chip), GDN out (32 value heads x 128),
QSA projection (q|gate x 16 heads + k|v|indexer), QSA out (16 q heads x 256).  L1-overflow configs are recorded as errors, not retried."""
import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time

import torch

import ttnn

DM = "/home/ttuser/ssinghal/main/tt-metal/models/demos/blackhole/qwen38_flash_next/ttnn/decode_matmul.py"
spec = importlib.util.spec_from_file_location("decode_matmul", DM)
dm = importlib.util.module_from_spec(spec)
sys.modules["decode_matmul"] = dm
spec.loader.exec_module(dm)

SHAPES = {  # name: (K, N)
    "gdn_in_full": (2048, 12544),
    "gdn_in_tp2": (2048, 6272),
    "gdn_in_tp4": (2048, 3136),
    "gdn_out_full": (4096, 2048),
    "gdn_out_tp2": (2048, 2048),
    "gdn_out_tp4": (1024, 2048),
    "qsa_proj_full": (2048, 9856),
    "qsa_proj_tp4": (2048, 5248),
    "qsa_out_full": (4096, 2048),
    "qsa_out_tp4": (2048, 2048),
    "shared_up_full": (2048, 1024),
}
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--ms", default="256,512,1024,2048,4096,8192")
ap.add_argument("--shapes", default=",".join(SHAPES))
ap.add_argument("--cfgs", default="prefill,auto")
ap.add_argument("--secs", type=float, default=0.5)
a = ap.parse_args()
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
fo = open(a.out, "a")
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    cwd=os.path.dirname(os.path.abspath(__file__)),
).stdout.strip()


def rec(**k):
    s = json.dumps({"commit": commit, "chips": os.environ.get("TT_VISIBLE_DEVICES"), **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=128 << 20)
rec(ev="open", argv=" ".join(sys.argv[1:]), grid=str(mesh.compute_with_storage_grid_size()))


def trace_time(fn, inner, secs, replays=2):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(inner):
        out = fn()
        if out is not None:
            ttnn.deallocate(out)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins, t_end = [], time.time() + secs
    while (time.time() < t_end or len(wins) < 6) and not stop:
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / (replays * inner) * 1e6)
    ttnn.release_trace(mesh, tid)
    wins.sort()
    return round(wins[len(wins) // 2], 2), round(wins[0], 2), len(wins)


cfg = ttnn.init_device_compute_kernel_config(
    mesh.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=False,
    fp32_dest_acc_en=False,
    packer_l1_acc=False,
)
try:
    for name in a.shapes.split(","):
        K, N = SHAPES[name]
        w = ttnn.from_torch(
            torch.randn(1, 1, K, N),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for M in (int(v) for v in a.ms.split(",")):
            x = ttnn.from_torch(
                torch.randn(1, 1, M, K),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for cname in a.cfgs.split(","):
                if stop:
                    break
                base = dict(ev="mm", shape=name, M=M, K=K, N=N, cfg=cname)
                try:
                    kw = dict(memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg)
                    if cname == "prefill":
                        kw["program_config"] = dm.prefill_matmul_program_config(mesh, M, K, N)
                    inner = 8 if M * N <= 4096 * 4096 else 4
                    med, mn, nw = trace_time(lambda: ttnn.matmul(x, w, **kw), inner, a.secs)
                    flops = 2.0 * M * K * N
                    wbytes = K * N * 1.0625
                    rec(
                        **base,
                        median_us=med,
                        min_us=mn,
                        windows=nw,
                        tflops=round(flops / med / 1e6, 1),
                        weight_stream_us_at_474GBs=round(wbytes / 474e9 * 1e6, 1),
                    )
                except Exception as e:
                    rec(
                        **base,
                        error=" | ".join(
                            l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("---")
                        )[:300],
                    )
            ttnn.deallocate(x)
        ttnn.deallocate(w)
finally:
    ttnn.close_mesh_device(mesh)
