# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""When the programs of a traced vision block start and end, per processor, in cycles (random data, 4096 rows, placed as in the tower).

    python vision_block_programs.py                                        time and cycles per block
    TT_METAL_DEVICE_PROFILER=1 python vision_block_programs.py zones [mlp] [norm] writes the records of 3 blocks (mlp, norm: also the phases of these)
    python vision_block_programs.py csv FILE                               prints them

Every row: first start and last end of the program on any core, the idle time before it, then per processor the median start and the
median / latest end of its kernel, relative to the program's first start; then the slowest cores."""

import csv
import statistics
import sys
from collections import defaultdict

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf.chip_clock import Clock
from models.demos.pplx_embed_v2_context.tt.vision.attention_ring import (
    attention_ring,
    attention_ring_weights,
    input_target,
    share_buffer,
)
from models.demos.pplx_embed_v2_context.tt.vision.fast import round_significant
from models.demos.pplx_embed_v2_context.tt.vision.heads_rope import rope_table
from models.demos.pplx_embed_v2_context.tt.vision.ln_split import layer_norm, residual_buffer
from models.demos.pplx_embed_v2_context.tt.vision.mlp_ring import mlp_ring, mlp_ring_weights, ones_tiles, preload


def show(path):
    prog = defaultdict(lambda: defaultdict(dict))
    with open(path) as f:
        f.readline()
        for row in csv.DictReader(f, skipinitialspace=True):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            name, risc = row["zone name"], row["RISC processor type"]
            if not name.endswith(("-FW", "-KERNEL")):
                continue
            key = (row["run host ID"], row.get("trace id", ""), row.get("trace id counter", ""))
            t = int(row["time[cycles since reset]"])
            prog[key][(int(row["core_x"]), int(row["core_y"]))][
                (risc, name.split("-")[-1], "S" if "START" in row["type"].upper() else "E")
            ] = t
    seq = sorted(
        (
            (min(v.values()) if v else 0, k)
            for k, c in prog.items()
            for v in [{(a, b): t for a, d in c.items() for b, t in d.items()}]
        )
    )
    last = None
    for t0, k in seq[-13:]:
        c = prog[k]
        fs = min(d[z] for d in c.values() for z in d if z[1:] == ("FW", "S"))
        fe = {
            core: max(d[z] for z in d if z[1:] == ("FW", "E"))
            for core, d in c.items()
            if any(z[1:] == ("FW", "E") for z in d)
        }
        end = max(fe.values())
        print(
            f"PROG {k} cores {len(c)} idle before {fs - last if last else 0} length {end - fs}; core end median {statistics.median(fe.values()) - fs:.0f}"
        )
        for risc in ("BRISC", "NCRISC", "TRISC_0", "TRISC_1", "TRISC_2"):
            s = [d[(risc, "KERNEL", "S")] - fs for d in c.values() if (risc, "KERNEL", "S") in d]
            x = [d[(risc, "KERNEL", "E")] - fs for d in c.values() if (risc, "KERNEL", "E") in d]
            if s and x:
                print(
                    f"    {risc:8s} start {min(s)} / {statistics.median(s):.0f} / {max(s)}   end {min(x)} / {statistics.median(x):.0f} / {max(x)}"
                )
        print(
            "    slowest cores", [(core, t - fs) for core, t in sorted(fe.items(), key=lambda q: -q[1])[:4]], flush=True
        )
        last = end


if "csv" in sys.argv:
    show(sys.argv[-1])
    sys.exit(0)
dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
L1, DRAM, B16, B8, S, K = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16, ttnn.bfloat8_b, 4096, 768
X = B8 if "bfp8" in sys.argv else B16  # normalized input of the attention
NZ = int("norm" in sys.argv)
torch.manual_seed(0)


def up(t, dt, mem=L1):
    return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)


def w(o, i, s):
    return round_significant(torch.randn(o, i) * s)


attn_w = attention_ring_weights(dev, w(3 * K, K, 0.036), torch.randn(3 * K) / 2, w(K, K, 0.036), torch.randn(K) / 2, 12)
mlp_w = mlp_ring_weights(dev, w(3072, K, 0.04), torch.randn(3072) / 2, w(K, 3072, 0.02), torch.randn(K) / 3)
ones = ones_tiles(dev)
ang = torch.rand(S, 32) * 6
rot = up(rope_table(ang.cos(), ang.sin()), B8)
start, e = residual_buffer(dev, S // 32, 24), up(torch.randn(1, 1, S, K), B16, DRAM)
ttnn.deallocate(layer_norm(e, 1e-6, (S, K), add=e, out=start, memory_config=L1))
share = share_buffer(dev, K, 12)


def blocks(n, keep=False):
    r = start
    for i in range(n):
        h = layer_norm(r, 1e-6, (S, K), dtype=X, into=input_target(dev, (S, K), 12, X), zones=NZ)
        a = attention_ring(h, attn_w, rot, share, i > 0, attn_w, shape=(S, K))
        ttnn.deallocate(h)
        pre = preload(dev, S // 32, mlp_w)
        h = layer_norm(r, 1e-6, (S, K), add=a, memory_config=L1, preload=pre, dtype=B8, local=True, zones=NZ)
        ttnn.deallocate(a)
        r2 = mlp_ring(h, r, mlp_w, ones, pre, zones=int("mlp" in sys.argv))
        ttnn.deallocate(pre.buffer)
        ttnn.deallocate(h)
        if r is not start:
            ttnn.deallocate(r)
        r = r2
    ttnn.deallocate(r)


blocks(2)
if "zones" in sys.argv:
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    blocks(3)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    ttnn.ReadDeviceProfiler(dev)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    ttnn.ReadDeviceProfiler(dev)
else:
    clock = Clock(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    blocks(11)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    for _ in range(3):
        t0, c0 = clock()
        for _ in range(60):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        t1, c1 = clock()
        n = 60 * 11
        print(
            f"BLOCK {(t1 - t0) / n * 1e6:.1f} us {(c1 - c0) / n / 1e3:.1f} kcycles {(c1 - c0) / (t1 - t0) / 1e6:.0f} MHz",
            flush=True,
        )
ttnn.close_device(dev)
