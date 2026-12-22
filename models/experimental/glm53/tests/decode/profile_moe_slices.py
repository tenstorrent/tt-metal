# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Proxy for spreading GLM-5.3's routed experts over more chips: device-profile the decode MoE op
(``fused_experts`` as ``GLM53MoE.decode_row`` / ``decode_rows`` call it: the in-op sigmoid router, top-8, the shared
expert, bf4 weights) on ONE chip holding the slice of every expert that a TP8, TP16 or TP32 split would give it
(intermediate 2048 / tp per expert), for 1, 2 and 8 token rows and a controlled union of distinct experts.

Synthetic weights; the router is rigged so row r picks exactly the 8 experts of block ``r % (U / 8)`` of a random
permutation (gate column weight 20 on one hidden dim per row, so those 8 logits saturate), which pins the union U.
The kernel time against U and the slice size says how much of the op is weight bandwidth (scales with the slice) and
how much is fixed cost (does not).

    TT_METAL_HOME=$PWD ./python_env/bin/python -m tracy -r -v --op-support-count=20000 --dump-device-data-mid-run \\
        --no-web-server models/experimental/glm53/tests/decode/profile_moe_slices.py
    ./python_env/bin/python models/experimental/glm53/tests/decode/profile_moe_slices.py summarize [csv]
    tt-smi -glx_reset
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

D, I_FULL, E, TOP_K, TILE = 6144, 2048, 256, 8, 32
TPS = [int(t) for t in os.environ.get("GLM53_SLICE_TPS", "8,16,32").split(",")]
# (rows, union) cases: a row alone picks 8; several rows pick the same 8 (U = 8) up to disjoint sets (U = 8 * rows)
CASES = [(1, 8), (2, 8), (2, 16), (8, 8), (8, 16), (8, 32), (8, 64)]
if os.environ.get("GLM53_SLICE_CASES"):  # e.g. "8x8,8x64"
    CASES = [tuple(int(v) for v in c.split("x")) for c in os.environ["GLM53_SLICE_CASES"].split(",")]
# experts_block_size above 2 rows (GLM's decode_rows: top_k); and num_experts: GLM's bound top_k * rows, or the union
BLOCK = int(os.environ.get("GLM53_SLICE_BLOCK", TOP_K))
NUM_EXACT = os.environ.get("GLM53_SLICE_NUM", "bound") == "union"
REPS = int(os.environ.get("GLM53_SLICE_REPS", 4))  # the first is dropped (compile)
CHECK = os.environ.get("GLM53_SLICE_CHECK", "0") == "1"  # compare each case's output with torch, no profiling
LIMIT, SCALING = float("inf"), 2.5  # GLM-5.3: no SwiGLU clamp


def configs():
    return [(tp, rows, union) for tp in TPS for rows, union in CASES]


def main():
    import torch

    import ttnn
    from models.experimental.glm53.tt.decode.moe import _nd_dram

    torch.manual_seed(0)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(8, 4))
    dev = mesh.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(0, 0))
    banks = dev.dram_grid_size().x
    DRAM = ttnn.DRAM_MEMORY_CONFIG

    def up(t, dtype, layout=ttnn.TILE_LAYOUT, mem=DRAM, tile=None):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, tile=tile, device=dev, memory_config=mem)

    # the router: gate [D, E] bf16 ND-sharded by 32-expert column; row r's hidden dim r drives its experts
    perm = torch.randperm(E)
    gate = torch.randn(D, E) * 0.01
    picks = {}
    for rows, union in CASES:
        blocks = union // TOP_K
        picks[(rows, union)] = [perm[(r % blocks) * TOP_K : (r % blocks + 1) * TOP_K].tolist() for r in range(rows)]
    # dims 0..7: row r of every case uses dim r, and each case gets its own gate (below), so cases do not interfere
    gates = {}
    for key, sets in picks.items():
        g = gate.clone()
        for r, s in enumerate(sets):
            g[r, s] = 20.0
        gates[key] = ttnn.to_memory_config(up(g, ttnn.bfloat16), _nd_dram(D, E, TILE, banks))
    bias = up(torch.zeros(1, 1, 1, E), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)

    def x_rows(rows):
        x = torch.randn(1, 1, rows, D) * 0.05
        for r in range(rows):
            x[0, 0, r, r] = 1.0
        if rows == 1:
            return up(x, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        return up(x, ttnn.bfloat16, tile=ttnn.Tile([rows, TILE]))

    xs = {rows: x_rows(rows) for rows in {r for r, _ in CASES}}
    for key, sets in picks.items():  # the host's view of each case's union
        assert len({e for s in sets for e in s}) == key[1], (key, sets)

    marker_src = ttnn.to_layout(up(torch.zeros(32, 32), ttnn.bfloat16), ttnn.TILE_LAYOUT)
    mark = lambda op: ttnn.deallocate(op(marker_src))

    for tp in TPS:
        s = I_FULL // tp
        k_shards = 6
        gu_nd = _nd_dram(D // k_shards, 2 * s, 2 * TILE, banks)
        dn_nd = _nd_dram(s, D, 2 * TILE, banks)
        w = lambda shape: torch.randn(*shape) * 0.02
        t0 = time.time()
        gate_up = [up(w((D, 2 * s)), ttnn.bfloat4_b, mem=gu_nd) for _ in range(E)]
        down = [up(w((s, D)), ttnn.bfloat4_b, mem=dn_nd) for _ in range(E)]
        sgu, sdn = up(w((D, 2 * s)), ttnn.bfloat4_b, mem=gu_nd), up(w((s, D)), ttnn.bfloat4_b, mem=dn_nd)
        print(f"TP{tp}: I/tp = {s}, {E} experts built in {time.time() - t0:.0f} s", flush=True)

        def expert(gu_t, dn_t):  # the dequantized weights: gate / up [D, s] from the tile-interleaved columns, down
            gu = ttnn.to_torch(gu_t).float().reshape(D, s // TILE, 2, TILE)
            return gu[:, :, 0].reshape(D, s), gu[:, :, 1].reshape(D, s), ttnn.to_torch(dn_t).float().reshape(s, D)

        def check(out, rows, union):
            """The op's rows against the torch MoE over the rigged picks (equal scores: weight 2.5 / 8 each), plus
            the shared expert at weight 1: confirms the router picked the intended union."""
            x = ttnn.to_torch(xs[rows]).float().reshape(rows, D)
            ffn = lambda xr, g, u, dn: (torch.nn.functional.silu(xr @ g) * (xr @ u)) @ dn
            shared = expert(sgu, sdn)
            ref = torch.zeros(rows, D)
            for r, picked in enumerate(picks[(rows, union)]):
                ref[r] = ffn(x[r], *shared) + sum(
                    SCALING / TOP_K * ffn(x[r], *expert(gate_up[e], down[e])) for e in picked
                )
            got = ttnn.to_torch(out).float().reshape(rows, D)
            pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
            print(f"  check TP{tp} rows {rows} union {union}: PCC {pcc:.4f}", flush=True)
            assert pcc > 0.99, "the op did not pick the rigged experts"

        for rows, union in CASES:
            mark(ttnn.neg)  # a case starts
            for _ in range(REPS):
                out = ttnn.experimental.deepseek.moe.fused_experts(
                    xs[rows],
                    gate_up_weights=gate_up,
                    down_weights=down,
                    num_experts=union if NUM_EXACT else TOP_K * rows,
                    experts_block_size=0 if rows <= 2 else BLOCK,
                    intermediate_size=s,
                    swiglu_limit=LIMIT,
                    top_k=TOP_K,
                    routed_scaling_factor=SCALING,
                    routing_eps=1e-20,
                    router_weight=gates[(rows, union)],
                    router_bias=bias,
                    router_sigmoid=True,
                    shared_gate_up_weights=sgu,
                    shared_down_weights=sdn,
                    shared_swiglu_limit=LIMIT,
                    memory_config=DRAM,
                )
                if CHECK:
                    check(out, rows, union)
                    break
                ttnn.deallocate(out)
            ttnn.synchronize_device(dev)
            print(f"  rows {rows} union {union}: ran", flush=True)
        for t in gate_up + down + [sgu, sdn]:
            ttnn.deallocate(t)
    print(f"profiled {len(configs())} cases x {REPS} reps")
    ttnn.ReadDeviceProfiler(dev)
    time.sleep(2)
    os._exit(0)  # closing the mesh with the device profiler on hangs; the data is on disk (mid-run dump)


def summarize(path: Path | None):
    import pandas as pd

    kernel = "DEVICE KERNEL DURATION [ns]"
    path = path or sorted(Path("generated/profiler/reports").glob("*/ops_perf_results_*.csv"))[-1]
    cols = ["OP CODE", "DEVICE ID", "ATTRIBUTES", "DEVICE FW START CYCLE", kernel]
    raw = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
    d = raw[raw["DEVICE ID"] == raw["DEVICE ID"].min()].sort_values("DEVICE FW START CYCLE")
    case, runs = -1, {}
    for _, r in d.iterrows():
        if r["OP CODE"] == "UnaryDeviceOperation" and "UnaryOpType::NEG" in str(r["ATTRIBUTES"]):
            case += 1
        elif "FusedExperts" in r["OP CODE"] and case >= 0:
            runs.setdefault(case, []).append(r[kernel] / 1e3)
    cfg = configs()
    print(f"report: {path}\nfused_experts kernel time [us], mean of reps 2..{REPS} (one chip):")
    table = {}
    for i, (tp, rows, union) in enumerate(cfg):
        us = runs.get(i, [])[1:]
        table[(rows, union, tp)] = sum(us) / len(us) if us else float("nan")
    print(f"{'rows':>4} {'union':>5} " + " ".join(f"{'TP' + str(tp):>9}" for tp in TPS) + "   us/expert by TP")
    for rows, union in CASES:
        vals = [table[(rows, union, tp)] for tp in TPS]
        per = [v / (union + 1) for v in vals]  # + the shared expert
        print(
            f"{rows:>4} {union:>5} " + " ".join(f"{v:9.1f}" for v in vals) + "   " + " ".join(f"{p:6.1f}" for p in per)
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        summarize(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        main()
