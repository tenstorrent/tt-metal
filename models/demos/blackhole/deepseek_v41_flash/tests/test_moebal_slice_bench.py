# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One-chip moe_compute micro-benchmark at TP-sliced expert widths (EP x TP decode layouts of DSV4.1-Flash).

An EP16xTP2 chip holds 24 slices of width 1152, an EP8xTP4 chip 48 slices of width 576: the same weight bytes as today's 12
experts of width 2304. This times one moe_compute call against the number n of active slices on the chip, so the per-slice
fixed cost (the part that does not shrink with the width) can be read off the slope.

1x1 mesh, cluster_axis=None (the SingleDevice path: tilize + matmul ring + local combine, no fabric), bfp4 weights, LoFi,
CLAMPED_SILU 10, hidden 5120, top-6. Experts 0..E-1 sit on this chip; every other expert id maps to another chip.
Per token count N one trace of MB_REPS calls is captured and replayed for every n (routing tensors rewritten in place).
Weights are random: timing does not depend on their values.

Env: MB_I (slice width, 2304), MB_E (slices per chip, 12 * 2304 / MB_I), MB_TOKENS (32,96), MB_NEXP (1,2,4,8),
MB_REPS (10), MB_REPLAYS (5), MB_OUT, MB_TAG, MB_WCACHE (prepared host weights cache dir).
"""
import json
import os
import random
import time

import pytest
import torch
from ttnn.operations.ccl import MoEActivationFunction

import ttnn

H, K_TOP, E_TOTAL = 5120, 6, 384
I = int(os.environ.get("MB_I", "2304"))
E_LOCAL = int(os.environ.get("MB_E", str(12 * 2304 // I)))
OUT = os.environ.get("MB_OUT", "/tmp/mb")
TAG = os.environ.get("MB_TAG", "run")
TOKENS = [int(x) for x in os.environ.get("MB_TOKENS", "32,96").split(",")]
NEXP = [int(x) for x in os.environ.get("MB_NEXP", "1,2,4,8").split(",")]
REPS = int(os.environ.get("MB_REPS", "10"))
REPLAYS = int(os.environ.get("MB_REPLAYS", "5"))
WCACHE = os.environ.get("MB_WCACHE", "")
# tokens per active expert (slice) on a chip, real-route statistics of the roofline note
TOK_PER_EXPERT = {16: 2, 24: 2, 32: 3, 48: 3, 64: 4, 96: 4}


def chip_of(e):
    return 0 if e < E_LOCAL else 1 + (e - E_LOCAL) % 31


def routing(N, n, seed):
    """indices [N, 6] and scores [N, 6]: exactly n of this chip's slices active, TOK_PER_EXPERT[N] tokens each; every other
    slot is an expert of another chip"""
    g = random.Random(seed)
    local = sorted(g.sample(range(E_LOCAL), n))
    remote = list(range(E_LOCAL, E_TOTAL))
    tpe = min(TOK_PER_EXPERT.get(N, 3), N)
    idx = torch.zeros(N, K_TOP, dtype=torch.int32)
    for t in range(N):
        idx[t] = torch.tensor(g.sample(remote, K_TOP), dtype=torch.int32)
    toks = g.sample(range(N), N)
    for j, e in enumerate(local):
        for q in range(tpe):
            t = toks[(j * tpe + q) % N]
            row = idx[t].tolist()
            if e in row:
                continue
            free = [s for s in range(K_TOP) if row[s] >= E_LOCAL]
            row[g.choice(free)] = e
            idx[t] = torch.tensor(row, dtype=torch.int32)
    sc = torch.rand(N, K_TOP, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    act = sorted({int(e) for e in idx.flatten().tolist() if e < E_LOCAL})
    assert act == local, (act, local)
    return idx, sc


def prepared_weights(md):
    ring = int(os.environ.get("MOE_COMPUTE_RING", "8"))
    key = f"mbs_I{I}_E{E_LOCAL}_r{ring}"
    p01 = os.path.join(WCACHE, f"{key}_w01.tensorbin") if WCACHE else ""
    p2 = os.path.join(WCACHE, f"{key}_w2.tensorbin") if WCACHE else ""
    wmc = ttnn.experimental.get_weight_mem_configs(
        md, num_layers=1, experts_per_device=E_LOCAL, hidden_size=H, intermediate_size=I, has_bias=False
    )
    if p01 and os.path.exists(p01) and os.path.exists(p2):
        h01, h2 = ttnn.load_tensor(p01), ttnn.load_tensor(p2)
    else:
        g = torch.Generator().manual_seed(1234)
        up = lambda shape: ttnn.from_torch(
            (torch.randn(*shape, generator=g) * 0.03).to(torch.bfloat16),
            device=md,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
        )
        w0, w1, w2 = up((1, E_LOCAL, H, I)), up((1, E_LOCAL, H, I)), up((1, E_LOCAL, I, H))
        w01p = ttnn.experimental.prepare_w0_w1_tensor_for_moe_compute(w0, w1, L=1, E=E_LOCAL, K=H, N=I)
        w2p = ttnn.experimental.prepare_w2_tensor_for_moe_compute(w2, L=1, E=E_LOCAL, N=I, K=H)
        for t in (w0, w1, w2):
            ttnn.deallocate(t)
        h01 = ttnn.experimental.quantize_weights_via_host(w01p, dtype=ttnn.bfloat4_b, memory_config=None)
        h2 = ttnn.experimental.quantize_weights_via_host(w2p, dtype=ttnn.bfloat4_b, memory_config=None)
        ttnn.deallocate(w01p)
        ttnn.deallocate(w2p)
        if p01:
            os.makedirs(WCACHE, exist_ok=True)
            ttnn.dump_tensor(p01, h01)
            ttnn.dump_tensor(p2, h2)
    return ttnn.to_device(h01, md, memory_config=wmc.w0_w1), ttnn.to_device(h2, md, memory_config=wmc.w2), ring


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [pytest.param({"l1_small_size": 16384, "trace_region_size": 64_000_000}, id="t")], indirect=True
)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_moebal_slice_bench(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k.startswith(("MOE_COMPUTE", "MZ_", "TT_METAL_MOE", "MB_"))}
    t0 = time.time()
    tt_w01, tt_w2, ring = prepared_weights(md)
    print(f"MBS weights ready I={I} E={E_LOCAL} ring={ring} in {time.time() - t0:.1f}s env={env}", flush=True)
    out_h = 4  # ComputeConfig.output_height_shard_dim of the decode config
    drain = ttnn.experimental.get_moe_tilize_drain_core(md, out_h, 4, H)
    drain_crs = ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)})
    mapping = torch.tensor([[chip_of(e) for e in range(E_TOTAL)]], dtype=torch.int32).repeat(32, 1)
    tt_map = ttnn.from_torch(
        mapping, device=md, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    results = []
    for N in TOKENS:
        l1_hs = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(drain_crs, [N, K_TOP], ttnn.ShardOrientation.ROW_MAJOR),
        )
        x = (torch.rand(1, N, H, generator=torch.Generator().manual_seed(N)) - 0.5).to(torch.bfloat16)
        tt_x = ttnn.from_torch(
            x, device=md, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        idx0, sc0 = routing(N, NEXP[0], seed=1000 * N + NEXP[0])
        host_i = lambda i: ttnn.from_torch(i.reshape(1, N, K_TOP), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16)
        host_s = lambda s: ttnn.from_torch(s.reshape(1, N, K_TOP), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
        tt_i = ttnn.to_device(host_i(idx0), md, memory_config=l1_hs)
        tt_s = ttnn.to_device(host_s(sc0), md, memory_config=l1_hs)
        zeros_out = ttnn.from_torch(torch.zeros(K_TOP, N, H, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT)
        tt_out = ttnn.to_device(zeros_out, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def call():
            r = ttnn.experimental.moe_compute(
                tt_x,
                tt_i,
                tt_s,
                tt_map,
                tt_w01,
                tt_w2,
                layer_id=0,
                output_height_shard_dim=out_h,
                intermediate_size=I,
                cluster_axis=None,
                optional_output_tensor=tt_out,
                activation_type=MoEActivationFunction.CLAMPED_SILU,
                activation_limit=10.0,
                num_shared_experts_per_device=0,
                math_fidelity=ttnn.MathFidelity.LoFi,
                fp32_dest_acc_en=False,
            )
            for j, t in enumerate(r):
                if j != 5:
                    ttnn.deallocate(t)

        call()  # compile
        ttnn.synchronize_device(md)
        tid = ttnn.begin_trace_capture(md, cq_id=0)
        for _ in range(REPS):
            call()
        ttnn.end_trace_capture(md, tid, cq_id=0)
        ttnn.synchronize_device(md)
        for n in NEXP:
            if n > E_LOCAL:
                continue
            idx, sc = routing(N, n, seed=1000 * N + n)
            ttnn.copy_host_to_device_tensor(host_i(idx), tt_i)
            ttnn.copy_host_to_device_tensor(host_s(sc), tt_s)
            ttnn.synchronize_device(md)
            ttnn.execute_trace(md, tid, cq_id=0, blocking=True)  # warm-up replay
            walls = []
            for _ in range(REPLAYS):
                a = time.perf_counter()
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                walls.append((time.perf_counter() - a) / REPS * 1e6)
            walls.sort()
            floor = n * 3 * H * I * 0.5625 / 511.6e9 * 1e6
            rec = {
                "N": N,
                "n": n,
                "I": I,
                "E": E_LOCAL,
                "ring": ring,
                "us_min": walls[0],
                "us_med": walls[len(walls) // 2],
            }
            rec["floor_us"] = floor
            results.append(rec)
            print(
                f"MBS {TAG} I={I} E={E_LOCAL} ring={ring} N={N} n={n} us/call med {rec['us_med']:.2f} min {rec['us_min']:.2f} floor {floor:.1f}",
                flush=True,
            )
        ttnn.release_trace(md, tid)
        for t in (tt_x, tt_i, tt_s, tt_out):
            ttnn.deallocate(t)
        with open(os.path.join(OUT, f"mbs_{TAG}.json"), "w") as f:
            json.dump({"env": env, "results": results}, f, indent=1)
    print(f"MBS done {TAG} {len(results)} configs in {time.time() - t0:.0f}s", flush=True)
