# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One-chip micro-benchmark of ttnn.experimental.moe_compute at the DSV4.1-Flash decode shapes.

1x1 mesh, cluster_axis=None (the SingleDevice path: tilize + 40-core matmul ring + local combine, no fabric). The
routed-expert config follows the rel8 catalog: bfp4 weights, MOE_COMPUTE_RING=40, MOE_COMPUTE_PIN_EAST_X=7,
LoFi with fp32 DEST off (MB_FP32=1 turns it on), CLAMPED_SILU limit 10, 12 experts per chip, hidden 5120, intermediate 2304, top-6 over
384 experts with the shipped sequential expert -> chip map (this chip owns experts 0..11).

Per token count N (mesh tokens a chip sees: B * (k + 1)) one trace of MB_REPS back-to-back calls is captured; for every
n (active experts on the chip) the routing tensors are rewritten in place and the trace replayed. Weights are random
(timing and stock-vs-new bit equality do not depend on their values).

Env: MB_TOKENS (16,24,32,48,64,96), MB_NEXP (1,2,3,4,5,6), MB_REPS (10), MB_REPLAYS (5), MB_OUT (output dir),
MB_DUMP=1 (one eager call per (N, n) into a zeroed output; outputs saved for bit-equality checks), MB_PROF=1 (eager
calls only, device profiler read per config), MB_TAG (label), MB_WCACHE (prepared host weights cache dir), MB_FP32,
MB_CHIP=r,c (run on that chip: a 1x1 submesh of the 4x8 mesh; the galaxy's chips come in two harvesting classes whose
DRAM-bank worker cores differ, and the 1x1 mesh is always the first chip).
"""
import json
import os
import random
import time

import pytest
import torch
from ttnn.operations.ccl import MoEActivationFunction

import ttnn

H, I, K_TOP, E_LOCAL, E_TOTAL = 5120, 2304, 6, 12, 384
OUT = os.environ.get("MB_OUT", "/tmp/mb")
TAG = os.environ.get("MB_TAG", "run")
TOKENS = [int(x) for x in os.environ.get("MB_TOKENS", "16,24,32,48,64,96").split(",")]
NEXP = [int(x) for x in os.environ.get("MB_NEXP", "1,2,3,4,5,6").split(",")]
REPS = int(os.environ.get("MB_REPS", "10"))
REPLAYS = int(os.environ.get("MB_REPLAYS", "5"))
DUMP = os.environ.get("MB_DUMP", "0") == "1"
PROF = os.environ.get("MB_PROF", "0") == "1"
# Production decode passes neither math_fidelity nor fp32_dest_acc_en: LoFi, fp32 DEST off.
FP32 = os.environ.get("MB_FP32", "0") == "1"
WCACHE = os.environ.get("MB_WCACHE", "")
CHIP = os.environ.get("MB_CHIP", "")
# (token, local expert) pairs per active expert, from the real-route statistics of the roofline note (B=4 ~2, B=8 ~2.5,
# B=16 ~4.3 tokens per active expert on a chip)
TOK_PER_EXPERT = {16: 2, 24: 2, 32: 3, 48: 3, 64: 4, 96: 4}


def chip_of(e):
    return ((e % 48) // 12) * 8 + e // 48  # shipped sequential map (tt/moe_place.py)


def routing(N, n, seed):
    """indices [N, 6] uint16 and scores [N, 6] bf16: exactly n of this chip's experts (0..11) active, each with
    TOK_PER_EXPERT[N] tokens; every other slot is a distinct expert of another chip."""
    g = random.Random(seed)
    local = sorted(g.sample(range(E_LOCAL), n))
    remote = [e for e in range(E_TOTAL) if chip_of(e) != 0]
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
            row[g.randrange(K_TOP)] = e
            idx[t] = torch.tensor(row, dtype=torch.int32)
    # a token can only hold an expert once; a remote duplicate created above is impossible (local ids are not remote)
    sc = torch.rand(N, K_TOP, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    act = sorted({int(e) for e in idx.flatten().tolist() if chip_of(int(e)) == 0})
    assert act == local, (act, local)
    return idx, sc, local


def prepared_weights(md):
    """Random bf16 experts packed by the decode's on-device packers (ttnn.experimental.prepare_*, ring from
    MOE_COMPUTE_RING) and quantized to bfloat4_b through the host; the host tensors are cached on local disk."""
    ring = int(os.environ.get("MOE_COMPUTE_RING", "8"))
    p01 = os.path.join(WCACHE, f"mb_w01_r{ring}.tensorbin") if WCACHE else ""
    p2 = os.path.join(WCACHE, f"mb_w2_r{ring}.tensorbin") if WCACHE else ""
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


@pytest.mark.parametrize("mesh_device", [(4, 8) if CHIP else (1, 1)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [pytest.param({"l1_small_size": 16384, "trace_region_size": 64_000_000}, id="t")], indirect=True
)
@pytest.mark.timeout(5400)
@torch.no_grad()
def test_moe_compute_bench(mesh_device):
    md = mesh_device
    if CHIP:
        r, c = (int(v) for v in CHIP.split(","))
        md = mesh_device.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(r, c))
    banks = ttnn.get_optimal_dram_bank_to_logical_worker_assignment(md, ttnn.NOC.RISCV_0_default)
    print(f"MB chip {CHIP or 'first'} bank worker cores {[(int(b.x), int(b.y)) for b in banks]}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k.startswith(("MOE_COMPUTE", "MZ_", "TT_METAL_MOE", "MB_"))}
    t0 = time.time()
    tt_w01, tt_w2, ring = prepared_weights(md)
    print(f"MB weights ready ring={ring} in {time.time() - t0:.1f}s env={env}", flush=True)
    out_h = 4  # ComputeConfig.output_height_shard_dim of the decode config
    drain = ttnn.experimental.get_moe_tilize_drain_core(md, out_h, 4, H)
    drain_crs = ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)})
    # [32, 384] like the decode's table (identical rows, one per mesh device), so the tilize reads as many pages
    mapping = torch.tensor([[chip_of(e) for e in range(E_TOTAL)]], dtype=torch.int32).repeat(32, 1)
    tt_map = ttnn.from_torch(
        mapping, device=md, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    results = []
    dumps = {}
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
        idx0, sc0, _ = routing(N, NEXP[0], seed=1000 * N + NEXP[0])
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
                fp32_dest_acc_en=FP32,
            )
            for j, t in enumerate(r):
                if j != 5:
                    ttnn.deallocate(t)

        call()  # compile
        ttnn.synchronize_device(md)
        tid = None
        if not PROF:
            tid = ttnn.begin_trace_capture(md, cq_id=0)
            for _ in range(REPS):
                call()
            ttnn.end_trace_capture(md, tid, cq_id=0)
            ttnn.synchronize_device(md)
        for n in NEXP:
            idx, sc, local = routing(N, n, seed=1000 * N + n)
            ttnn.copy_host_to_device_tensor(host_i(idx), tt_i)
            ttnn.copy_host_to_device_tensor(host_s(sc), tt_s)
            ttnn.synchronize_device(md)
            rec = {"N": N, "n": n, "local": local, "tag": TAG}
            if PROF:
                for _ in range(3):
                    call()
                ttnn.synchronize_device(md)
                ttnn.ReadDeviceProfiler(md)
                print(f"MBPROF N={N} n={n} local={local}", flush=True)
            else:
                ttnn.execute_trace(md, tid, cq_id=0, blocking=True)  # warm-up replay
                walls = []
                for _ in range(REPLAYS):
                    a = time.perf_counter()
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(md)
                    walls.append((time.perf_counter() - a) / REPS * 1e6)
                walls.sort()
                rec.update(us_min=walls[0], us_med=walls[len(walls) // 2], us_all=walls)
                floor = n * 3 * H * I * 0.5625 / 511.6e9 * 1e6
                rec["floor_us"] = floor
                print(
                    f"MB {TAG} N={N} n={n} us/call med {rec['us_med']:.2f} min {rec['us_min']:.2f} floor {floor:.1f}",
                    flush=True,
                )
            if DUMP:
                ttnn.copy_host_to_device_tensor(zeros_out, tt_out)
                call()
                ttnn.synchronize_device(md)
                dumps[f"N{N}_n{n}"] = ttnn.to_torch(tt_out).clone()
            results.append(rec)
        if tid is not None:
            ttnn.release_trace(md, tid)
        for t in (tt_x, tt_i, tt_s, tt_out):
            ttnn.deallocate(t)
        with open(os.path.join(OUT, f"mb_{TAG}.json"), "w") as f:
            json.dump({"env": env, "results": results}, f, indent=1)
    if DUMP:
        torch.save(dumps, os.path.join(OUT, f"mb_{TAG}_dump.pt"))
    print(f"MB done {TAG} {len(results)} configs in {time.time() - t0:.0f}s", flush=True)
