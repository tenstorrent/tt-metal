# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""One GDN decode step per chip at the Qwen4 TP4 shape (32 users, 8 v / 4 qk heads x 128): PCC over consecutive steps
against the oracle (main tt/gdn.py, "virtual TP4": the four head shards in turn on this one chip) and device time in
trace replay.  ``--variant custom`` = the ported fused gdn_step (sigmoid gate), ``--variant stock`` =
ttnn.experimental.gdn.gdn_decode_step (hard-wired silu(z): PERF-ONLY, its PCC is taken against the silu form of the
reference, ``gated_sigmoid * z``).

Run on a claimed chip:  chips.sh run b2-gdn -- python <this file> --variant custom --label p0_custom
Prints one JSON line per record (also appended to --out)."""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)  # the JIT resolves relative kernel paths against the cwd first
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=("custom", "stock"), required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--mode", choices=("pcc", "bench", "both", "tracepcc", "prof"), default="both")
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--secs", type=float, default=15.0)
ap.add_argument("--calls", type=int, default=20, help="calls per captured trace")
ap.add_argument("--aux-mem", choices=("dram", "l1"), default="dram", help="ring slots + taps placement (custom)")
ap.add_argument(
    "--state-layout", choices=("interleaved", "sharded"), default="interleaved", help="state tensor layout (custom)"
)
ap.add_argument("--out-mem", choices=("dram", "l1"), default="l1", help="op output placement")
ap.add_argument("--stock-fast", type=int, default=1, help="stock: fast_mode (and fp32_state when 1)")
ap.add_argument(
    "--stock-sigmoid",
    type=int,
    default=0,
    help="stock: pass gate_sigmoid=True (needs b2/b2-gdn/stock_sigmoid.patch built); PCC then vs the sigmoid oracle",
)
ap.add_argument("--out", default=None)
args = ap.parse_args()

OUT = args.out or f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/{args.label}.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT, "a")
stop = False


def on_term(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, on_term)


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


MEM = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
rec(
    ev="open",
    label=args.label,
    variant=args.variant,
    visible=os.environ.get("TT_VISIBLE_DEVICES"),
    cache=os.environ.get("TT_METAL_CACHE"),
    grid=str(mesh.compute_with_storage_grid_size()),
    args=vars(args),
)


def up(t, dtype, mem=ttnn.DRAM_MEMORY_CONFIG, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=mem, mesh_mapper=rep)


def host_tile(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)


def down(t):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()  # 1x1 mesh: the one chip


def pack_taps(taps):
    """taps [4, 2048] -> stock packed [Nv, 4, 32, 32]: head h's [q(hk) | k(hk) | v(h)] channel chunk c in tile rows 2c and 2c+1."""
    out = torch.zeros(D.HEADS, 4, 32, 32, dtype=torch.bfloat16)
    for h in range(D.HEADS):
        hk = h // D.GQA
        for j in range(4):
            r = taps[j]
            chunks = torch.cat(
                [
                    r[hk * D.HEAD_DIM : (hk + 1) * D.HEAD_DIM],
                    r[D.QK_WIDTH + hk * D.HEAD_DIM : D.QK_WIDTH + (hk + 1) * D.HEAD_DIM],
                    r[2 * D.QK_WIDTH + h * D.HEAD_DIM : 2 * D.QK_WIDTH + (h + 1) * D.HEAD_DIM],
                ]
            ).reshape(-1, 32)
            n = chunks.shape[0]
            for par in (0, 1):
                out[h, j, par : 2 * n + par : 2, :] = chunks
    return out


class CustomShard:
    """Device tensors of one head shard for the fused gdn_step and its host reference."""

    def __init__(self, weights, d):
        self.d = d
        self.taps, self.dt_bias, self.neg_exp_a, self.norm, self.out_w = H.shard_constants(weights, d)
        aux = MEM[args.aux_mem]
        self.ring = [up(torch.zeros(1, 1, D.USERS, D.QKV_WIDTH), ttnn.bfloat16, aux) for _ in range(4)]
        self.taps_dev = [up(self.taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, aux) for i in range(4)]
        dt = up(self.dt_bias.reshape(1, 1, 1, -1), ttnn.float32)
        na = up(self.neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
        self.constants = gs.constant_tiles(mesh, dt, na)
        self.norm_dev = up(
            self.norm.reshape(1, 1, 1, -1),
            ttnn.bfloat16,
            ttnn.L1_MEMORY_CONFIG if os.environ.get("QWEN4_GDN_CONST_MEM") == "l1" else ttnn.DRAM_MEMORY_CONFIG,
        )
        self.head_major = args.state_layout == "sharded"
        self.state = up(
            torch.zeros(*((D.HEADS, D.USERS) if self.head_major else (D.USERS, D.HEADS)), D.HEAD_DIM, D.HEAD_DIM),
            ttnn.float32,
            gs.state_memory_config(D.USERS, mesh) if self.head_major else ttnn.DRAM_MEMORY_CONFIG,
        )
        self.out = fp.allocate((1, 1, D.USERS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, MEM[args.out_mem])
        self.projected = up(
            torch.zeros(1, 1, D.USERS, H.PROJECTION_WIDTH), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG
        )  # the matmul's L1 output in the model
        self.ref_state = torch.zeros(D.USERS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
        self.host_ring = H.HostRing()

    def call(self, step):
        r = self.ring
        gs.run(
            self.projected,
            [r[(step + 1) % 4], r[(step + 2) % 4], r[(step + 3) % 4]],
            r[step % 4],
            self.taps_dev,
            self.constants,
            self.norm_dev,
            self.state,
            self.out,
        )

    def load(self, row):
        ttnn.copy_host_to_device_tensor(host_tile(row.reshape(1, 1, D.USERS, -1)), self.projected)

    def read_out(self):
        return down(self.out).reshape(D.USERS, D.VALUE_WIDTH)

    def read_state(self):
        if self.head_major:
            return down(self.state).reshape(D.HEADS, D.USERS, D.HEAD_DIM, D.HEAD_DIM).permute(1, 0, 2, 3).contiguous()
        return down(self.state).reshape(D.USERS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)


class StockShard:
    """Device tensors of one head shard for ttnn.experimental.gdn.gdn_decode_step (packed history and taps)."""

    def __init__(self, weights, d):
        self.d = d
        self.taps, self.dt_bias, self.neg_exp_a, self.norm, self.out_w = H.shard_constants(weights, d)
        self.dtb = up(self.dt_bias.reshape(1, 1, 1, -1), ttnn.float32)
        self.nea = up(self.neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
        self.w = up(self.norm, ttnn.bfloat16)
        self.taps_dev = up(pack_taps(self.taps), ttnn.bfloat16)
        self.hist = up(torch.zeros(D.USERS, D.HEADS, 4, 32, 32), ttnn.bfloat16)
        self.state = up(torch.zeros(D.USERS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM), ttnn.float32)
        self.qkv = up(torch.zeros(1, D.USERS, H.STOCK_WIDTH), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
        self.last = None
        self.ref_state = torch.zeros(D.USERS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
        self.host_ring = H.HostRing()

    def call(self, step=0):
        fast = bool(args.stock_fast)
        extra = {"gate_sigmoid": True} if args.stock_sigmoid else {}
        self.last = ttnn.experimental.gdn.gdn_decode_step(
            self.qkv,
            self.dtb,
            self.nea,
            self.state,
            self.w,
            D.HEADS,
            D.QK_HEADS,
            D.HEAD_DIM,
            D.HEAD_DIM,
            scale=D.HEAD_DIM**-0.5,
            memory_config=MEM[args.out_mem],
            output_dtype=ttnn.bfloat16,
            conv_hist=self.hist,
            conv_taps=self.taps_dev,
            qkvz_dim=H.A_COLUMN,
            fast_mode=fast,
            fp32_state=fast,
            **extra,
        )
        return self.last

    def load(self, row):
        ttnn.copy_host_to_device_tensor(host_tile(row.reshape(1, D.USERS, -1)), self.qkv)

    def read_out(self):
        return down(self.last).reshape(D.USERS, D.VALUE_WIDTH)

    def read_state(self):
        return down(self.state).reshape(D.USERS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)


def pcc_run():
    weights = H.make_layer(7)
    xs = H.step_inputs(11, args.steps)
    oracle = H.OracleRun(weights)
    Shard = CustomShard if args.variant == "custom" else StockShard
    shards = [Shard(weights, d) for d in range(D.TP)]
    ok = True
    first_call_ms = None
    for step, x in enumerate(xs):
        expected = oracle.step(x)
        total = torch.zeros(D.USERS, D.HIDDEN)
        gated_pccs, state_pccs, ring_ok = [], [], True
        for d, sh in enumerate(shards):
            row = H.shard_rows(weights, d, x, stock=args.variant == "stock")
            sh.load(row)
            t0 = time.perf_counter()
            sh.call(step)
            ttnn.synchronize_device(mesh)
            if first_call_ms is None:
                first_call_ms = (time.perf_counter() - t0) * 1e3
            gated = sh.read_out()
            # host reference of the kernel arithmetic (sigmoid gate), the same call on the sigmoid row
            prow = H.shard_rows(weights, d, x)
            older = sh.host_ring.push(prow)
            sh.ref_state, ref_gated, *_ = gs.reference_step(
                prow, older, list(sh.taps), sh.dt_bias, sh.neg_exp_a, sh.norm, sh.ref_state
            )
            if args.variant == "stock" and not args.stock_sigmoid:
                # stock gates with silu(z): n * silu(z) = (n * sigmoid(z)) * z; perf-only variant, own contract
                z = prow[:, D.QKV_WIDTH : D.QKV_WIDTH + D.VALUE_WIDTH].float()
                ref_gated = (ref_gated.float() * z).to(torch.bfloat16)
            gated_pccs.append(H.pcc(gated, ref_gated))
            state_pccs.append(H.pcc(sh.read_state(), oracle.state.recurrent[:, d * D.HEADS : (d + 1) * D.HEADS]))
            if args.variant == "custom":  # the ring slot written this step must hold the projection's q|k|v exactly
                landed = down(sh.ring[step % 4]).reshape(D.USERS, D.QKV_WIDTH)
                ring_ok &= bool(torch.equal(landed.to(torch.bfloat16), row[:, : D.QKV_WIDTH]))
            total += gated.float() @ sh.out_w.float().t()
        layer_pcc = H.pcc(total, expected) if args.variant == "custom" else None
        st = dict(
            ev="pcc",
            step=step,
            gated_pcc_min=min(gated_pccs),
            state_pcc_min=min(state_pccs),
            ring_exact=ring_ok if args.variant == "custom" else None,
            layer_out_pcc=layer_pcc,
        )
        rec(**st)
        ok &= min(gated_pccs) >= 0.999 and min(state_pccs) >= 0.9999 and ring_ok
        if layer_pcc is not None:
            ok &= layer_pcc >= 0.999
    rec(
        ev="pcc_summary", variant=args.variant, steps=args.steps, passed=bool(ok), first_call_ms=round(first_call_ms, 1)
    )
    for sh in shards[1:]:
        pass
    return shards[0], ok


def trace_pcc():
    """The deployment pattern on one shard: 4 traces, one per ring phase (the ring tensors are bound at capture, so a
    trace is valid at positions congruent mod 4), replayed in step order on a persistent projection tensor."""
    weights = H.make_layer(7)
    xs = H.step_inputs(11, args.steps)
    oracle = H.OracleRun(weights)
    sh = CustomShard(weights, 0)
    for ph in range(4):  # compile every phase eagerly, then zero the state and the ring again
        sh.load(H.shard_rows(weights, 0, xs[0]))
        sh.call(ph)
    ttnn.synchronize_device(mesh)
    traces = []
    for ph in range(4):
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        sh.call(ph)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        traces.append(tid)
    ttnn.synchronize_device(mesh)
    if sh.head_major:  # the sharded head-major state is zeroed by a device-side copy of a fresh zero tensor
        fresh = up(torch.zeros(*sh.state.shape), ttnn.float32, gs.state_memory_config(D.USERS, mesh))
        ttnn.copy(fresh, sh.state)
        ttnn.synchronize_device(mesh)
    else:
        zeros_state = ttnn.from_torch(
            torch.zeros(D.USERS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT
        )
        ttnn.copy_host_to_device_tensor(zeros_state, sh.state)
    for slot in sh.ring:
        ttnn.copy_host_to_device_tensor(host_tile(torch.zeros(1, 1, D.USERS, D.QKV_WIDTH)), slot)
    ok = True
    for step, x in enumerate(xs):
        oracle.step(x)
        row = H.shard_rows(weights, 0, x)
        sh.load(row)
        ttnn.execute_trace(mesh, traces[step % 4], cq_id=0, blocking=True)
        older = sh.host_ring.push(row)
        sh.ref_state, ref_gated, *_ = gs.reference_step(
            row, older, list(sh.taps), sh.dt_bias, sh.neg_exp_a, sh.norm, sh.ref_state
        )
        g_pcc = H.pcc(sh.read_out(), ref_gated)
        s_pcc = H.pcc(sh.read_state(), oracle.state.recurrent[:, : D.HEADS])
        landed = down(sh.ring[step % 4]).reshape(D.USERS, D.QKV_WIDTH)
        ring_ok = bool(torch.equal(landed.to(torch.bfloat16), row[:, : D.QKV_WIDTH]))
        rec(ev="tracepcc", step=step, phase=step % 4, gated_pcc=g_pcc, state_pcc=s_pcc, ring_exact=ring_ok)
        ok &= g_pcc >= 0.999 and s_pcc >= 0.9999 and ring_ok
    for tid in traces:
        ttnn.release_trace(mesh, tid)
    rec(ev="tracepcc_summary", passed=bool(ok), steps=args.steps)
    return ok


def prof(sh):
    """Eager calls with the device profiler (TT_METAL_DEVICE_PROFILER=1): per-core kernel start/end land in the profiler CSV."""
    sh.call(0)
    ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)
    for i in range(4):
        sh.call(1)
        ttnn.synchronize_device(mesh)
        ttnn.ReadDeviceProfiler(mesh)
    rec(ev="prof_done")


def bench(sh):
    """Trace of ``--calls`` back-to-back calls on one shard (32 users x 8 heads); replay windows of 10 replays."""
    ttnn.synchronize_device(mesh)
    sh.call(0)
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    keep = [sh.call(1) for _ in range(args.calls)]
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins, t_end = [], time.time() + args.secs
    while time.time() < t_end and not stop:
        t0 = time.perf_counter()
        for _ in range(10):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / (10 * args.calls) * 1e6)
    ttnn.release_trace(mesh, tid)
    del keep
    wins.sort()
    med = wins[len(wins) // 2]
    state_bytes = 2 * D.STATE_BYTES_PER_LAYER
    rec(
        ev="bench",
        variant=args.variant,
        calls_per_trace=args.calls,
        windows=len(wins),
        median_us=round(med, 2),
        min_us=round(wins[0], 2),
        max_us=round(wins[-1], 2),
        state_GBps_median=round(state_bytes / med / 1e3, 1),
        bound_us={k: round(D.bound_us(v), 1) for k, v in D.PEAK_GBPS.items()},
        pct_of_bound_455=round(100 * D.bound_us() / med, 1),
        pct_of_bound_360=round(100 * D.bound_us(D.PEAK_GBPS["interleaved_matmul"]) / med, 1),
    )


rc = 0
try:
    if args.mode == "tracepcc":
        sys.exit(0 if trace_pcc() else 3)
    shard0, ok = pcc_run() if args.mode in ("pcc", "both") else (None, True)
    if args.mode == "prof":
        weights = H.make_layer(7)
        shard0 = CustomShard(weights, 0)
        shard0.load(H.shard_rows(weights, 0, H.step_inputs(11, 1)[0], stock=False))
        prof(shard0)
    if args.mode in ("bench", "both") and not stop:
        if shard0 is None:
            weights = H.make_layer(7)
            shard0 = (CustomShard if args.variant == "custom" else StockShard)(weights, 0)
            shard0.load(H.shard_rows(weights, 0, H.step_inputs(11, 1)[0], stock=args.variant == "stock"))
        bench(shard0)
    rc = 0 if ok else 3
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed", terminated=stop)
sys.exit(rc)
