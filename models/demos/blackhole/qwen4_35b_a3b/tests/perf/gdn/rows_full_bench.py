# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-A0b (DFLASH2_PLAN.md K-A first gate): per-layer time of the multi-row GDN proxy WITH the per-row work, ONE chip, trace replay.

Variants ``full:replay`` (``QWEN4_GDN_ROWS_FULL`` bits 1 per-row work, 2 V2 records, 4 V1 snapshots; replay = V2 read-side passes; ``stub`` = the G-A0 recurrence-only stub, ``base`` = the plain 1-row kernel) at B lanes
and R rows per lane (B * R <= 32, tile row lane * R + j).  Traces of ``--calls`` back-to-back calls are replayed in ALTERNATING windows (the order rotates every round); the report is the median us per call:
  t_base                 one launch, 1 row per lane (B rows)               = today's gdn_step, the serial chain's unit
  t_R(variant)           one launch with R rows per lane
  slope_vs_base          (t_R - t_base) / (R - 1)   us per extra row per layer (x 30 layers / 1000 = ms per round per extra row)
  state roofline         read + write of B x 8 x 64 KB fp32 state at 455 GB/s (+ the records / snapshots the variant moves)
Decision rules, pre-registered:
  * G-A0 (the stub, recurrence only; D-698a): PASS t_8 <= 200 us and slope <= 17 us.  Reproduced here as variant ``stub``.
  * G-A0b (this script; the OLD rule of KSPEC_KERNEL_PLAN s6 / DFLASH2_PLAN 3.2): PASS t_8 <= 200 us and slope <= 17 us with the per-row work in; FAIL_STOP t_8 > 300 us or slope > 25.5 us (ends the multi-row GDN track).
    V1 vs V2: V1 (snapshots, ``--depth-out 2``) is built first iff its t_8 <= 200 us, else V2 (records + replay).
  * c-minimization TARGET (D-716, informational for this SEQUENTIAL proxy, binding for the real kernel's G-A1): slope <= 6 us/row/layer (0.18 ms/row over 30 layers); > 13 is a stop.  The proxy repeats the
    recurrence R times, so its slope is expected near the G-A0 13 us plus the per-row extras: the number that matters here is how much the extras add (the report prints ``extras_us_per_row`` = slope(variant) - slope(stub)).
``--compile-only`` (mock device, no trace, no timing) builds every variant once: syntax / CB / argument check for the window script.
G-A0c (the census stub of the chunked / WY form, ``QWEN4_GDN_ROWS_CHUNKED_STUB``; needs ``QWEN4_GDN_OUTLINE=1``): variants ``chunk`` (Neumann solve) and ``chunk2`` (SFPU ``triangle_solve_tile``), B lanes x R rows (R = W).
  Pre-registered (coordinator, D-719): PASS t_8 <= 100 us per layer at B = 4 (``ga0c.verdict`` = PASS); STOP t_8 > 150 us; in between AMBER.  The slope band is READ FROM t_4 / t_5 / t_8 (the ``ga0c`` record: least-squares us per row and the
  intercept of t(W), the model's t(W) = 84.7 / 85.8 / 87.6 us with its +-40 % band on the 29.4 .. 30 us chunk-side terms, KA_DESIGN.md section 3); each cell also prints ``meets_target`` (slope vs base <= 6, the D-716 G-A1 line).
Run on one claimed chip:  chips.sh run <task> -- python <this file> --label ga0b [--rows 4,8]   (QWEN4_GDN_DEPTH_OUT=1 for every variant but V1; ``--depth-out 2`` run separately for the V1 variant)."""

import argparse
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--rows", default="4", help="lanes B to measure; B = 8 runs R = 4 (B * R <= 32)")
ap.add_argument(
    "--variants", default="stub,1:0,3:0,3:3,5:0", help="comma list: stub | full:replay (5:0 = V1 needs --depth-out 2)"
)
ap.add_argument("--reps", default="2,4,8", help="rows per lane R of the proxy (B * R <= 32 is applied)")
ap.add_argument("--depth-out", type=int, default=1)
ap.add_argument("--calls", type=int, default=20)
ap.add_argument("--secs", type=float, default=12.0)
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--compile-only", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()
if args.compile_only:
    os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = os.environ.get(
        "GS_MOCK_DESC",
        "/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml",
    )
    os.environ.pop("TT_VISIBLE_DEVICES", None)
REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
os.environ["QWEN4_GDN_DEPTH_OUT"] = str(args.depth_out)
os.environ.setdefault("QWEN4_GDN_DEPTH_IN_ITEMS", "1")

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

gdn_p3.configure()
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402

BS = [int(b) for b in args.rows.split(",")]
REPS = [int(r) for r in args.reps.split(",")]


def parse_variant(v):
    """-> (name, full, replay, chunked): ``stub``; ``chunk`` / ``chunk2`` (G-A0c, full 3 / replay 1 implied), optionally ``chunk@ABL`` (perf ablation bitmask QWEN4_GDN_CHUNK_ABL, garbage results,
    kernels/compute.cpp lists the bits) and / or ``chunk+OPT`` (QWEN4_GDN_CHUNK_OPT, real variants, e.g. ``chunk+1`` = the reordered writer) and / or ``chunk~FID`` (QWEN4_GDN_FIDELITY of the
    compute kernel: LoFi | HiFi2 | HiFi3 | HiFi4; default = the env, HiFi4) and / or a trailing ``!`` (QWEN4_GDN_FILL_UNROLL=1, the production lever F1, ON by default at B = 4 | 8 in model.py; without it the cell
    runs F1 = 0: the pre-registered G-A0c figures); ``full:replay`` (G-A0b).  ``chunked`` packs mode | ABL << 8 | OPT << 24 | FID << 32 | F1 << 40 (FID 1 .. 4 = LoFi .. HiFi4).
    """
    if v == "stub":
        return v, 0, 0, 0
    m = re.fullmatch(r"(chunk2?)(?:@(\d+))?(?:\+(\d+))?(?:~(LoFi|HiFi[234]))?(!)?", v)
    if m:
        fid = ["LoFi", "HiFi2", "HiFi3", "HiFi4"].index(m[4]) + 1 if m[4] else 0
        return (
            v,
            3,
            1,
            (1 if m[1] == "chunk" else 2)
            | int(m[2] or 0) << 8
            | int(m[3] or 0) << 24
            | fid << 32
            | (1 if m[5] else 0) << 40,
        )
    return v, *(int(x) for x in v.split(":")), 0


VARIANTS = [parse_variant(v) for v in args.variants.split(",")]
F1_ENV0 = os.environ.get("QWEN4_GDN_FILL_UNROLL")
OLD_T8, OLD_SLOPE, STOP_F, TARGET, STOP_TARGET = 200.0, 17.0, 1.5, 6.0, 13.0
GA0C_PASS_T8, GA0C_STOP_T8 = 100.0, 150.0
MODEL_T = {
    4: 84.7,
    5: 85.8,
    8: 87.6,
}  # KA_DESIGN.md section 3 (B = 4, per layer, the census-based model); band +-40 % on the chunk-side terms (29.4 .. 30 us)
MODEL_BAND = 0.4 * 29.7
OUT = args.out or f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/{args.label}.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT, "a")
stop = False


def on_term(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, on_term)


def rec_(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), **({} if args.compile_only else dict(trace_region_size=96 << 20)))
rep = ttnn.ReplicateTensorToMesh(mesh)
rec_(
    ev="open",
    label=args.label,
    args=vars(args),
    grid=str(mesh.compute_with_storage_grid_size()),
    depth_out=gs.DEPTH_OUT,
    preset=os.environ.get("QWEN4_GDN_PRESET"),
)


def up(t, dtype, mem=DRAM, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=mem, mesh_mapper=rep)


weights = H.make_layer(7)
taps, dt_bias, neg_exp_a, norm, _ = H.shard_constants(weights, 0)
constants = gs.constant_tiles(
    mesh, up(dt_bias.reshape(1, 1, 1, -1), ttnn.float32), up(neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
)
taps_dev = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, L1) for i in range(4)]
norm_dev = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)


class Layer:
    """B lanes with R rows each (R = 1: the plain kernel): a warm state and ring from 4 warm-up tokens through the 1-row host reference, random projection rows."""

    def __init__(self, B, R):
        self.B, self.R, pr = B, R, B * R
        warm = [H.shard_rows(weights, 0, x) for x in H.step_inputs(args.seed + 50, 4, users=pr)]
        ring_host, state0 = H.HostRing(pr), torch.zeros(pr, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
        if not args.compile_only:
            for row in warm:
                state0, *_ = gs.reference_step(row, ring_host.push(row), list(taps), dt_bias, neg_exp_a, norm, state0)
        self.ring = [up(torch.zeros(1, 1, pr, D.QKV_WIDTH), ttnn.bfloat16, L1) for _ in range(3)]
        for slot, rows_host in zip(self.ring, ring_host.rows[:3]):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(rows_host.reshape(1, 1, pr, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), slot
            )
        self.newest = up(torch.zeros(1, 1, pr, D.QKV_WIDTH), ttnn.bfloat16, L1)
        self.proj = up(torch.zeros(1, 1, pr, H.PROJECTION_WIDTH), ttnn.bfloat16, L1)
        x_row = H.shard_rows(weights, 0, H.step_inputs(args.seed, 1, users=pr)[0])
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(x_row.reshape(1, 1, pr, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.proj
        )
        self.state = gdn_p3.alloc_state(mesh, B, state0[::R].contiguous() if R > 1 else state0)
        self.out = fp.allocate((1, 1, pr, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
        self.rec = up(torch.zeros(B * D.HEADS * R, 1, 1, gs.REC_PAGE_ELEMS), ttnn.float32, DRAM, ttnn.ROW_MAJOR_LAYOUT)
        self.snaps = [gdn_p3.alloc_state(mesh, B) for _ in range(R - 1)]

    def call(self, full, replay, stub_rows, chunked=0):
        os.environ["QWEN4_GDN_ROWS_STUB"] = str(stub_rows)
        if F1_ENV0 is None:  # the cells without ``!`` keep the environment's F1 value
            os.environ.pop("QWEN4_GDN_FILL_UNROLL", None)
        else:
            os.environ["QWEN4_GDN_FILL_UNROLL"] = F1_ENV0
        if chunked:
            os.environ["QWEN4_GDN_ROWS_CHUNKED_STUB"] = str(chunked & 255)
            os.environ["QWEN4_GDN_CHUNK_ABL"] = str((chunked >> 8) & 0xFFFF)
            os.environ["QWEN4_GDN_CHUNK_OPT"] = str((chunked >> 24) & 255)
            fid = (chunked >> 32) & 255
            if fid:
                os.environ["QWEN4_GDN_FIDELITY"] = ["LoFi", "HiFi2", "HiFi3", "HiFi4"][fid - 1]
            else:
                os.environ.pop("QWEN4_GDN_FIDELITY", None)
            if chunked >> 40:  # ``!``: the production lever F1
                os.environ["QWEN4_GDN_FILL_UNROLL"] = "1"
            os.environ.pop("QWEN4_GDN_ROWS_FULL", None)  # implied by the flag (3 / 1)
            os.environ.pop("QWEN4_GDN_ROWS_REPLAY", None)
        else:
            for e in (
                "QWEN4_GDN_ROWS_CHUNKED_STUB",
                "QWEN4_GDN_CHUNK_ABL",
                "QWEN4_GDN_CHUNK_OPT",
                "QWEN4_GDN_FIDELITY",
            ):
                os.environ.pop(e, None)
            os.environ["QWEN4_GDN_ROWS_FULL"] = str(full)
            os.environ["QWEN4_GDN_ROWS_REPLAY"] = str(replay)
        gs.run(
            self.proj, self.ring, self.newest, taps_dev, constants, norm_dev, self.state, self.out,
            rec=self.rec if (full & 2 or replay) else None, snaps=self.snaps if full & 4 else None,
        )  # fmt: skip


def traffic_bytes(B, R, full, replay):
    state = 2 * B * D.HEADS * D.HEAD_DIM * D.HEAD_DIM * 4
    snap = (R - 1) * B * D.HEADS * D.HEAD_DIM * D.HEAD_DIM * 4 if full & 4 else 0
    recs = (R + replay) * B * D.HEADS * gs.REC_PAGE_BYTES if (full & 2 or replay) else 0
    return state, snap, recs


def measure(B):
    layers = {R: Layer(B, R) for R in [1, *[r for r in REPS if B * r <= 32]]}
    # cells: (name, R, layer key, full, replay, stub rows): the G-A0 stub repeats the recurrence R times on the plain B-row layer; the G-A0b variants take the B * R-row layer
    cells = [("base", 1, 1, 0, 0, 1, 0)] + [
        (name, R, 1 if name == "stub" else R, full, replay, R if (name == "stub" or full) else 1, chunked)
        for name, full, replay, chunked in VARIANTS
        for R in layers
        if R > 1 and replay < R  # (the replay reads P < R records of the previous round)
    ]
    for (
        _,
        R,
        lk,
        full,
        replay,
        stub_rows,
        chunked,
    ) in cells:  # compile + warm every program eagerly (one program per cell)
        layers[lk].call(full, replay, stub_rows, chunked)
        if not args.compile_only:
            ttnn.synchronize_device(mesh)
        rec_(ev="built", B=B, R=R, full=full, replay=replay, stub_rows=stub_rows)
    if args.compile_only:
        return
    traces = {}
    for key, (_, R, lk, full, replay, stub_rows, chunked) in enumerate(cells):
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        keep = [layers[lk].call(full, replay, stub_rows, chunked) for _ in range(args.calls)]
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.synchronize_device(mesh)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        traces[key] = tid
        del keep
    wins = {k: [] for k in traces}
    t_end, rnd = time.time() + args.secs * len(cells) / 4, 0
    keys = list(traces)
    while time.time() < t_end and not stop:
        order = keys[rnd % len(keys) :] + keys[: rnd % len(keys)]
        if rnd % 2:
            order = order[::-1]
        for k in order:
            t0 = time.perf_counter()
            for _ in range(10):
                ttnn.execute_trace(mesh, traces[k], cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            wins[k].append((time.perf_counter() - t0) / (10 * args.calls) * 1e6)
        rnd += 1
    for tid in traces.values():
        ttnn.release_trace(mesh, tid)
    med = {k: sorted(w)[len(w) // 2] for k, w in wins.items() if w}
    t_base = med[0]
    stub_slope = {}
    for key, (name, R, _, full, replay, _, chunked_) in enumerate(cells):
        if key == 0 or key not in med:
            continue
        slope = (med[key] - t_base) / (R - 1)
        if name == "stub":
            stub_slope[R] = slope
        st, sn, rc = traffic_bytes(B, R, full, replay)
        verdict = "PASS" if med[key] <= OLD_T8 and slope <= OLD_SLOPE else "FAIL"
        if med[key] > STOP_F * OLD_T8 or slope > STOP_F * OLD_SLOPE:
            verdict = "FAIL_STOP (> 1.5x: ends the multi-row GDN track)"
        rec_(
            ev="ga0b", B=B, R=R, variant=name, full=full, replay=replay, chunk_abl=(chunked_ >> 8) & 0xFFFF, chunk_opt=(chunked_ >> 24) & 255, fidelity=(chunked_ >> 32) & 255, fill_unroll=bool(chunked_ >> 40), windows=len(wins[key]), t_us=round(med[key], 2), min_us=round(min(wins[key]), 2),
            t_base_us=round(t_base, 2), slope_us_per_row=round(slope, 2), slope_ms_per_round_30_layers=round(slope * 30 / 1000, 3),
            extras_us_per_row=round(slope - stub_slope[R], 2) if R in stub_slope and name != "stub" else None,
            target_us_per_row=TARGET, stop_us_per_row=STOP_TARGET, meets_target=slope <= TARGET, beyond_stop=slope > STOP_TARGET,
            state_bound_us_455=round(st / 455e3, 1), snapshot_bytes=sn, record_bytes=rc, serial_R_us=round(R * t_base, 2), speedup_vs_serial=round(R * t_base / med[key], 2),
            old_rule=dict(t8_us_max=OLD_T8, slope_us_max=OLD_SLOPE), verdict=verdict,
        )  # fmt: skip
    for name in dict.fromkeys(
        n for n, *_ in cells if n.startswith("chunk")
    ):  # G-A0c summary per variant: t(W) over the measured R, the slope band from the fit, the pre-registered verdict at R = 8 (B = 4)
        ts = {R: med[k] for k, (n, R, *_) in enumerate(cells) if n == name and k in med}
        if not ts:
            continue
        ws = sorted(ts)
        fit = None
        if len(ws) >= 2:  # least squares t = a + b W
            mw, mt = sum(ws) / len(ws), sum(ts[w] for w in ws) / len(ws)
            b = sum((w - mw) * (ts[w] - mt) for w in ws) / sum((w - mw) ** 2 for w in ws)
            fit = dict(slope_us_per_row=round(b, 3), intercept_us=round(mt - b * mw, 2))
        t8 = ts.get(8)
        rec_(
            ev="ga0c", B=B, variant=name, t_us={w: round(ts[w], 2) for w in ws}, t_base_us=round(t_base, 2), fit=fit,
            slope_vs_base={w: round((ts[w] - t_base) / (w - 1), 2) for w in ws},
            model_t_us={w: MODEL_T[w] for w in ws if w in MODEL_T}, model_band_us=round(MODEL_BAND, 1),
            inside_model_band={w: abs(ts[w] - MODEL_T[w]) <= MODEL_BAND for w in ws if w in MODEL_T and B == 4},
            pass_t8_us=GA0C_PASS_T8, stop_t8_us=GA0C_STOP_T8,
            verdict=None if t8 is None or B != 4 or "@" in name else ("PASS" if t8 <= GA0C_PASS_T8 else "STOP" if t8 > GA0C_STOP_T8 else "AMBER"),
        )  # fmt: skip


try:
    for B in BS:
        if stop:
            break
        measure(B)
except BaseException:
    import traceback

    traceback.print_exc()
    raise
finally:
    rec_(ev="closed", terminated=stop)
    if args.compile_only:
        os._exit(0)  # the mock device's teardown can hang after programs that never ran
    ttnn.close_mesh_device(mesh)
