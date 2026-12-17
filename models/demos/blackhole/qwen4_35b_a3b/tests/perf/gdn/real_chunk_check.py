# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-A1 SMALL real-numerics check of the REAL chunked ``gdn_step`` round (``QWEN4_GDN_CHUNK_REAL=1``): ONE chip OR the simulator (``bin/sim.sh run``), one layer, B lanes (users) x W rows per user in ONE launch.

What is checked: the state, the gated rows, the new pending records and the stacked ring of the real kernel against the SERIAL chain (``gdn_step.reference_step`` row by row, the oracle of the serial-verify path).
The scenario is a full round r of the one-round-deferral protocol (KA_DESIGN.md sections 1, 2.2):
  * history: every user has a conv history A, B, C (roles 0 .. 2 of ``ring_stack``) and a stored state S_stored (= the state at the start of the previous round r - 1);
  * the previous round r - 1 ran W rows and left W pending records (k_j, u_j, g_j) in ``rec``; user u advanced ``n_u`` of its rows (the commit table word ``u``; 0 = idle lane / first round; a mix of 0, partial, W);
  * the round now sees W new rows per user at the carrier rows ``j B + u`` of the projection (the trunk's layout: no permutation) and must (a) replay the ``n_u`` records on S_stored (the state it writes = S_0 of this round, bit-equal to
    S_stored for n_u = 0), (b) run the W rows as ONE chained chunk from S_0 with the conv history of (A, B, C) advanced by n_u rows: gated rows at the carrier rows, (c) write the W new records, (d) write the round's conv inputs to
    the roles W_1 .. W_W (rows 0 .. B - 1 of pages 3 .. W + 2) of ``ring_stack`` and leave the history roles untouched.
``--solve 1`` (default, the Neumann matmul solve = the tf32 variant) or ``--solve 2`` (the SFPU ``triangle_solve_tile``, exact fp32; the simulator may not support it: reported as SKIP when ``--allow-skip``).
Contract (printed as ``REAL_CHUNK PASS`` / ``REAL_CHUNK FAIL``, one JSON line per check on ``--label``'s log): state PCC >= 0.9999 and the idle lanes bit-equal; gated PCC >= 0.999 (every row j too); record k, u PCC >= 0.999, g to 2e-3
relative; the ring exact (history roles unchanged, W roles = the rows' conv inputs, rows >= B zero); everything finite.  ``--time N`` adds N windows of trace-replayed launches (median us per launch = per layer) after the check: chip only (the simulator has no timing).
"""

import argparse
import copy
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
for key, val in {
    "QWEN4_GDN_DEPTH_OUT": "1",
    "QWEN4_GDN_DEPTH_IN_ITEMS": "1",
    "QWEN4_GDN_OUTLINE": "1",
    "QWEN4_GDN_CHUNK_OPT": "127",
    "QWEN4_GDN_FILL_UNROLL": "1",
}.items():
    os.environ.setdefault(key, val)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

gdn_p3.configure()
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--rows", type=int, default=4, help="lanes B (users)")
ap.add_argument("--width", type=int, default=8, help="rows per user W (B * W <= 32)")
ap.add_argument(
    "--solve", type=int, default=1, choices=(1, 2), help="1 Neumann matmul solve (tf32), 2 SFPU triangle solve (fp32)"
)
ap.add_argument(
    "--prev-width",
    type=int,
    default=0,
    help="rows per user of the PREVIOUS round (default: --width; K-F's adaptive widths: the advance and the replay are of the previous round's rows)",
)
ap.add_argument(
    "--adv",
    default="",
    help="comma list: the rows each lane advanced in the previous round (default: 0, 3, W, 1, 2, W - 1, ... cycled)",
)
ap.add_argument(
    "--tile-lanes",
    type=int,
    default=0,
    help="K7 half-tile layout (QWEN4_GDN_TILE_LANES): TL lanes per 32-row tile, B / TL tiles (B = 8, W = 8, TL = 4 = the 64-row verify); adds the bit-equality check against one 32-row launch per half",
)
ap.add_argument("--seed", type=int, default=5)
ap.add_argument(
    "--plain-taps",
    action="store_true",
    help="plain tap tensors (default: the packed tap image, the model's configuration)",
)
ap.add_argument(
    "--time",
    type=int,
    default=0,
    help="N windows of trace-replayed launches after the check (chip only; 0 = no timing)",
)
ap.add_argument(
    "--allow-skip", action="store_true", help="an unsupported SFPU solve on the simulator exits 0 with SKIP"
)
args = ap.parse_args()
B, W = args.rows, args.width
WP = args.prev_width or W  # the previous round's width
WM = max(W, WP)  # the stacked ring is allocated for the widest round
PR = B * W
TL = args.tile_lanes
S = gs.MAX_W  # the record page stride of one item
if not args.plain_taps:
    os.environ.setdefault("QWEN4_GDN_TAPS_PACKED", "1")
if TL:
    os.environ["QWEN4_GDN_TILE_LANES"] = str(TL)
    assert (
        B % TL == 0 and TL * W <= 32 and TL * WP <= 32 and W >= 2 and WP >= 2 and 16 % TL == 0
    ), "half-tile: TL | B, TL * W <= 32, TL | 16"
else:
    assert PR <= 32 and B * WP <= 32 and W >= 2 and WP >= 2 and 16 % B == 0, "B * W <= 32, 2 <= W, B divides 16"
NH = B // TL if TL else 1  # halves
NROWS = 32 * NH if TL else PR  # projection / out tile rows


def row_of(u, j):
    """The tile row of (user u, round row j): the carrier row j B + u, or in the half-tile layout row j TL + u % TL of tile u // TL."""
    return (u // TL) * 32 + j * TL + u % TL if TL else j * B + u


ROWS_IDX = [row_of(u, j) for j in range(W) for u in range(B)]  # round-row major, as the carrier rows
ADV = (
    [int(x) for x in args.adv.split(",")]
    if args.adv
    else [(0, 3, WP, 1, 2, WP - 1, WP // 2, 0)[i % 8] for i in range(B)]
)
ADV = [min(a, WP) for a in ADV][:B]
assert len(ADV) == B

OUT = f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/{args.label}.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT, "a")
signal.signal(signal.SIGTERM, signal.SIG_DFL if os.environ.get("TT_METAL_SIMULATOR") else (lambda *_: sys.exit(143)))


def rec_(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), **(dict(trace_region_size=96 << 20) if args.time else {}))
rep = ttnn.ReplicateTensorToMesh(mesh)


def up(t, dtype, mem=DRAM, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=mem, mesh_mapper=rep)


def down(t):
    return ttnn.to_torch(t).float()


# ---------------------------------------------------------------------------------------------------- host: the serial chain
weights = H.make_layer(7)
taps, dt_bias, neg_exp_a, norm, _ = H.shard_constants(weights, 0)
inputs = [H.shard_rows(weights, 0, x) for x in H.step_inputs(args.seed, 4 + WP + W, users=B)]  # [B, 3136] bf16 per step
warm, prev_rows, cur_rows = inputs[:4], inputs[4 : 4 + WP], inputs[4 + WP :]


def records_of(conv, decay, beta, state):
    """k_j (l2-normalised), u_j, g_j of every (user, head) for the row whose conv output / gates are given and whose starting state is ``state``: [B, 8, 128], [B, 8, 128], [B, 8]."""
    conv = conv.float()
    gq = D.HEADS // D.QK_HEADS
    k = torch.stack(
        [
            conv[:, D.QK_WIDTH + (h // gq) * D.HEAD_DIM : D.QK_WIDTH + (h // gq + 1) * D.HEAD_DIM]
            for h in range(D.HEADS)
        ],
        dim=1,
    )
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + gs.EPS)
    v = torch.stack(
        [conv[:, 2 * D.QK_WIDTH + h * D.HEAD_DIM : 2 * D.QK_WIDTH + (h + 1) * D.HEAD_DIM] for h in range(D.HEADS)],
        dim=1,
    )
    g = decay.float()
    kS = torch.einsum("rhk,rhkv->rhv", k, state)
    return k, (v - g.unsqueeze(-1) * kS) * beta.float().unsqueeze(-1), g


def chain(rows_in, ring, state):
    """The serial chain over ``rows_in`` (W steps of B users): per step the gated rows, the records (k, u, g) and the state AFTER the step."""
    out = dict(gated=[], k=[], u=[], g=[], states=[state.clone()])
    for x in rows_in:
        older = ring.push(x)
        new_state, gated, conv, _, beta, decay = gs.reference_step(
            x, older, list(taps), dt_bias, neg_exp_a, norm, out["states"][-1].clone()
        )
        k, u, g = records_of(conv, decay, beta, out["states"][-1])
        out["gated"].append(gated)
        out["k"].append(k)
        out["u"].append(u)
        out["g"].append(g)
        out["states"].append(new_state)
    return out


ring_warm, state_warm = H.HostRing(B), torch.zeros(B, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
for x in warm:
    state_warm, *_ = gs.reference_step(x, ring_warm.push(x), list(taps), dt_bias, neg_exp_a, norm, state_warm)
hist_prev = [r.clone() for r in ring_warm.rows]  # A, B, C before the previous round
s_stored = state_warm.clone()
prev = chain(prev_rows, copy.deepcopy(ring_warm), s_stored)
seq_prev = [
    *hist_prev,
    *[x[:, : D.QKV_WIDTH] for x in prev_rows],
]  # the conv-input roles of the previous round: A B C W1 .. W_W
# user u advanced ADV[u] rows: S_0 = the state after them, the history = the last three conv inputs
s0 = torch.stack([prev["states"][ADV[u]][u] for u in range(B)])
hist = [torch.stack([seq_prev[ADV[u] + i][u] for u in range(B)]) for i in range(3)]
ring_cur = H.HostRing(B)
ring_cur.rows = [h.clone() for h in hist]
cur = chain(cur_rows, ring_cur, s0)
gated_ref = torch.zeros(
    max(32, NROWS), D.VALUE_WIDTH, dtype=torch.bfloat16
)  # carrier rows j B + u (half-tile: see row_of)
for j in range(W):
    for u in range(B):
        gated_ref[row_of(u, j)] = cur["gated"][j][u]

# ---------------------------------------------------------------------------------------------------- device inputs
proj_host = torch.zeros(
    1, 1, NROWS, H.PROJECTION_WIDTH, dtype=torch.bfloat16
)  # B W logical rows (gdn_step takes its lanes as rows // W), padded to the tile
for j in range(W):
    for u in range(B):
        proj_host[0, 0, row_of(u, j)] = cur_rows[j][u]
ring_host = torch.zeros(1, 1, 32 * (WM + 3), D.QKV_WIDTH, dtype=torch.bfloat16)
for role in range(3):
    ring_host[0, 0, role * 32 : role * 32 + B] = hist[role]
for m in range(WP):  # the previous round's conv inputs sit in the W roles (the ones past this round's width must stay)
    ring_host[0, 0, (3 + m) * 32 : (3 + m) * 32 + B] = prev_rows[m][:, : D.QKV_WIDTH]
table_host = torch.zeros(1, 1, 1, 152, dtype=torch.int32)
table_host[0, 0, 0, :B] = torch.tensor(ADV, dtype=torch.int32)
rec_host = torch.zeros(B * D.HEADS * S, gs.REC_PAGE_ELEMS)  # the previous round's W records of every item
for lane in range(B):
    for head in range(D.HEADS):
        for j in range(WP):
            page = rec_host[(head * B + lane) * S + j]
            page[:128], page[128:256], page[256] = (
                prev["k"][j][lane, head],
                prev["u"][j][lane, head],
                prev["g"][j][lane, head],
            )
taps_dev = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, L1) for i in range(4)]
constants = gs.constant_tiles(
    mesh, up(dt_bias.reshape(1, 1, 1, -1), ttnn.float32), up(neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
)
norm_dev = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)
proj = up(proj_host, ttnn.bfloat16, L1)
ring_dev = up(ring_host, ttnn.bfloat16, DRAM)
table_dev = up(table_host, ttnn.uint32, DRAM, ttnn.ROW_MAJOR_LAYOUT)
rec = up(rec_host.reshape(B * D.HEADS * S, 1, 1, gs.REC_PAGE_ELEMS), ttnn.float32, DRAM, ttnn.ROW_MAJOR_LAYOUT)
state = gdn_p3.alloc_state(mesh, B, s_stored)
out = fp.allocate((1, 1, NROWS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
rec_(
    ev="open",
    label=args.label,
    args=vars(args),
    adv=ADV,
    depth_out=gs.DEPTH_OUT,
    kernel_dir=os.environ.get("QWEN4_GDN_KERNEL_DIR"),
)


def launch():
    with gs.chunk_round(W, solve=args.solve, real=True, tile_lanes_=TL):
        gs.run(
            proj, None, None, taps_dev, constants, norm_dev, state, out, rec=rec, ring_stack=ring_dev, table=table_dev
        )


rec_(ev="launch", solve=args.solve)
try:
    launch()
    ttnn.synchronize_device(mesh)
except Exception as e:  # noqa: BLE001
    msg = str(e)
    if args.allow_skip and "Unsupported" in msg:
        rec_(ev="skip", why=msg[:300])
        print("REAL_CHUNK SKIP", flush=True)
        os._exit(0)
    raise

# ---------------------------------------------------------------------------------------------------- compare
got_state = gdn_p3.read_state(state)
got_out = down(out).reshape(NROWS, D.VALUE_WIDTH)
got_ring = down(ring_dev).reshape(32 * (WM + 3), D.QKV_WIDTH)
pages = down(rec).reshape(B * D.HEADS * S, gs.REC_PAGE_ELEMS)
checks = {}
got_valid, ref_valid = got_out[ROWS_IDX], gated_ref[ROWS_IDX]  # round-row major
ok = all(bool(torch.isfinite(v).all()) for v in (got_state, got_valid, got_ring, pages))
checks["finite"] = ok
checks["state_pcc"] = H.pcc(got_state, s0)
idle = [u for u in range(B) if ADV[u] == 0]
checks["idle_bit_equal"] = bool(all(torch.equal(got_state[u], s_stored[u]) for u in idle)) if idle else None
for u in range(B):
    checks[f"state_pcc_lane{u}_adv{ADV[u]}"] = H.pcc(got_state[u], s0[u])
checks["gated_pcc"] = H.pcc(got_valid, ref_valid)
checks["gated_pcc_rows"] = [
    round(H.pcc(got_valid[j * B : (j + 1) * B], ref_valid[j * B : (j + 1) * B]), 5) for j in range(W)
]
checks["gated_max_abs"] = float((got_valid - ref_valid.float()).abs().max())
pk, pu, pg, hk, hu, hg = [], [], [], [], [], []
for lane in range(B):
    for head in range(D.HEADS):
        for j in range(W):
            page = pages[(head * B + lane) * S + j]
            pk.append(page[:128])
            pu.append(page[128:256])
            pg.append(page[256])
            hk.append(cur["k"][j][lane, head])
            hu.append(cur["u"][j][lane, head])
            hg.append(cur["g"][j][lane, head])
checks["rec_k_pcc"] = H.pcc(torch.stack(pk).reshape(-1), torch.stack(hk).reshape(-1))
checks["rec_u_pcc"] = H.pcc(torch.stack(pu).reshape(-1), torch.stack(hu).reshape(-1))
checks["rec_g_maxrel"] = float(max(abs(a - b) / max(abs(b), 1e-6) for a, b in zip(pg, hg)))
want_ring = ring_host.reshape(32 * (WM + 3), D.QKV_WIDTH).float().clone()
for m in range(W):
    want_ring[(3 + m) * 32 : (3 + m) * 32 + B] = cur_rows[m][:, : D.QKV_WIDTH].float()
checks["ring_exact"] = bool(torch.equal(got_ring, want_ring))
if not checks["ring_exact"]:
    bad = (got_ring != want_ring).any(dim=1).nonzero().flatten().tolist()
    checks["ring_bad_rows"] = bad[:40]
if (
    TL
):  # K7: the half-tile launch must be BIT-equal, per half, to the existing 32-row kernel (TL lanes) fed that half's data: lanes are independent, so equality is exact by design
    eq = {}
    for h in range(NH):
        lanes_h = list(range(h * TL, (h + 1) * TL))
        ring_h = torch.zeros(1, 1, 32 * (WM + 3), D.QKV_WIDTH, dtype=torch.bfloat16)
        ring_h_full = ring_host.reshape(32 * (WM + 3), D.QKV_WIDTH)
        for role in range(WM + 3):
            ring_h[0, 0, role * 32 : role * 32 + TL] = ring_h_full[role * 32 + h * TL : role * 32 + h * TL + TL]
        proj_h = proj_host[:, :, 32 * h : 32 * h + 32].clone()
        table_h = torch.zeros(1, 1, 1, 152, dtype=torch.int32)
        table_h[0, 0, 0, :TL] = torch.tensor([ADV[u] for u in lanes_h], dtype=torch.int32)
        rec_h = torch.zeros(TL * D.HEADS * S, gs.REC_PAGE_ELEMS)
        for lane_l, lane in enumerate(lanes_h):
            for head in range(D.HEADS):
                for j in range(S):
                    rec_h[(head * TL + lane_l) * S + j] = rec_host[(head * B + lane) * S + j]
        proj_d, ring_d, rec_d = (
            up(proj_h, ttnn.bfloat16, L1),
            up(ring_h, ttnn.bfloat16, DRAM),
            up(rec_h.reshape(TL * D.HEADS * S, 1, 1, gs.REC_PAGE_ELEMS), ttnn.float32, DRAM, ttnn.ROW_MAJOR_LAYOUT),
        )
        table_d = up(table_h, ttnn.uint32, DRAM, ttnn.ROW_MAJOR_LAYOUT)
        state_d = gdn_p3.alloc_state(mesh, TL, s_stored[lanes_h])
        out_d = fp.allocate((1, 1, 32, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
        os.environ.pop("QWEN4_GDN_TILE_LANES", None)
        with gs.chunk_round(W, solve=args.solve, real=True, tile_lanes_=0):
            gs.run(
                proj_d,
                None,
                None,
                taps_dev,
                constants,
                norm_dev,
                state_d,
                out_d,
                rows=TL * W,
                rec=rec_d,
                ring_stack=ring_d,
                table=table_d,
            )
        ttnn.synchronize_device(mesh)
        os.environ["QWEN4_GDN_TILE_LANES"] = str(TL)
        r_state, r_out = gdn_p3.read_state(state_d), down(out_d).reshape(32, D.VALUE_WIDTH)
        r_rec, r_ring = down(rec_d).reshape(TL * D.HEADS * S, gs.REC_PAGE_ELEMS), down(ring_d).reshape(
            32 * (WM + 3), D.QKV_WIDTH
        )
        rows_h = [j * TL + u for j in range(W) for u in range(TL)]
        eq[f"h{h}_state"] = bool(torch.equal(got_state[lanes_h], r_state))
        eq[f"h{h}_out"] = bool(torch.equal(got_out[32 * h : 32 * h + 32][rows_h], r_out[rows_h]))
        eq[f"h{h}_rec"] = bool(
            all(
                torch.equal(pages[(head * B + lane) * S + j], r_rec[(head * TL + lane_l) * S + j])
                for lane_l, lane in enumerate(lanes_h)
                for head in range(D.HEADS)
                for j in range(W)
            )
        )
        eq[f"h{h}_ring"] = bool(
            all(
                torch.equal(got_ring[role * 32 + h * TL : role * 32 + h * TL + TL], r_ring[role * 32 : role * 32 + TL])
                for role in range(WM + 3)
            )
        )
    checks["half_bit_equal"] = eq
    checks["half_bit_equal_all"] = all(eq.values())
ok = (
    ok
    and checks["state_pcc"] >= 0.9999
    and (checks["idle_bit_equal"] in (None, True))
    and checks["gated_pcc"] >= 0.999
    and min(checks["gated_pcc_rows"]) >= 0.998
    and checks["rec_k_pcc"] >= 0.999
    and checks["rec_u_pcc"] >= 0.999
    and checks["rec_g_maxrel"] < 2e-3
    and checks["ring_exact"]
    and (not TL or checks["half_bit_equal_all"])
)
rec_(ev="check", passed=ok, rows=B, width=W, prev_width=WP, solve=args.solve, **checks)

# ---------------------------------------------------------------------------------------------------- optional wall timing (chip only)
if args.time and ok and not os.environ.get("TT_METAL_SIMULATOR"):
    # TRACE replay (the model's way: no host dispatch in the figure): 8 launches per trace, windows of 10 replays, the median per launch.  The launches repeat the same round (the state replays the same records again and again:
    # bounded, g < 1); the figure is the per-layer device time of the real round at this B / W / solve, to be read against the census stub's 83.8 us (rows_full_ga0bc_window_v2.sh, B = 4 W = 8).
    N_TRACE = 8
    launch()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(N_TRACE):
        launch()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins = []
    for _ in range(args.time):
        t0 = time.perf_counter()
        for _ in range(10):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / (10 * N_TRACE) * 1e6)
    ttnn.release_trace(mesh, tid)
    wins.sort()
    rec_(
        ev="time",
        windows=args.time,
        us_per_launch=round(wins[len(wins) // 2], 2),
        min_us=round(wins[0], 2),
        rows=B,
        width=W,
        prev_width=WP,
        solve=args.solve,
        finite_after=bool(torch.isfinite(gdn_p3.read_state(state)).all()),
    )
rec_(ev="done", passed=ok)
print("REAL_CHUNK PASS" if ok else "REAL_CHUNK FAIL", flush=True)
ttnn.close_mesh_device(mesh)
sys.exit(0 if ok else 3)
