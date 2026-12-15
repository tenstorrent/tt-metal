# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-A0b smoke (``QWEN4_GDN_ROWS_FULL`` / ``QWEN4_GDN_ROWS_REPLAY``): ONE chip OR the simulator (``bin/sim.sh run``).

The proxy: B lanes, R rows per lane (tile row lane * R + j), every row an INDEPENDENT single-row recurrence from the lane's S_0 (not chained: timing only), with the real per-row work around it
(per-row decay / beta / mask tiles, the o row merge, the B * R gated rows, the V2 record of every row, the V1 snapshot of every row but the last, the V2 replay passes).  Its contract against the
host (``gdn_step.reference_step`` run on B * R independent lanes, each with its lane's S_0):
  * gated output rows (all B * R): PCC >= 0.999;  the lane's final state = the state after row R - 1: PCC >= 0.9999;  the ring slot written: exact;
  * every other mode is BIT-identical to the per-row mode (records, snapshots and replay passes leave no trace in the outputs);
  * ``rec`` (bit 2): for every item (lane, head) and row j: k_j (l2-normalised), u_j = (v_j - g_j (k_j S_0)) beta_j and g_j equal the host values (PCC >= 0.999 over all items);
  * ``snaps`` (bit 4): snapshot j of every lane = the state after row j: PCC >= 0.9999.
Run each ``--modes`` entry ``full[:replay]`` (default ``1,3,5,7,3:3``) and print ``ROWS_FULL PASS`` / ``ROWS_FULL FAIL``.  ``QWEN4_GDN_DEPTH_OUT=2`` (env) double-buffers the output CBs, legal for V1-only modes."""

import argparse
import copy
import json
import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
os.environ.setdefault("QWEN4_GDN_DEPTH_OUT", "1")
os.environ.setdefault("QWEN4_GDN_DEPTH_IN_ITEMS", "1")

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
ap.add_argument("--rows", type=int, default=4, help="lanes B")
ap.add_argument("--reps", type=int, default=8, help="rows per lane R (B * R <= 32)")
ap.add_argument("--modes", default="1,3,5,7,3:3")
ap.add_argument("--seed", type=int, default=5)
args = ap.parse_args()
B, R = args.rows, args.reps
PR = B * R
MODES = [tuple(int(x) for x in (m.split(":") + ["0"])[:2]) for m in args.modes.split(",")]
assert PR <= 32 and MODES[0] in (
    (1, 0),
    (5, 0),
), "the first mode is the baseline the others must equal bit for bit: per-row (1), or snapshots-only (5) with QWEN4_GDN_DEPTH_OUT=2"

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
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
rep = ttnn.ReplicateTensorToMesh(mesh)


def up(t, dtype, mem=DRAM, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=mem, mesh_mapper=rep)


def host_tile(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)


def down(t):
    return ttnn.to_torch(t).float()


# ---- host: PR independent rows with their own ring history; the lane's S_0 is the state of its first row
weights = H.make_layer(7)
taps, dt_bias, neg_exp_a, norm, _ = H.shard_constants(weights, 0)
warm = [H.shard_rows(weights, 0, x) for x in H.step_inputs(args.seed + 50, 4, users=PR)]
ring_host, state_all = H.HostRing(PR), torch.zeros(PR, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
for row in warm:
    state_all, *_ = gs.reference_step(row, ring_host.push(row), list(taps), dt_bias, neg_exp_a, norm, state_all)
s0 = state_all[::R].contiguous()  # [B, 8, 128, 128]
s0_rows = s0.repeat_interleave(R, dim=0)  # row (l, j) starts from lane l's S_0

r_dev = [up(torch.zeros(1, 1, PR, D.QKV_WIDTH), ttnn.bfloat16, L1) for _ in range(3)]
for slot, rows_host in zip(r_dev, ring_host.rows[:3]):
    ttnn.copy_host_to_device_tensor(host_tile(rows_host.reshape(1, 1, PR, -1)), slot)
taps_dev = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, L1) for i in range(4)]
constants = gs.constant_tiles(
    mesh, up(dt_bias.reshape(1, 1, 1, -1), ttnn.float32), up(neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
)
norm_dev = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)
x_row = H.shard_rows(weights, 0, H.step_inputs(args.seed, 1, users=PR)[0])
proj = up(torch.zeros(1, 1, PR, H.PROJECTION_WIDTH), ttnn.bfloat16, L1)
ttnn.copy_host_to_device_tensor(host_tile(x_row.reshape(1, 1, PR, -1)), proj)
rec_(
    ev="open",
    label=args.label,
    args=vars(args),
    modes=MODES,
    depth_out=gs.DEPTH_OUT,
    kernel_dir=os.environ.get("QWEN4_GDN_KERNEL_DIR"),
)

ref_ring = copy.deepcopy(ring_host)
ref_state, ref_gated, ref_conv, _, ref_beta, ref_decay = gs.reference_step(
    x_row, ref_ring.push(x_row), list(taps), dt_bias, neg_exp_a, norm, s0_rows.clone()
)


def host_records():
    """k_j (l2-normalised), u_j, g_j of every (row, head) from the host reference: [PR, 8, 128], [PR, 8, 128], [PR, 8]."""
    conv = ref_conv.float()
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
    g = ref_decay.float()  # [PR, 8]
    kS = torch.einsum("rhk,rhkv->rhv", k, s0_rows)  # k S_0 of the row's lane
    u = (v - g.unsqueeze(-1) * kS) * ref_beta.float().unsqueeze(-1)
    return k, u, g


results, passed, base = {}, True, None
host_k, host_u, host_g = host_records()
for full, replay in MODES:
    os.environ["QWEN4_GDN_ROWS_STUB"] = str(R)
    os.environ["QWEN4_GDN_ROWS_FULL"] = str(full)
    os.environ["QWEN4_GDN_ROWS_REPLAY"] = str(replay)
    state = gdn_p3.alloc_state(mesh, B, s0)
    w1 = up(torch.zeros(1, 1, PR, D.QKV_WIDTH), ttnn.bfloat16, L1)
    out = fp.allocate((1, 1, PR, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
    rec = None
    if full & 2 or replay:
        rec = up(torch.zeros(B * D.HEADS * R, 1, 1, gs.REC_PAGE_ELEMS), ttnn.float32, DRAM, ttnn.ROW_MAJOR_LAYOUT)
    snaps = [gdn_p3.alloc_state(mesh, B) for _ in range(R - 1)] if full & 4 else None
    rec_(ev="launch", full=full, replay=replay)
    gs.run(proj, r_dev, w1, taps_dev, constants, norm_dev, state, out, rec=rec, snaps=snaps)
    ttnn.synchronize_device(mesh)
    got = dict(
        state=gdn_p3.read_state(state), out=down(out).reshape(PR, D.VALUE_WIDTH), w1=down(w1).reshape(PR, D.QKV_WIDTH)
    )
    ok = all(bool(torch.isfinite(v).all()) for v in got.values())
    final_ref = ref_state[R - 1 :: R]  # the state after row R - 1 of every lane
    checks = dict(
        state_pcc=H.pcc(got["state"], final_ref),
        gated_pcc=H.pcc(got["out"], ref_gated),
        ring_exact=bool(torch.equal(got["w1"].to(torch.bfloat16), x_row[:, : D.QKV_WIDTH])),
    )
    ok = ok and checks["state_pcc"] >= 0.9999 and checks["gated_pcc"] >= 0.999 and checks["ring_exact"]
    if rec is not None and full & 2:
        pages = down(rec).reshape(B * D.HEADS * R, gs.REC_PAGE_ELEMS)
        kk, uu, gg = [], [], []
        for lane in range(B):
            for head in range(D.HEADS):
                for j in range(R):
                    page, row = pages[(head * B + lane) * R + j], lane * R + j
                    kk.append((page[:128], host_k[row, head]))
                    uu.append((page[128:256], host_u[row, head]))
                    gg.append((page[256], host_g[row, head]))
        pc = lambda pairs: H.pcc(
            torch.stack([a for a, _ in pairs]).reshape(-1), torch.stack([b for _, b in pairs]).reshape(-1)
        )  # noqa: E731
        # the 128 values of a row are stored as 4 tiles x (16 + 16) columns: tile t, face half h -> columns 32 t + 16 h ..: the page holds them in that order = column order
        checks.update(
            rec_k_pcc=pc(kk), rec_u_pcc=pc(uu), rec_g_maxrel=float(max(abs(a - b) / max(abs(b), 1e-6) for a, b in gg))
        )
        ok = ok and checks["rec_k_pcc"] >= 0.999 and checks["rec_u_pcc"] >= 0.999 and checks["rec_g_maxrel"] < 1e-3
    if snaps is not None:
        sp = [H.pcc(gdn_p3.read_state(snaps[j]), ref_state[j::R]) for j in range(R - 1)]
        checks.update(snap_pcc_min=min(sp))
        ok = ok and min(sp) >= 0.9999
    if base is None:
        base = got
    else:
        eq = {k: bool(torch.equal(v, base[k])) for k, v in got.items()}
        checks.update(bit_equal_to_per_row=eq)
        ok = ok and all(eq.values())
    rec_(ev="mode", full=full, replay=replay, passed=ok, **checks)
    passed = passed and ok
rec_(ev="done", rows=B, reps=R, modes=MODES, passed=passed)
print("ROWS_FULL PASS" if passed else "ROWS_FULL FAIL", flush=True)
ttnn.close_mesh_device(mesh)
sys.exit(0 if passed else 3)
