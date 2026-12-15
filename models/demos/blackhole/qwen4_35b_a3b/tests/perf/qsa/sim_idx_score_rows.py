# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-759) ttsim ONLY (``bin/sim.sh run kh-rows -- python sim_idx_score_rows.py``): ``qsa_q4.score_rows.index_score_rows_paged`` (the MULTI-ROW index scorer: one pass over the user's keys scores the user's ``rows`` lanes)
against the host rule ``idx_pool.score_paged_lanes`` per lane.  Checks per lane (user u, row r): finite columns within the bf16 tolerance, columns at or beyond the lane's own ``valid`` inside a chunk the item scored
bit-exact the finite NEG 0xFF7F, columns beyond the USER's last live chunk (the max over its rows) bit-exact the prefill pattern 0x5A5A.  Cases: W = 8 / 4 / 2 / 1 rows (B = 4 / 8 / 16 users), rows of one user whose bounds straddle a
block / chunk edge (the max-live rule), idle rows, a user whose rows span two 16-row face groups (row0 / rows not aligned), segments, more than one item per core.  ``--mutant``: a BROKEN kernel (scratch copy)."""
import argparse
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
if not os.environ.get("TT_METAL_SIMULATOR"):
    sys.exit(
        "sim_idx_score_rows.py: refuses to run without TT_METAL_SIMULATOR (use bin/sim.sh run kh-rows -- python ...)"
    )
signal.signal(signal.SIGTERM, signal.SIG_DFL)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import k1_variants as k1v  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import idx_pool as ip  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.qsa_q4 import score_rows as sr  # noqa: E402

TILE, BF, U32, RM = ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
POOL, HEADS, DIM, PATTERN, NEG_BITS = 96, 4, 128, 0x5A5A, 0xFF7F
VERBOSE, FIDELITY = False, None


def straddle(users, rows, base):
    """per-lane valid: rows of a user at base + r, base varying per user so some users straddle a 256-pool chunk edge."""
    return [base * (u + 1) % 4000 + r for u in range(users) for r in range(rows)]


CASES = {
    "w8_b4": dict(
        users=4,
        rows=8,
        row0=0,
        width=4096,
        seg=1,
        valid=[4000 - r for r in range(8)] + [300 + r for r in range(8)] + [255 + r for r in range(8)] + [0] * 8,
    ),
    "w4_b8": dict(users=8, rows=4, row0=0, width=4096, seg=1, valid=straddle(8, 4, 509)),
    "w2_b16": dict(users=16, rows=2, row0=0, width=2048, seg=1, valid=straddle(16, 2, 251)),
    "w1": dict(users=8, rows=1, row0=0, width=2048, seg=1, valid=straddle(8, 1, 333)),
    "edge": dict(
        users=2,
        rows=8,
        row0=0,
        width=4096,
        seg=1,
        valid=[256 + r - 4 for r in range(8)] + [512 + r - 1 for r in range(8)],
    ),
    "face_span": dict(users=2, rows=5, row0=11, width=2048, seg=1, valid=straddle(2, 5, 700)),
    "row0_8": dict(users=3, rows=8, row0=8, width=2048, seg=1, valid=straddle(3, 8, 611)),
    "seg": dict(
        users=2, rows=4, row0=0, width=2048, seg=2, valid=[1100 + r for r in range(4)] + [700 + r for r in range(4)]
    ),
    "multiitem": dict(users=8, rows=4, row0=0, width=2048, seg=1, valid=straddle(8, 4, 173), max_cores=5),
    "short_long": dict(
        users=2, rows=8, row0=0, width=16384, seg=1, valid=[16384 - r for r in range(8)] + [100 + r for r in range(8)]
    ),
}
R, W_ = "reader", "writer"
MUTANTS = {
    "r_rows_live_first": (R, "live = l > live ? l : live;", "live = (r == 0) ? l : live;"),
    "w_rows_live_first": (W_, "live = l > live ? l : live;", "live = (r == 0) ? l : live;"),
    "r_wdiag_h0": (
        R,
        "z16[face * (face_bytes / 2) + (r % 16) * 16 + (c % 16)] = wh[h];",
        "z16[face * (face_bytes / 2) + (r % 16) * 16 + (c % 16)] = wh[0];",
    ),
    "r_qrow_flat": (R, "r * heads + h;  // the tile row of (row r, head h)", "h;  // the tile row of (row r, head h)"),
    "r_row_lane0": (R, "const uint32_t trow = trow0 + r;", "const uint32_t trow = trow0;"),
    "w_mask_row0": (W_, "const uint32_t valid = vw[r * valid_stride];", "const uint32_t valid = vw[0];"),
    "w_page_lane": (
        W_,
        "const uint32_t page = (u * ROWS + r) * segs_per_user",
        "const uint32_t page = (u * ROWS) * segs_per_user",
    ),
    "w_src_row0": (W_, "dst[j * 16 + w] = t[r * row_words + w];", "dst[j * 16 + w] = t[w];"),
    "no_mask": (W_, "if (valid < col0 + chunk_cols) {", "if (false) {"),
}


def mutate(label):
    which, old, new = MUTANTS[label]
    attr = "IDX_SCORE_ROWS_" + which.upper()
    saved = getattr(sr, attr)
    orig = Path(REPO) / saved
    text = orig.read_text()
    assert text.count(old) == 1, (label, old)
    path = Path(tempfile.mkdtemp(prefix="idx_rows_mut_")) / f"idx_score_rows_{which}_{label}.cpp"
    path.write_text(k1v._absolutize(text.replace(old, new), orig.parent))
    setattr(sr, attr, str(path))
    return lambda: setattr(sr, attr, saved)


def table_for(case, g):
    """u32 [32, N]: every lane of a user maps the SAME pages (random, never page 0), garbage past the user's live pages."""
    users, rows, row0, width, valid = (case[k] for k in ("users", "rows", "row0", "width", "valid"))
    tt = width // 32
    n = -(-tt // 16) * 16
    tab = torch.zeros(32, n, dtype=torch.int64)
    for u in range(users):
        live = min(-(-max(valid[u * rows : (u + 1) * rows]) // 32), tt)
        pages = torch.randint(1, POOL, (live,), generator=g)
        junk = torch.tensor([1000, 0xFFFFFFFF])[: max(0, min(2, n - live))]
        for r in range(rows):
            tab[row0 + u * rows + r, :live] = pages
            tab[row0 + u * rows + r, live : live + 2] = junk
    return tab


def run_case(mesh, name, mutant=None, seed=7):
    case = CASES[name]
    users, rows, row0, width, seg, valid = (case[k] for k in ("users", "rows", "row0", "width", "seg", "valid"))
    lanes = users * rows
    g = torch.Generator().manual_seed(seed)
    pool0 = torch.randn(POOL, 1, 32, DIM, generator=g).bfloat16()
    pool0[0] = float("nan")
    iqr0 = torch.randn(1, HEADS, 32, DIM, generator=g).bfloat16()
    gate0 = (
        torch.rand(1, 1, 32, HEADS, generator=g) + 0.5
    ).bfloat16()  # distinct head weights: a mixed-up weight column is visible
    tab = table_for(case, g)
    tt = lambda x, dt, lay: ttnn.from_torch(x, dtype=dt, layout=lay, device=mesh, memory_config=DRAM)  # noqa: E731
    seg_cols = width // seg
    pre = torch.full((lanes * seg, 1, 1, seg_cols), PATTERN, dtype=torch.int16).view(torch.bfloat16)
    args = dict(
        iqr=tt(iqr0, BF, TILE),
        gate=tt(gate0, BF, TILE),
        pool=tt(pool0, BF, TILE),
        table=tt(tab.to(torch.uint32).reshape(1, 1, 32, -1), U32, RM),
        valid_rows=tt(torch.tensor(valid, dtype=torch.int64).reshape(lanes, 1).to(torch.uint32), U32, RM),
        out=tt(pre, BF, RM),
    )
    restore = mutate(mutant) if mutant else (lambda: None)
    try:
        sr.index_score_rows_paged(
            **args,
            users=users,
            rows=rows,
            row0=row0,
            segments=seg,
            fidelity=FIDELITY,
            _max_cores=case.get("max_cores", 0),
        )
        got = ttnn.to_torch(args["out"]).reshape(lanes, seg * seg_cols)
    except Exception as e:  # noqa: BLE001
        return summary(
            f"{name}_{mutant or 'rows'}",
            bool(mutant),
            detected=1,
            raised=type(e).__name__,
            msg=str(e).splitlines()[0][:160],
        )
    finally:
        restore()
    pool = ip.IdxPool(POOL)
    pool.k[:] = pool0[:, 0].float().numpy()
    gate = gate0[0, 0, 0, :HEADS].float().numpy()
    tabm = np.where(tab.numpy() >= POOL, 0, tab.numpy())
    qs = np.stack([iqr0[0, :, row0 + lane].float().numpy() for lane in range(lanes)])
    want_rows = ip.score_paged_lanes(pool, tabm, qs, gate, valid, width, row0=row0)
    bits = got.view(torch.int16).numpy().astype(np.int64) & 0xFFFF
    chunk = qsa_q4.IDX_SCORE_KC * 32
    bad_fin = bad_neg = bad_pat = n_fin = 0
    worst = 0.0
    for u in range(users):
        lane_live = [min(max(1, -(-valid[u * rows + r] // chunk)), width // chunk) for r in range(rows)]
        ulive = max(lane_live) * chunk  # the columns the item wrote
        for r in range(rows):
            lane = u * rows + r
            want = want_rows[lane]
            neg = np.zeros(width, bool)
            neg[min(valid[lane], width) : ulive] = True  # at or beyond the lane's bound inside the user's written span
            fin = np.zeros(width, bool)
            fin[: min(valid[lane], ulive)] = ~np.isnan(want[: min(valid[lane], ulive)])
            vals = got[lane].float().numpy()
            scale = float(np.abs(want[fin]).max()) if fin.any() else 1.0
            ok = np.abs(vals - np.nan_to_num(want)) <= 0.02 * np.abs(np.nan_to_num(want)) + 1e-2 * scale
            bad_fin += int((~ok & fin).sum())
            if fin.any():
                worst = max(worst, float(np.abs(vals[fin] - want[fin]).max()) / scale)
            if VERBOSE:
                for c in np.flatnonzero(~ok & fin)[:8]:
                    print(f"  lane {lane} (u {u} r {r}) col {c} got {vals[c]:.6g} want {want[c]:.6g}", flush=True)
            bad_neg += int((bits[lane][neg] != NEG_BITS).sum())
            bad_pat += int((bits[lane][ulive:] != PATTERN).sum())
            n_fin += int(fin.sum())
    bad = bad_fin + bad_neg + bad_pat
    kw = dict(
        finite_cols=n_fin,
        bad_finite=bad_fin,
        bad_neg=bad_neg,
        bad_untouched=bad_pat,
        max_abs_err_over_lane_max=f"{worst:.4f}",
    )
    if mutant:
        return summary(f"{name}_{mutant}", bad > 0, detected=int(bad > 0), **kw)
    return summary(name, bad == 0, **kw)


def summary(case, ok, **kw):
    print(
        "SUMMARY " + " ".join([f"sim=1 case={case} ok={int(bool(ok))}"] + [f"{k}={v}" for k, v in kw.items()]),
        flush=True,
    )
    return bool(ok)


def supervised(name, mutant, seed, hang_after):
    pid = os.fork()
    if pid == 0:
        status = 1
        try:
            mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
            try:
                status = 0 if run_case(mesh, name, mutant, seed) else 1
            finally:
                ttnn.close_mesh_device(mesh)
        finally:
            os._exit(status)
    deadline = time.time() + hang_after
    while time.time() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status) == 0
        time.sleep(0.5)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return summary(f"{name}_{mutant}", True, detected=1, hang=1, after_s=hang_after)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--mutant", default=None, choices=sorted(MUTANTS))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--hang-after", type=float, default=300.0)
    a = ap.parse_args()
    global VERBOSE
    VERBOSE = a.verbose
    names = a.cases.split(",")
    if a.mutant:
        caught = sum(int(supervised(n, a.mutant, a.seed, a.hang_after)) for n in names)
        print(f"MUTANT {a.mutant} detected_in={caught}/{len(names)} cases", flush=True)
        ok = caught > 0
    else:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
        try:
            ok = all([run_case(mesh, n, None, a.seed) for n in names])
        finally:
            ttnn.close_mesh_device(mesh)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
