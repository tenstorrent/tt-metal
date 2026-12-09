# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX R4 (ttsim ONLY: ``bin/sim.sh run c-idx -- python sim_idx_score.py``): ``qsa_q4.index_score_paged`` (S1, the paged per-lane decode scorer, a port of GLM ``index_score_decode``) against the host rule
``idx_pool.score_paged`` (per lane: key tile kt = pool page ``table[row0 + lane][kt]``, score = sum_h gate[h] * relu(q[h] . key), bf16; columns >= valid OVERWRITTEN with the finite NEG 0xFF7F, columns
past the live bound never written).  Three classes of check per lane: finite columns within a bf16 tolerance (HiFi2 matmul, bf16 intermediate S: rtol 2e-2 of the value + 1e-2 of the lane max: the bf16 DEST accumulation of the Dt inner matmul steps puts ~0.5% of the lane max of absolute noise on a score), masked columns
bit-exact 0xFF7F, unwritten columns bit-exact the prefill pattern 0x5A5A.  Random bf16 keys / queries, permuted page tables (lane 0 and 1 share their first pages), pool page 0 = NaN (the scratch page).
Cases: ``base`` (4 lanes incl. an idle lane valid 0, unbounded), ``row14`` (iqr rows 14..17 cross the 16-row face group), ``bound`` / ``bound1`` (live bound: 2 chunks of 4 / a bound that rounds up to the
chunk), ``seg`` (2 segments), ``segbound`` (bound ends one chunk into the second segment), ``garbage`` (table entries 1000 / 0xFFFFFFFF past the live pages read the scratch page), ``garbage_live`` (the same inside the live pages, finite scratch page: the clamp is
observable), ``lanes32`` (32 lanes x 4 bands of 4 chunks, 2 live: 128 items over 120 cores, reader / writer agree on the live split).
``--mutant``: a BROKEN kernel (scratch dir, never the repo); expected DETECTED: ``ignore_table``, ``wrong_row`` (every lane uses lane row0), ``drop_head``, ``wrong_face`` (face group 0 for every row),
``no_clamp``, ``inf_mask`` (-inf instead of the finite NEG), ``no_mask`` (valid ignored), ``ignore_bound`` (all chunks scored).
"""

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
    sys.exit("sim_idx_score.py: refuses to run without TT_METAL_SIMULATOR (use bin/sim.sh run c-idx -- python ...)")
signal.signal(signal.SIGTERM, signal.SIG_DFL)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import k1_variants as k1v  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import idx_pool as ip  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402

TILE, BF, U32, RM = ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
POOL, HEADS, DIM, PATTERN = 96, 4, 128, 0x5A5A
NEG_BITS = 0xFF7F
VERBOSE = False
FIDELITY = None  # --fidelity HiFi2 | HiFi4 (default: qsa_q4.IDX_SCORE_FIDELITY = HiFi4, the stock indexer's)
WORST = [0.0]
CASES = {
    "base": dict(lanes=4, row0=0, width=512, seg=1, valid=[512, 300, 17, 0], bound=None),
    "row14": dict(lanes=4, row0=14, width=512, seg=1, valid=[400, 512, 1, 256], bound=None),
    "bound": dict(lanes=3, row0=2, width=1024, seg=1, valid=[512, 300, 40], bound=512),
    "bound1": dict(lanes=2, row0=0, width=1024, seg=1, valid=[300, 100], bound=300),
    "seg": dict(lanes=2, row0=0, width=1024, seg=2, valid=[1000, 520], bound=None),
    "segbound": dict(lanes=2, row0=0, width=2048, seg=2, valid=[1100, 700], bound=1280),
    "garbage": dict(lanes=2, row0=0, width=512, seg=1, valid=[200, 130], bound=None, garbage=True),
    # a garbage entry INSIDE the live pages reads page 0 (finite here): the clamp is observable (without it the read leaves the pool)
    "garbage_live": dict(lanes=2, row0=0, width=512, seg=1, valid=[200, 130], bound=None, garbage_live=True),
    # 32 lanes x 4 bands = 128 items over 120 cores (the multi-item-per-core stride), bands of 4 chunks of which 2 are live: reader / writer must agree on the live split
    "lanes32": dict(
        lanes=32,
        row0=0,
        width=4096,
        seg=1,
        valid=[512, 256, 255, 1, 0] + [37 * i % 512 + 1 for i in range(27)],
        bound=512,
    ),
}
R, K, W_, T_ = "reader", "compute", "writer", "table"
MUTANTS = {
    "ignore_table": (R, "uint32_t phys = entries[c0 * KC + c - e_lo];", "uint32_t phys = c0 * KC + c;"),
    "wrong_row": (R, "const uint32_t row = row0 + b;", "const uint32_t row = row0;"),
    "drop_head": (
        R,
        "for (uint32_t h = 0; h < heads; ++h) {\n                volatile",
        "for (uint32_t h = 0; h + 1 < heads; ++h) {\n                volatile",
    ),
    "wrong_face": (R, "const uint32_t grp = (row / 16) * pair_bytes;", "const uint32_t grp = 0;"),
    "no_clamp": (R, "if (phys >= pool_pages) {", "if (false) {"),
    "inf_mask": (W_, "constexpr uint16_t NEG_INF_BF16 = 0xFF7F;", "constexpr uint16_t NEG_INF_BF16 = 0xFF80;"),
    "no_mask": (W_, "if (valid < col0 + chunk_cols) {", "if (false) {"),
    "ignore_bound": (R, "live = index_score_live_chunks(word[0], Tt, KC);", "live = total_chunks;"),
}


def mutate(label):
    which, old, new = MUTANTS[label]
    attr = "IDX_SCORE_" + which.upper()
    saved = getattr(qsa_q4, attr)
    orig = Path(REPO) / saved
    text = orig.read_text()
    assert text.count(old) == 1, (label, old)
    path = Path(tempfile.mkdtemp(prefix="idx_smut_")) / f"idx_score_{which}_{label}.cpp"
    path.write_text(k1v._absolutize(text.replace(old, new), orig.parent))
    setattr(qsa_q4, attr, str(path))
    return lambda: setattr(qsa_q4, attr, saved)


def table_for(case, g):
    """u32 [32, N] page table: lane rows row0 .. row0 + lanes - 1 map their pages to random physical pages (never page 0); lanes 0 and 1 share their first 4 pages (a prefix hit)."""
    lanes, row0, width, valid = case["lanes"], case["row0"], case["width"], case["valid"]
    tt = width // 32
    n = -(-tt // 16) * 16
    tab = torch.zeros(32, n, dtype=torch.int64)
    for lane in range(lanes):
        live = -(-valid[lane] // 32)
        ids = torch.randperm(POOL - 1, generator=g)[:live] + 1
        if lane == 1 and live >= 4 and valid[0] >= 128:
            ids[:4] = tab[row0, :4]
        tab[row0 + lane, :live] = ids
        if case.get("garbage"):
            tab[row0 + lane, live : live + 2] = torch.tensor([1000, 0xFFFFFFFF])
        if case.get("garbage_live"):
            tab[row0 + lane, 1 + lane] = [0xFFFFFFFF, 1000][lane]
    return tab


def run_case(mesh, name, mutant=None, seed=7):
    case = CASES[name]
    WORST[0] = 0.0
    lanes, row0, width, seg, valid, bound = (case[k] for k in ("lanes", "row0", "width", "seg", "valid", "bound"))
    g = torch.Generator().manual_seed(seed)
    pool0 = torch.randn(POOL, 1, 32, DIM, generator=g).bfloat16()
    if not case.get("garbage_live"):
        pool0[0] = float("nan")  # the scratch page: finite NEG must overwrite whatever a masked column scores
    iqr0 = torch.randn(1, HEADS, 32, DIM, generator=g).bfloat16()
    gate0 = torch.full((1, 1, 32, HEADS), DIM**-0.5).bfloat16()
    tab = table_for(case, g)
    tt = lambda x, dt, lay: ttnn.from_torch(x, dtype=dt, layout=lay, device=mesh, memory_config=DRAM)  # noqa: E731
    seg_cols = width // seg
    pre = torch.full((lanes * seg, 1, 1, seg_cols), PATTERN, dtype=torch.int16).view(torch.bfloat16)
    args = dict(
        iqr=tt(iqr0, BF, TILE),
        gate=tt(gate0, BF, TILE),
        pool=tt(pool0, BF, TILE),
        table=tt(tab.to(torch.uint32).reshape(1, 1, 32, -1), U32, RM),
        valid_rows=tt(torch.tensor(valid, dtype=torch.int32).reshape(lanes, 1).to(torch.uint32), U32, RM),
        out=tt(pre, BF, RM),
    )
    bound_t = tt(torch.tensor([[bound]], dtype=torch.int32).to(torch.uint32), U32, RM) if bound is not None else None
    restore = mutate(mutant) if mutant else (lambda: None)
    try:
        qsa_q4.index_score_paged(**args, lanes=lanes, row0=row0, segments=seg, bound=bound_t, fidelity=FIDELITY)
        got = ttnn.to_torch(args["out"]).reshape(lanes, seg * seg_cols)  # row lane * seg + s = columns s * seg_cols ..
    except Exception as e:  # noqa: BLE001  (a build / launch error of a broken kernel IS the detection)
        return summary(
            f"{name}_{mutant or 's1'}",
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
    bits = got.view(torch.int16).numpy().astype(np.int64) & 0xFFFF
    bad_fin = bad_neg = bad_stale = n_fin = 0
    for lane in range(lanes):
        row = tab[row0 + lane].numpy()
        row = np.where(row >= POOL, 0, row)
        want = ip.score_paged(
            pool,
            row,
            iqr0[0, :, row0 + lane].float().numpy(),
            gate,
            valid[lane],
            width,
            min_cols=bound or 0,
            bounded=bound is not None,
        )
        stale, neg = np.isnan(want), want == ip.NEG
        fin = ~stale & ~neg
        vals = got[lane].float().numpy()
        scale = float(np.abs(want[fin]).max()) if fin.any() else 1.0
        ok = np.abs(vals - np.nan_to_num(want)) <= 0.02 * np.abs(np.nan_to_num(want)) + 1e-2 * scale
        bad_fin += int((~ok & fin).sum())
        if fin.any():
            WORST[0] = max(WORST[0], float(np.abs(vals[fin] - want[fin]).max()) / scale)
        if VERBOSE:
            for c in np.flatnonzero(~ok & fin)[:12]:
                print(
                    f"  lane {lane} col {c} got {vals[c]:.6g} want {want[c]:.6g} rel {(vals[c] - want[c]) / (abs(want[c]) + 1e-30):.3g} scale {scale:.4g}",
                    flush=True,
                )
        bad_neg += int((bits[lane][neg] != NEG_BITS).sum())
        bad_stale += int((bits[lane][stale] != PATTERN).sum())
        n_fin += int(fin.sum())
    bad = bad_fin + bad_neg + bad_stale
    kw = dict(
        finite_cols=n_fin,
        bad_finite=bad_fin,
        bad_neg=bad_neg,
        bad_untouched=bad_stale,
        max_abs_err_over_lane_max=f"{WORST[0]:.4f}",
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
    ap.add_argument("--fidelity", default=None, choices=["HiFi2", "HiFi4"])
    ap.add_argument("--hang-after", type=float, default=240.0)
    a = ap.parse_args()
    global VERBOSE, FIDELITY
    VERBOSE = a.verbose
    FIDELITY = getattr(ttnn.MathFidelity, a.fidelity) if a.fidelity else None
    names = a.cases.split(",")
    if a.mutant:
        caught = sum(int(supervised(n, a.mutant, a.seed, a.hang_after)) for n in names)
        print(f"MUTANT {a.mutant} detected_in={caught}/{len(names)} cases", flush=True)
        ok = caught > 0
    else:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
        try:
            print("GRID", mesh.compute_with_storage_grid_size(), flush=True)
            ok = all([run_case(mesh, n, None, a.seed) for n in names])
        finally:
            ttnn.close_mesh_device(mesh)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
