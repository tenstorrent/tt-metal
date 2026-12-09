# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX R5 (ttsim ONLY: ``bin/sim.sh run c-idx -- python sim_idx_score_v2.py``): ``qsa_q4.index_score_paged(lane_bound=True)`` (S1.v2: every lane scored over its OWN live chunks, c-idx/IDX_S1V2.md)
against the host rule ``idx_pool.score_paged_lanes``.  Per lane three classes of check (as R4): finite columns within the bf16 tolerance (rtol 2e-2 + 1e-2 of the lane max), columns of a written chunk at or
beyond ``valid`` bit-exact the finite NEG 0xFF7F, columns beyond the lane's LAST LIVE CHUNK bit-exact the prefill pattern 0x5A5A (the new claim: a short lane next to a long lane never writes past its own
chunks).  The unequal-lane cases are the point: different chunk counts per lane, empty bands (a band that starts past the lane's live chunks), idle lanes (valid 0: ONE chunk of NEG), a lane longer than the
row (capped), 32 lanes, bound edges (255 / 256 / 257 ...), two segments, row0 > 0, a table garbage entry inside the live pages (clamp), and MORE THAN ONE ITEM PER CORE (``_max_cores`` hook: 32 lanes on
10 cores, uneven item counts, the per-item mailbox protocol).  Hang = the supervised child is killed after ``--hang-after`` seconds (counts as DETECTED for a mutant, FAIL otherwise).
``--mutant``: a BROKEN lane kernel (scratch copy, never the repo); the lane-bound mutants are in ``MUTANTS`` (reader / compute / writer disagree on an item's chunk range or on the per-item mailbox protocol)
plus the R4 mutants that still apply to the lane files.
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
    sys.exit("sim_idx_score_v2.py: refuses to run without TT_METAL_SIMULATOR (use bin/sim.sh run c-idx -- python ...)")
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
FIDELITY = None
WORST = [0.0]
CASES = {
    # equal lanes: v2 == v1 with a scalar bound >= every valid
    "eq4": dict(lanes=4, row0=0, width=4096, seg=1, valid=[4000, 4000, 4000, 4000]),
    # different chunk counts: 16 / 2 / 1 / 1 (idle lane valid 0: ONE chunk of NEG)
    "unequal": dict(lanes=4, row0=0, width=4096, seg=1, valid=[4000, 300, 5, 0]),
    # a long lane next to a one-chunk lane on a 64-chunk row: 22 bands of 3 chunks, the short lane has ONE live band
    "short_long": dict(lanes=2, row0=0, width=16384, seg=1, valid=[16384, 100]),
    # the long lane second (the lane index is not the order of the lengths)
    "long_second": dict(lanes=3, row0=0, width=8192, seg=1, valid=[40, 8000, 600]),
    # 32 lanes x 3 bands = 96 items (every lane its own length, incl. 0 / 1 / chunk edges)
    "lanes32": dict(
        lanes=32,
        row0=0,
        width=4096,
        seg=1,
        valid=[0, 1, 255, 256, 257, 511, 512, 513, 4095, 4096, 5000] + [(97 * i + 13) % 4096 for i in range(21)],
    ),
    # a MID-LENGTH lane (11 chunks) next to a full one on a 64-chunk row: 32 bands of 2 static chunks, the lane's own plan is 11 bands of ONE chunk (per_band 1 != band_chunks 2): a kernel that keeps the static
    # per_band reads / writes other chunk ranges than the other two
    "mid_lane": dict(lanes=2, row0=0, width=16384, seg=1, valid=[16384, 2800]),
    # 4 lanes x 128 chunks: 26 bands of 5 static chunks; lane 1 has 4 live chunks, lane 2 12, lane 3 78: a kernel that reads / computes the static 5-chunk band of a short lane (dead chunks, more than the
    # double-buffered out CB holds) hangs against a writer that stops at the lane's live chunks
    "deadband": dict(lanes=4, row0=0, width=32768, seg=1, valid=[32768, 1000, 3000, 20000]),
    "edges": dict(lanes=8, row0=0, width=4096, seg=1, valid=[255, 256, 257, 511, 512, 513, 3840, 3841]),
    "cap": dict(lanes=3, row0=0, width=2048, seg=1, valid=[2048, 2049, 100000]),
    "seg": dict(lanes=4, row0=0, width=2048, seg=2, valid=[1100, 700, 1024, 1025]),
    "row14": dict(lanes=4, row0=14, width=2048, seg=1, valid=[1800, 20, 600, 256]),
    "garbage_live": dict(lanes=2, row0=0, width=1024, seg=1, valid=[900, 130], garbage_live=True),
    # table entries == pool_pages (96: the first out-of-pool id) and pool_pages - 1 (valid) inside the live pages: the clamp is `>=`, not `>`
    "garbage_edge": dict(lanes=2, row0=0, width=1024, seg=1, valid=[900, 130], garbage_edge=True),
    # MORE THAN ONE ITEM PER CORE: 32 lanes on 10 cores (n_bands 1, 32 items: 4 4 3 3 3 3 3 3 3 3), every lane its own length incl. empty lanes
    "multiitem": dict(
        lanes=32, row0=0, width=2048, seg=1, valid=[(53 * i + 7) % 2049 for i in range(32)], max_cores=10
    ),
    # 8 lanes on 3 cores: items 3 3 2, a long lane first then short ones
    "multiitem8": dict(lanes=8, row0=0, width=2048, seg=1, valid=[2048, 1, 0, 700, 256, 257, 100, 1900], max_cores=3),
}
R, K, W_ = "reader", "compute", "writer"
MUTANTS = {
    # reader / writer / compute disagree on an item's range or the mailbox protocol (hang or wrong columns)
    "r_lane0": (
        R,
        "noc_async_read(valid_acc.get_noc_addr(b), vl1, valid_page_bytes);",
        "noc_async_read(valid_acc.get_noc_addr(0), vl1, valid_page_bytes);",
    ),
    "r_static_per_band": (
        R,
        "const uint32_t per_band = index_score_band_chunks(live, n_bands);",
        "const uint32_t per_band = band_chunks;",
    ),
    "r_live_floor": (
        R,
        "const uint32_t live = index_score_live_chunks(word[0], Tt, KC);",
        "const uint32_t live = word[0] / (32u * KC);",
    ),
    "r_live_cap": (
        R,
        "const uint32_t live = index_score_live_chunks(word[0], Tt, KC);",
        "const uint32_t live = total_chunks;",
    ),
    "r_no_empty_push": (
        R,
        "        word[0] = live;\n        cb_push_back(cb_bound, 1);\n        uint32_t c_begin, c_end;\n        index_score_item_range(band, per_band, live, c_begin, c_end);",
        "        word[0] = live;\n        uint32_t c_begin, c_end;\n        index_score_item_range(band, per_band, live, c_begin, c_end);\n        if (c_begin < c_end) { cb_push_back(cb_bound, 1); }",
    ),
    "c_no_pop": (
        K,
        "        cb_pop_front(cb_bound, 1);\n        const uint32_t per_band",
        "        const uint32_t per_band",
    ),
    "c_band0": (K, "const uint32_t band = item % n_bands;", "const uint32_t band = 0;"),
    "w_static": (
        W_,
        "const uint32_t per_band = index_score_band_chunks(live, n_bands);",
        "const uint32_t per_band = band_chunks;",
    ),
    "w_lane0": (
        W_,
        "noc_async_read(valid_acc.get_noc_addr(b), valid_l1, valid_page_bytes);",
        "noc_async_read(valid_acc.get_noc_addr(0), valid_l1, valid_page_bytes);",
    ),
    "w_live_cap": (
        W_,
        "const uint32_t live = index_score_live_chunks(valid, total_chunks * KC, KC);",
        "const uint32_t live = total_chunks;",
    ),
    # R4 mutants that still apply to the lane files
    "ignore_table": (R, "uint32_t phys = entries[c0 * KC + c - e_lo];", "uint32_t phys = c0 * KC + c;"),
    "wrong_row": (R, "const uint32_t row = row0 + b;", "const uint32_t row = row0;"),
    "drop_head": (
        R,
        "for (uint32_t h = 0; h < heads; ++h) {\n                volatile",
        "for (uint32_t h = 0; h + 1 < heads; ++h) {\n                volatile",
    ),
    "wrong_face": (R, "const uint32_t grp = (row / 16) * pair_bytes;", "const uint32_t grp = 0;"),
    "no_clamp": (R, "if (phys >= pool_pages) {", "if (false) {"),
    "clamp_gt": (R, "if (phys >= pool_pages) {", "if (phys > pool_pages) {"),
    "inf_mask": (W_, "constexpr uint16_t NEG_INF_BF16 = 0xFF7F;", "constexpr uint16_t NEG_INF_BF16 = 0xFF80;"),
    "no_mask": (W_, "if (valid < col0 + chunk_cols) {", "if (false) {"),
}


def mutate(label):
    which, old, new = MUTANTS[label]
    attr = "IDX_SCORE_LANE_" + which.upper()
    saved = getattr(qsa_q4, attr)
    orig = Path(REPO) / saved
    text = orig.read_text()
    assert text.count(old) == 1, (label, old)
    path = Path(tempfile.mkdtemp(prefix="idx_s1v2_mut_")) / f"idx_score_lane_{which}_{label}.cpp"
    path.write_text(k1v._absolutize(text.replace(old, new), orig.parent))
    setattr(qsa_q4, attr, str(path))
    return lambda: setattr(qsa_q4, attr, saved)


def table_for(case, g):
    """u32 [32, N] page table: lane rows row0 .. row0 + lanes - 1 map their live pages to random physical pages (never page 0; pages repeat across lanes: the pool is small, the wide cases are about
    chunk counts, not about key identity)."""
    lanes, row0, width, valid = case["lanes"], case["row0"], case["width"], case["valid"]
    tt = width // 32
    n = -(-tt // 16) * 16
    tab = torch.zeros(32, n, dtype=torch.int64)
    for lane in range(lanes):
        live = min(-(-valid[lane] // 32), tt)
        tab[row0 + lane, :live] = torch.randint(1, POOL, (live,), generator=g)
        # entries past the live pages: garbage that must never be read (v1 would clamp them to page 0 and read it)
        tab[row0 + lane, live : live + 2] = torch.tensor([1000, 0xFFFFFFFF])[: max(0, min(2, n - live))]
        if case.get("garbage_live") and live > 2:
            tab[row0 + lane, 1 + lane] = [0xFFFFFFFF, 1000][lane % 2]
        if case.get("garbage_edge") and live > 4:
            tab[row0 + lane, 1 + lane] = POOL  # == pool_pages: out of the pool
            tab[row0 + lane, 3 + lane] = POOL - 1  # the last page: valid
    return tab


def run_case(mesh, name, mutant=None, seed=7):
    case = CASES[name]
    WORST[0] = 0.0
    lanes, row0, width, seg, valid = (case[k] for k in ("lanes", "row0", "width", "seg", "valid"))
    g = torch.Generator().manual_seed(seed)
    pool0 = torch.randn(POOL, 1, 32, DIM, generator=g).bfloat16()
    if not (case.get("garbage_live") or case.get("garbage_edge")):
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
        valid_rows=tt(
            torch.tensor([min(v, 2**31) for v in valid], dtype=torch.int64).reshape(lanes, 1).to(torch.uint32),
            U32,
            RM,
        ),
        out=tt(pre, BF, RM),
    )
    restore = mutate(mutant) if mutant else (lambda: None)
    try:
        qsa_q4.index_score_paged(
            **args,
            lanes=lanes,
            row0=row0,
            segments=seg,
            lane_bound=True,
            fidelity=FIDELITY,
            _max_cores=case.get("max_cores", 0),
        )
        got = ttnn.to_torch(args["out"]).reshape(lanes, seg * seg_cols)
    except Exception as e:  # noqa: BLE001  (a build / launch error of a broken kernel IS the detection)
        return summary(
            f"{name}_{mutant or 's1v2'}",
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
    bad_fin = bad_neg = bad_stale = n_fin = 0
    chunk = qsa_q4.IDX_SCORE_KC * 32
    for lane in range(lanes):
        want = want_rows[lane]
        stale, neg = np.isnan(want), want == ip.NEG
        fin = ~stale & ~neg
        # the rung's own statement of the contract, independent of score_paged_lanes: the lane's written columns are exactly [0, min(ceil(valid / 256), width / 256) * 256) (at least one chunk)
        live_chunks = min(max(1, -(-valid[lane] // chunk)), width // chunk)
        assert (~stale).sum() == live_chunks * chunk and not stale[: live_chunks * chunk].any(), (name, lane)
        vals = got[lane].float().numpy()
        scale = float(np.abs(want[fin]).max()) if fin.any() else 1.0
        ok = np.abs(vals - np.nan_to_num(want)) <= 0.02 * np.abs(np.nan_to_num(want)) + 1e-2 * scale
        bad_fin += int((~ok & fin).sum())
        if fin.any():
            WORST[0] = max(WORST[0], float(np.abs(vals[fin] - want[fin]).max()) / scale)
        if VERBOSE:
            for c in np.flatnonzero(~ok & fin)[:12]:
                print(f"  lane {lane} col {c} got {vals[c]:.6g} want {want[c]:.6g} scale {scale:.4g}", flush=True)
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
