# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P5 fold rungs (ttsim simulator, one chip; D-480 agent D): ``selection_row_pipe`` / ``selection_row_ks`` built with QSA_PT map LOGICAL block ids to physical ones through the lane's uint32 page table row.

  F1  selection_row_pipe + page table  vs the host reference (``page_pool.fold_map`` then the kernel math), tiers 16000 / 128K / 1M widths, live rows (0, 16) and (4, 12), sentinel / garbage ids
      on masked columns and dead rows, selection width 2080 and 2112
  F2  selection_row_ks + page table    vs ``ksplit.selection_split_ref`` on fold-mapped ids, (lanes, k, row0) in the K-split cases of sim_ksplit_rungs R1 and the three tier widths
  F3  the default build (no page table) of both kernels on the same ids == the gather form: kernel on PRE-MAPPED ids (``PagedRows.remap_ids``) without a page table == kernel on logical ids WITH the table (bit-equal)
  --broken NAME  one deliberately broken kernel (a text mutation, kernel file copied to a temp file): its case must FAIL (mismatch / sim error / timeout = the rung can see the bug); sim cannot show NoC races, so
                 a dropped barrier is NOT a mutant here (audit item)

Run (sim): cd <tree> && PYTHONPATH=<tree> nice -n 19 taskset -c 4-7,12-15 ~/ssinghal/qwen4_program/bin/sim.sh run d-p5 -t 900 -- ~/ssinghal/main/tt-metal/python_env/bin/python <this file> [--rungs F1,F2,F3]
One SUMMARY line per case (sim=1 under the simulator).  Exit 0 = every case passed.  REFUSES to run without TT_METAL_SIMULATOR (a chip is never opened from here: silicon only through the coordinator's window).
"""
import argparse
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

if not os.environ.get("TT_METAL_SIMULATOR") or os.environ.get("TT_VISIBLE_DEVICES"):
    sys.exit(
        "sim_fold_rungs.py: needs TT_METAL_SIMULATOR (bin/sim.sh run ...) and no TT_VISIBLE_DEVICES: refusing to open a real chip"
    )

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import fold_map, fold_pages  # noqa: E402

U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))
SENT, M32 = 0xFFFFFFFF, 0xFFFFFFFF
TIERS = {"t16k": 4064, "t128k": 32832, "t1m": 262208}  # QsaShape.block_rows = (tier + 128) // 4 + 32
N_PAGES = 20000  # page ids of the synthetic pool: below 2^15, like a pair pool


def summary(rung, ok, **kw):
    print(
        "SUMMARY "
        + " ".join([f"sim={SIM}", f"rung={rung}", f"ok={int(bool(ok))}"] + [f"{k}={v}" for k, v in kw.items()]),
        flush=True,
    )
    return bool(ok)


def up(mesh, t, dt=U32):
    return ttnn.from_torch(t, dtype=dt, layout=RM, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def u32t(t):
    return torch.as_tensor(np.asarray(t, dtype=np.int64) & M32).to(torch.int64).to(torch.uint32)


def u32(t):
    return ttnn.to_torch(t).to(torch.int64) & M32


def make_inputs(width, live, seed, sentinel_cols=32, clamp=False):
    """ids [32, 512] logical blocks (garbage 32-bit values on dead rows, SENT picks whose 4 columns are masked), page table [32, fold_pages(width)], keep / fill [32, 2048 + sentinel_cols].
    ``clamp``: the SENT / garbage picks are NOT masked and the table's last entry is a real page, so the documented clamp (an id past the table reads the LAST entry) is what the output shows;
    the last four picks of every live row are the TABLE EDGE ids 32 * pages - 1, 32 * pages, 32 * pages + 31, 32 * pages + 32 (audit F1: an off-by-one ``p <= pt_pages`` clamp reads the next row's first group and only these ids see it).
    """
    g = np.random.default_rng(seed)
    pages = fold_pages(width)
    pt = np.zeros((32, pages), dtype=np.int64)
    ids = g.integers(0, width, (32, 512))
    ids[:, 0], ids[:, 1], ids[:, 2], ids[:, 3], ids[:, 4] = 0, width - 1, 31, 32, width - 32  # table / page boundaries
    keep = np.full((32, 2048 + sentinel_cols), M32, dtype=np.int64)
    fill = np.zeros((32, 2048 + sentinel_cols), dtype=np.int64)
    keep[:, ::7] = g.integers(
        0, 2**32, keep[:, ::7].shape
    )  # random keep bits / fill words: pass-through, masked and mixed columns
    fill[:, ::5] = g.integers(0, 2**32, fill[:, ::5].shape)
    lo, hi = live
    for r in range(32):
        if lo <= r < hi:
            pt[r, : -(-width // 32)] = g.permutation(np.arange(2, N_PAGES))[
                : -(-width // 32)
            ]  # a lane's pages (unique, scattered)
            if clamp:
                pt[r, pages - 1] = g.integers(2, N_PAGES)
            bad = g.choice(512, 6, replace=False)
            ids[r, bad[:3]] = SENT  # a -inf pick of topk
            ids[r, bad[3:]] = g.integers(width, 2**32, 3)  # a garbage pick past the table
            for j in bad:
                keep[r, 4 * j : 4 * j + 4] = (
                    M32 if clamp else 0
                )  # the masked columns hide it (the real chain masks them: keep bits)
                fill[r, 4 * j : 4 * j + 4] = 0
            if clamp:  # table edge ids, never masked
                ids[r, 508:512] = [32 * pages - 1, 32 * pages, 32 * pages + 31, 32 * pages + 32]
                keep[r, 4 * 508 : 4 * 512] = M32
                fill[r, 4 * 508 : 4 * 512] = 0
        else:
            ids[r] = g.integers(0, 2**32, 512)  # dead row: never read as a block
    return ids, pt, keep, fill


def pipe_ref(phys, offsets, sentinel, keep, fill, live):
    rows, n = phys.shape
    out = np.zeros_like(fill)
    for r in range(rows):
        if live[0] <= r < live[1]:
            body = ((phys[r].repeat(4) << 2) + offsets[r if offsets.shape[0] > 1 else 0]) & M32
            out[r] = ((np.concatenate([body, sentinel]) & keep[r]) | fill[r]) & M32
        else:
            out[r] = fill[r]
    return out


def tables_for(width, live, seed, sc, clamp=False):
    ids, pt, keep, fill = make_inputs(width, live, seed, sc, clamp)
    offs = np.tile(np.arange(4), 512)[None, :]  # paged: the block base is 0
    sentinel = np.full(sc, SENT, dtype=np.int64)
    sentinel[::3] = 0x12345  # not all-ones: a wrong sentinel column is visible
    return ids, pt, keep, fill, offs, sentinel


# ------------------------------------------------------------------------------------------------------------------------------------ F1
def run_pipe(mesh, ids, pt, keep, fill, offs, sentinel, live, fold, width=None):
    t = lambda x: up(mesh, u32t(x).reshape(1, 1, *x.shape[-2:]))  # noqa: E731
    return qsa_q4.selection_row(
        t(ids),
        t(sentinel[None, :]),
        t(offs),
        t(keep),
        t(fill),
        live=live,
        pipelined=True,
        page_table=t(pt) if fold else None,
        block_rows=width if fold else None,
    )


def f1(mesh, tier, live, sc, seed, clamp=False):
    width = TIERS[tier]
    ids, pt, keep, fill, offs, sentinel = tables_for(width, live, seed, sc, clamp)
    phys = np.zeros_like(ids)
    phys[live[0] : live[1]] = fold_map(pt[live[0] : live[1]], ids[live[0] : live[1]])
    want = pipe_ref(phys, offs, sentinel, keep, fill, live)
    got = u32(run_pipe(mesh, ids, pt, keep, fill, offs, sentinel, live, True, width)).reshape(32, 2048 + sc).numpy()
    bad = int((got != want).sum())
    return summary(
        "F1",
        bad == 0,
        kernel="selection_row_pipe+pt",
        tier=tier,
        width=width,
        pages=pt.shape[1],
        live=f"{live[0]}-{live[1]}",
        sentinel_cols=sc,
        clamp=int(clamp),
        mismatches=bad,
    )


# ------------------------------------------------------------------------------------------------------------------------------------ F2
def f2(mesh, tier, lanes, k, row0, seed, clamp=False):
    width = TIERS[tier]
    ks = ksp.KSplit(k, lanes)
    ids, pt, keep, fill = make_inputs(width, (row0, row0 + lanes), seed, 64, clamp)
    phys = np.zeros_like(ids)
    phys[row0 : row0 + lanes] = fold_map(pt[row0 : row0 + lanes], ids[row0 : row0 + lanes])
    zero_base = SimpleNamespace(block_base=lambda u: 0)
    ids_t, keep_t, fill_t = (torch.as_tensor(x) for x in (phys, keep, fill))
    # F-1 dummy keys: the same tables the chain builds (an empty virtual row gets key ``zero``; the kernel just applies the tables)
    kv, fv = ksp.split_tables(keep_t, fill_t, row0, ks, 0, zero=5)
    want = (
        ksp.selection_ref(
            ids_t.reshape(32 * k, 512 // k)[row0 * k : (row0 + lanes) * k],
            ksp.split_offsets(0, list(range(lanes)), ks, zero_base),
            kv,
            fv,
        )
        & M32
    ).numpy()
    t = lambda x, r, c: up(mesh, u32t(x).reshape(1, 1, r, c))  # noqa: E731
    out = qsa_q4.selection_row_ks(
        t(ids, 32, 512), t(ksp.split_offsets(0, list(range(lanes)), ks, zero_base).numpy(), ks.rows, ks.body_cols), t(kv.numpy(), ks.rows, ks.cols), t(fv.numpy(), ks.rows, ks.cols),
        row0=row0, ks=ks, page_table=t(pt, 32, pt.shape[1]), block_rows=width,
    )  # fmt: skip
    got = u32(out).reshape(ks.rows, ks.cols).numpy()
    bad = int((got != want).sum())
    return summary(
        "F2",
        bad == 0,
        kernel="selection_row_ks+pt",
        tier=tier,
        width=width,
        lanes=lanes,
        k=k,
        row0=row0,
        rows=ks.rows,
        cols=ks.cols,
        clamp=int(clamp),
        mismatches=bad,
    )


# ------------------------------------------------------------------------------------------------------------------------------------ F3
def f3(mesh, tier, seed):
    """Default build vs fold: the same selection through (a) pre-mapped ids, no table, default kernels and (b) logical ids + table; ids within [0, width) and no SENT / garbage picks (the default has no clamp).
    NOTE (audit F5): the pre-mapped ids here come from ``fold_map``, the same reference formula F1 / F2 use; the INDEPENDENT link ``fold_map == PagedRows.remap_ids`` (P1's gather form, itself checked on silicon by G0) is the host test
    ``test_fold_map_equals_the_gather_form_for_every_id_of_the_row...``; the timed silicon cell feeds the gather path from the fp32 block map and the fold from the u32 page row separately.
    """
    width, live = TIERS[tier], (0, 16)
    ids, pt, keep, fill, offs, sentinel = tables_for(width, live, seed, 64)  # selection width 2112 (the K-split tables)
    ids = np.where(ids >= width, ids % width, ids)  # the gather form's contract: ids < width
    phys = np.zeros_like(ids)
    phys[:16] = fold_map(pt[:16], ids[:16])
    a = u32(
        run_pipe(mesh, phys, pt, keep, fill, offs, sentinel, live, False)
    ).numpy()  # default pipe kernel (no QSA_PT), P1's gather already applied
    b = u32(run_pipe(mesh, ids, pt, keep, fill, offs, sentinel, live, True, width)).numpy()  # fold
    ks = ksp.KSplit(8, 4)
    kv, fv = ksp.split_tables(torch.as_tensor(keep), torch.as_tensor(fill), 0, ks, 0, zero=5)
    zb = SimpleNamespace(block_base=lambda u: 0)
    so = ksp.split_offsets(0, [0, 1, 2, 3], ks, zb).numpy()
    t = lambda x, r, c: up(mesh, u32t(x).reshape(1, 1, r, c))  # noqa: E731
    args = (so, kv.numpy(), fv.numpy())

    def run_ks(i, table):
        return u32(
            qsa_q4.selection_row_ks(
                t(i, 32, 512),
                t(args[0], ks.rows, ks.body_cols),
                t(args[1], ks.rows, ks.cols),
                t(args[2], ks.rows, ks.cols),
                row0=0,
                ks=ks,
                page_table=table,
                block_rows=None if table is None else width,
            )
        ).numpy()

    c = run_ks(phys, None)
    d = run_ks(ids, t(pt, 32, pt.shape[1]))
    bad = int((a != b).sum()) + int((c != d).sum())
    return summary(
        "F3", bad == 0, tier=tier, pipe_default_vs_fold=int((a != b).sum()), ks_default_vs_fold=int((c != d).sum())
    )


CASES = {
    "F1": [
        (f1, dict(tier=t, live=lv, sc=sc, seed=i, clamp=cl))
        for i, (t, lv, sc, cl) in enumerate(
            [
                ("t16k", (0, 16), 32, False),
                ("t16k", (4, 12), 64, False),
                ("t128k", (0, 16), 32, False),
                ("t1m", (0, 16), 32, False),
                ("t1m", (4, 12), 64, False),
                ("t16k", (0, 16), 32, True),
                ("t1m", (4, 12), 64, True),
                ("t16k", (16, 32), 32, False),  # audit F9: the second pair's rows (pipe slots m = 2, 3 live)
                ("t128k", (16, 32), 64, True),
                ("t1m", (0, 32), 32, False),
                ("t16k", (8, 24), 64, True),
            ]
        )
    ],
    "F2": [
        (f2, dict(tier=t, lanes=l, k=k, row0=r, seed=10 + i, clamp=cl))
        for i, (t, l, k, r, cl) in enumerate(
            [
                ("t16k", 4, 8, 0, False),
                ("t1m", 4, 8, 0, False),
                ("t128k", 2, 16, 0, False),
                ("t1m", 8, 8, 0, False),
                ("t16k", 4, 8, 4, False),
                ("t1m", 1, 32, 0, False),
                ("t128k", 4, 2, 0, False),
                ("t16k", 4, 8, 0, True),
                ("t1m", 2, 16, 0, True),
                ("t128k", 4, 8, 16, False),  # the second pair's lanes (row0 = 16) and the last rows (row0 + lanes = 32)
                ("t16k", 4, 8, 28, True),
                ("t1m", 4, 8, 28, False),
            ]
        )
    ],
    "F3": [(f3, dict(tier=t, seed=20 + i)) for i, t in enumerate(["t16k", "t1m"])],
}

# --broken: (kernel attr, file, text mutation) -> the case that must FAIL.  The text anchors are asserted (a changed kernel breaks the rung loudly).
BROKEN = {
    "pipe_shift": (
        "SELECTION_ROW_PIPE",
        "selection_row_pipe.cpp",
        "(pt_slots[page & 15] << 5)",
        "(pt_slots[page & 15] << 4)",
        ("F1", 0),
    ),
    "pipe_lowbits": (
        "SELECTION_ROW_PIPE",
        "selection_row_pipe.cpp",
        "| (id & 31)) << 2;",
        "| (id & 15)) << 2;",
        ("F1", 0),
    ),
    "pipe_row": (
        "SELECTION_ROW_PIPE",
        "selection_row_pipe.cpp",
        "{.page_id = r, .offset_bytes = (page & ~15u) * 4}",
        "{.page_id = row_first, .offset_bytes = (page & ~15u) * 4}",
        ("F1", 0),
    ),
    "pipe_slot": (
        "SELECTION_ROW_PIPE",
        "selection_row_pipe.cpp",
        "pt_l1 + (m * slice_ids + j) * 64",
        "pt_l1 + j * 64",
        ("F1", 0),
    ),
    "pipe_noclamp": (
        "SELECTION_ROW_PIPE",
        "selection_row_pipe.cpp",
        "const uint32_t page = p < pt_pages ? p : pt_pages - 1;\n                noc.async_read(",
        "const uint32_t page = p;\n                noc.async_read(",
        ("F1", 5),
    ),
    "ks_noclamp": (
        "SELECTION_ROW_KS",
        "selection_row_ks.cpp",
        "const uint32_t page = p < pt_pages ? p : pt_pages - 1;\n        noc.async_read(",
        "const uint32_t page = p;\n        noc.async_read(",
        ("F2", 7),
    ),
    "pipe_le_clamp": (
        "SELECTION_ROW_PIPE",
        "selection_row_pipe.cpp",
        "const uint32_t page = p < pt_pages ? p : pt_pages - 1;\n                noc.async_read(",
        "const uint32_t page = p <= pt_pages ? p : pt_pages - 1;\n                noc.async_read(",
        ("F1", 5),
    ),
    "ks_le_clamp": (
        "SELECTION_ROW_KS",
        "selection_row_ks.cpp",
        "const uint32_t page = p < pt_pages ? p : pt_pages - 1;\n        noc.async_read(",
        "const uint32_t page = p <= pt_pages ? p : pt_pages - 1;\n        noc.async_read(",
        ("F2", 7),
    ),
    "ks_slot": ("SELECTION_ROW_KS", "selection_row_ks.cpp", "(c >> 2) - first_id) * 16", "(c >> 2)) * 16", ("F2", 0)),
    "ks_group": ("SELECTION_ROW_KS", "selection_row_ks.cpp", "(page & 15)] << 5)", "(page & 7)] << 5)", ("F2", 0)),
    "ks_off": ("SELECTION_ROW_KS", "selection_row_ks.cpp", "(page & ~15u) * 4}", "(page & ~15u) * 2}", ("F2", 0)),
}


def with_broken(name, run):
    attr, fname, old, new, _ = BROKEN[name]
    src = REPO / "models/demos/blackhole/qwen4_35b_a3b/ttnn/fused/qsa_q4/kernels" / fname
    text = src.read_text()
    assert text.count(old) >= 1, f"mutation anchor of {name} not found in {fname}: the kernel changed, update BROKEN"
    tmp = src.with_name(f"_sim_broken_{fname}")
    tmp.write_text(text.replace(old, new, 1))
    saved = getattr(qsa_q4, attr)
    setattr(qsa_q4, attr, str(tmp.relative_to(REPO)))
    print(f"BROKEN variant={name} kernel={fname} mutation={old!r} -> {new!r}", flush=True)
    try:
        return run()
    finally:
        setattr(qsa_q4, attr, saved)
        tmp.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="F1,F2,F3")
    ap.add_argument("--only", type=int, default=None, help="run only case i of each rung")
    ap.add_argument("--broken", default=None, choices=sorted(BROKEN))
    a = ap.parse_args()
    if a.broken:
        signal.signal(
            signal.SIGTERM, signal.SIG_DFL
        )  # a hung kernel sits in a native wait: the Python handler would never run
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    ok = True
    try:
        if a.broken:
            rung, i = BROKEN[a.broken][4]
            fn, kw = CASES[rung][i]
            try:
                passed = with_broken(a.broken, lambda: fn(mesh, **kw))
            except Exception as e:  # noqa: BLE001 (a sim error on a broken kernel counts as detected)
                passed = False
                summary(rung, False, broken=a.broken, error=repr(e)[:300])
            summary("BROKEN", not passed, variant=a.broken, detected=int(not passed))
            return 0 if not passed else 1
        for rung in a.rungs.split(","):
            for i, (fn, kw) in enumerate(CASES[rung]):
                if a.only is not None and i != a.only:
                    continue
                try:
                    ok &= fn(mesh, **kw)
                except Exception as e:  # noqa: BLE001 (a sim UB error is a finding: print it verbatim)
                    ok = False
                    summary(rung, False, case=kw, error=repr(e)[:400])
    finally:
        ttnn.close_mesh_device(mesh)
    print(f"SUMMARY sim={SIM} done ok={int(ok)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
