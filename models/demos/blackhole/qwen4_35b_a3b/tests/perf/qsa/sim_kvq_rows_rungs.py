# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P2 M3 rungs: the PREFILL row writer W2 ``kv_quant_rows.cpp`` (THE quantizer ``kv_quant.h`` ``write_row_rm`` in a device data-movement kernel) on the ttsim simulator
(``bin/sim.sh run p2-w2 -- python sim_kvq_rows_rungs.py``: the kernel EXECUTES; on the sim a hang is a timeout, UB errors are findings).  Single chip, one deterministic NoC schedule, no timing, no watcher.
One ``SUMMARY`` line per case.  b5-model ``p2/P2_M3_R1_DESIGN_v3.md`` s2b / s3 / s4 / s6, plan model ``ttnn/kv_quant_rows_plan.py``.

  R1 w2_bytes    source rows -> pool rows through per-device ids: every pool row of a page >= 1 is byte-equal to ``kv_quant_ref.quant_row`` of its source row for rows < t_real (plain 512 B and K-split 576 B:
                 ones 0x38, pad 0), every OTHER row of those pages keeps its 0xA5 poison (nothing written outside the ids); the cases cover mid-page starts (several cores), one core over THREE ids blocks
                 (700 rows), FIVE ids blocks on one core (1,200), page-aligned core ends (256, 512), a partial last batch, MORE CORES THAN ROWS (empty cores), t_real < tp (padded rows go to page 0), the largest chunk
                 (tp 4096) on 16 cores AND on the production default (``cores=None``: 110 cores)
  R2 w2_all      every one of the 65,536 bf16 patterns through the real kernel (128 rows x 512 elements, K-split and plain): pool bytes == the table; the flag build's count per core is the NaN count of its rows;
                 R2b = the same with the two 256-column halves swapped (the NaN / inf patterns then land in V, not only in K)
  R3 w2_flag     the flag build (``KQ_NAN_FLAG=1``, diagnostic): clean input leaves every flag page zero; a NaN in V, in K, on two cores sets the flag of page ``lane`` only (word 0 non-zero, words 1..15 zero);
                 a NaN at the LAST real row sets it, a NaN at row ``t_real`` or in a padded row sets nothing, one real row with the largest lane (31); the SAME program with NON-OWNER ids (every id on the scratch page 0) and a NaN input leaves the whole flag tensor zero (audit F-11)
  R4 w2_repeat   the same program twice (program-cache hit) with a different ``t_real`` / ``lane`` / ids: the second result is right (runtime args are refreshed)
  R5 w2_junk     a junk-predecessor program fills the scratch L1 with bf16 NaN patterns first: a clean input then leaves the flag zero (no quantizer / NaN count over rows that never landed) and a NaN input leaves flag
                 words 1..15 zero (the whole 64 B page is written, never a stale buffer)

The mutants (``--broken NAME``) are one-line damages of ``kv_quant_rows.cpp`` written next to it and removed afterwards; the committed kernel is never touched.  Each must make the rung named in BROKEN fail.
ttsim's NoC is INSTANTANEOUS (a read lands and a write samples its source at issue): hazards created by an EARLY landing are visible (one source slot; the R1-rule ids prefetch, from three ids blocks on a
core: BROKEN ids_prefetch_after_first_read), hazards that need a LATE completion are not (a dropped staging / source / final barrier, the owner latch before its barrier, the flag aliased on staging).  Those are killed
by the host-compiled trace test of the kernel text (``tests/test_kv_quant_rows_host_trace_no_device.py``), the plan models (``tests/test_kv_quant_rows_plan_no_device.py``,
``tests/test_noc_event_sim_no_device.py``) and the silicon arms C' / F'.
"""

import argparse
import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
if not os.environ.get(
    "TT_METAL_SIMULATOR"
):  # on the sim a hung kernel is a native spin: the default SIGTERM action must stay
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout as kl  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_pool  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows as host  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows_plan as plan  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402

BF, RM, U32 = ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32
SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))
POISON = 0xA5
POOL_ROWS = 128 + 4096 + 256  # page 0 (scratch) + 4096 request rows + a spare 2 pages
LANE = 5
NAN_BF16 = 0x7FC0
JUNK_KERNEL = "models/demos/blackhole/qwen4_35b_a3b/tests/perf/qsa/kernels/l1_junk.cpp"


def summary(rung, ok, **kw):
    print(
        "SUMMARY "
        + " ".join([f"sim={SIM}", f"rung={rung}", f"ok={int(bool(ok))}"] + [f"{k}={v}" for k, v in kw.items()]),
        flush=True,
    )
    return bool(ok)


def up(mesh, t, dt):
    return ttnn.from_torch(t, dtype=dt, layout=RM, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def make_src(rng, tp, nan_cells=()):
    """bf16 bits ``[tp, 512]``: random finite values plus specials (+inf, subnormals); ``nan_cells`` = [(row, col)] get a qNaN."""
    x = (rng.standard_normal((tp, 512)) * rng.choice([0.01, 1.0, 40.0], size=(tp, 1))).astype(np.float32)
    bits = kq.f32_to_bf16_bits(x)
    bits[::7, 3] = 0x7F80
    bits[::11, 260] = 0x0001
    for r, c in nan_cells:
        bits[r, c] = NAN_BF16
    return bits.astype(np.uint16)


def to_bf16(bits):
    return torch.from_numpy(bits.astype(np.uint16).view(np.int16)).view(torch.bfloat16).reshape(1, 1, *bits.shape)


def owner_ids(rng, tp, t_real):
    ids = np.zeros(tp, dtype=np.uint32)
    ids[:t_real] = rng.permutation(np.arange(128, POOL_ROWS))[:t_real]
    ids[t_real:] = np.arange(t_real, tp) % 128  # the padded rows: scratch page 0
    return ids


def non_owner_ids(tp):
    return (np.arange(tp) % 128).astype(np.uint32)


def ids_tensor(mesh, ids):
    tp = len(ids)
    pages = np.zeros((-(-tp // 256), 256), dtype=np.int64)
    pages.reshape(-1)[:tp] = ids  # the tail stays row 0: a VALID id
    return up(mesh, torch.from_numpy(pages).reshape(1, 1, -1, 256), U32)


def new_pool(mesh, ks):
    c = 576 if ks else 512
    pool = kv_pool.empty(mesh, POOL_ROWS, c)
    block = np.full((4096, c), POISON, dtype=np.uint8)
    for r0 in range(0, POOL_ROWS, 4096):
        n = min(4096, POOL_ROWS - r0)
        kv_pool.write_rows(mesh, pool, r0, block[:n])
    return pool, c


def flag_words(mesh, flag):
    host_t = ttnn.to_torch(flag, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
    return (host_t.to(torch.int64).numpy() & 0xFFFFFFFF).reshape(-1, plan.N_LANES, 16)[0]


def run(
    mesh,
    tp,
    t_real,
    cores,
    ks,
    rng,
    *,
    nan_cells=(),
    flag_build=False,
    owner=True,
    lane=LANE,
    src_bits=None,
    pool=None,
    flag=None,
):
    """One W2 launch on a fresh poisoned pool (or the given one); returns ``(pool_bytes, src_bits, ids, flag_words or None)``."""
    src = make_src(rng, tp, nan_cells) if src_bits is None else src_bits
    ids = owner_ids(rng, tp, t_real) if owner else non_owner_ids(tp)
    if pool is None:
        pool, c = new_pool(mesh, ks)
    else:
        c = 576 if ks else 512
    if flag_build and flag is None:
        flag = kv_pool.nan_flag_create(mesh)
    host.kv_quant_rows(
        up(mesh, to_bf16(src), BF),
        ids_tensor(mesh, ids),
        pool,
        t_real=t_real,
        lane=lane,
        flag=flag if flag_build else None,
        cores=cores,
    )
    out = kv_pool.read_bytes(mesh, pool).reshape(POOL_ROWS, c)
    return out, src, ids, (flag_words(mesh, flag) if flag_build else None)


def expect_pool(src, ids, t_real, ks, owner, c):
    ref = np.full((POOL_ROWS, c), POISON, dtype=np.uint8)
    if owner:
        for i in range(t_real):
            ref[ids[i]] = kq.quant_row(src[i, :256], src[i, 256:], ks)
    return ref


def pool_ok(out, ref):
    """Pages >= 1 exact (page 0 takes the padded / non-owner scratch writes in an unspecified order)."""
    bad = np.flatnonzero((out[128:] != ref[128:]).any(axis=1))
    return len(bad) == 0, bad[:4] + 128


# ------------------------------------------------------------------------------------------------------------------------------------ R1
def r1(mesh, tp, t_real, cores, ks, seed=1):
    rng = np.random.default_rng(seed)
    out, src, ids, _ = run(mesh, tp, t_real, cores, ks, rng)
    ok, bad = pool_ok(out, expect_pool(src, ids, t_real, ks, True, out.shape[1]))
    return summary(
        "R1",
        ok,
        kernel="kv_quant_rows",
        tp=tp,
        t_real=t_real,
        cores=cores,
        ksplit=int(ks),
        bad_rows=list(map(int, bad)),
    )


# ------------------------------------------------------------------------------------------------------------------------------------ R2
def r2(mesh, ks, flag_build=False, swap=False):
    """All 65,536 bf16 patterns: 128 rows x 512 elements, two cores (64 rows each); ``swap``: the two 256-column halves exchanged."""
    rng = np.random.default_rng(2)
    src = np.arange(65536, dtype=np.uint32).astype(np.uint16).reshape(128, 512)
    if swap:
        src = np.ascontiguousarray(np.roll(src, 256, axis=1))
    out, _, ids, fw = run(mesh, 128, 128, 2, ks, rng, src_bits=src, flag_build=flag_build)
    ok, bad = pool_ok(out, expect_pool(src, ids, 128, ks, True, out.shape[1]))
    extra = {}
    if flag_build:
        nan_per_core = [
            int(((src[lo:hi].astype(np.uint32) & 0x7FFF) > 0x7F80).sum()) for lo, hi in plan.core_ranges(128, 2)
        ]
        ok = ok and int(fw[LANE, 0]) in nan_per_core and bool((fw[LANE, 1:] == 0).all())
        extra = dict(flag_word0=int(fw[LANE, 0]), nan_per_core=nan_per_core)
    return summary(
        "R2",
        ok,
        kernel="kv_quant_rows",
        patterns=65536,
        ksplit=int(ks),
        flag_build=int(flag_build),
        swap=int(swap),
        bad_rows=list(map(int, bad)),
        **extra,
    )


# ------------------------------------------------------------------------------------------------------------------------------------ R3
def r3(mesh, case):
    """case = (name, tp, t_real, cores, ks, nan_cells, owner, want_flag[, lane]): the flag build on one launch."""
    name, tp, t_real, cores, ks, nan_cells, owner, want, *lane = case
    lane = lane[0] if lane else LANE
    rng = np.random.default_rng(3)
    out, src, ids, fw = run(
        mesh, tp, t_real, cores, ks, rng, nan_cells=nan_cells, flag_build=True, owner=owner, lane=lane
    )
    set_lane = fw[lane, 0] != 0
    others_zero = bool((np.delete(fw, lane, axis=0) == 0).all())
    words_zero = bool((fw[lane, 1:] == 0).all())
    ok_pool, bad = pool_ok(out, expect_pool(src, ids, t_real, ks, owner, out.shape[1]))
    ok = bool(set_lane) == want and others_zero and words_zero and ok_pool
    return summary(
        "R3",
        ok,
        kernel="kv_quant_rows",
        case=name,
        owner=int(owner),
        flag_set=int(set_lane),
        expected=int(want),
        other_lanes_zero=int(others_zero),
        words_1_15_zero=int(words_zero),
        pool_ok=int(ok_pool),
    )


R3_CASES = [
    ("clean", 48, 40, 4, False, (), True, False),
    ("nan_in_v", 48, 40, 4, False, [(3, 5)], True, True),
    ("nan_in_k_ksplit", 48, 40, 4, True, [(3, 300)], True, True),
    ("nan_on_two_cores", 48, 40, 4, True, [(3, 5), (30, 300)], True, True),
    (
        "nan_on_the_straddling_core",
        48,
        40,
        4,
        False,
        [(37, 5)],
        True,
        True,
    ),  # core 3 = rows 36..47, first row real, last padded
    ("nan_in_a_padded_row", 48, 40, 4, False, [(41, 5)], True, False),
    ("non_owner_with_nan", 48, 40, 4, False, [(3, 5), (41, 5)], False, False),
    ("non_owner_nan_ksplit", 700, 700, 3, True, [(650, 300)], False, False),
    # audit F-20: the t_real boundary, more cores than rows, the largest lane
    ("nan_at_the_last_real_row", 48, 40, 4, False, [(39, 5)], True, True),
    ("nan_at_row_t_real", 48, 40, 4, False, [(40, 5)], True, False),
    ("more_cores_than_rows_flag", 3, 3, 5, False, [(1, 5)], True, True),
    ("one_real_row_lane_31", 8, 1, 1, False, [(0, 5)], True, True, 31),
]


# ------------------------------------------------------------------------------------------------------------------------------------ R4
def r4(mesh, ks=True):
    """The same program (same shapes) launched twice on ONE pool and ONE flag tensor: runtime args (t_real, lane, ids content, source) must be refreshed on the program-cache hit."""
    rng = np.random.default_rng(4)
    tp, cores = 130, 4
    pool, c = new_pool(mesh, ks)
    flag = kv_pool.nan_flag_create(mesh)
    prev = None
    oks, flags = [], []
    for t_real, lane, nan in ((130, 3, ()), (100, 21, [(60, 5)])):
        out, src, ids, fw = run(
            mesh, tp, t_real, cores, ks, rng, nan_cells=nan, flag_build=True, lane=lane, pool=pool, flag=flag
        )
        ref = np.full((POOL_ROWS, c), POISON, dtype=np.uint8) if prev is None else prev.copy()
        for i in range(t_real):
            ref[ids[i]] = kq.quant_row(src[i, :256], src[i, 256:], ks)
        ok, _ = pool_ok(out, ref)
        oks.append(ok)
        flags.append((int(fw[lane, 0]) != 0, bool((np.delete(fw, lane, axis=0) == 0).all() or lane == 21)))
        prev = out
    ok = all(oks) and flags[0][0] is False and flags[1][0] is True
    return summary(
        "R4",
        ok,
        kernel="kv_quant_rows",
        first_ok=int(oks[0]),
        second_ok=int(oks[1]),
        clean_launch_flag_lane3=int(flags[0][0]),
        nan_launch_flag_lane21=int(flags[1][0]),
    )


# ------------------------------------------------------------------------------------------------------------------------------------ R5
def junk_fill(mesh, c, n_cores):
    """A predecessor program that writes the bf16 NaN pattern 0x7FC0 over the whole scratch L1 region the W2 program will use (same circular buffer index, same size, same cores)."""
    grid = mesh.compute_with_storage_grid_size()
    coords = [ttnn.CoreCoord(i // grid.y, i % grid.y) for i in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cc, cc) for cc in coords])
    pages = plan.scratch_pages(c)
    kernel = fp.reader_kernel(JUNK_KERNEL, core_set, [], [(cc, [pages]) for cc in coords])
    cb = fp.cb_descriptor(0, ttnn.uint32, plan.ALIGN, pages, core_set)
    dummy = ttnn.from_torch(
        torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16),
        dtype=BF,
        layout=RM,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    fp.run_program(
        [dummy, ttnn.clone(dummy)], fp.program_descriptor([kernel], cbs=[cb])
    )  # generic_op wants an input and an output tensor


def r5(mesh, ks=True):
    rng = np.random.default_rng(5)
    tp, cores = 7, 7  # one row per core: partial batches everywhere
    c = 576 if ks else 512
    flag = kv_pool.nan_flag_create(mesh)
    junk_fill(mesh, c, cores)
    out, src, ids, fw = run(mesh, tp, tp, cores, ks, rng, flag_build=True, flag=flag)  # CLEAN input after the junk
    ok_pool, _ = pool_ok(out, expect_pool(src, ids, tp, ks, True, c))
    clean_flag_zero = bool((fw == 0).all())
    kv_pool.nan_flag_reset(flag)
    junk_fill(mesh, c, cores)
    out, src, ids, fw = run(mesh, tp, tp, cores, ks, rng, nan_cells=[(2, 9)], flag_build=True, flag=flag)
    ok_pool2, _ = pool_ok(out, expect_pool(src, ids, tp, ks, True, c))
    nan_flag_ok = (
        int(fw[LANE, 0]) != 0 and bool((fw[LANE, 1:] == 0).all()) and bool((np.delete(fw, LANE, axis=0) == 0).all())
    )
    return summary(
        "R5",
        ok_pool and ok_pool2 and clean_flag_zero and nan_flag_ok,
        kernel="kv_quant_rows",
        ksplit=int(ks),
        clean_flag_zero=int(clean_flag_zero),
        nan_flag_page_exact=int(nan_flag_ok),
        pool_ok=int(ok_pool and ok_pool2),
    )


CASES = {
    "R1": [(r1, dict(tp=tp, t_real=t, cores=cs, ks=ks)) for tp, t, cs, ks in [
        (1, 1, 1, False), (8, 5, 1, False), (7, 7, 4, True), (33, 33, 2, True), (130, 130, 64, False),
        (300, 290, 3, False), (700, 690, 1, True), (1000, 1000, 2, False), (4096, 4000, 16, True),
        # audit F-20 (append only: BROKEN picks cases by index): more cores than rows, the production default core count, page-aligned core ends, five ids blocks on one core
        (3, 3, 5, False), (1, 1, 4, True), (40, 40, 64, True), (4096, 4000, None, False), (4096, 4096, None, True),
        (256, 256, 1, False), (512, 512, 2, True), (1200, 1200, 1, False),
    ]],
    "R2": [(r2, dict(ks=False)), (r2, dict(ks=True)), (r2, dict(ks=True, flag_build=True)),
           (r2, dict(ks=False, swap=True)), (r2, dict(ks=True, swap=True)), (r2, dict(ks=True, flag_build=True, swap=True))],
    "R3": [(r3, dict(case=c)) for c in R3_CASES],
    "R4": [(r4, dict(ks=True))],
    "R5": [(r5, dict(ks=True)), (r5, dict(ks=False))],
}  # fmt: skip

# ------------------------------------------------------------------------------------------------------------------------------------
# Deliberately broken kernels: one mutation of kv_quant_rows.cpp each, run through the rung named.
BROKEN = {
    "none": (None, None, "R1"),
    "row_id_always_zero": ("id_mem[(a + j) & (ID_PAGE - 1)]", "id_mem[0]", "R1"),
    "row_id_off_by_one": ("id_mem[(a + j) & (ID_PAGE - 1)]", "id_mem[(a + j + 1) & (ID_PAGE - 1)]", "R1"),
    "short_write": ("noc.async_write(row_dst, pool, C, {},", "noc.async_write(row_dst, pool, C - 64, {},", "R1"),
    "source_row_off_by_one": ("{.page_id = a + j},", "{.page_id = a + j + 1},", "R1"),
    "ids_prefetch_dropped": ("if ((a == lo || (a & (ID_PAGE - 1)) == 0) && ((p + 1) << 8) < hi) {", "if (false) {", "R1"),
    "ids_prefetch_wrong_page": ("issue_ids(p + 1);", "issue_ids(p);", "R1"),
    "flag_gate_dropped": ("if (owner && nan != 0 && lane < N_LANES) {", "if (nan != 0 && lane < N_LANES) {", "R3"),
    "owner_threshold_zero": (">= OWN_MIN_ID;", ">= 0;", "R3"),
    "flag_counts_padded_rows": ("if (a + j < t_real) {", "if (true) {", "R3"),
    "flag_wrong_lane": (".page_id = lane, .offset_bytes = 0});\n    }\n#else", ".page_id = lane + 1, .offset_bytes = 0});\n    }\n#else", "R3"),
    "flag_words_not_zeroed": ("for (uint32_t w = 1; w < FLAG_BYTES / 4; ++w) {", "for (uint32_t w = 1; w < 1; ++w) {", "R5"),
    "quant_over_unlanded_rows": ("for (uint32_t j = 0; j < b - a; ++j) {\n            const CoreLocalMem<const volatile uint32_t> row_src", "for (uint32_t j = 0; j < BATCH; ++j) {\n            const CoreLocalMem<const volatile uint32_t> row_src", "R5"),
    "runtime_lane_ignored": ("const uint32_t lane = get_arg_val<uint32_t>(8);", "const uint32_t lane = 0;", "R4"),
    "t_real_ignored": ("const uint32_t t_real = get_arg_val<uint32_t>(7);", "const uint32_t t_real = 0xFFFFFFFFu;", "R3"),
    "flag_counts_row_t_real": ("if (a + j < t_real) {", "if (a + j <= t_real) {", "R3"),
    "ids_prefetch_after_first_read": (
        [
            "        if ((a == lo || (a & (ID_PAGE - 1)) == 0) && ((p + 1) << 8) < hi) {\n            issue_ids(p + 1);\n        }\n",
            "    issue_src(a, b, 0);\n",
            "issue_src(b, nb, (k + 1) & 1);",
        ],
        [
            "",
            "    issue_src(a, b, 0);\n    if (((p_lo + 1) << 8) < hi) {\n        issue_ids(p_lo + 1);\n    }\n",
            "issue_src(b, nb, (k + 1) & 1);\n            if ((b & (ID_PAGE - 1)) == 0 && (((b >> 8) + 1) << 8) < hi) {\n                issue_ids((b >> 8) + 1);\n            }\n           ",
        ],
        "R1",
    ),  # the R1 rule (ids prefetch right after the first READ of a block, incl. the prologue) in W2: hazardous from 3 ids blocks on a core
    # NoC-ORDER mutants: ttsim has ONE deterministic NoC schedule, so these are expected to SURVIVE here (rung_passed=1); the CPU simulator (tests/test_noc_event_sim_no_device.py) and silicon arms C' / F'b carry them.
    "staging_wbar_dropped": ("            noc.async_write_barrier();  // W(k-1) acked: the staging slot is free", "            ;", "R1"),
    "source_rbar_dropped": ("            noc.async_read_barrier();  // S(k) (and any ids prefetch) landed", "            ;", "R1"),
    "final_wbar_dropped": ("    noc.async_write_barrier();  // ALL row writes and the flag write acked before the kernel returns", "    ;", "R1"),
}  # fmt: skip


def with_broken(name, run_fn):
    old, new, _ = BROKEN[name]
    src = REPO / host.KERNEL
    text = src.read_text()
    for o, n in zip(old if isinstance(old, list) else [old], new if isinstance(new, list) else [new]):
        if o is not None:
            assert (
                text.count(o) == 1
            ), f"mutation anchor of {name} found {text.count(o)} times in {src.name}: the kernel changed, update BROKEN"
            text = text.replace(o, n, 1)
    tmp = src.with_name(f"_sim_broken_{src.name}")
    tmp.write_text(text)
    saved = host.KERNEL
    host.KERNEL = str(tmp.relative_to(REPO))
    print(f"BROKEN variant={name} kernel={src.name} mutation={old!r} -> {new!r}", flush=True)
    try:
        return run_fn()
    finally:
        host.KERNEL = saved
        tmp.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="R1,R2,R3,R4,R5")
    ap.add_argument("--only", type=int, default=None, help="run only case i of each rung")
    ap.add_argument(
        "--broken",
        default=None,
        choices=sorted(BROKEN),
        help="run the rung the mutant targets with one deliberately broken kernel",
    )
    a = ap.parse_args()
    if a.broken:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    ok = True
    try:
        if a.broken:
            rung = BROKEN[a.broken][2]
            cases = CASES[rung] if a.broken != "none" else CASES["R1"][:3]
            pick = {"R1": (2, 5, 6), "R3": (1, 5, 6)}.get(
                rung
            )  # the cases that reach the mutated line: several ids blocks, several cores
            pick = {"flag_counts_row_t_real": (8, 9), "ids_prefetch_after_first_read": (6, 16)}.get(a.broken, pick)
            if pick:
                cases = [CASES[rung][i] for i in pick]
            allok = True
            for fn, kw in cases:
                try:
                    allok &= with_broken(a.broken, lambda fn=fn, kw=kw: fn(mesh, **kw))
                except Exception as e:  # noqa: BLE001
                    allok = False
                    summary(rung, False, broken=a.broken, error=repr(e)[:400])
            summary("BROKEN", True, variant=a.broken, targets=rung, rung_passed=int(bool(allok)))
            return 0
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
