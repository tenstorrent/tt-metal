# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P2 F1 M2 rungs: the decode row writer ``kv_row_writer_q.cpp`` (W1, THE quantizer ``kv_quant.h`` in a device kernel) on the ttsim simulator (``bin/sim.sh run p2-w1 -- python sim_kvq_rungs.py``: the kernels EXECUTE; on the sim a hang is a
timeout, UB errors are findings).  Single chip.  One ``SUMMARY`` line per case (sim=1 when TT_METAL_SIMULATOR is set).  b5-model ``p2/P2_F1_CPU_SPEC.md`` s5 L3 (a) / (b) / (e), ``P2_F1_CPU_SPEC_v3.md`` s3.

  Q1 w1_rows   the e4m3 stage (``qsa_q4.kv_row_stage(fmt="e4m3")`` + ``main_tail_live``) vs the SAME program on a bf16 pool (the control, unchanged kernels) on the same inputs: every live lane's e4m3 pool row (plain 512 B / K-split
               576 B) is byte-equal to ``kv_quant_ref.quant_codes`` of the control's bf16 row (V and K); the K-split ones columns are 0x38 and the pad 0x00; every other row of the pool is byte-for-byte what it was (no
               write outside the lanes' rows); the sparse query rows equal the control's (the q-row writers are shared); no NaN flag is raised on finite data
  Q2 w1_all    the same with the lanes' V columns carrying EVERY bf16 pattern (16 lanes x 256 per run, 16 runs = 65,536 patterns): NaN, inf, +-0, subnormal, tie and overflow classes reach the real kernel; the pool bytes equal the
               table; the flag word of each lane equals its NaN count (the byte 0x7F count of the row, V only: K stays finite)
  Q4 w1_flagc  the flag CONTRACT (audit F1): the last flagged layer assigns word 0 (no sum), a clean layer changes nothing, the reset is global (all 32 lanes)
  Q3 w1_flag   the N1 guard: a NaN in the V (or K) of ONE lane raises exactly that lane's flag page (word 0 = the number of 0x7F bytes of its row, words 1..15 zero) and no other lane's; the flag is sticky (a clean step after it does not clear it)

Builds (P2 M2 audit F2 / F3): the SHIPPING build is KQ_NAN_FLAG=0 (``flag=None``, production wires no flag), so Q1 and Q2 run on it as the main case; the flag build (``flag_build=True``) is the diagnostic one and is run once per rung where its
flag words are checked (Q3 always).  Lane coverage: plain 32 lanes (both face pairs) in Q1, the flag pages of lanes 17 and 31 in Q3, the Q pad columns (``qc + 256:``) of the 576 layout in Q1.

The mutants (``--broken NAME``) are one-line damages of ``kv_row_writer_q.cpp`` written next to it, used through ``qsa_q4.KV_ROW_WRITER_Q`` and removed afterwards; the committed kernel is never touched.  Each must make the rung named in ``BROKEN`` fail.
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
):  # on the sim a hung kernel is a native spin: the default SIGTERM action must stay (SIM.md)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout as kl  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_pool  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402

U32, BF, RM, TILE = ttnn.uint32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
Y_WIDTH = 5248  # proj output: index_q 512 | index_k 128 | qg 4096 | k 256 | v 256
O_QG, O_K, O_V = 640 // 32, (640 + 4096) // 32, (640 + 4096 + 256) // 32
V_COL = O_V * 32
SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))


def summary(rung, ok, **kw):
    print(
        "SUMMARY "
        + " ".join([f"sim={SIM}", f"rung={rung}", f"ok={int(bool(ok))}"] + [f"{k}={v}" for k, v in kw.items()]),
        flush=True,
    )
    return bool(ok)


def up(mesh, t, dt, lay):
    return ttnn.from_torch(t, dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def bf16_bits(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


def from_bits(bits: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(bits.astype(np.uint16).view(np.int16)).view(torch.bfloat16)


class Rig:
    """Everything of one chip that the two stages share: the projection ``y``, the norm gains, the rotation tables, the pool rows."""

    def __init__(self, mesh, lanes, k, seed=3, stride=512):
        g = torch.Generator().manual_seed(seed)
        self.mesh, self.lanes, self.k = mesh, lanes, k
        self.row_of_lane = (np.arange(32) * stride + 37).astype(
            np.int64
        )  # pool row of lane l (stride 512 as sim_ksplit_rungs R3; a small stride keeps a many-run rung cheap)
        self.pool_rows = 32 * stride + 64
        self.ks = ksp.KSplit(k, lanes) if k else None
        self.y_host = torch.randn(1, 1, 32, Y_WIDTH, generator=g).bfloat16()
        self.gq = up(mesh, (torch.rand(1, 1, 1, 256, generator=g) + 0.5).bfloat16(), BF, TILE)
        self.gk = up(mesh, (torch.rand(1, 1, 1, 256, generator=g) + 0.5).bfloat16(), BF, TILE)
        ang = torch.rand(32, 32, generator=g) * 6.2
        self.cos = up(mesh, torch.cat([ang.cos()] * 2, -1).reshape(1, 1, 32, 64).bfloat16(), BF, TILE)
        self.sin = up(mesh, torch.cat([ang.sin()] * 2, -1).reshape(1, 1, 32, 64).bfloat16(), BF, TILE)
        rows = torch.from_numpy(self.row_of_lane).to(torch.int64).to(torch.uint32)
        self.rows = up(mesh, rows.reshape(1, 1, 1, 32), U32, RM)

    def set_v(self, v_bits: np.ndarray):
        """Lane l's V (256 bf16 patterns) := ``v_bits[l]`` in the projection."""
        y = self.y_host.clone()
        y[0, 0, : self.lanes, V_COL : V_COL + 256] = from_bits(v_bits.reshape(self.lanes, 256))
        return y

    def stage(self, y_host, fmt, flag=None, dev_y=None):
        """One step of the decode writer + main_tail_live on a FRESH pool: returns (pool bytes / bf16 rows, sq, initial pool bytes)."""
        mesh, ks, lanes = self.mesh, self.ks, self.lanes
        y = dev_y if dev_y is not None else up(mesh, y_host, BF, TILE)
        ksplit = ks is not None
        if fmt == "bf16":
            width = ksp.KV_WIDTH if ksplit else 512
            init = torch.zeros(1, 1, self.pool_rows, width).bfloat16()
            if ksplit:
                init[..., ksp.HD : ksp.K_COL] = 1.0
            pool = up(mesh, init, BF, RM)
            q_cols = width
        else:
            lay = kl.KvLayout("e4m3", ksplit)
            pool = kv_pool.create(mesh, lay, self.pool_rows)
            q_cols = lay.q_cols
            init = kv_pool.read_bytes(mesh, pool).reshape(self.pool_rows, lay.row_cols).copy()
        sq = up(mesh, torch.zeros(1, 32, ks.rows if ksplit else 32, q_cols).bfloat16(), BF, RM)
        stage = qsa_q4.kv_row_stage(
            y, self.rows, pool, lanes=range(lanes), v_first=O_V, ks=ksplit, fmt=fmt, nan_flag=flag
        )
        qsa_q4.main_tail_live(
            y,
            y,
            y,
            self.gq,
            self.gk,
            self.cos,
            self.sin,
            sq,
            live=(0, lanes),
            kv_stage=stage,
            qg_first=O_QG,
            k_first=O_K,
            v_first=O_V,
            ks=ks,
            q_cols=q_cols,
        )
        if fmt == "bf16":
            out = ttnn.to_torch(pool).reshape(self.pool_rows, -1)
            out = bf16_bits(out)
        else:
            out = kv_pool.read_bytes(mesh, pool).reshape(self.pool_rows, -1)
        return out, ttnn.to_torch(sq).float(), init

    def expected_rows(self, control_bits: np.ndarray) -> np.ndarray:
        """The e4m3 rows the contract gives for the control's bf16 rows ``control_bits`` [lanes, 512 | 544] (V and K quantized, ones 0x38, pad 0)."""
        ksplit = self.ks is not None
        out = []
        for r in control_bits:
            v, kk = (r[:256], r[288:544]) if ksplit else (r[:256], r[256:512])
            out.append(kq.quant_row(v, kk, ksplit))
        return np.stack(out)


def check_pool(rig, e4m3_pool, init, want_rows):
    """Lane rows == the contract rows, every other row == the initial pool."""
    lanes = rig.row_of_lane[: rig.lanes]
    got = e4m3_pool[lanes]
    rows_ok = bool((got == want_rows).all())
    rest = np.ones(rig.pool_rows, bool)
    rest[lanes] = False
    rest_ok = bool((e4m3_pool[rest] == init[rest]).all())
    return rows_ok, rest_ok, int((got != want_rows).sum()), int((e4m3_pool[rest] != init[rest]).sum())


# ------------------------------------------------------------------------------------------------------------------------------------ Q1
def q1(mesh, lanes, k, flag_build=False):
    rig = Rig(mesh, lanes, k)
    ctl_pool, ctl_sq, _ = rig.stage(rig.y_host, "bf16")
    flag = kv_pool.nan_flag_create(mesh) if flag_build else None  # None = the shipping build (KQ_NAN_FLAG=0)
    pool, sq, init = rig.stage(rig.y_host, "e4m3", flag=flag)
    ctl_rows = ctl_pool[rig.row_of_lane[:lanes]]
    rows_ok, rest_ok, bad_rows, bad_rest = check_pool(rig, pool, init, rig.expected_rows(ctl_rows))
    lay = kl.KvLayout("e4m3", bool(k))
    ones_ok = pad_ok = True
    if k:
        lane_rows = pool[rig.row_of_lane[:lanes]]
        ones_ok = bool((lane_rows[:, lay.ones_byte_col : lay.k_col] == kl.ONES_BYTE).all())
        pad_ok = bool((lane_rows[:, lay.k_col + lay.head_dim :] == 0).all())
    # the sparse query: the q part (columns k_col ..) is the control's, the rest zero in both
    qc = lay.k_col
    sq_ok = (
        bool(torch.equal(sq[..., qc : qc + 256], ctl_sq[..., qc : qc + 256]))
        and bool((sq[..., :qc] == 0).all())
        and bool((sq[..., qc + 256 :] == 0).all())  # the Q pad columns of the 576 layout (empty for the plain 512)
    )
    flag_ok = True if flag is None else bool((kv_pool.nan_flag_read(mesh, flag) == 0).all())
    return summary(
        "Q1",
        rows_ok and rest_ok and ones_ok and pad_ok and sq_ok and flag_ok,
        kernel="kv_row_writer_q",
        build="flag" if flag_build else "noflag",
        lanes=lanes,
        k=k,
        row_bytes=lay.row_bytes,
        rows_equal_contract=int(rows_ok),
        mismatching_bytes=bad_rows,
        other_rows_untouched=int(rest_ok),
        changed_outside=bad_rest,
        ones_0x38=int(ones_ok),
        pad_0=int(pad_ok),
        query_equals_control=int(sq_ok),
        no_flag_on_finite_data=int(flag_ok),
    )


# ------------------------------------------------------------------------------------------------------------------------------------ Q2
def q2(mesh, lanes, k, runs, flag_build=False):
    rig = Rig(mesh, lanes, k, seed=5, stride=8)
    per_run = lanes * 256
    table = kq.quant_codes(np.arange(65536, dtype=np.uint16))
    bad = flag_bad = nan_total = 0
    flag = kv_pool.nan_flag_create(mesh) if flag_build else None  # None = the shipping build (KQ_NAN_FLAG=0)
    for run in runs:
        pats = ((run * per_run + np.arange(per_run)) & 0xFFFF).astype(np.uint16)
        y = rig.set_v(pats)
        if flag is not None:
            kv_pool.nan_flag_reset(flag)
        pool, _, init = rig.stage(y, "e4m3", flag=flag)
        got_v = pool[rig.row_of_lane[:lanes], :256]
        want_v = table[pats].reshape(lanes, 256)
        bad += int((got_v != want_v).sum())
        # K comes from the key cores (finite): the flag counts the V NaNs of each lane
        want_flag = (want_v == 0x7F).sum(axis=1)
        if (
            flag is not None
        ):  # non-zero iff the lane's row held a NaN (the value is the count of ONE layer here: a single stage)
            got_flag = kv_pool.nan_flag_read(mesh, flag)[0, :lanes]
            flag_bad += int((got_flag != want_flag).sum())
        nan_total += int(want_flag.sum())
    n = len(runs) * per_run
    return summary(
        "Q2",
        bad == 0 and flag_bad == 0,
        kernel="kv_row_writer_q",
        build="flag" if flag_build else "noflag",
        lanes=lanes,
        k=k,
        patterns=n,
        runs=f"{runs[0]}..{runs[-1]}",
        mismatching_bytes=bad,
        flag_mismatches=flag_bad,
        nan_patterns=nan_total,
    )


# ------------------------------------------------------------------------------------------------------------------------------------ Q3
def q3(mesh, lanes, k, nan_lane, where):
    rig = Rig(mesh, lanes, k, seed=7)
    y = rig.y_host.clone()
    lo = V_COL if where == "v" else O_K * 32
    y[0, 0, nan_lane, lo + 5] = float("nan")
    y[0, 0, nan_lane, lo + 200] = float("nan")
    flag = kv_pool.nan_flag_create(mesh)
    pool, _, init = rig.stage(y, "e4m3", flag=flag)
    first = kv_pool.nan_flag_read(mesh, flag)[0, :lanes].copy()
    page_words = ttnn.to_torch(flag).to(torch.int64).reshape(32, 16).numpy() & 0xFFFFFFFF
    row = pool[rig.row_of_lane[nan_lane]]
    n7f = int((row == 0x7F).sum())
    only_lane = all(int(first[i]) == 0 for i in range(lanes) if i != nan_lane)
    # V: exactly the two injected NaNs reach the writer (K stays finite): count == 0x7F bytes == 2.  K: the NaN goes through the key cores' norm / rope, which do NOT propagate it (sim: the row comes out finite with
    # saturated bytes, ``row_saturated`` below; the guard sees only what the writer is handed): the flag must mirror the row, whatever it became
    count_ok = (int(first[nan_lane]) == n7f == 2) if where == "v" else (int(first[nan_lane]) == n7f)
    n_sat = int(np.isin(row, (0x7E, 0xFE)).sum())
    words_ok = bool((page_words[nan_lane, 1:] == 0).all())
    # sticky: a clean step with the flag tensor NOT reset keeps the lane flagged
    rig2 = Rig(mesh, lanes, k, seed=7)
    pool2, _, _ = rig2.stage(rig2.y_host, "e4m3", flag=flag)
    after = kv_pool.nan_flag_read(mesh, flag)[0, :lanes]
    sticky = bool((after == first).all())
    return summary(
        "Q3",
        only_lane and count_ok and words_ok and sticky,
        kernel="kv_row_writer_q",
        lanes=lanes,
        k=k,
        nan_lane=nan_lane,
        where=where,
        count=int(first[nan_lane]),
        row_0x7F=n7f,
        row_saturated=n_sat,
        only_that_lane=int(only_lane),
        count_equals_row=int(count_ok),
        words_1_15_zero=int(words_ok),
        sticky=int(sticky),
    )


# ------------------------------------------------------------------------------------------------------------------------------------ Q4
def q4(mesh, lanes=32, k=0):
    """The flag contract (audit F1, ``kv_pool`` CONTRACT): across layers a lane's word 0 is ASSIGNED by the last flagged layer (not summed), a clean layer changes nothing, ``nan_flag_reset`` zeroes all 32 lanes."""
    flag = kv_pool.nan_flag_create(mesh)

    def step(nan_at):  # nan_at: {lane: number of NaNs in its V}; a fresh pool + rig per "layer", the SAME flag tensor
        rig = Rig(mesh, lanes, k, seed=9)
        y = rig.y_host.clone()
        for lane, n in nan_at.items():
            for i in range(n):
                y[0, 0, lane, V_COL + 5 + 7 * i] = float("nan")
        rig.stage(y, "e4m3", flag=flag)
        return kv_pool.nan_flag_read(mesh, flag)[0, :lanes].copy()

    a = step({17: 2, 31: 1})
    b = step({17: 1})
    c = step({})
    ok_a = int(a[17]) == 2 and int(a[31]) == 1 and int(a.sum()) == 3
    ok_b = int(b[17]) == 1 and int(b[31]) == 1  # assigned (1), not summed (3); lane 31 kept
    ok_c = bool((c == b).all())
    kv_pool.nan_flag_reset(flag)
    z = kv_pool.nan_flag_read(mesh, flag)[0, :lanes]
    ok_z = bool((z == 0).all())  # global reset: lane 31's unread flag is gone too
    return summary(
        "Q4",
        ok_a and ok_b and ok_c and ok_z,
        kernel="kv_row_writer_q",
        lanes=lanes,
        k=k,
        first_layer_17_31=f"{int(a[17])},{int(a[31])}",
        second_layer_17_31=f"{int(b[17])},{int(b[31])}",
        clean_layer_unchanged=int(ok_c),
        reset_zeroes_all_lanes=int(ok_z),
    )


CASES = {
    # the shipping build first (flag_build False), then the flag build once; plain 32 lanes = both face pairs of the real packer layout
    "Q1": [(q1, dict(lanes=l, k=k)) for l, k in [(4, 0), (4, 8), (2, 16), (8, 8), (16, 2), (32, 0)]]
    + [(q1, dict(lanes=l, k=k, flag_build=True)) for l, k in [(4, 8), (32, 0)]],
    "Q2": [(q2, dict(lanes=16, k=k, runs=list(range(16)))) for k in (0, 2)]
    + [(q2, dict(lanes=16, k=0, runs=list(range(16)), flag_build=True))],
    "Q3": [
        (q3, dict(lanes=lanes, k=k, nan_lane=n, where=w))
        for lanes, k, n, w in [(4, 0, 2, "v"), (4, 8, 3, "v"), (4, 8, 1, "k"), (32, 0, 17, "v"), (32, 0, 31, "v")]
    ],
    "Q4": [(q4, dict(lanes=32, k=0))],
}

# ------------------------------------------------------------------------------------------------------------------------------------
# Deliberately broken kernels: one mutation of kv_row_writer_q.cpp, run through the rung named, to show which class of kernel bug the sim DETECTS.
#   page_of_lane0       the row goes to page index[0] instead of index[lane]                      (expect Q1: every lane but 0 misses its row / lane 0 overwritten)
#   short_write         the row write is 64 bytes short                                            (expect Q1: tail bytes missing)
#   index_off_by_one    index[lane + 1]                                                            (expect Q1)
#   value_tile_off      the value tiles are read one tile late                                     (expect Q1 / Q2: V bytes wrong)
#   flag_wrong_page     the flag goes to page lane + 1                                             (expect Q3)
#   flag_always         the flag page is written even when the row held no NaN (count 0)          (expect Q3 sticky: a clean step clears the flag)
#   flag_count_dropped  the flag page carries 1 instead of the count                               (expect Q3 for two NaNs)
#   skip_normalized_wait / skip_rotated_wait   the writer does not wait for the key cores' handoff semaphore (K tiles 8..15 may not be there yet)   (the sim runs ONE deterministic NoC schedule: it does not show the race, both mutants
#                       SURVIVE here.  They are KILLED at CPU level: ``test_kv_row_writer_q_no_device.py::test_the_cb_and_semaphore_protocol_is_the_one_of_the_ks_writer`` raises on the mutated text (audit B3 / N1).  The race itself is silicon's: window gate G3)
#   none                control: the same copy, unmutated                                          (the rung passes: proves the path override works)
BROKEN = {
    "none": (None, None, "Q1"),
    "page_of_lane0": (".page_id = index[lane], .offset_bytes = 0}", ".page_id = index[0], .offset_bytes = 0}", "Q1"),
    "short_write": ("noc.async_write(row, cache, row_bytes,", "noc.async_write(row, cache, row_bytes - 64,", "Q1"),
    "index_off_by_one": (".page_id = index[lane], .offset_bytes = 0}", ".page_id = index[lane + 1], .offset_bytes = 0}", "Q1"),
    "value_tile_off": (".page_id = value_first_tile + c}", ".page_id = value_first_tile + c + 1}", "Q1"),
    "flag_wrong_page": ("{.page_id = lane, .offset_bytes = 0});\n    }", "{.page_id = lane + 1, .offset_bytes = 0});\n    }", "Q3"),
    "flag_always": ("    if (nan != 0) {", "    if (true) {", "Q3"),
    "flag_count_dropped": ("        flag[0] = nan;", "        flag[0] = 1;", "Q3"),
    "skip_normalized_wait": ("    key_normalized_handoff.wait_min(1);\n    invalidate_l1_cache();\n\n    uint32_t nan", "    invalidate_l1_cache();\n\n    uint32_t nan", "Q1"),
    "skip_rotated_wait": ("    key_rotated_handoff.wait_min(1);\n    key_normalized_handoff.wait_min(1);", "    key_normalized_handoff.wait_min(1);", "Q1"),
}  # fmt: skip


def with_broken(name, run):
    old, new, _ = BROKEN[name]
    src = REPO / qsa_q4.KV_ROW_WRITER_Q
    text = src.read_text()
    if old is not None:
        assert (
            text.count(old) == 1
        ), f"mutation anchor of {name} found {text.count(old)} times in {src.name}: the kernel changed, update BROKEN"
        text = text.replace(old, new, 1)
    tmp = src.with_name(f"_sim_broken_{src.name}")
    tmp.write_text(text)
    saved = qsa_q4.KV_ROW_WRITER_Q
    qsa_q4.KV_ROW_WRITER_Q = str(tmp.relative_to(REPO))
    print(f"BROKEN variant={name} kernel={src.name} mutation={old!r} -> {new!r}", flush=True)
    try:
        return run()
    finally:
        qsa_q4.KV_ROW_WRITER_Q = saved
        tmp.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="Q1,Q2,Q3,Q4")
    ap.add_argument("--only", type=int, default=None, help="run only case i of each rung")
    ap.add_argument(
        "--runs", default=None, help="Q2: pattern runs 'a:b' (default every run 0..15 = all 65,536 patterns)"
    )
    ap.add_argument(
        "--broken",
        default=None,
        choices=sorted(BROKEN),
        help="run the rung the mutant targets with one deliberately broken kernel",
    )
    a = ap.parse_args()
    if a.broken:  # a hung kernel leaves the host thread in a native wait: the Python SIGTERM handler would never run
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    ok = True
    try:
        if a.broken:
            rung = BROKEN[a.broken][2]
            fn, kw = CASES[rung][0]  # Q1: 4 lanes plain; Q3: a NaN in the V of lane 2 (plain)
            try:
                ok = with_broken(a.broken, lambda: fn(mesh, **kw))
            except Exception as e:  # noqa: BLE001
                ok = False
                summary(rung, False, broken=a.broken, error=repr(e)[:400])
            summary("BROKEN", True, variant=a.broken, rung=rung, rung_passed=int(bool(ok)))
            return 0
        for rung in a.rungs.split(","):
            for i, (fn, kw) in enumerate(CASES[rung]):
                if a.only is not None and i != a.only:
                    continue
                if rung == "Q2" and a.runs:
                    lo, hi = (int(x) for x in a.runs.split(":"))
                    kw = {**kw, "runs": list(range(lo, hi))}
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
