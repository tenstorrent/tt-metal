# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the W2 kernel TEXT (``ttnn/fused/qsa_q4/kernels/kv_quant_rows.cpp``) is compiled with the host g++ against recording stubs (``tests/host_stubs``) and the NoC ops / barriers / L1 accesses it
emits are compared with ``kv_quant_rows_plan.core_trace`` (the op list the NoC event simulator proves hazard-free).  This is what ties the plan to the C++ (audit F-19: the Python transliteration of
``test_kv_quant_rows_kernel_no_device.py`` never reads the kernel).  Harness and method: the auditor a54feb28's (``AUDIT_P2_M3.md``, "M3 W2 kernel audit"), 15,092 cases / 0 differences on the audited text.

Checked per case: the op sequence (including the owner latch and the flag write, which the kernel makes only for an owner core with a counted NaN), every NoC read / write size and L1 address inside its
region and 64 B aligned, the 16 stores of the flag page, the CB reserve count == ``scratch_pages``, an empty core emitting nothing.  The stub quantizer counts one NaN for the row whose source page is
``nan_row`` (so a NaN at row ``t_real`` or below ``lo`` is a different case from a NaN at ``t_real - 1``).  Reads land at issue: ORDER is what is compared, not completion timing.
Then 11 mutants of the kernel text (a dropped / late barrier, the R1 prefetch rule, a prefetch bound, the owner latch before its barrier, the flag buffer aliased on staging, NaN counted at ``t_real``, ...)
must each make the comparison FAIL.  Run from the repo root with the mock-cluster env of every host test (``--confcutdir=tests``).
"""

import itertools
import shutil
import subprocess
from pathlib import Path

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows_plan as wp

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent / "ttnn" / "fused" / "qsa_q4" / "kernels" / "kv_quant_rows.cpp"
STUBS = HERE / "host_stubs"
SHIMS = [
    "api/dataflow/dataflow_api.h",
    "api/dataflow/noc.h",
    "api/dataflow/circular_buffer.h",
    "api/core_local_mem.h",
    "api/tensor/noc_traits.h",
    "kv_quant.h",
]
NONE = 0xFFFFFFFF
LOS = [0, 1, 5, 7, 8, 9, 127, 128, 200, 247, 248, 255, 256, 257, 300, 511, 512, 700, 1000, 4000]
SPANS = [1, 2, 7, 8, 9, 15, 16, 17, 31, 100, 247, 248, 249, 255, 256, 257, 258, 263, 264, 265, 511, 513, 700, 1100]
CBS = [0x1000, 0x1010, 0x1020, 0x1030]


def build(tmp: Path, kernel: Path, ks: int, flag: int, tag: str) -> Path:
    gxx = shutil.which("g++")
    assert gxx, "g++ is required by the host trace tests"
    inc = tmp / "inc"
    for s in SHIMS:
        (inc / s).parent.mkdir(parents=True, exist_ok=True)
        (inc / s).write_text('#include "kv_quant_rows_stub.h"\n')
    out = tmp / tag
    src = (
        tmp / f"{tag}.cpp"
    )  # a copy: ``#include "kv_quant.h"`` must find the stub, not the real header next to the kernel
    src.write_text(kernel.read_text())
    cmd = [
        gxx,
        "-std=c++20",
        "-O1",
        "-w",
        f"-I{inc}",
        f"-I{STUBS}",
        f"-DKQ_KS={ks}",
        f"-DKQ_NAN_FLAG={flag}",
        f'-DKERNEL_PATH="{src}"',
        str(STUBS / "kv_quant_rows_host_main.cpp"),
        "-o",
        str(out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    return out


def case_list(flag: int, los=LOS, spans=SPANS):
    """(lo, hi, t_real, lane, cb, own, nan_row, n_id_pages) over core ranges (mid-page starts, page-aligned hi, several ids blocks), t_real below / at / above the range, a NaN row at lo, t_real - 1, t_real, none."""
    out, n = [], 0
    for lo, span in itertools.product(los, spans):
        hi = lo + span
        for t_real in sorted({hi, (lo + hi) // 2, lo, 1}) if flag else [hi]:
            for own, nr in [(1, lo), (1, t_real - 1), (1, t_real), (1, NONE), (0, lo)] if flag else [(1, NONE)]:
                out.append((lo, hi, t_real, 9 if n % 7 else 31, CBS[n % 4], own, nr & 0xFFFFFFFF, (hi - 1) // 256 + 1))
                n += 1
    out += [(5, 5, 5, 3, 0x1000, 1, 5, 1), (9, 3, 3, 3, 0x1000, 1, 3, 1)]  # empty / inverted core ranges
    return out


def parse(text: str):
    cases, cur = [], None
    for ln in text.splitlines():
        if ln.startswith("CASE "):
            f = list(map(int, ln.split()[1:]))
            cur = dict(lo=f[0], hi=f[1], t_real=f[2], lane=f[3], cb=f[4], own=f[5], nan_row=f[6], ev=[])
        elif ln == "END":
            cases.append(cur)
            cur = None
        else:
            cur["ev"].append(ln)
    return cases


def to_ops(c, ks):
    """Event lines -> the plan's op tuples; ``errs`` = region / size / alignment violations."""
    C = 576 if ks else 512
    base = (c["cb"] + 63) & ~63
    stag = base + 16384
    ids0 = stag + 8 * C
    flagb = ids0 + 2048
    ops, errs, row_page, q, reserved, nstore = [], [], {}, [], None, 0

    def flush_quant():
        nonlocal q
        if q:
            slot = (q[0][0] - base) // 8192
            ops.append(("quant", slot, row_page.get((slot, 0)), len(q)))
            for j, (s, d) in enumerate(q):
                if s != base + slot * 8192 + j * 1024:
                    errs.append(f"quant src {s} not slot {slot} row {j}")
                if d != stag + j * C:
                    errs.append(f"quant dst {d} not staging row {j}")
            q = []

    for ln in c["ev"]:
        w = ln.split()
        if w[0] != "Q":
            flush_quant()
        kv = dict(x.split("=") for x in w[1:] if "=" in x)
        if w[0] == "CBRESERVE":
            reserved = int(w[1])
        elif w[0] == "RD":
            kind, page, dst, size = (int(kv[k]) for k in ("kind", "page", "dst", "size"))
            if size != 1024 or dst % 64:
                errs.append(f"read size {size} dst {dst}")
            if kind == 1:
                if not ids0 <= dst < ids0 + 2048:
                    errs.append(f"ids read dst {dst} outside the ids region")
                ops.append(("ids_read", (dst - ids0) // 1024, page))
            else:
                if not 0 <= dst - base < 16384:
                    errs.append(f"source read dst {dst} outside the ring")
                slot, j = (dst - base) // 8192, ((dst - base) % 8192) // 1024
                row_page[(slot, j)] = page
                ops.append(("read_src", slot, j, page))
        elif w[0] == "RBAR":
            ops.append(("rbar",))
        elif w[0] == "WBAR":
            ops.append(("wbar",))
        elif w[0] == "Q":
            q.append((int(kv["src"]), int(kv["dst"])))
        elif w[0] == "L1R":
            a = int(w[1])
            if not ids0 <= a < ids0 + 2048:
                errs.append(f"L1 read {a} outside the ids region")
            ops.append(("L1R", (a - ids0) // 1024, ((a - ids0) % 1024) // 4))
        elif w[0] == "L1W":
            if not flagb <= int(w[1]) < flagb + 64:
                errs.append(f"L1 store {w[1]} outside the flag region")
            nstore += 1
        elif w[0] == "WR":
            kind, page, src, size = (int(kv[k]) for k in ("kind", "page", "src", "size"))
            if kind == 2:
                if size != C or (src - stag) % C or not 0 <= src - stag < 8 * C:
                    errs.append(f"row write src {src} size {size}")
                prev = ops.pop()  # the id dereference of this write
                if prev[0] != "L1R":
                    errs.append("a row write without its id dereference")
                    continue
                ops.append(("write_pool", (src - stag) // C, prev[1], prev[2]))
            else:
                if kind != 3 or src != flagb or size != 64:
                    errs.append(f"flag write kind {kind} src {src} size {size}")
                ops.append(("flag_write_if_nan", page))
        elif w[0] not in ("INV", "CASE"):
            errs.append("unknown event " + ln)
    flush_quant()
    return [("own_latch", o[1], o[2]) if o[0] == "L1R" else o for o in ops], errs, reserved, nstore


def expected(c, flag):
    lo, hi = c["lo"], c["hi"]
    tr = wp.core_trace(lo, hi, (hi - 1) // 256 + 1, flag=bool(flag), lane=c["lane"])
    if flag and lo < hi:
        wrote = c["own"] and lo <= c["nan_row"] < min(hi, c["t_real"]) and c["lane"] < wp.N_LANES
        if not wrote:
            tr = [o for o in tr if o[0] != "flag_write_if_nan"]
    return tr


def differences(binary: Path, ks: int, flag: int, cases_in) -> tuple[int, list]:
    inp = "".join(" ".join(map(str, x)) + "\n" for x in cases_in)
    out = subprocess.run([str(binary)], input=inp, capture_output=True, text=True, timeout=600).stdout
    cases, bad = parse(out), []
    assert len(cases) == len(cases_in), "the host driver stopped early"
    for c in cases:
        if c["lo"] >= c["hi"]:
            if c["ev"]:
                bad.append((c, "an empty core emitted events"))
            continue
        got, errs, reserved, nstore = to_ops(c, ks)
        want = expected(c, flag)
        if got != want:
            n = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
            bad.append((c, f"op {n}: got {got[n] if n < len(got) else None} want {want[n] if n < len(want) else None}"))
        elif errs:
            bad.append((c, errs[0]))
        elif reserved != wp.scratch_pages(576 if ks else 512):
            bad.append((c, f"CB reserve {reserved}"))
        elif flag and any(o[0] == "flag_write_if_nan" for o in got) and nstore != 16:
            bad.append((c, f"flag page stores {nstore} != 16"))
    return len(cases), bad


@pytest.fixture(scope="module")
def tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("kvq_host")


@pytest.mark.parametrize("ks,flag", list(itertools.product((0, 1), (0, 1))))
def test_the_kernel_text_emits_the_plan_trace(tmp, ks, flag):
    n, bad = differences(build(tmp, KERNEL, ks, flag, f"k{ks}{flag}"), ks, flag, case_list(flag))
    assert n >= 480 and not bad, f"{len(bad)} of {n} cases differ, first: {bad[:1]}"


# (old, new) text edits of the kernel (each ``old`` must occur exactly once).  Every mutant must make the comparison fail.
MUTANTS = {
    "wbar_skipped_at_k1": [
        (
            "        if (k >= 1) {\n            noc.async_write_barrier();",
            "        if (k >= 2) {\n            noc.async_write_barrier();",
        )
    ],
    "stage_wbar_dropped": [("#ifndef KQ_FAULT_NO_STAGE_WBAR", "#ifdef KQ_FAULT_NO_STAGE_WBAR")],
    "source_rbar_dropped": [
        ("            noc.async_read_barrier();  // S(k) (and any ids prefetch) landed", "            ;")
    ],
    "final_wbar_dropped": [
        (
            "    noc.async_write_barrier();  // ALL row writes and the flag write acked before the kernel returns",
            "    ;",
        )
    ],
    "prefetch_bound_le": [("((p + 1) << 8) < hi", "((p + 1) << 8) <= hi")],
    "prefetch_after_first_read": [  # the R1 rule (right after the first READ of a block, prologue included) instead of after the first write
        (
            "        if ((a == lo || (a & (ID_PAGE - 1)) == 0) && ((p + 1) << 8) < hi) {\n            issue_ids(p + 1);\n        }\n",
            "",
        ),
        (
            "    issue_src(a, b, 0);\n",
            "    issue_src(a, b, 0);\n    if (((p_lo + 1) << 8) < hi) {\n        issue_ids(p_lo + 1);\n    }\n",
        ),
        (
            "issue_src(b, nb, (k + 1) & 1);",
            "issue_src(b, nb, (k + 1) & 1);\n            if ((b & (ID_PAGE - 1)) == 0 && (((b >> 8) + 1) << 8) < hi) {\n                issue_ids((b >> 8) + 1);\n            }\n           ",
        ),
    ],
    "owner_latch_before_the_barrier": [
        (
            "    noc.async_read_barrier();\n    invalidate_l1_cache();\n#if KQ_NAN_FLAG\n",
            "#if KQ_NAN_FLAG\n    const bool owner0 = CoreLocalMem<const volatile uint32_t>(ids_l1)[lo & (ID_PAGE - 1)] >= OWN_MIN_ID;\n#endif\n    noc.async_read_barrier();\n    invalidate_l1_cache();\n#if KQ_NAN_FLAG\n",
        ),
        (
            "    const bool owner = CoreLocalMem<const volatile uint32_t>(ids_l1)[lo & (ID_PAGE - 1)] >= OWN_MIN_ID;",
            "    const bool owner = owner0;",
        ),
    ],
    "flag_aliased_on_staging": [
        (
            "const CoreLocalMem<volatile uint32_t> flag(base + FLAG_OFF);",
            "const CoreLocalMem<volatile uint32_t> flag(stag_l1);",
        )
    ],
    "nan_counted_at_t_real": [("if (a + j < t_real) {", "if (a + j <= t_real) {")],
    "ids_buffer_always_zero": [("{.offset_bytes = ((page - p_lo) & 1) * ID_PAGE_BYTES}", "{.offset_bytes = 0}")],
    "empty_core_runs": [("    if (lo >= hi) {", "    if (lo > hi) {")],
}
SMALL = case_list(1, [0, 5, 128, 300, 700], [1, 8, 9, 100, 128, 256, 257, 513, 1100])


def test_every_anchor_of_the_mutants_occurs_once():
    text = KERNEL.read_text()
    for name, edits in MUTANTS.items():
        for old, _ in edits:
            assert text.count(old) == 1, f"{name}: anchor found {text.count(old)} times"


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_the_host_trace_catches_every_kernel_mutant(tmp, name):
    text = KERNEL.read_text()
    for old, new in MUTANTS[name]:
        text = text.replace(old, new, 1)
    mutated = tmp / f"{name}.cpp"
    mutated.write_text(text)
    n, bad = differences(build(tmp, mutated, 1, 1, f"m_{name}"), 1, 1, SMALL)
    assert bad, f"mutant {name} survived {n} cases"
