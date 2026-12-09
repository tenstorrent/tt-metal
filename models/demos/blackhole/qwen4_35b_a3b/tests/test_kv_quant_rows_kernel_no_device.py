# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the W2 kernel ``kv_quant_rows.cpp`` and its host wrapper against the plan model (P2 M3, design v3 s2b / s3 / s4).  No device.

* the constants of the kernel source (ids page, batch, ring / ids buffers, flag page, owner threshold, 64 B grid) EQUAL the plan model's and the simulator's, and the kernel's L1 carve-up is the plan's
  ``scratch_bytes`` / ``scratch_pages`` (the host allocates exactly the pages the kernel reserves);
* the kernel's loop arithmetic (``slot_end``, the ids buffer of a page, the prefetch condition, the owner latch index) written as the closed form the C++ uses emits, op for op, the plan's ``core_trace`` for every
  (lo, hi) of a grid that covers mid-page starts, page-aligned starts, one-slot cores, 1-5 ids blocks, partial last slots (the plan itself is hazard-free under ``noc_event_sim``);
* the kernel source carries every protocol line the plan has (the ordering of rbar / S(k+1) / wbar / quant / W / prefetch / flag / final wbar, the ACK barrier, ids read at issue, the whole 64 B flag page with
  words 1..15 zeroed, the owner gate, the empty-core early return, the canary defines);
* the host wrapper refuses tensors that break the layout contract (shape, dtype, layout, ids shape, pool width) before any program is built.
"""

import re
from pathlib import Path
from types import SimpleNamespace

from models.demos.blackhole.qwen4_35b_a3b.tests import noc_event_sim as sim
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows_plan as wp

KERNEL = (
    Path(__file__).resolve().parent.parent / "ttnn" / "fused" / "qsa_q4" / "kernels" / "kv_quant_rows.cpp"
).read_text()
LANE = 9


def const(name):
    m = re.search(rf"constexpr uint32_t {name} = (\d+);", KERNEL)
    assert m, f"{name} not found in kv_quant_rows.cpp"
    return int(m.group(1))


def test_the_kernel_constants_are_the_plan_constants():
    assert const("ID_PAGE") == wp.ID_PAGE == sim.ID_PAGE == 256
    assert const("BATCH") == wp.BATCH == 8
    assert const("SRC_BYTES") == wp.SRC_BYTES == 1024
    assert const("SRC_SLOTS") == wp.SRC_SLOTS == 2
    assert const("ID_BUFFERS") == wp.ID_BUFFERS == 2
    assert const("FLAG_BYTES") == wp.FLAG_PAGE_BYTES == 64
    assert const("N_LANES") == wp.N_LANES == 32
    assert const("OWN_MIN_ID") == sim.OWN_MIN_ID == 128
    assert const("ALIGN") == wp.ALIGN == 64
    assert "constexpr uint32_t ID_PAGE_BYTES = ID_PAGE * 4;" in KERNEL
    assert "KQ_SCRATCH_PAGES = SCRATCH_BYTES / ALIGN + 1" in KERNEL
    # the carve-up: source ring | staging | ids buffers | flag page: the plan's scratch bytes, per row width
    assert "STAG_OFF = SRC_OFF + SRC_SLOTS * BATCH * SRC_BYTES;" in KERNEL
    assert "IDS_OFF = STAG_OFF + BATCH * C;" in KERNEL
    assert "FLAG_OFF = IDS_OFF + ID_BUFFERS * ID_PAGE_BYTES;" in KERNEL
    assert "SCRATCH_BYTES = FLAG_OFF + FLAG_BYTES;" in KERNEL
    for c in (512, 576):
        assert wp.scratch_bytes(c) == 2 * 8 * 1024 + 8 * c + 2 * 1024 + 64 and wp.scratch_bytes(c) % 64 == 0
        assert wp.scratch_pages(c) == wp.scratch_bytes(c) // 64 + 1
        assert wp.l1_bytes(c) == wp.scratch_bytes(c) + wp.L1_SLACK  # the budget still covers it with the slack


def kernel_ops(lo, hi, flag, lane=LANE):
    """The kernel's control flow as the closed form the C++ uses (``slot_end``, ``p_lo``, buffer ``(page - p_lo) & 1``, the prefetch after the first write of a block), emitted as plan ops."""
    ops = []
    if lo >= hi:
        return ops
    p_lo = lo >> 8

    def slot_end(a):
        return min(a + 8, min(hi, ((a >> 8) + 1) << 8))

    ops.append(("ids_read", 0, p_lo))
    a, b = lo, slot_end(lo)
    ops += [("read_src", 0, j, a + j) for j in range(b - a)]
    ops.append(("rbar",))
    if flag:
        ops.append(("own_latch", 0, lo & 255))
    k = 0
    while True:
        p = a >> 8
        if k >= 1:
            ops.append(("rbar",))
        more = b < hi
        nb = slot_end(b) if more else b
        if more:
            ops += [("read_src", (k + 1) & 1, j, b + j) for j in range(nb - b)]
        if k >= 1:
            ops.append(("wbar",))
        ops.append(("quant", k & 1, a, b - a))
        ops += [("write_pool", j, (p - p_lo) & 1, (a + j) & 255) for j in range(b - a)]
        if (a == lo or (a & 255) == 0) and ((p + 1) << 8) < hi:
            ops.append(("ids_read", (p + 1 - p_lo) & 1, p + 1))
        if not more:
            break
        a, b = b, nb
        k += 1
    if flag:
        ops.append(("flag_write_if_nan", lane))
    ops.append(("wbar",))
    return ops


def test_the_kernel_loop_arithmetic_emits_the_plan_trace():
    los = [0, 1, 5, 7, 8, 9, 127, 128, 200, 247, 248, 255, 256, 257, 300, 511, 512, 700, 1000, 4000]
    spans = [1, 2, 7, 8, 9, 15, 16, 17, 31, 100, 247, 248, 249, 255, 256, 257, 258, 263, 264, 265, 511, 513, 700, 1100]
    n = 0
    for lo in los:
        for span in spans:
            hi = lo + span
            for flag in (False, True):
                want = wp.core_trace(lo, hi, (hi - 1) // 256 + 1, flag=flag, lane=LANE)
                got = kernel_ops(lo, hi, flag)
                assert (
                    got == want
                ), f"lo {lo} hi {hi} flag {flag}: first difference at op {next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))}"
                n += 1
    assert n == len(los) * len(spans) * 2
    assert (
        kernel_ops(5, 5, True) == [] == wp.core_trace(5, 5, 1, flag=True)
    )  # empty core: early return, no flag, no barrier


def test_the_kernel_source_has_every_protocol_line_of_the_plan():
    k = KERNEL
    # the empty core returns before any op
    assert re.search(r"if \(lo >= hi\) \{\s*return;", k)
    # the order inside the loop: rbar (k >= 1) | S(k+1) | wbar (k >= 1, ACK barrier) | quant | W | prefetch
    body = k[k.index("for (uint32_t k = 0;; ++k)") :]
    order = [
        "if (k >= 1) {\n            noc.async_read_barrier();",
        "issue_src(b, nb, (k + 1) & 1);",
        "noc.async_write_barrier();  // W(k-1) acked",
        "kv_quant::write_row_rm<KS>(row_src, row_dst, n_row);",
        "noc.async_write(row_dst, pool, C, {}, {.page_id = id_mem[(a + j) & (ID_PAGE - 1)], .offset_bytes = 0});",
        "issue_ids(p + 1);",
    ]
    pos = [body.index(x) for x in order]
    assert pos == sorted(pos), f"protocol order broken: {pos}"
    # the final wbar comes after the flag write and is the last statement
    tail = k[k.index("#if KQ_NAN_FLAG\n    if (owner && nan != 0") :]
    assert tail.index("noc.async_write(flag, flag_t, FLAG_BYTES") < tail.index("noc.async_write_barrier();  // ALL")
    assert tail.rstrip().endswith(
        "noc.async_write_barrier();  // ALL row writes and the flag write acked before the kernel returns\n}"
    )
    # the barriers are the ACK barrier (never a flush), the ids are read at issue, the whole flag page is written
    assert "writes_flushed" not in k and "async_write_barrier" in k
    assert "flag[w] = 0;  // ALL 16 words are written every time" in k
    assert "const bool owner = CoreLocalMem<const volatile uint32_t>(ids_l1)[lo & (ID_PAGE - 1)] >= OWN_MIN_ID;" in k
    assert "static_assert(C > 0 && C % ALIGN == 0" in k
    assert "#ifndef KQ_FAULT_NO_STAGE_WBAR" in k and "#ifdef KQ_FAULT_FLIP" in k
    # the L1 base is aligned UP to 64 B
    assert "(CircularBuffer(cb_scratch).get_write_ptr() + (ALIGN - 1)) & ~(ALIGN - 1)" in k


def tensor(shape, dtype, layout):
    return SimpleNamespace(shape=tuple(shape), dtype=dtype, layout=layout)


def test_the_host_wrapper_refuses_a_broken_layout_before_building_anything(expect_error):
    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows as host

    RM = ttnn.ROW_MAJOR_LAYOUT
    ok_src = tensor((1, 1, 300, 512), ttnn.bfloat16, RM)
    ok_ids = tensor((1, 1, 2, 256), ttnn.uint32, RM)
    ok_pool = tensor((1, 1, 5000, 576), ttnn.DataType.FP8_E4M3, RM)
    assert host.check_tensors(ok_src, ok_ids, ok_pool) == (300, 576)
    assert host.check_tensors(ok_src, ok_ids, tensor((1, 1, 5000, 512), ttnn.DataType.FP8_E4M3, RM)) == (300, 512)
    ok_flag = tensor((1, 1, 32, 16), ttnn.uint32, RM)
    assert host.check_tensors(ok_src, ok_ids, ok_pool, ok_flag) == (300, 576)
    bad = [
        (tensor((1, 1, 300, 256), ttnn.bfloat16, RM), ok_ids, ok_pool, None),  # source width
        (tensor((1, 1, 300, 512), ttnn.float32, RM), ok_ids, ok_pool, None),  # source dtype
        (tensor((1, 1, 300, 512), ttnn.bfloat16, ttnn.TILE_LAYOUT), ok_ids, ok_pool, None),  # source layout
        (ok_src, tensor((300,), ttnn.uint32, RM), ok_pool, None),  # row-major [tp]: ONE page of 4 tp bytes
        (ok_src, tensor((1, 1, 1, 300), ttnn.uint32, RM), ok_pool, None),
        (ok_src, tensor((1, 1, 2, 256), ttnn.int32, RM), ok_pool, None),  # ids dtype
        (ok_src, tensor((1, 1, 3, 256), ttnn.uint32, RM), ok_pool, None),  # one page too many
        (ok_src, ok_ids, tensor((1, 1, 5000, 544), ttnn.DataType.FP8_E4M3, RM), None),  # the old 544 K-split row
        (ok_src, ok_ids, tensor((1, 1, 5000, 576), ttnn.bfloat16, RM), None),  # a bf16 pool
        (ok_src, ok_ids, tensor((5000, 576), ttnn.DataType.FP8_E4M3, RM), None),
        (ok_src, ok_ids, ok_pool, tensor((1, 1, 31, 16), ttnn.uint32, RM)),  # flag with 31 lanes
    ]
    for args in bad:
        with expect_error(ValueError, "."):
            host.check_tensors(*args)
