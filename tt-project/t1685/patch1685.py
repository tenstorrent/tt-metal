#!/usr/bin/env python3
"""Task 1685: build the private kernel source root (one root for every arm).

Task 1496's patch script (tt-project/t1496/patch1496.py, imported, read-only) with this folder's header copy,
the data folder /home/smarton/fasth3/data/t1685, a new edit mode "r" (replace the line's text, keep its
indentation; shifts nothing) and a new mark list for compute_streaming.hpp. The marks are on only when the
kernel define SDPA_MIN_BLOCKED_PACK_TILES is 4096 or more; the kernel packs with the value % 4096.
Safe to run again: it rebuilds src and root from scratch.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "t1496"))
import patch1496 as p  # noqa: E402

p.HERE = HERE
p.DATA = "/home/smarton/fasth3/data/t1685"
p.SRC = p.DATA + "/src"
p.ROOT = p.DATA + "/root"
p.OK = p.DATA + "/root.ok"
INC, L, S = p.INC, p.L, p.S

# Marks dropped to make the marked program fit, if any: (line, mode) pairs. T1685_DROP="997b,1472a" also works.
DROP = set()
for tok in os.environ.get("T1685_DROP", "").replace(",", " ").split():
    DROP.add((int(tok[:-1]), tok[-1]))

# (line in B, "b" before / "a" after / "r" replace, text expected on that line, insert or new text)
CS = [
    (26, "a", '#include "api/debug/kernel_profiler.hpp"', INC),
    (
        42,
        "r",
        "constexpr uint32_t MIN_BLOCKED_PACK_TILES = SDPA_MIN_BLOCKED_PACK_TILES;",
        "constexpr uint32_t MIN_BLOCKED_PACK_TILES = SDPA_MIN_BLOCKED_PACK_TILES % 4096;",
    ),
    (311, "a", "reduce_block_max_row_init_runtime(out_cb, reduce_cols, in0_cb, scale_cb, respect_trigger);", S(10)),
    (315, "a", "}", S(6)),
    (997, "b", "exp_packthread_tile_init<true, scale_fp32, InputClamping::None>();", S(0)),
    (997, "a", "exp_packthread_tile_init<true, scale_fp32, InputClamping::None>();", S(7)),
    (1010, "b", "CircularBuffer(cb_kt_in).wait_front(DHt * KT_stride);", S(0)),
    (1010, "a", "CircularBuffer(cb_kt_in).wait_front(DHt * KT_stride);", L(1)),
    (1014, "a", "CircularBuffer(cb_q_in).wait_front(q_wait_tiles);", L(0)),
    (1025, "a", "configure_row_pack_width(cb_qkt_im, actual_sbw);", S(7)),
    (1076, "b", "if (q_subblock > 0) {", S(4)),
    (1088, "a", "/*skip_pack_configure=*/true);", S(5)),
    (1091, "a", "sdpa_mm_reinit(cb_q_in, cb_kt_in, true, actual_sbw, qkt_subblock_h, in0_block_w);", S(7)),
    (1115, "a", "}", S(4)),
    (1183, "a", "}", S(0)),
    (1216, "a", "}", S(2)),
    (1274, "b", "CircularBuffer(out_cb).reserve_back(qktv_output_num_tiles);", S(0)),
    (1274, "a", "CircularBuffer(out_cb).reserve_back(qktv_output_num_tiles);", L(11)),
    (1304, "b", "if (kt_sub == 0) {", S(5)),
    (1306, "a", "CircularBuffer(cb_v_in).wait_front(Sk_chunk_t * v_cb_physical_width_t);", L(3)),
    (1321, "a", "configure_row_pack_width(out_cb, qktv_subblock_w);", S(7)),
    (1349, "a", "}", S(8)),
    (1438, "b", "pushed++;", S(11)),
    (1465, "a", "PACK((llk_pack_reconfig_l1_acc(0)));", S(9)),
    (1472, "a", "exp_packthread_tile_init<EXP_APPROX_MODE>();", S(7)),
    (1490, "a", "CircularBuffer(cb_exp_max_diff).push_back(qktv_h);", S(9)),
    (1508, "a", "configure_row_pack_width(out_cb, qktv_subblock_w);", S(7)),
    (1532, "a", "}", S(8)),
    (1639, "a", "CircularBuffer(cb_qkt_im).pop_front(Sq_chunk_t * KT_stride);", S(0)),
    (2448, "b", "CircularBuffer(cb_signal).reserve_back(1);", S(0)),
    (2449, "a", "sdpa_cb_push_back_out_of_line(cb_signal, 1);", S(11)),
    (2791, "b", "if constexpr (!has_sliding_window) {", S(0)),
    (2834, "b", "}", S(11)),
]
p.EDITS["sdpa_kernels/compute/compute_streaming.hpp"] = [e for e in CS if (e[0], e[1]) not in DROP]

_insert = p.patch


def patch(path, edits):
    """Inserts as task 1496 does (it also checks every expected text, the "r" lines' too), then the "r" lines."""
    for n, where, want, ins in edits:
        assert where in ("a", "b", "r"), (path, n, where)
    with open(path) as f:
        before = f.read().split("\n")
    bad = []
    for n, where, want, ins in edits:
        got = before[n - 1].strip() if n <= len(before) else "<past end of file>"
        if not p.matches(got, want):
            bad.append("%s:%d expected %r, found %r" % (path, n, want, got))
    if bad:
        sys.exit("patch1685: text mismatch, nothing usable written\n  " + "\n  ".join(bad))
    # Replace first: it shifts no line, so the inserts' line numbers stay valid.
    rep = [e for e in edits if e[1] == "r"]
    if rep:
        for n, where, want, new in rep:
            src = before[n - 1]
            before[n - 1] = src[: len(src) - len(src.lstrip())] + new
        with open(path, "w") as f:
            f.write("\n".join(before))
    return _insert(path, [e for e in edits if e[1] != "r"]) + len(rep)


p.patch = patch

if __name__ == "__main__":
    if DROP:
        print("patch1685: dropped marks %s" % sorted(DROP))
    p.main()
