#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Writes conv2d_col_compute.cpp: the instruction streams of regime COL (see that file's head comment).

    python3 gen_conv2d_col_compute.py            # writes the kernel beside this script
    python3 gen_conv2d_col_compute.py --check    # prints the schedule's counts, writes nothing

A group is one (tap column b, channel tile c): the three taps a = 0, 1, 2 of that column on that channel tile. Its
window tiles are T_0 .. T_7, 32 consecutive band sticks each, T_j starting 32 j + b sticks into the image; its weight
tiles W_0, W_1, W_2 (tap a's K tile, the NEO's own channel tile). The products of a group, on accumulators 0 .. 6
(the image's seven padded tile-rows):

    (T_j, W_0)  -> accumulator j                                   j = 0 .. 6      16 MVMULs
    (T_j, W_2)  -> accumulator j - 1                               j = 1 .. 7      16 MVMULs
    (T_j, W_1)  -> rows 16..31 of T_j into rows 0..15 of j         j = 0 .. 6       8 MVMULs
                   rows  0..15 of T_j into rows 16..31 of j - 1    j = 1 .. 7       8 MVMULs

ORDER is the order the products are made in. Each source register has two banks; the math releases the bank it reads
when the next product's operand on that side differs (the release is in the product's last MVMULDI), which also moves it
to the other bank. So on each side the operands are a sequence of VISITS, visit i reading the i-th fill of that side:
a LOAD (an UNPACR) when the tile is not the one visit i - 2 read, else a KEEP (UNPACR_NOP that only sets the bank valid
again: the tile is still in it). A fill can go once visit i - 2 has been released, and the unpack thread issues the
fills of both sides in the order of those releases.
"""

from __future__ import annotations

import argparse
from pathlib import Path

# (j, a): window tile T_j with tap a's weight tile, in the order of a group's products
ORDER = [
    (2, 2),
    (2, 0),
    (3, 0),
    (3, 2),
    (3, 1),
    (2, 1),
    (0, 1),
    (0, 0),
    (1, 0),
    (1, 1),
    (1, 2),
    (7, 2),
    (5, 2),
    (5, 1),
    (5, 0),
    (4, 0),
    (6, 0),
    (6, 1),
    (6, 2),
    (4, 2),
    (7, 1),
    (4, 1),
]
LEAD = 1  # products a load goes ahead of a keep needed at the same product, in the unpack thread's order
ROWS = 7  # accumulators: the padded tile-rows of an image


def check_order(order):
    want = {(j, a) for j in range(ROWS + 1) for a in range(3) if not (j == 0 and a == 2) and not (j == ROWS and a == 0)}
    assert set(order) == want and len(order) == len(want), "every product of a group once"


def mvmuls(j, a):
    """A product's MVMULDIs as (srcb, srca, dst), each in units of four rows."""
    parts = []  # (accumulator, the output's row half or None for both, the window's row half)
    if a == 0:
        parts = [(j, h, h) for h in (0, 1)]
    elif a == 2:
        parts = [(j - 1, h, h) for h in (0, 1)]
    else:
        if j <= ROWS - 1:
            parts.append((j, 0, 1))
        if j >= 1:
            parts.append((j - 1, 1, 0))
    out = []
    for kh in (0, 1):  # the K half last-but-outermost: the same eight DEST rows come back eight MVMULs later
        for acc, h_out, h_src in parts:
            for g in (0, 1):
                for r in (0, 1):
                    out.append((4 * (2 * h_src + kh) + 2 * r, 4 * (2 * kh + g), 16 * acc + 4 * (2 * h_out + g) + 2 * r))
    return out


def schedule(order):
    """The releases of each product and the fills of each side, for a group in steady state."""
    n = len(order)
    clr = []
    for i, (j, a) in enumerate(order):
        nj, na = order[(i + 1) % n]
        last = i + 1 == n  # the next group's tiles are all new
        clr.append((1 if (last or na != a) else 0) | (2 if (last or nj != j) else 0))
    fills = {"A": [], "B": []}  # per side: (tile, first product, last product)
    for side, key in (("A", 1), ("B", 0)):
        for i, p in enumerate(order):
            if i == 0 or order[i - 1][key] != p[key]:
                fills[side].append([p[key], i, i])
            else:
                fills[side][-1][2] = i
    events = []  # (enabled after product, needed at product, side, tile, kind)
    for side in "AB":
        v = fills[side]
        for i, (tile, first, _) in enumerate(v):
            if i >= 2:
                kind = "keep" if v[i - 2][0] == tile else "load"
                events.append((v[i - 2][2], first, side, tile, kind, "this"))
            else:  # the group's first two fills replace the previous group's last two visits
                prev = v[len(v) - 2 + i]
                events.append((prev[2] - n, first, side, tile, "load", "this"))
    return clr, fills, events


def thread_ops(order, groups, lead=None):
    """The unpack thread's fills over `groups` consecutive groups, in its order: by the product that needs the fill, a
    load `lead` products ahead of a keep (the thread stops at a keep until its bank is released, so a load behind a
    keep starts streaming only then; one reached while its bank is still read streams at once and is in place soon
    after the release). Each: side, kind, group, tile (j or a), need (the product, counted over the groups), rel (the
    product whose end releases its bank, -1: none)."""
    lead = LEAD if lead is None else lead
    prods = [(g, j, a) for g in range(groups) for j, a in order]
    ops = []
    for side, key in (("A", lambda p: (p[0], p[2])), ("B", lambda p: (p[0], p[1]))):
        visits = []  # [tile, first product, last product]
        for i, p in enumerate(prods):
            if visits and visits[-1][0] == key(p):
                visits[-1][2] = i
            else:
                visits.append([key(p), i, i])
        for i, (tile, first, last) in enumerate(visits):
            ops.append(
                {
                    "side": side,
                    "kind": "keep" if i >= 2 and visits[i - 2][0] == tile else "load",
                    "group": tile[0],
                    "tile": tile[1],
                    "need": first,
                    "rel": visits[i - 2][2] if i >= 2 else -1,
                }
            )
    ops.sort(key=lambda o: (o["need"] - (lead if o["kind"] == "load" else 0), o["rel"], o["side"]))
    return ops


def group_ops(order):
    """A middle group's run of the thread (its fills from behind the last fill of the group before, with the next
    group's among them: (op, is the next group's)), and the fills of a group that ride in the run before it."""
    ops = thread_ops(order, 3)
    last = {g: max(i for i, o in enumerate(ops) if o["group"] == g) for g in range(3)}
    first = [o for o in ops[: last[0] + 1] if o["group"] == 1]
    run = [(o, o["group"] == 2) for o in ops[last[0] + 1 : last[1] + 1]]
    assert all(o["group"] in (1, 2) for o, _ in run)
    return first, run


HEAD = r"""// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// GENERATED by gen_conv2d_col_compute.py: edit that script, not this file (kept as the script writes it: no
// clang-format).
// clang-format off
//
// conv2d, split PADGRID, regime COL: a 3x3 stride-1 product on the padded grid with a NEO a channel tile column.
//
// The band and the padded grid are conv2d_padgrid_compute.cpp's (read its head comment first). What differs:
//
//   - A NEO's tiles are ONE channel tile (its own: column `neo` of the cluster's N_b = C) on all the image's seven
//     padded tile-rows, seven accumulators in DEST, where STAIR gives it a run of a path over two channel tiles.
//   - K runs (b, c)-major, the tap rows a = 0, 1, 2 innermost: a GROUP is (b, c). With the padded row pitch 16, tap
//     (a, b)'s window tile of padded tile-row P is the band's sticks [32 P + 16 a + b, + 32): tap a = 2 of tile-row P
//     is tap a = 0 of tile-row P + 1, and tap a = 1 is the second half of the one and the first half of the other.
//     So a group unpacks EIGHT window tiles T_0 .. T_7 (T_j = sticks [32 j + b, + 32) of the image, channel tile c)
//     for its 21 products, and each T_j meets the three taps' weight tiles at different rows:
//         (T_j, W_0) -> accumulator j;   (T_j, W_2) -> accumulator j - 1;
//         (T_j, W_1) -> T_j's rows 16..31 into rows 0..15 of accumulator j, its rows 0..15 into rows 16..31 of j - 1.
//   - The products are a straight run of MVMULDI, which carries its SrcB, SrcA and DEST rows in the instruction (in
//     units of four rows, DEST over the whole register file): no row counters, no address modifiers, no MOP, no SETRWC.
//     A product's last MVMULDI releases the source bank(s) the next product replaces.
//   - Both banks of SrcA and of SrcB hold a tile. A release moves the math to the other bank; when the tile it comes
//     back to is still there, the unpack thread sets that bank valid again with UNPACR_NOP (set valid only, waiting on
//     the unpacker's own bank) instead of unpacking it a second time. A group: 8 window loads, 6 weight loads, 22
//     products of 16 (four of them 8) MVMULs: 336 MVMULs, one a cycle.
//   - The weight slice's ring is in the order of use: K tile-row 3 g + a of the ring is tap row a of group g
//     (conv2d_col_weight_reader.cpp; the prepared weight in DRAM is what it was). The unpack thread waits for a
//     group's landing flag before the group's first weight load.
//
// The schedule (which product follows which, hence every release, load and keep) is the generator's ORDER; the unpack
// thread issues the fills of both sides in the order their banks are released.
//
// Around the K loop (conv2d_col_weight_reader.cpp, conv2d_col_band_reader.cpp):
//   - A WARM-UP group first: the first group's fills and products run once on whatever the rings hold, and DEST is
//     cleared behind it, so the unpack and the math thread's small instruction caches hold the loop when the band
//     and the first weights are in.
//   - The band and the weights are waited for on plain L1 words the RISCs read (the band reader's flag, the wave's
//     landing flag a group), not on the rings' tile counters. The first group's first two weight tiles are loaded
//     before the band is waited for (they are in the ring long before it), its first two window tiles as soon as it
//     is in.
//   - The bias is added in front of the LAST group (DEST += the bias's row, broadcast), from a stick behind the band.
//   - The pack (CONV2D_COL_COMPACT) stores the seven accumulators with PACR_STRIDE in the OUTPUT tensor's layout,
//     this NEO's seventh of the ring, in the output's order, and pushes an entry every two sixteen-row blocks; it
//     starts inside the last group, on a semaphore the math posts once the first padded rows' accumulators are whole.
//     conv2d_padgrid_writer.cpp sends whole tiles behind it.
//
// RAW TENSIX INSTRUCTIONS, NOT the LLK: there is no LLK call for a product at given operand rows (MVMULDI outside the
// direct-indexing matmul's own MOP), for a release inside a product, or for making a source bank valid again without
// unpacking it. The cleaner place for all three is tt_llk_quasar (llk_math_matmul.h, llk_unpack_common.h).

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"  // the unpacker's tilize LLK (_llk_unpack_tilize_set_src_offset_)

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;
constexpr uint32_t COL_ROWS = @ROWS@;       // accumulators: the padded tile-rows of an image
constexpr uint32_t COL_WINDOWS = @WINDOWS@;    // window tiles a group
constexpr uint32_t COL_TAP_ROWS = 3;   // tap rows: the weight tiles a group
// The last group's early hand-over to the pack (the generator's early_stage): a Tensix semaphore the LLK does not use.
// The pack thread seeds it at the kernel's start and waits on it; the math posts it once, in the last group.
constexpr uint32_t COL_EARLY_SEM = @EARLY_SEM@;

// The ReLU by the packer on the way out of DEST (conv2d_padgrid_compute.cpp's).
ALWI void out_relu(bool on) {
    PACK((_llk_stall_cfg_on_<p_stall::PACK>()));
    pack_relu_config(on ? ReluConfig::zero() : ReluConfig::none());
}

#ifdef TRISC_UNPACK
// conv2d_padgrid_compute.cpp's fused_tilize_unpack_init: the band (row-major, entry_tiles tiles a stick) -> SrcB by
// UNPACR_TILIZE, the weight (tiles) -> SrcA.
template <uint32_t entry_tiles>
ALWI void fused_tilize_unpack_init(uint32_t rows_cb, uint32_t w_cb) {
    const uint32_t rows_id = get_operand_id(rows_cb);
    const uint32_t w_id = get_operand_id(w_cb);
    const ckernel::TensorShape rows_shape = get_operand_tensor_shape(rows_id);
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(rows_id);
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(w_id);
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);
    ckernel::unpack::unpack_tilize_cfg_u unpk_cfg = {};
    unpk_cfg.f.src_z_stride = rows_shape.num_faces_c_dim;
    unpk_cfg.f.dst_z_stride = 1;
    unpk_cfg.f.stride_val_source = 0;
    unpk_cfg.f.stride_offset_0 = entry_tiles * rows_shape.num_faces_c_dim;  // one stick of the band
    cfg[THCON_UNPACKER1_REG1_UNPACK_TILIZE_SRC_Z_STRIDE_ADDR32] = unpk_cfg.val[0];
    cfg[THCON_UNPACKER1_REG2_UNPACK_STRIDE_OFFSET_0_ADDR32] = unpk_cfg.val[2];
}

namespace col {
// A window tile into SrcB's next bank: 32 sticks of the band from L1 row l1_idx (rows one tile wide).
ALWI void load_window(const ckernel::TensorShape& shape, uint32_t l1_idx, uint8_t bfd_b) {
    _llk_unpack_tilize_set_src_offset_<p_unpacr::UNP_B>(shape, l1_idx);
    TT_UNPACR_TILIZE(0, 1 /*Cntr_Reset*/, 0, 0, p_unpacr::UNP_B, bfd_b, 1 /*SetDatValid*/);
}
// A weight tile into SrcA's next bank.
ALWI void load_weight(uint32_t tile, uint8_t bfd_a) {
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, tile);
    TT_UNPACR0_TILE_INC(0, 0, bfd_a, 1 /*SetDatValid*/);
}
// The tile in the unpacker's next bank is the one wanted: once the math has released that bank, make it valid again.
// Nop_type "set valid only" leaves the bank's data and format; Stall_Cntrl makes it wait on the unpacker's own bank.
ALWI void keep_weight() {
    TTI_UNPACR_NOP(p_unpacr::UNP_A, 0, p_unpacr::UNP_STALL_UNP_WR, 0, 0, p_unpacr::UNP_SET_DVALID);
}
ALWI void keep_window() {
    TTI_UNPACR_NOP(p_unpacr::UNP_B, 0, p_unpacr::UNP_STALL_UNP_WR, 0, 0, p_unpacr::UNP_SET_DVALID);
}

// A flag word of the cluster: semaphore `id`'s word in L1, read by this RISC as plain memory (the uncached alias: a
// data-movement hart or the NoC writes it).
ALWI uintptr_t flag_word(uint32_t id) {
    return reinterpret_cast<uintptr_t>(dfb_l1_uncached_u32_ptr(
        reinterpret_cast<uintptr_t>(sem_l1_base[static_cast<int>(ProgrammableCoreType::TENSIX)]) + id * L1_ALIGNMENT));
}

// Until `tiles` of the weight slice are in the ring: `sync` is the landing flag of the last group of them (the groups
// before it are known to be in): the group's multicast leaves it behind the data (conv2d_col_weight_reader.cpp), and
// the RISC reads it, so no hart posts tiles while the slice streams.
ALWI void wait_weight([[maybe_unused]] uint32_t tiles, uintptr_t sync) {
    while (*reinterpret_cast<volatile uint32_t*>(sync) == 0) {
    }
}

// T(j): window tile T_j's first L1 row of this group; W(a): tap row a's weight tile of this group; NT, NW: the next
// group's.
#define T(j) (win + (j) * win_pitch)
#define W(a) (wt + (a) * wt_pitch)
#define NT(j) (nwin + (j) * win_pitch)
#define NW(a) (nwt + (a) * wt_pitch)
// The unpack thread's fills are in the order of the products that need them, a load LEAD products ahead of a keep (the
// generator's thread_ops), ACROSS groups: a group's first fills go out among the last of the group before.
// The first group's fills that, in a later group, ride in the run of the group before.
// (not inlined, as unpack_pre and unpack_pre_a: the warm-up group and the first group run the same code)
__attribute__((noinline)) void unpack_first(const ckernel::TensorShape& shape, uint32_t win, uint32_t wt,
                                            uint32_t win_pitch, uint32_t wt_pitch, uint8_t bfd_b, uint8_t bfd_a) {
@UNPACK_FIRST@
}
// The first group's leading window loads (one a SrcB bank): the band is in the ring before the first weights, so
// these go out before the weights are waited for (`pre` in the first group's run: it has them already).
__attribute__((noinline)) void unpack_pre(const ckernel::TensorShape& shape, uint32_t win, uint32_t win_pitch,
                                          uint8_t bfd_b) {
@UNPACK_PRE@
}
// The first group's leading weight loads (the SrcA bank the first fills left free): the group's weights are in the ring
// long before the band, so these go out before the band is waited for (`pre` in the first group's run).
__attribute__((noinline)) void unpack_pre_a(uint32_t wt, uint32_t wt_pitch, uint8_t bfd_a) {
@UNPACK_PRE_A@
}
// A group's run: its other fills and, among them, the next group's first ones (`next`: there is a next group; its
// three K tile-rows are waited for, `next_tiles` of the slice on `nsync`, before its first weight load).
ALWI void unpack_group(const ckernel::TensorShape& shape, uint32_t win, uint32_t wt, uint32_t nwin, uint32_t nwt,
                       uint32_t win_pitch, uint32_t wt_pitch, bool next, bool pre, uint32_t group_tiles,
                       uint32_t next_tiles, uintptr_t sync, uintptr_t nsync, uint8_t bfd_b, uint8_t bfd_a) {
    // (this group's K tile-rows, `group_tiles` of the slice: already waited for where its first weight load rode in
    // the run before, and in front of the first group's head)
    if (!pre) {
        wait_weight(group_tiles, sync);
    }
@UNPACK_GROUP@
}
#undef T
#undef W
#undef NT
#undef NW
}  // namespace col
#endif

#if defined(TRISC_PACK) && defined(CONV2D_COL_COMPACT)
namespace col {
// The seven accumulators stored as OUTPUT tiles. An accumulator is a padded tile-row: two padded rows of sixteen
// sticks, of which fourteen are real output rows; the output tensor's tiles hold thirty-two real rows each. Stored
// as they are (one PACR a tile), the writer cuts every tile into the runs that are contiguous on both sides, dozens
// of small packets a NEO through the cluster's one NoC interface after the last pack. Stored here in the output's
// own layout, a NEO's output is about ten packets.
// PACR_STRIDE with a one-row tile descriptor (llk_pack_untilize.h's strided form) moves four DEST rows to any
// 16-datum row of L1; the generator's pack_compact lays the rows out (its comment). The NEO's region is the
// cluster's ring cb_out_tiles cut in C equal parts, NEO t's the t-th (the writer's thread t reads it there): the
// ring's entries are posted for the protocol alone.
// RAW pack (bypassed: pack_tile, one whole tile from DEST to one entry). The cleaner place: llk_pack.h, a "pack rows
// [a, b) of face f to L1 row r" call.
// The strided packs' buffer descriptor: the packer's one (BFD_ID_PACK0), re-programmed for them at the kernel's start;
// this kernel packs nothing else into the ring.
constexpr uint32_t COL_PACK_BFD = ckernel::trisc::BFD_ID_PACK0;
@PACK_COMPACT@

// The strided packs' set-up, at the kernel's start (the pack thread has nothing else to do until the last product):
// `region_16B`: this NEO's region of the ring (16-byte units).
ALWI void pack_compact_init(uint32_t region_16B) {
    using namespace ckernel::trisc;
    // The ring's descriptor, with the tile one 16-datum row and the base this NEO's region.
    const uint32_t output_id = get_output_id(dfb::cb_out_tiles);
    program_bfd<BFD_ID_PACK0, L1AccessMode::Strided>(
        get_output_tensor_shape(output_id), region_16B, static_cast<uint32_t>(pack_dst_format[output_id]));
    ckernel::pack::pack_untilize_stride_cfg_u stride = {};
    stride.f.stride_offset_0 = 1;  // a group's four rows go to four consecutive rows of L1
    cfg[THCON_PACKER0_REG1_PACK_STRIDE_OFFSET_0_ADDR32] = stride.val[1];
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_RMW, 0);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_COL_MASK_RMW, 0);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_RMW, 0);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_RMW, 1);  // a masked row is skipped, not written as the mask's value
    TTI_SEMINIT(1, 0, 0, semaphore::t6_sem(COL_EARLY_SEM));
}
// `phase`: the image's first real output row, modulo 16; `tc`: the ring's tile counter of this NEO.
ALWI void pack_compact(uint32_t phase, uint32_t tc) {
    TTI_SEMWAIT(p_stall::STALL_TDMA, p_stall::STALL_ON_ZERO, 0, semaphore::t6_sem(COL_EARLY_SEM));
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    switch (phase) {
        case 0: pack_compact_0(tc); break;
        case 4: pack_compact_4(tc); break;
        case 8: pack_compact_8(tc); break;
        default: pack_compact_12(tc); break;
    }
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_RMW, 0);
}
}  // namespace col
#endif

#ifdef TRISC_MATH
namespace col {
// One MVMULDI: SrcB rows 4 sb .. + 8 (16 values each) times the 16 x 16 face of SrcA at rows 4 sa, into the eight
// DEST rows from 4 dst; clr releases SrcA (1), SrcB (2) or both (3) behind it.
#define MM(clr, sb, sa, dst) TTI_MVMULDI(clr, 0, sb, sa, ADDR_MOD_6, dst);
// A group's @N_MVMUL@ MVMULDIs (@N_PRODUCTS@ products).
ALWI void math_group([[maybe_unused]] bool early) {
@MATH_GROUP@
}
#undef MM
}  // namespace col
#endif

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    constexpr uint32_t C_in_t = get_arg(args::in_c_tiles);
    constexpr uint32_t kernel_w = get_arg(args::kernel_w);
    constexpr uint32_t taps = get_arg(args::taps);
    static_assert(taps == COL_TAP_ROWS * kernel_w, "regime COL: three tap rows");
    static_assert(K_t == taps * C_in_t, "K tile-rows: the taps' channel tiles");
    static_assert(kernel_w * C_in_t >= 2, "the bias goes between the last two groups");
    constexpr uint32_t wp = get_arg(args::row_pitch);        // sticks a padded row
    static_assert(wp == 16, "regime COL: a tap row is half a tile of sticks");
    constexpr uint32_t img_out = get_arg(args::img_out);     // padded output positions an image (whole tiles)
    constexpr uint32_t img_skip = get_arg(args::img_skip);   // padded input sticks an image beyond img_out
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    static_assert(img_out == COL_ROWS * 32, "regime COL: an image is COL_ROWS padded tile-rows");
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    static_assert(N_b == C, "regime COL: a NEO a channel tile of the cluster's");
    constexpr uint32_t group_rows = get_arg(args::group_tile_rows);
    static_assert(group_rows == COL_ROWS, "regime COL: an M group is one image");
    static_assert(COL_ROWS <= compute_kernel_lib::DEST_AUTO_LIMIT, "the accumulators must fit DEST");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t T_all = K_t * N_b;
    constexpr uint32_t groups = kernel_w * C_in_t;

    const uint32_t row_start = get_arg(args::row_start);  // the image's first padded tile-row
    const uint32_t band_lo = get_arg(args::band_lo);      // the band's first padded stick
    const uint32_t neo = get_my_thread_id();

    DataflowBuffer band(dfb::cb_band);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    // The bias's row lies in the band ring behind the band (conv2d_col_band_reader.cpp): the entries of 32 sticks.
    constexpr uint32_t bias_entries = get_arg(args::bias_entries);
#else
    constexpr uint32_t bias_entries = 0;
#endif
    [[maybe_unused]] const uint32_t s_wt = weight.get_consumer_stride_tiles();

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight, dfb::cb_out_tiles);

    pack_reconfig_data_format(dfb::cb_out_tiles);
    pack_init(dfb::cb_out_tiles);
    out.reserve_back(COL_ROWS);  // this NEO's column of cb_out_tiles
#if defined(CONV2D_COL_COMPACT) && defined(TRISC_PACK)
    {
        // NEO t's first entry is the ring's t-th (the writer's thread t reads there); its region the ring's t-th seven
        const LocalDFBInterface& o = get_local_dfb_interface(get_output_id(dfb::cb_out_tiles));
        const auto& slot = o.tc_slots[o.tc_idx];
        col::pack_compact_init(slot.base_addr + slot.wr_entry_idx * o.entry_size + neo * (COL_ROWS - 1) * o.entry_size);
    }
#endif
#ifdef CONV2D_COL_COMPACT
    // (the packer's ReLU here: the pack of the image's first rows starts inside the last group, col::pack_compact)
    if constexpr (activation == ACT_RELU) {
        out_relu(true);
    }
#endif
    tile_regs_acquire();
    // (the units set up while the band and the first weights land; the unpack thread waits for the band's flag)
    reconfig_data_format<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight);
    UNPACK((fused_tilize_unpack_init<C_in_t>(dfb::cb_band, dfb::cb_weight)));
    MATH((llk_math_matmul_init<MATH_FIDELITY>(dfb::cb_band, dfb::cb_weight, 1, 1)));
#if defined(TRISC_MATH)
    addr_mod_t{}.set(ADDR_MOD_6);    // MVMULDI moves no counter
    _set_dst_write_addr_by_rows_(0);  // the accumulators from the DEST buffer's first row
    // A WARM-UP group first: the first group's products on whatever the rings hold while the band and the first
    // weights are on their way (the unpack thread runs the first group's fills through the same code, see there),
    // and DEST cleared behind it. The math thread's instruction cache is small and cold: fetching the group's
    // straight run of MVMULDIs line by line, the first real group would run well behind the FPU, and the unpack
    // thread's loads (tens of instructions each) behind the math. The groups after the warm-up find the code in the
    // caches.
    constexpr uint32_t warm = 1;
    for (uint32_t g = 0; g < groups + warm; ++g) {
        if (warm && g == warm) {
            // (the warm-up group multiplied whatever the rings held: the accumulators start from zero)
            TTI_ZEROACC(p_zeroacc::CLR_ALL, 0, 0, ADDR_MOD_6, 0);
        }
#ifdef CONV2D_HAS_BIAS
        if (g + 1 == groups + warm) {
            // The bias, in front of the LAST group: the pack of the image's first rows starts inside that group, so
            // their accumulators must have it by then; it comes from DRAM behind the first weights and is not here
            // before the band, so it cannot go first. DEST += SrcA (cleared) + the bias's row in SrcB, broadcast down
            // the rows. The band reader laid the row out as a stick of the band, so the unpacker's tilize puts values
            // 0-15 in SrcB row 0 (the left faces' columns) and 16-31 in row 16 (the right faces'). Eight ELWADDs a
            // tile: eight DEST rows each.
        addr_mod_t{.srcb = {.incr = 16}}.set(ADDR_MOD_5);
        addr_mod_t{.srcb = {.clr = 1}}.set(ADDR_MOD_4);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, p_setrwc::SET_AB);
        for (uint32_t j = 0; j < COL_ROWS; ++j) {
            const uint32_t d = j * 64;  // accumulator j's first DEST row: faces at d, d + 16, d + 32, d + 48
            const bool last = j + 1 == COL_ROWS;
            TT_ELWADD(0, 1 /*dest_accum_en*/, 2 /*SrcB row broadcast*/, ADDR_MOD_6, d);
            TT_ELWADD(0, 1, 2, ADDR_MOD_6, d + 8);
            TT_ELWADD(0, 1, 2, ADDR_MOD_6, d + 32);
            TT_ELWADD(0, 1, 2, ADDR_MOD_5, d + 40);  // then SrcB row 16
            TT_ELWADD(0, 1, 2, ADDR_MOD_6, d + 16);
            TT_ELWADD(0, 1, 2, ADDR_MOD_6, d + 24);
            TT_ELWADD(0, 1, 2, ADDR_MOD_6, d + 48);
            TT_ELWADD(last ? 3 : 0 /*clear_dvalid*/, 1, 2, ADDR_MOD_4, d + 56);  // then SrcB row 0 again
        }
        }
#endif
#ifdef CONV2D_COL_COMPACT
        col::math_group(g + 1 == groups + warm);
#else
        col::math_group(false);
#endif
    }
#endif
#if defined(TRISC_UNPACK)
    {
        const ckernel::TensorShape shape = get_operand_tensor_shape(get_operand_id(dfb::cb_band));
        constexpr uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
        constexpr uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
        const uint32_t band_id = get_operand_id(dfb::cb_band);
        const LocalDFBInterface& r = get_local_dfb_interface(band_id);
        const uint32_t face_row_16B = SCALE_DATUM_SIZE(unpack_src_format[band_id], ckernel::trisc::FACE_C_DIM) >> 4;
        const uint32_t per_entry = r.entry_size / (face_row_16B * shape.num_faces_c_dim);
        const uint32_t front = r.tc_slots[r.tc_idx].rd_entry_idx * per_entry;  // the band's stick 0
        const LocalDFBInterface& w = get_local_dfb_interface(get_operand_id(dfb::cb_weight));
        // the image's first padded input stick, as an L1 row of the band (rows one tile wide, C_in_t a stick)
        const uint32_t g0 = row_start * 32 + (row_start * 32 / img_out) * img_skip;
        const uint32_t win0 = front + (g0 - band_lo) * C_in_t;
        const uint32_t win_pitch = 32 * C_in_t;                                    // T_j to T_j+1
        // (conv2d_col_weight_reader.cpp: a K tile-row's tiles lie in the ring a DRAM bank after the other)
        constexpr uint32_t banks = get_arg(args::dram_banks);
        const uint32_t wt_col = (neo % banks) * (N_b / banks) + neo / banks;
        const uint32_t wt0 = w.tc_slots[w.tc_idx].rd_entry_idx + wt_col * s_wt;  // this NEO's column
        const uint32_t wt_pitch = N_b * s_wt;                                      // a K tile-row of the ring
        // group g = (b, c): its windows start b sticks in, on channel tile c; its weight rows are 3 g .. 3 g + 2
        // What says the slice's first n groups are in, the n - 1 before the last known to be: the landing flag of
        // group n - 1, a word of the ring's spare entry (conv2d_col_weight_reader.cpp: a group's injector leaves it
        // behind the group's data). The flags are zeroed HERE, at the kernel's start: the data-movement kernels, whose
        // sends set them, get their go well after the compute kernels.
        volatile uint32_t* const flags = dfb_l1_uncached_u32_ptr(static_cast<uintptr_t>(
            (w.tc_slots[w.tc_idx].base_addr +
             (w.tc_slots[w.tc_idx].rd_entry_idx + groups * COL_TAP_ROWS * N_b) * w.entry_size)
            << 4));
        for (uint32_t i = 0; i < groups; ++i) {
            flags[i] = 0;
        }
        auto sync_of = [&](uint32_t n) __attribute__((always_inline)) {
            return reinterpret_cast<uintptr_t>(flags + (n - 1));
        };
        constexpr int32_t first_group = -1;  // the warm-up group: the first group's fills on whatever the rings hold
        uint32_t b = 0, c = 0;
        for (int32_t gi = first_group; gi < static_cast<int32_t>(groups); ++gi) {
            const bool warming = gi < 0;
            const uint32_t g = warming ? 0 : static_cast<uint32_t>(gi);
            if (gi <= 0) {
                // The first group's head, and the warm-up group's through the same code (it waits for nothing).
                // The first weight tiles first: they are in the ring long before the band (two groups are asked for
                // at once; the band takes longer), so their loads are done when the band's flag comes.
                if (!warming) {
                    col::wait_weight(COL_TAP_ROWS * N_b, sync_of(1));
                }
                col::unpack_first(shape, win0, wt0, win_pitch, wt_pitch, bfd_b, bfd_a);
                col::unpack_pre_a(wt0, wt_pitch, bfd_a);
                // The whole band, once: the band reader's flag, a plain L1 word (conv2d_col_band_reader.cpp). Waited
                // for HERE, behind everything this thread can do before the band has landed.
                if (!warming) {
                    while (*reinterpret_cast<volatile uint32_t*>(col::flag_word(get_arg(args::col_b_id))) == 0) {
                    }
                }
                col::unpack_pre(shape, win0, win_pitch, bfd_b);
            }
            const uint32_t nb = c + 1 < C_in_t ? b : b + 1;
            const uint32_t nc = c + 1 < C_in_t ? c + 1 : 0;
#ifdef CONV2D_HAS_BIAS
            // (the bias goes in front of the last group, see the math thread: the group before does not carry the
            // last group's first fills, they follow the bias's)
            const bool next = !warming && g + 2 < groups;
            if (g + 1 == groups) {
                // The bias: SrcA cleared and made valid, the bias's stick (this NEO's channel tile of it) as a
                // window tile into SrcB. Only SrcB rows 0 and 16 are read; the 31 sticks behind the row are the
                // ring's spare entries.
                const uint32_t band_counter = dfb::get_counter_id(r.tc_slots[r.tc_idx].packed_tile_counter);
                TT_WAIT_TILES(ckernel::p_stall::STALL_UNPACK, band_entries + bias_entries, band_counter);
                TTI_UNPACR_NOP(p_unpacr::UNP_A, 1 /*Set_Dvalid*/, p_unpacr::UNP_STALL_UNP_WR, 0,
                               p_unpacr::UNP_CLRSRC_ZERO, p_unpacr::UNP_CLRSRC);
                col::load_window(shape, front + band_entries * per_entry + neo, bfd_b);
                col::wait_weight(groups * COL_TAP_ROWS * N_b, sync_of(groups));
                col::unpack_first(shape, win0 + b * C_in_t + c, wt0 + g * COL_TAP_ROWS * wt_pitch, win_pitch,
                                  wt_pitch, bfd_b, bfd_a);
            }
#else
            const bool next = !warming && g + 1 < groups;
#endif
            col::unpack_group(shape, win0 + b * C_in_t + c, wt0 + g * COL_TAP_ROWS * wt_pitch,
                              win0 + nb * C_in_t + nc, wt0 + (g + 1) * COL_TAP_ROWS * wt_pitch, win_pitch, wt_pitch,
                              next, g == 0, (g + 1) * COL_TAP_ROWS * N_b, (g + 2) * COL_TAP_ROWS * N_b, sync_of(g + 1),
                              sync_of(g + 2), bfd_b, bfd_a);
            if (!warming) {
                b = nb;
                c = nc;
            }
        }
    }
#endif
    tile_regs_commit();
#ifndef CONV2D_COL_COMPACT
    if constexpr (activation == ACT_RELU) {
        out_relu(true);
    }
    tile_regs_wait();
#endif
#ifdef CONV2D_COL_COMPACT
#if defined(TRISC_PACK)
    {
        // (the image: the M group's first padded tile-row over an image's; its real output rows before it, mod 16)
        static_assert(COL_ROWS * 32 == img_out && @OUT_W@ * 2 * COL_ROWS % 4 == 0, "the generator's geometry");
        const uint32_t image = row_start * 32 / img_out;
        LocalDFBInterface& o = get_local_dfb_interface(get_output_id(dfb::cb_out_tiles));
        auto& slot = o.tc_slots[o.tc_idx];
        const uint32_t tc = dfb::get_counter_id(slot.packed_tile_counter);
        col::pack_compact((image * (@OUT_W@ * 2 * COL_ROWS)) & 15, tc);
        // the NEO's seventh push, and the ring's bookkeeping of the seven (llk_push_tiles's, DataflowBuffer::push_back)
        TT_PUSH_TILES(1, 1, tc);
        o.wr_entry_ptr = 0;
        dfb_advance_slot<true>(o, slot, COL_ROWS);
    }
#endif
#else
    for (uint32_t j = 0; j < COL_ROWS; ++j) {
        pack_tile<true>(j, dfb::cb_out_tiles, 0);  // accumulator j = padded tile-row j: the next entry of this NEO's column
        out.push_back(1);
    }
#endif
    tile_regs_release();
    weight.wait_front(T_all);  // (the ring's tiles: posted for this pop alone, by the cluster's weight reader)
    weight.pop_front(T_all);
    band.pop_front(band_entries + bias_entries);
}
// clang-format on
"""


OUT_W = 14  # real output columns of a padded row (the pitch is 16)
PADDED_ROWS = 2 * ROWS  # padded rows of an image (two a tile-row)


PACK_ROW_CYCLES = 36  # a padded row's strided packs (nine PACR_STRIDE), in the time of MVMULs at one a cycle
EARLY_SEM = 6  # a Tensix semaphore the LLK does not use (ckernel_trisc_common.h: 1, 3, 4 and 7 are its)


def early_stage(order):
    """The last group's early hand-over to the pack: (products before it, padded rows whole by then). The pack of an
    image column takes longer than the last group's products, and the accumulators of the image's first padded rows
    are whole well before the group's end: behind the chosen product the math posts EARLY_SEM, and the pack stores
    those rows while the math finishes. Chosen for the earliest end of the pack, the math at a MVMUL a cycle."""
    seq = [(i, m) for i, p in enumerate(order) for m in mvmuls(*p)]
    last_row, ends = {}, {}
    for k, (i, (sb, sa, dst)) in enumerate(seq):
        last_row[(dst // 16) * 2 + (dst % 16) // 8] = k
        ends[i] = k
    best = None
    for i in range(len(order) - 1):
        k = ends[i]  # the product's last MVMUL
        rows = 0
        while rows < PADDED_ROWS and last_row[rows] <= k:
            rows += 1
        if rows == 0:
            continue
        end = max(k + rows * PACK_ROW_CYCLES, len(seq)) + (PADDED_ROWS - rows) * PACK_ROW_CYCLES
        if best is None or end < best[0]:
            best = (end, i + 1, rows)
    return best[1], best[2]


PACK_BLOCKS = [
    2,
    4,
    6,
    8,
    10,
    12,
    13,
]  # push i (of a NEO's seven): the region's sixteen-row blocks before this are whole


def pack_compact(phase, early_rows=0):
    """The pack thread's instructions that store a NEO's seven accumulators as OUTPUT tiles (conv2d_padgrid_writer.cpp
    then sends whole tiles): for the image's first real output row at row `phase` of a sixteen-row block of the
    output. Position p (0-based over the image's real rows, a padded row's fourteen after the one before's) of column
    half h goes to the 16-datum row 32 B + 16 h + r of the NEO's region, B = (phase + p) / 16, r = (phase + p) % 16:
    the block-pair layout of a tile. PACR_STRIDE moves four DEST rows from a multiple of four; a padded row's
    fourteen are three fours and a two, whose two garbage rows the next padded row's first four overwrite (masked
    where they would leave the block's half); a four that crosses a block goes twice, masked. Padded row by padded
    row, both halves: the region fills in the output's order, and the first six of the NEO's seven pushes go where
    PACK_BLOCKS' blocks are whole (the writer sends a tile when its blocks are: the NoC sends a tile faster than the
    packer stores one, so all but the last tile leaves while the packer works). The seventh push is the caller's.
    Returns the lines and the PACR_STRIDE count."""
    lines, cur_dst, cur_mask, n_pacr, pushed = [], None, 0, 0, 0

    def pacr(dst, mask, field, adv):
        nonlocal cur_dst, cur_mask, n_pacr
        if mask != cur_mask:
            lines.append(f"cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_RMW, {mask});")
            cur_mask = mask
        if dst != cur_dst:
            lines.append(f"TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, {dst});")
        code = {4: 2, 2: 1}[adv]
        lines.append(f"TTI_PACR_STRIDE({field}, 0, {code}, 1, 0, COL_PACK_BFD, 0, 0);")
        cur_dst = dst + adv
        n_pacr += 1

    for R in range(PADDED_ROWS):
        j, h2 = divmod(R, 2)
        if R == early_rows:
            # (the rows before: behind the math's early post; from here: behind its last product, tile_regs_wait's)
            lines.append(
                "TTI_SEMWAIT(p_stall::STALL_TDMA, p_stall::STALL_ON_ZERO, 0, semaphore::t6_sem(semaphore::MATH_PACK));"
            )
        if h2 == 0 or R == early_rows:
            lines.append(f"TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, {64 * j});")
        for h in (0, 1):
            for q in range(4):
                rows = 4 if q < 3 else OUT_W - 12
                pos = phase + OUT_W * R + 4 * q
                B, r = divmod(pos, 16)
                field = (32 * h2 + 16 * h) // 4 + q
                dst = 32 * B + 16 * h + r
                if 16 - r >= rows:
                    pacr(dst, 0b1100 if rows == 2 and r + 4 > 16 else 0, field, rows)
                else:
                    assert 16 - r == 2 and rows == 4, (phase, R, q)
                    pacr(dst, 0b1100, field, 2)
                    pacr(32 * (B + 1) + 16 * h - 2, 0b0011, field, 4)
        while pushed < len(PACK_BLOCKS) - 1 and phase + OUT_W * (R + 1) >= 16 * PACK_BLOCKS[pushed]:
            lines.append("TT_PUSH_TILES(1, 1, tc);")  # (waits for the packer's stores, as the library's push)
            pushed += 1
    assert pushed == len(PACK_BLOCKS) - 1 and phase + OUT_W * PADDED_ROWS <= 16 * PACK_BLOCKS[-1]
    if cur_mask:
        lines.append("cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_RMW, 0);")
    return lines, n_pacr


def emit(order):
    check_order(order)
    clr, fills, events = schedule(order)
    n = len(order)
    math = []
    total = 0
    early_after, early_rows = early_stage(order)
    for i, (j, a) in enumerate(order):
        if i == early_after:
            math.append(
                "    if (early) {  // the accumulators of the image's first padded rows are whole: the pack starts"
            )
            math.append(
                "        // (behind the products so far: the post waits for the FPU, as llk_math_dest_section_done's)"
            )
            math.append("        t6_semaphore_post<p_stall::MATH>(COL_EARLY_SEM);")
            math.append("    }")
        ms = mvmuls(j, a)
        total += len(ms)
        math.append(
            f"    // T_{j} x W_{a}"
            + (f", then release {['', 'SrcA', 'SrcB', 'SrcA and SrcB'][clr[i]]}" if clr[i] else "")
        )
        line = "   "
        for q, (sb, sa, dst) in enumerate(ms):
            c = clr[i] if q + 1 == len(ms) else 0
            line += f" MM({c}, {sb}, {sa}, {dst})"
            if q % 4 == 3:
                math.append(line)
                line = "   "
        if line.strip():
            math.append(line)

    first, run = group_ops(order)

    def fill(o, nxt):
        t, w = ("NT", "NW") if nxt else ("T", "W")
        if o["side"] == "A":
            text = f"load_weight({w}({o['tile']}), bfd_a);" if o["kind"] == "load" else "keep_weight();"
        else:
            text = f"load_window(shape, {t}({o['tile']}), bfd_b);" if o["kind"] == "load" else "keep_window();"
        return text + f"  // for product {o['need'] % n + 1}"

    head = ["    " + fill(o, False) for o in first]
    # The run's leading window loads (one a SrcB bank): the first group's go out before its weights are waited for.
    pre = []
    for o, nxt in run:
        if o["side"] == "B":
            if nxt or o["kind"] != "load" or len(pre) == 2:
                break
            pre.append(o)
    # The run's leading weight loads, into the SrcA banks the first fills left free: the first group's go out before
    # the band is waited for.
    pre_a = []
    for o, nxt in run:
        if o["side"] == "A":
            if nxt or o["kind"] != "load" or len(pre_a) + sum(1 for q in first if q["side"] == "A") == 2:
                break
            pre_a.append(o)
    body, waited, open_next = [], False, False
    for o, nxt in run:
        if any(o is q for q in pre + pre_a):
            body.append("    if (!pre) {")
            body.append("        " + fill(o, False))
            body.append("    }")
            continue
        if nxt and not open_next:
            body.append("    if (next) {")
        if not nxt and open_next:
            body.append("    }")
        open_next = nxt
        if nxt and o["side"] == "A" and o["kind"] == "load" and not waited:
            body.append("        wait_weight(next_tiles, nsync);")
            waited = True
        body.append(("        " if nxt else "    ") + fill(o, nxt))
    if open_next:
        body.append("    }")
    assert waited or not any(nxt for _, nxt in run), "the next group's weights are waited for in the run"
    text = HEAD
    for key, value in (
        ("@UNPACK_FIRST@", "\n".join(head)),
        ("@UNPACK_GROUP@", "\n".join(body)),
        ("@UNPACK_PRE@", "\n".join("    " + fill(o, False) for o in pre)),
        ("@UNPACK_PRE_A@", "\n".join("    " + fill(o, False) for o in pre_a)),
        (
            "@PACK_COMPACT@",
            "\n".join(
                f"__attribute__((noinline)) void pack_compact_{v}(uint32_t tc) {{\n"
                + "\n".join("    " + line for line in pack_compact(v, early_rows)[0])
                + "\n}"
                for v in range(0, 16, 4)
            ),
        ),
        ("@EARLY_SEM@", str(EARLY_SEM)),
        ("@OUT_W@", str(OUT_W)),
        ("@MATH_GROUP@", "\n".join(math)),
        ("@N_MVMUL@", str(total)),
        ("@N_PRODUCTS@", str(n)),
        ("@ROWS@", str(ROWS)),
        ("@WINDOWS@", str(ROWS + 1)),
    ):
        text = text.replace(key, value)
    return text, clr, fills, events, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text, clr, fills, events, total = emit(ORDER)
    first, run = group_ops(ORDER)
    loads = {
        s: sum(1 for o in first + [o for o, nxt in run if not nxt] if o["side"] == s and o["kind"] == "load")
        for s in "AB"
    }
    print(f"{len(ORDER)} products, {total} MVMULDI a group; weight loads {loads['A']}, window loads {loads['B']}")
    if not args.check:
        path = Path(__file__).with_name("conv2d_col_compute.cpp")
        path.write_text(text)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
