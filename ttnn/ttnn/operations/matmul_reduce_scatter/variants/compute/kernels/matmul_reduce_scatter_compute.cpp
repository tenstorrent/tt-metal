// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs). fp32 DEST, half sync (subblocks of at most 4 tiles).
//
// Per entry (one bm x bn sub-block of one piece, all of K; the first grp entries K-interleaved, see `grp` below):
//   matmul_piece: packer L1 accumulation per K-block into ONE caller-owned fp32 slot of cb_partial (the slot holds
//     the bm x bn tiles row-major, the layout the port sends and the writer stores).
//   finish_piece: the fp32 partial plus the arriving partial(s) of the same piece (bf16, from the neighbour(s)),
//     added in fp32 DEST, packed bf16 into cb_finished:
//       chain start           -> copy(partial)
//       relay / one arrival   -> add(partial, arrival)
//       owner with two (line) -> partial + arrival_e, then + arrival_w by DEST reuse
//
// The matmul leaves the packer's L1 accumulation on after the last K-block; the finish must pack plainly, so it is
// switched off between the two.
//
// Band of a piece (compute bucket Perf 1, round 3, perf_experiments/rotate_remainder): this core's band of each piece
// is its grid line shifted by the piece's band shifts (entry word bits 20.. / 26..), and an entry whose band is short
// (a split remainder: vr < bm rows or vc < bn columns valid) computes only its valid vr x vc tiles, in their own
// subblock (short_subblock), at the same slot positions and in the same K order (bit-identical); a full band keeps
// the compile-time path. Measured per entry (single core): a 2-of-3-column entry at 0.68 of a full one.
//
// RAW LLK (matmul_piece), helper bypassed: compute_kernel_lib::matmul_block. Same loop order and data path as the
// helper call it replaces (matmul_block<false, packer_l1_acc, Interm, TileRowMajor, Short, WaitAndPopPerKBlock x2,
// ..., caller_owns_pack_target>: K-block outer, subblock inner, one fp32 packer-L1-acc pack per (K-block, subblock)
// into the caller-owned slot, row-major), bit-identical output, but each (K-block, subblock) is ONE
// ckernel::matmul_block_k call over its kb inner steps, run as the Blackhole row MOP (one math MOP per reuse row,
// the DEST offset written once for all K steps when the subblock is a single reuse row). The helper issues one
// ckernel::matmul_block per inner step (kb calls per subblock, each with its own state check, throttle read, DEST
// offset write and per-tile MOP runs) and has no K-batched / row-MOP mode: a capability gap, not ergonomics.
// Measured (perf_experiments/compute_entry, single core, ns per entry, base -> this): 4x12 Kt264 HiFi2 330006 ->
// 307442 (with the 1x4 subblock), 2x3 Kt96 HiFi3 22316 -> 21343, 1x8 Kt128 HiFi4 51278 -> 49609, 2x3 Kt128 bf8b
// HiFi2 20399 -> 19106, 2x5 Kt128 bf8b HiFi2 34018 -> 31798.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "api/debug/kernel_profiler.hpp"
// Per-stage device zones (permanent). Compiled in only with MRS_PERF_ZONES (host: MRS_ZONES=1): the ccl_perf protocol
// holds 600 programs per profiler read, which per-entry zones would overflow, so headline numbers run without them.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_PERF_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_act_window = get_compile_time_arg_val(0);
constexpr uint32_t cb_weight_window = get_compile_time_arg_val(1);
constexpr uint32_t cb_partial = get_compile_time_arg_val(2);
constexpr uint32_t cb_finished = get_compile_time_arg_val(3);
constexpr uint32_t cb_arrival_e = get_compile_time_arg_val(4);
constexpr uint32_t cb_arrival_w = get_compile_time_arg_val(5);
constexpr uint32_t bm = get_compile_time_arg_val(6);
constexpr uint32_t bn = get_compile_time_arg_val(7);
constexpr uint32_t sb_h = get_compile_time_arg_val(8);
constexpr uint32_t sb_w = get_compile_time_arg_val(9);
constexpr uint32_t kb = get_compile_time_arg_val(10);
constexpr uint32_t nkb = get_compile_time_arg_val(11);
constexpr uint32_t P = get_compile_time_arg_val(12);
constexpr uint32_t num_entries = get_compile_time_arg_val(13);
static_assert(bm % sb_h == 0 && bn % sb_w == 0, "subblock must divide the block");
static_assert(P == bm * bn, "slot = block");
static_assert(sb_h * sb_w <= 4, "fp32 DEST, half sync: at most 4 tiles per subblock");
// The row MOP is Blackhole's (a build error elsewhere); without it the K-batched call measured the same as the helper.
#if defined(ARCH_BLACKHOLE)
constexpr bool kRowMop = true;
#else
constexpr bool kRowMop = false;
#endif
constexpr uint32_t a_win = bm * kb;  // tiles of one A K-block window
constexpr uint32_t w_win = kb * bn;  // tiles of one W K-block window

constexpr uint32_t ROLE_START = 0;

// The first `grp` entries are K-interleaved (window order: mrs::window_of; Perf 1 of bucket compute, round 3,
// perf_experiments/first_pass_interleave): the resident operand's K-block b is waited for once (cumulatively: the panel
// CB holds every K-block of a pass) and feeds K-block b of each grouped entry, so the first pass's reads hide under
// grp entries' compute. Each grouped entry accumulates into its own fp32 slot of cb_partial (grp slots; entry i at
// (i - pushed) P from the write pointer) and is finished right after its last K-block, before the next grouped entry's
// last K-block, so it reaches its port as early as the order allows (finishing every grouped entry after the group
// measured equal or slower: kimi_k3_kda_o_proj_ring slowest chip 185.5 vs 180.0 us, deepseek_v3_o_proj 168.8 vs 167.7).
// The resident panel is popped once, at the end of the group. Raw LLK here too (matmul_block_k at tile offsets into
// the resident panel and into a second slot): compute_kernel_lib::matmul_block owns one output slot and waits / pops
// its inputs per K-block, so it cannot interleave two slots over one window (kimi_k3_dense_ffn_down_ring -4.2% over the
// plain order, on top of the band rotation).
constexpr uint32_t grp = get_compile_time_arg_val(14);  // grouped entries (1: the plain order)
constexpr uint32_t res = get_compile_time_arg_val(15);  // resident operand: 0 none, 1 A (in0), 2 W (in1)
static_assert(grp >= 1, "at least one entry per group");
static_assert(grp == 1 || res != 0, "a group needs a resident operand (its K-blocks feed every grouped entry)");
static_assert(grp <= num_entries, "group larger than the call");
// W streams: the reader packs a short band's W window at its valid width (in1 stride = valid cols)
constexpr bool w_compact = get_compile_time_arg_val(16) != 0;

#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/compute/kernels/matmul_reduce_scatter_order.hpp"

// The subblock of an entry whose band is short (vr x vc valid tiles of the bm x bn block): h | vr, w | vc, h * w <= 4;
// a single reuse row (h == 1 or w == 1) first, then the larger, then the wider. Measured (compute bucket Perf 1, round
// 3, perf_experiments/rotate_remainder/test_skip_bench.py, valid 2x2 of a 2x3 block, ns per entry; a full 2x3 entry
// 19053 / 21390 / 35157): 1x2 13003 / 2x1 13015 vs 2x2 13194 (deepseek, bf8b HiFi2), 14582 / 14585 vs 14702 (kda,
// HiFi3), 23802 / 23812 vs 24072 (ffn-like, Kt 240): the row MOP's single reuse row beats the larger subblock; valid
// 4x4 of 4x5: 1x4 38572 vs 1x2 38676.
FORCE_INLINE void short_subblock(uint32_t vr, uint32_t vc, uint32_t& sh, uint32_t& sw) {
    uint32_t bh = 1, bw = 1;
    for (uint32_t h = 1; h <= vr; ++h) {
        if (vr % h) {
            continue;
        }
        for (uint32_t w = 1; w <= vc && h * w <= 4; ++w) {
            if (vc % w) {
                continue;
            }
            const uint32_t a = h * w, b = bh * bw;
            const bool row = h == 1 || w == 1, brow = bh == 1 || bw == 1;
            if (row > brow || (row == brow && (a > b || (a == b && w > bw)))) {
                bh = h;
                bw = w;
            }
        }
    }
    sh = bh;
    sw = bw;
}

FORCE_INLINE uint32_t valid_band(uint32_t n, uint32_t b, uint32_t w) {
    const uint32_t lo = b * w;
    const uint32_t v = n > lo ? ((n - lo) < w ? (n - lo) : w) : 0;
    return v ? v : 1;  // an empty band computes one garbage tile (never stored)
}

// This core's band of one entry: its valid rows x cols, the subblock that computes them and the W window's row stride.
struct Band {
    bool full;
    uint32_t vr, vc, sh, sw, ws;
};

void kernel_main() {
    using namespace ckl;
    const uint32_t half = get_arg_val<uint32_t>(0);
    const uint32_t band_i = get_arg_val<uint32_t>(1);
    const uint32_t band_j = get_arg_val<uint32_t>(2);
    const uint32_t gm = get_arg_val<uint32_t>(3);
    const uint32_t gn = get_arg_val<uint32_t>(4);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_window, cb_weight_window, cb_partial);

    DataflowBuffer act_buf(cb_act_window), weight_buf(cb_weight_window), partial_buf(cb_partial);
    DataflowBuffer finished_buf(cb_finished), arr_e_buf(cb_arrival_e), arr_w_buf(cb_arrival_w);
    constexpr auto slot = IterationShape::tiles(P);

    // common args per entry: w1 (rows | cols << 16), w2 (role, arrivals, piece, band shifts)
    auto band_of = [&](uint32_t e) __attribute__((always_inline)) -> Band {
        const uint32_t ext = get_common_arg_val<uint32_t>(2 * (half * num_entries + e));
        const uint32_t word = get_common_arg_val<uint32_t>(2 * (half * num_entries + e) + 1);
        // this core's band of the piece and its valid tiles; a full band runs the compile-time path
        const uint32_t bi = band_i + ((word >> 20) & 0x3F), bj = band_j + (word >> 26);
        Band b;
        b.vr = valid_band(ext & 0xFFFF, bi >= gm ? bi - gm : bi, bm);
        b.vc = valid_band(ext >> 16, bj >= gn ? bj - gn : bj, bn);
        b.full = b.vr == bm && b.vc == bn;
        b.sh = sb_h;
        b.sw = sb_w;
        if (!b.full) {
            short_subblock(b.vr, b.vc, b.sh, b.sw);
        }
        b.ws = w_compact && b.vc < bn ? b.vc : bn;
        return b;
    };
    // matmul state (the finish left eltwise state): srcA = in1, srcB = in0; pack to the fp32 slot. cur_* is the
    // subblock the state is configured for (0 after a finish), so a group re-inits only when its entries' subblocks
    // differ.
    uint32_t cur_sh = 0, cur_sw = 0;
    auto matmul_init = [&](const Band& b) __attribute__((always_inline)) {
        reconfig_data_format(cb_weight_window, cb_act_window);
        PACK((pack_reconfig_data_format(cb_partial)));
        ckernel::matmul_block_init<kRowMop>(cb_act_window, cb_weight_window, false, b.sw, b.sh, kb);
        cur_sh = b.sh;
        cur_sw = b.sw;
    };
    // (These lambdas are force-inlined: called out of line, the per-K-block call measured +0.15..+0.3% on
    // mimo_v26_flash_o_proj, whose feed runs at the compute's pace.)
    // K-block blk of one entry: the A / W windows at tile offsets in0_off / in1_off from their CBs' read pointers,
    // packed (fp32, packer L1 accumulation after K-block 0) into the slot at slot_off tiles from cb_partial's write
    // pointer. A full band: compile-time bm x bn in sb_h x sb_w subblocks; a short band: only its valid vr x vc tiles
    // in sh x sw subblocks, at the same slot positions (row stride bn) and in the same K order per output tile.
    auto kblock = [&](uint32_t in0_off,
                      uint32_t in1_off,
                      uint32_t slot_off,
                      uint32_t blk,
                      const Band& b) __attribute__((always_inline)) {
        PACK((llk_pack_reconfig_l1_acc(blk == 0 ? 0 : 1)));  // K-block 0 writes the slot, the rest accumulate
        if (b.full) {
            for (uint32_t sr = 0; sr < bm / sb_h; ++sr) {
                for (uint32_t sc = 0; sc < bn / sb_w; ++sc) {
                    tile_regs_acquire();
#ifndef SKIP_COMPUTE
                    ckernel::matmul_block_k<kRowMop>(
                        cb_act_window,
                        cb_weight_window,
                        in0_off + sr * sb_h * kb,  // in0: the A window is bm rows of kb tiles
                        in1_off + sc * sb_w,       // in1: the W window is kb rows of bn tiles
                        0,
                        false,
                        sb_w,
                        sb_h,
                        kb,
                        kb,
                        bn);
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t r = 0; r < sb_h; ++r) {
                        for (uint32_t c = 0; c < sb_w; ++c) {
                            pack_tile<true>(r * sb_w + c, cb_partial, slot_off + (sr * sb_h + r) * bn + sc * sb_w + c);
                        }
                    }
                    tile_regs_release();
                }
            }
            return;
        }
        const uint32_t nsr = b.vr / b.sh, nsc = b.vc / b.sw;
        for (uint32_t sr = 0; sr < nsr; ++sr) {
            for (uint32_t sc = 0; sc < nsc; ++sc) {
                tile_regs_acquire();
#ifndef SKIP_COMPUTE
                ckernel::matmul_block_k<kRowMop>(
                    cb_act_window,
                    cb_weight_window,
                    in0_off + sr * b.sh * kb,
                    in1_off + sc * b.sw,  // in1 row stride: the W window's (its valid width when packed)
                    0,
                    false,
                    b.sw,
                    b.sh,
                    kb,
                    kb,
                    b.ws);
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0; r < b.sh; ++r) {
                    for (uint32_t c = 0; c < b.sw; ++c) {
                        pack_tile<true>(r * b.sw + c, cb_partial, slot_off + (sr * b.sh + r) * bn + sc * b.sw + c);
                    }
                }
                tile_regs_release();
            }
        }
    };
    // entry e's slot (the front of cb_partial, pushed) + its arrival(s) -> cb_finished
    auto finish = [&](uint32_t e) __attribute__((always_inline)) {
        MaybeDeviceZoneScope("CMP-FINISH");
        const uint32_t word = get_common_arg_val<uint32_t>(2 * (half * num_entries + e) + 1);
        const uint32_t role = word & 0x3;
        const uint32_t arr_mask = (word >> 4) & 0x3;
        if (role == ROLE_START || arr_mask == 0) {
            copy<input(cb_partial), output(cb_finished)>(slot, partial_buf, finished_buf);
        } else if (arr_mask == 1) {
            add<input(cb_partial), input(cb_arrival_e), output(cb_finished)>(
                slot, partial_buf, arr_e_buf, finished_buf);
        } else if (arr_mask == 2) {
            add<input(cb_partial), input(cb_arrival_w), output(cb_finished)>(
                slot, partial_buf, arr_w_buf, finished_buf);
        } else {
            eltwise_chain(
                slot,
                BinaryFpu<BinaryFpuOp::Add, input(cb_partial), input(cb_arrival_e)>{partial_buf, arr_e_buf},
                DestReuseBinary<BinaryFpuOp::Add, input(cb_arrival_w), DestReuseType::DEST_TO_SRCA>{arr_w_buf},
                PackTile<output(cb_finished)>{finished_buf});
        }
        cur_sh = cur_sw = 0;  // eltwise state now
    };

    if constexpr (grp > 1) {
        Band gb[grp];
        for (uint32_t i = 0; i < grp; ++i) {
            gb[i] = band_of(i);
        }
        uint32_t pushed = 0;  // grouped entries whose slot is pushed (finished)
        {
            MaybeDeviceZoneScope("CMP-MATMUL");
            partial_buf.reserve_back(grp * P);
            for (uint32_t s = 0; s < grp * nkb; ++s) {
                const mrs::Win w = mrs::window_of(s, nkb, grp);
                const Band& b = gb[w.e];
                if (b.sh != cur_sh || b.sw != cur_sw) {
                    matmul_init(b);
                }
                if constexpr (res == 1) {  // A resident (in0): K-block blk of the panel; W streamed
                    act_buf.wait_front((w.blk + 1) * a_win);
                    weight_buf.wait_front(w_win);
                    kblock(w.blk * a_win, 0, (w.e - pushed) * P, w.blk, b);
                    weight_buf.pop_front(w_win);
                } else {  // W resident (in1); A streamed
                    weight_buf.wait_front((w.blk + 1) * w_win);
                    act_buf.wait_front(a_win);
                    kblock(0, w.blk * w_win, (w.e - pushed) * P, w.blk, b);
                    act_buf.pop_front(a_win);
                }
                if (w.blk == nkb - 1 && w.e + 1 < grp) {  // the entry's last K-block (the group's last: after the loop)
                    partial_buf.push_back(P);
                    PACK((llk_pack_reconfig_l1_acc(0)));
                    finish(w.e);
                    ++pushed;
                }
            }
            if constexpr (res == 1) {
                act_buf.pop_front(nkb * a_win);
            } else {
                weight_buf.pop_front(nkb * w_win);
            }
            PACK((llk_pack_reconfig_l1_acc(0)));
        }
        partial_buf.push_back(P);
        finish(grp - 1);
    }

    for (uint32_t e = grp > 1 ? grp : 0; e < num_entries; ++e) {
        const Band b = band_of(e);
        {
            MaybeDeviceZoneScope("CMP-MATMUL");
            matmul_init(b);
            partial_buf.reserve_back(P);
            for (uint32_t blk = 0; blk < nkb; ++blk) {
                act_buf.wait_front(a_win);
                weight_buf.wait_front(w_win);
                kblock(0, 0, 0, blk, b);
                act_buf.pop_front(a_win);
                weight_buf.pop_front(w_win);
            }
            partial_buf.push_back(P);
            PACK((llk_pack_reconfig_l1_acc(0)));
        }
        finish(e);
    }
}
