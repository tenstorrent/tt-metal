// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Perf 1 graduation from perf_experiments/matmul_kwalk_efficiency (focus whole op 466.3 -> 441.5 us, bit-identical);
// tournament 2 extension from perf_experiments/t2_raw_kwalk_hxw (sb_h x sb_w subblocks + streamed epilogue-none copy).
// kw::matmul_accumulate_interm -- the K-walk of gen_dit_minimal_matmul_addcmul_fused's matmul_accumulate_block for the
// (TileRowMajor, packer_l1_acc, LastBlockTarget::Interm) configuration, i.e. what
// compute_kernel_lib::matmul_block<false, true, Interm, TileRowMajor, Short, WaitAndPop, WaitAndPop, ...,
// caller_owns_pack_target> computes, with two mechanism changes. Bit-identical result (every subblock shape).
//
// RAW-LLK justification (bypasses compute_kernel_lib::matmul_block; capability, not ergonomics):
//  1. DEST advance by address modifier. The stock math call (_llk_math_matmul_, used by every
//     matmul_block flavour incl. matmul_block_no_mop) writes the DEST offset register (TT_SETC16 via
//     math::set_dst_write_addr) before EVERY output tile's MVMUL sequence; each such write costs ~1 FPU
//     cycle on Blackhole (measured: 16 + ~1.3 cyc per LoFi tile-K). Here the offset is written once per
//     subblock pass; the last MVMUL of each tile carries an address modifier that moves the DEST counter's
//     carry register to the next tile (cr += 64 rows) -- the last tile of the subblock clears it. The first 15
//     MVMULs of each fidelity phase are the stock replay buffer written by llk_math_matmul_init. The stock tile
//     order is kept: sb_w >= sb_h walks rows (SrcB = A row tile reused across the row, SrcA cleared per tile,
//     SrcB at each row end), sb_w == 1 walks the one column (SrcA = B tile reused down it, SrcB cleared per
//     tile). No helper or LLK API exposes a multi-tile matmul without the per-tile SETC16.
//     Measured (t2_raw_kwalk_hxw, isolated K-walk, 110 cores, no NoC): 16x5 block, 4 x 1, HiFi2, bf16 x bfp8,
//     fp32 DEST 35.63 -> 33.06 cycles per tile-K (-7.2%); 3 x 1 HiFi2 bf16 -8.5%; 2 x 2 LoFi bfp4 -7.7%;
//     2 x 4 / 8 x 1 16-bit DEST -9.3% / -8.4%; HiFi4 4 x 1 bf16 -4.9%; 1 x 4 LoFi bfp4 (Perf 1) unchanged.
//  2. One reserve / one push of the partials block (the helper's caller_owns_pack_target protocol):
//     no per-row-group reserve/push and no per-K-block drain wait/pop on the UNPACK thread (which made
//     the unpacker wait for the packer to finish each K-block before unpacking the next).
//  The packer data format / L1-acc state is also set once (K-block 0 / 1) instead of per subblock.
//  3. stream_out (epilogue none, R1a fixed lines -- the chunked finish's measured carve-out): the last K-block pushes
//  the
//     partials row group by row group and the identity copy (copy_tile -> pack_tile, the same numerics as the
//     CopyTile -> PackTile chain) moves each fronted row group to the output CB one row group behind the walk, so the
//     output leaves during the last K-block instead of after the walk. The helper has no "accumulate in an L1 partials
//     block, emit per row group on the last K-block" mode (its Out target re-loads the partials into DEST per subblock,
//     with a reconfig + copy init + matmul re-init per subblock). Bit-identical to the walk + the whole-block identity
//     copy. Measured whole op (text-encoder MLP gate 512x5120x16384, bf16 x bfp8, HiFi2): 404.1 -> 379.3 us.
//  4. Chunked finish (epilogue none everywhere else, matmul_accumulate_chunked; Perf 1 round 1,
//     perf_experiments/out_tail_overlap): the walk's last L deliveries are walked column chunk by column chunk, so the
//     block's output leaves chunk by chunk while the rest of the block multiplies. The helper has no mode in which an
//     output tile is final before the last K-block's walk reaches it (it visits every subblock once per K-block), so
//     the whole block's output trails the walk. Measured (whole op): text-encoder 512x16384x5120 431.9 -> 398.2 us,
//     Qwen M = 1024 in_proj 111.7 -> 103.4 us; see matmul_accumulate_chunked for the mechanism.
//
// Dynamic throttle: the firmware flag is read once per subblock pass (stock reads it per call); a
// throttled pass runs the stock throttled call and the custom state is re-armed on the way back.
// Address modifiers used: ADDR_MOD_3, ADDR_MOD_6, ADDR_MOD_7 (math thread), re-armed by the init.
// Contract: full 32x32 tiles, no transpose, 1 <= sb_h * sb_w <= DEST half, sb_w >= sb_h or sb_w == 1 (a
// multi-column column walk, sb_h > sb_w > 1 -- 16-bit DEST only -- is not expressed: the caller keeps the helper).

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/kernels/gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp"

namespace kw {

template <uint32_t rt, uint32_t ct>
struct Walk {
    static constexpr bool reuse_a = ct >= rt;
    static constexpr uint32_t t_dim = reuse_a ? rt : ct;
    static constexpr uint32_t rut_dim = reuse_a ? ct : rt;
    // DEST tile index r * ct + c: consecutive in MVMUL order for a row walk and a one-column walk. A multi-column
    // column walk (sb_h > sb_w > 1, 16-bit DEST only) is not expressed (t2_raw_kwalk_hxw: a DEST-stride-sb_w
    // walk with a re-base per column measured incorrect), so kwalk_expressible keeps the helper there.
    static constexpr bool contiguous = reuse_a || ct == 1;
};

#ifdef TRISC_MATH
constexpr uint32_t mm_phases = to_underlying(MATH_FIDELITY) == 0 ? 1 : to_underlying(MATH_FIDELITY);
constexpr uint8_t AM_ADVANCE = ADDR_MOD_3;  // next tile: dest cr += 64, dest = cr
constexpr uint8_t AM_RESET = ADDR_MOD_6;    // last tile of the pass (or of a column): every counter cleared
constexpr uint8_t AM_PHASE = ADDR_MOD_7;    // HiFi phase end: back to the tile base, next phase

ALWI void set_addrmods() {
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(AM_ADVANCE);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(AM_RESET);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(AM_PHASE);
}

static bool pass_throttled = false;

template <uint32_t rt, uint32_t ct>
ALWI void pass_begin(uint32_t in0_cb, uint32_t in1_cb) {
    const bool thr = (*throttle_ptr % 2) != 0;
    if (!thr && throttled_mop_status != 0) {  // back from a throttled pass: stock MOP/replay + ours
        llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(in0_cb, in1_cb, 0, ct, rt);
        throttled_mop_status = 0;
        set_addrmods();
    }
    pass_throttled = thr;
    if (!thr) {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    }
}

template <uint32_t rt, uint32_t ct>
ALWI void math_call(uint32_t in0_cb, uint32_t in1_cb) {
    using W = Walk<rt, ct>;
    if (pass_throttled) {
        matmul_block_math_dynamic_throttle(in0_cb, in1_cb, 0, 0, ct, rt);
        return;
    }
    constexpr uint32_t clr_tile = W::reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B;  // streamed operand
    constexpr uint32_t clr_row = W::reuse_a ? p_setrwc::CLR_B : p_setrwc::CLR_A;   // reused operand
#pragma GCC unroll 8
    for (uint32_t t = 0; t < W::t_dim; ++t) {
#pragma GCC unroll 8
        for (uint32_t u = 0; u < W::rut_dim; ++u) {
            for (uint32_t p = 0; p + 1 < mm_phases; ++p) {
                lltt::replay(ckernel::math::replay_buf_offset, 15);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, AM_PHASE, 0);
            }
            lltt::replay(ckernel::math::replay_buf_offset, 15);
            if (u + 1 == W::rut_dim && t + 1 == W::t_dim) {
                TTI_MVMUL(clr_tile, 0, AM_RESET, 0);
            } else {
                TTI_MVMUL(clr_tile, 0, AM_ADVANCE, 0);
            }
        }
        if (t + 1 == W::t_dim) {
            TTI_SETRWC(clr_row, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
        } else {
            // end of a reuse row: release the reused operand, keep the DEST counter (= the next tile base)
            TTI_SETRWC(clr_row, 0, 0, 0, 0, 0);
        }
    }
}
#endif

// Identity copy of `ntiles` fronted partials tiles (from the read pointer + src0) into out_cb (reserved by the
// caller, at offsets dst0..), DEST-half-sized batches. Leaves unpack / math in copy mode and the packer on
// out_cb's format with L1 accumulation off.
template <uint32_t batch>
ALWI void copy_tiles(uint32_t partials_cb, uint32_t out_cb, uint32_t src0, uint32_t dst0, uint32_t ntiles) {
    for (uint32_t t = 0; t < ntiles; t += batch) {
        const uint32_t n = ntiles - t < batch ? ntiles - t : batch;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(partials_cb, src0 + t + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, out_cb, dst0 + t + i);
        }
        tile_regs_release();
    }
}

// Mixed-width N subblocks (Perf 1 round 1, perf_experiments/ragged_subblock_88core; gm_ks::NSplit): every 1-row width
// keeps reuse_a (ct >= rt), so the unpack MOP, the 15-MVMUL replay and the walk's address modifiers are
// width-independent: no re-init between widths, only the unpack / math ct_dim. RAW-LLK (extends this file's justified
// walk): the helper's matmul_block requires block_n == in1_num_subblocks * sb_w. Measured: Qwen gate_up
// 512x5120x8704 on 8 x 11 at 2 x 25 144.3 us vs 8 x 10 at 2 x 28 157.8 us; compute-only 17.07 vs 16.98 cycles per
// tile-K (1 x 4 walk).
using gm_ks::NSplit;

// One subblock pass: sb_h x W output tiles over `inner` K steps from (in0_index, in1_index), packed (L1 acc) at
// partials tile pack0 + r * row_stride + c.
template <uint32_t sb_h, uint32_t W, uint32_t row_stride, uint32_t block_n, uint32_t block_k>
ALWI void subblock_pass(
    uint32_t a_cb,
    uint32_t in1_cb,
    uint32_t partials_cb,
    uint32_t inner,
    uint32_t in0_index,
    uint32_t in1_index,
    uint32_t pack0) {
    tile_regs_acquire();
    MATH((pass_begin<sb_h, W>(a_cb, in1_cb)));
    for (uint32_t k = 0; k < inner; ++k) {
#ifndef SKIP_COMPUTE
        UNPACK((llk_unpack_AB_matmul(a_cb, in1_cb, in0_index, in1_index, W, sb_h, block_k)));
        MATH((math_call<sb_h, W>(a_cb, in1_cb)));
#endif
        in0_index++;
        in1_index += block_n;
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < sb_h; ++r) {
        for (uint32_t c = 0; c < W; ++c) {
            pack_tile<true>(r * W + c, partials_cb, pack0 + r * row_stride + c);
        }
    }
    tile_regs_release();
}

// Accumulate one (in0_num_subblocks x sb_h) x block_n block over the gm_ks K deliveries into partials_cb (fp32, packer
// L1 acc), tile row-major, row stride block_n. Waits / pops in0 and in1 per K-block; reserves the whole block in
// partials_cb before. stream_out == false: pushes it after (it ends fronted there for the epilogue). stream_out == true
// (epilogue none, the chunked finish's carve-out): see the head comment (3.); out_cb receives the block row group by
// row group (reserve / push per row group) and partials_cb ends empty. `ragged`: mixed-width 1-row subblocks (NSplit).
// Leaves packer L1 accumulation enabled (caller disables it, as with the helper).
template <
    uint32_t sb_h,
    uint32_t sb_w,
    uint32_t in0_num_subblocks,
    uint32_t in1_num_subblocks,
    uint32_t block_k,
    uint32_t num_k_blocks,
    uint32_t last_block_k,
    bool stream_out = false,
    bool ragged = false,
    uint32_t block_n_arg = in1_num_subblocks * sb_w>
ALWI void matmul_accumulate_interm(uint32_t in0_cb, uint32_t in1_cb, uint32_t partials_cb, uint32_t out_cb = 0) {
    constexpr uint32_t block_m = in0_num_subblocks * sb_h;
    constexpr uint32_t block_n = block_n_arg;
    using NS = NSplit<block_n, in1_num_subblocks, sb_w, ragged>;
    static_assert(!ragged || sb_h == 1, "ragged N subblocks: 1-row subblocks only (every width keeps reuse_a)");
    static_assert(ragged || block_n == in1_num_subblocks * sb_w);
    constexpr uint32_t block_tiles = block_m * block_n;
    constexpr uint32_t rg_tiles = sb_h * block_n;  // one row group
    constexpr uint32_t in0_block_tiles = block_m * block_k;
    constexpr uint32_t in1_block_tiles = block_k * block_n;
    constexpr uint32_t copy_batch = sb_h * sb_w;  // the walk's own DEST-half budget
    static_assert(Walk<sb_h, sb_w>::contiguous, "multi-column column walk (sb_h > sb_w > 1): use the helper");

    reconfig_data_format(in1_cb, in0_cb);  // SrcA = in1, SrcB = in0
    PACK((pack_reconfig_data_format(partials_cb)));
    matmul_block_init(in0_cb, in1_cb, /*transpose=*/0, sb_w, sb_h, block_k);
    MATH((set_addrmods()));
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_reserve_back(partials_cb, block_tiles);

    using KS = gm_ks::Sched<block_k, num_k_blocks, last_block_k>;
    for (uint32_t kb = 0; kb < KS::n; ++kb) {
        const uint32_t inner = KS::kv(kb);
        const uint32_t a_stride = gm_ks::compact_a ? inner : block_k;  // A slot row stride (tiles)
        const uint32_t a_cb = in0_cb;
        cb_wait_front(a_cb, in0_block_tiles);
        cb_wait_front(in1_cb, in1_block_tiles);
        const bool last_kb = kb == KS::n - 1;
        if (kb == 1) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        for (uint32_t m = 0; m < in0_num_subblocks; ++m) {
            // stream_out pushes row groups on the last K-block: offsets are relative to the moving write ptr
            const uint32_t pushed = (stream_out && last_kb) ? m * rg_tiles : 0;
            const uint32_t in0_index = m * sb_h * a_stride;
            for (uint32_t n = 0; n < in1_num_subblocks; ++n) {
                const uint32_t col0 = NS::offset(n);
                if (n < NS::n_first) {
                    subblock_pass<sb_h, NS::w_first, block_n, block_n, block_k>(
                        a_cb, in1_cb, partials_cb, inner, in0_index, col0, m * rg_tiles + col0 - pushed);
                } else {
                    subblock_pass<sb_h, NS::w_rest, block_n, block_n, block_k>(
                        a_cb, in1_cb, partials_cb, inner, in0_index, col0, m * rg_tiles + col0 - pushed);
                }
            }
            if constexpr (stream_out) {
                if (last_kb) {
                    cb_push_back(partials_cb, rg_tiles);
                    if (m > 0) {  // copy the previous row group, one behind the walk
                        cb_wait_front(partials_cb, rg_tiles);
                        reconfig_data_format_srca(in1_cb, partials_cb);
                        copy_init(partials_cb);
                        PACK((pack_reconfig_data_format(out_cb)));
                        PACK((llk_pack_reconfig_l1_acc(0)));
                        cb_reserve_back(out_cb, rg_tiles);
                        copy_tiles<copy_batch>(partials_cb, out_cb, 0, 0, rg_tiles);
                        cb_push_back(out_cb, rg_tiles);
                        cb_pop_front(partials_cb, rg_tiles);
                        // back to the walk
                        reconfig_data_format_srca(partials_cb, in1_cb);
                        PACK((pack_reconfig_data_format(partials_cb)));
                        PACK((llk_pack_reconfig_l1_acc(1)));
                        matmul_block_init(in0_cb, in1_cb, /*transpose=*/0, sb_w, sb_h, block_k);
                        MATH((set_addrmods()));
                    }
                }
            }
        }
        cb_pop_front(a_cb, in0_block_tiles);
        cb_pop_front(in1_cb, in1_block_tiles);
    }
    if constexpr (stream_out) {
        // the last row group: the only serialized part of the streamed copy (the others ride the last K-block).
        // PERMANENT zone (free with the profiler off); one execution per block, as the old per-block cmp_epilogue.
        // OCCUPANCY: includes the wait on the packer's last row group and the reserve on out_cb (writer drain).
        MaybeDeviceZoneScope("cmp_out_tail");
        cb_wait_front(partials_cb, rg_tiles);
        reconfig_data_format_srca(in1_cb, partials_cb);
        copy_init(partials_cb);
        PACK((pack_reconfig_data_format(out_cb)));
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_reserve_back(out_cb, rg_tiles);
        copy_tiles<copy_batch>(partials_cb, out_cb, 0, 0, rg_tiles);
        cb_push_back(out_cb, rg_tiles);
        cb_pop_front(partials_cb, rg_tiles);
    } else {
        cb_push_back(partials_cb, block_tiles);
    }
}

// Chunked finish (Perf 1 round 1, perf_experiments/out_tail_overlap) -- the epilogue-none multi-K-block walk.
// RAW-LLK (extends matmul_accumulate_interm; same bypass of compute_kernel_lib::matmul_block, head comment 1. and 3.).
// Mechanism: the partials block is laid out chunk-major (chunk n = column subblock n of every row, block_m x W_n tiles,
// row-major inside, at block_m * NS::offset(n)). Deliveries [0, n_del - L) are walked as usual (row-major subblock
// order). The last L deliveries (both operand rings hold them at once: L <= ring depth) are walked pass by pass, pass
// (n, j) = column chunk n over delivery n_del - L + j (every row subblock), in a wavefront that lags one chunk pass per
// delivery (pass (n, j) at step n + 2 j, older deliveries first within a step), so the last delivery is first needed
// two chunk passes into the phase and chunk n is final after its pass over the last delivery. Each final chunk is
// pushed and copied at once to out_cb as W_n output column units (block_m tiles each, column-major: unit c holds
// column c of every block row), which the writer / reader drain while the rest of the block multiplies. Every output
// tile still accumulates its deliveries in K order (DEST per delivery, packer L1 acc across them): bit-identical to the
// row-major walk on the same schedule. Ring slots: delivery j of the last L sits at ring slot (slot0 + j) % depth; a
// wrapped slot is passed as the (mod 2^32) negative tile offset from the read pointer (the unpacker's address
// arithmetic is 32-bit; verified on device).
// Measured (8 x 10 split, Qwen gate_up 512x5120x8704, bf16 x bfp4 LoFi): 158.7 -> 150.9 us whole op, 143.0 -> 127.6
// us with B's DRAM reads stubbed; text-encoder 512x16384x5120 (bfp8) 429.6 -> 398.7 us. Wavefront lag 0 / 2 / 3 and
// copying one chunk behind the walk measured slower (perf_experiments/out_tail_overlap/results.txt).
// `seq`: deliveries consumed so far by this kernel (the operand rings' read slot), advanced here.
template <
    uint32_t sb_h,
    uint32_t sb_w,
    uint32_t in0_num_subblocks,
    uint32_t in1_num_subblocks,
    uint32_t block_k,
    uint32_t num_k_blocks,
    uint32_t last_block_k,
    uint32_t L,
    uint32_t depth_a,
    uint32_t depth_b,
    bool mixed = false,
    uint32_t block_n_arg = in1_num_subblocks * sb_w>
ALWI void matmul_accumulate_chunked(
    uint32_t in0_cb, uint32_t in1_cb, uint32_t partials_cb, uint32_t out_cb, uint32_t& seq) {
    constexpr uint32_t block_m = in0_num_subblocks * sb_h;
    constexpr uint32_t block_n = block_n_arg;
    using NS = NSplit<block_n, in1_num_subblocks, sb_w, mixed>;
    static_assert(!mixed || sb_h == 1, "mixed-width N subblocks: 1-row subblocks only");
    static_assert(mixed || block_n == in1_num_subblocks * sb_w);
    constexpr uint32_t block_tiles = block_m * block_n;
    constexpr uint32_t in0_block_tiles = block_m * block_k;
    constexpr uint32_t in1_block_tiles = block_k * block_n;
    constexpr uint32_t copy_batch = sb_h * sb_w;  // the walk's own DEST-half budget
    using KS = gm_ks::Sched<block_k, num_k_blocks, last_block_k>;
    constexpr uint32_t n_del = KS::n;
    constexpr uint32_t Le = L < n_del ? L : n_del;
    constexpr uint32_t split = n_del - Le;
    constexpr uint32_t C = in1_num_subblocks;
    constexpr uint32_t step = 2;  // wavefront lag: one chunk pass per delivery
    constexpr uint32_t T = C + (Le - 1) * step;
    static_assert(Walk<sb_h, sb_w>::contiguous, "multi-column column walk (sb_h > sb_w > 1): use the helper");
    static_assert(!gm_ks::compact_a, "chunked finish: A slots keep the block_k row stride");
    static_assert(Le >= 1 && Le <= depth_a && Le <= depth_b, "the last L deliveries must fit both rings at once");

    reconfig_data_format(in1_cb, in0_cb);  // SrcA = in1, SrcB = in0
    PACK((pack_reconfig_data_format(partials_cb)));
    matmul_block_init(in0_cb, in1_cb, /*transpose=*/0, sb_w, sb_h, block_k);
    MATH((set_addrmods()));
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_reserve_back(partials_cb, block_tiles);

    // Subblock (m, n) over `inner` K steps from (in0_index, in1_index), packed chunk-major (base = partials tiles
    // already pushed: the pack index is relative to the moving write pointer).
    auto pass = [&](uint32_t m, uint32_t n, uint32_t inner, uint32_t in0_index, uint32_t in1_index, uint32_t base) {
        const uint32_t pack0 = block_m * NS::offset(n) + m * sb_h * NS::width(n) - base;
        if (n < NS::n_first) {
            subblock_pass<sb_h, NS::w_first, NS::w_first, block_n, block_k>(
                in0_cb, in1_cb, partials_cb, inner, in0_index, in1_index, pack0);
        } else {
            subblock_pass<sb_h, NS::w_rest, NS::w_rest, block_n, block_k>(
                in0_cb, in1_cb, partials_cb, inner, in0_index, in1_index, pack0);
        }
    };

    // ---- deliveries [0, split): the plain row-major subblock walk, packed chunk-major ----
    for (uint32_t kb = 0; kb < split; ++kb) {
        const uint32_t inner = KS::kv(kb);
        cb_wait_front(in0_cb, in0_block_tiles);
        cb_wait_front(in1_cb, in1_block_tiles);
        if (kb == 1) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        for (uint32_t m = 0; m < in0_num_subblocks; ++m) {
            for (uint32_t n = 0; n < C; ++n) {
                pass(m, n, inner, m * sb_h * block_k, NS::offset(n), 0);
            }
        }
        cb_pop_front(in0_cb, in0_block_tiles);
        cb_pop_front(in1_cb, in1_block_tiles);
        ++seq;
    }

    // ---- the last Le deliveries: chunk by chunk, each chunk final in turn ----
    const uint32_t a_slot0 = seq % depth_a, b_slot0 = seq % depth_b;
    uint32_t a_off[Le], b_off[Le];
    for (uint32_t j = 0; j < Le; ++j) {
        // (mod 2^32: a wrapped slot is a negative offset from the read pointer)
        a_off[j] = (((a_slot0 + j) % depth_a) - a_slot0) * in0_block_tiles;
        b_off[j] = (((b_slot0 + j) % depth_b) - b_slot0) * in1_block_tiles;
    }
    bool acc_on = split > 1;  // L1 acc state left by the plain phase (on from kb == 1)
    uint32_t waited = 0, pushed = 0;
    // Chunk n (final, fronted in partials_cb) -> W output column units in out_cb, then back to the walk.
    auto copy_chunk = [&](uint32_t n) {
        MaybeDeviceZoneScope("cmp_chunk_copy");
        const uint32_t W = NS::width(n);
        const uint32_t tiles = block_m * W;
        cb_wait_front(partials_cb, tiles);
        reconfig_data_format_srca(in1_cb, partials_cb);
        copy_init(partials_cb);
        PACK((pack_reconfig_data_format(out_cb)));
        PACK((llk_pack_reconfig_l1_acc(0)));
        for (uint32_t c = 0; c < W; ++c) {
            cb_reserve_back(out_cb, block_m);
            for (uint32_t i0 = 0; i0 < block_m; i0 += copy_batch) {
                const uint32_t cnt = block_m - i0 < copy_batch ? block_m - i0 : copy_batch;
                tile_regs_acquire();
                for (uint32_t i = 0; i < cnt; ++i) {
                    copy_tile(partials_cb, (i0 + i) * W + c, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < cnt; ++i) {
                    pack_tile<true>(i, out_cb, i0 + i);
                }
                tile_regs_release();
            }
            cb_push_back(out_cb, block_m);
        }
        cb_pop_front(partials_cb, tiles);
        reconfig_data_format_srca(partials_cb, in1_cb);
        PACK((pack_reconfig_data_format(partials_cb)));
        PACK((llk_pack_reconfig_l1_acc(acc_on ? 1 : 0)));
        matmul_block_init(in0_cb, in1_cb, /*transpose=*/0, sb_w, sb_h, block_k);
        MATH((set_addrmods()));
    };
    // PERMANENT zone (free with the profiler off): the chunked phase, once per block. OCCUPANCY: includes the waits on
    // the last deliveries and the copies (cmp_chunk_copy, which include the reserve on out_cb: writer back-pressure).
    MaybeDeviceZoneScope("cmp_finish");
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t jj = 0; jj < Le; ++jj) {
            const uint32_t j = Le - 1 - jj;  // older deliveries' passes first within a step
            if (t < j * step || t - j * step >= C) {
                continue;
            }
            const uint32_t n = t - j * step;
            if (j + 1 > waited) {
                cb_wait_front(in0_cb, (j + 1) * in0_block_tiles);
                cb_wait_front(in1_cb, (j + 1) * in1_block_tiles);
                waited = j + 1;
            }
            {
                const uint32_t kb = split + j;
                const bool want_acc = kb > 0;
                if (want_acc != acc_on) {
                    PACK((llk_pack_reconfig_l1_acc(want_acc ? 1 : 0)));
                    acc_on = want_acc;
                }
                const uint32_t inner = KS::kv(kb);
                for (uint32_t m = 0; m < in0_num_subblocks; ++m) {
                    pass(m, n, inner, a_off[j] + m * sb_h * block_k, b_off[j] + NS::offset(n), pushed);
                }
                if (j == Le - 1) {
                    cb_push_back(partials_cb, block_m * NS::width(n));  // chunk n is final (chunks complete in order)
                    pushed += block_m * NS::width(n);
                }
            }
            if (j == Le - 1) {
                copy_chunk(n);
            }
        }
    }
    cb_pop_front(in0_cb, Le * in0_block_tiles);
    cb_pop_front(in1_cb, Le * in1_block_tiles);
    seq += Le;
}

}  // namespace kw
