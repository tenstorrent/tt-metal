// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Perf 1 graduation from perf_experiments/matmul_kwalk_efficiency (focus whole op 466.3 -> 441.5 us, bit-identical);
// tournament 2 extension from perf_experiments/t2_raw_kwalk_hxw (sb_h x sb_w subblocks + streamed epilogue-none copy).
// kw::matmul_accumulate_interm -- the K-walk of g1_minimal_matmul_split's matmul_accumulate_block for the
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
//  3. stream_out (epilogue none): the last K-block pushes the partials row group by row group and the identity
//     copy (copy_tile -> pack_tile, the same numerics as the CopyTile -> PackTile chain) moves each fronted row
//     group to the output CB one row group behind the walk, so the output leaves during the last K-block instead
//     of after the walk. The helper has no "accumulate in an L1 partials block, emit per row group on the last
//     K-block" mode (its Out target re-loads the partials into DEST per subblock, with a reconfig + copy init +
//     matmul re-init per subblock). Bit-identical to the walk + the whole-block identity copy.
//     Measured whole op (text-encoder MLP gate 512x5120x16384, bf16 x bfp8, HiFi2): 404.1 -> 379.3 us.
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
#include "ttnn/cpp/ttnn/kernel_lib/sfpu_activation_helpers.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/tail_drain_overlap/kernels/g1_minimal_matmul_split_kschedule.hpp"

#ifndef GM_RG_SKEW
#define GM_RG_SKEW 0
#endif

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

// Refinement 3 (column clip): the 1 x w tail subblock of a row walk, w in [1, W] chosen at run time (W = sb_w - 1).
// Every 1 x w walk is a reuse-A row walk, the same replay / clear pattern as the 1 x sb_w passes around it.
template <uint32_t W>
ALWI void math_tail(uint32_t w, uint32_t in0_cb, uint32_t in1_cb) {
    if constexpr (W > 0) {
        if (w == W) {
            math_call<1, W>(in0_cb, in1_cb);
        } else {
            math_tail<W - 1>(w, in0_cb, in1_cb);
        }
    }
}
#endif

struct DefaultIn0 {
    ALWI uint32_t operator()(uint32_t /*kb*/, uint32_t in0_cb) const { return in0_cb; }
};
struct NoPostKBlock {
    ALWI void operator()(uint32_t, uint32_t, bool) const {}
};

// Identity copy of `ntiles` fronted partials tiles (from the read pointer + src0) into out_cb (reserved by the
// caller, at offsets dst0..), DEST-half-sized batches. Leaves unpack / math in copy mode and the packer on
// out_cb's format with L1 accumulation off. `Act` (Refinement 1: the epilogue-none GELU) runs on the packer thread
// before the pack, as matmul_block's Activation slot does; its init is the caller's (boot).
template <uint32_t batch, typename Act = compute_kernel_lib::NoneActivation>
ALWI void copy_tiles(uint32_t partials_cb, uint32_t out_cb, uint32_t src0, uint32_t dst0, uint32_t ntiles) {
    for (uint32_t t = 0; t < ntiles; t += batch) {
        const uint32_t n = ntiles - t < batch ? ntiles - t : batch;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(partials_cb, src0 + t + i, i);
        }
        tile_regs_commit();
        if constexpr (Act::activation != KernelActivation::NONE) {
            compute_kernel_lib::apply_activation_from_pack<Act::activation, Act::param0, Act::param1, Act::param2>(n);
        } else {
            tile_regs_wait();
        }
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, out_cb, dst0 + t + i);
        }
        tile_regs_release();
    }
}

// Accumulate one (in0_num_subblocks x sb_h) x (in1_num_subblocks x sb_w) block over the gm_ks K deliveries into
// partials_cb (fp32, packer L1 acc), tile row-major, row stride block_n. Waits / pops in0 and in1 per K-block;
// reserves the whole block in partials_cb before. stream_out == false: pushes it after (it ends fronted there
// for the epilogue). stream_out == true (epilogue none): see the head comment (3.); out_cb receives the
// block row group by row group (reserve / push per row group) and partials_cb ends empty.
// Leaves packer L1 accumulation enabled (caller disables it, as with the helper).
// n_cols (Refinement 3, column clip): the block's valid columns (default: all). Only they are computed: the
// subblocks wholly past them are skipped and, on a row walk (sb_h == 1), the straddling one runs as a 1 x tail
// subblock; a multi-row walk computes the straddling subblock whole. The skipped columns of cb_partials / out_cb are
// left unwritten (garbage) -- the caller's consumers must drop them (the writer writes only a block's valid columns).
// The CB protocol (waits, pops, reserves, pushes, row-group sizes) is unchanged.
template <
    uint32_t sb_h,
    uint32_t sb_w,
    uint32_t in0_num_subblocks,
    uint32_t in1_num_subblocks,
    uint32_t block_k,
    uint32_t num_k_blocks,
    uint32_t last_block_k,
    bool stream_out = false,
    typename In0SourceFn = DefaultIn0,
    typename PostKBlockFn = NoPostKBlock,
    typename Act = compute_kernel_lib::NoneActivation>  // stream_out: the identity copy's packer activation
ALWI void matmul_accumulate_interm(
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t partials_cb,
    uint32_t out_cb = 0,
    In0SourceFn in0_source = {},
    PostKBlockFn post_k_block = {},
    uint32_t n_cols = in1_num_subblocks * sb_w) {
    constexpr uint32_t block_m = in0_num_subblocks * sb_h;
    constexpr uint32_t block_n = in1_num_subblocks * sb_w;
    constexpr uint32_t block_tiles = block_m * block_n;
    constexpr uint32_t rg_tiles = sb_h * block_n;  // one row group
    constexpr uint32_t in0_block_tiles = block_m * block_k;
    constexpr uint32_t in1_block_tiles = block_k * block_n;
    constexpr uint32_t copy_batch = sb_h * sb_w;  // the walk's own DEST-half budget
    static_assert(Walk<sb_h, sb_w>::contiguous, "multi-column column walk (sb_h > sb_w > 1): use the helper");
    // Column clip: full subblocks, then (row walk only) the 1 x n_tail subblock.
    const uint32_t n_tail = sb_h == 1 ? n_cols % sb_w : 0;
    const uint32_t n_full = sb_h == 1 ? n_cols / sb_w : (n_cols + sb_w - 1) / sb_w;

    reconfig_data_format(in1_cb, in0_cb);  // SrcA = in1, SrcB = in0
    PACK((pack_reconfig_data_format(partials_cb)));
    matmul_block_init(in0_cb, in1_cb, /*transpose=*/0, sb_w, sb_h, block_k);
    MATH((set_addrmods()));
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_reserve_back(partials_cb, block_tiles);

    using KS = gm_ks::Sched<block_k, num_k_blocks, last_block_k>;
    // perf_experiments/tail_drain_overlap (b): skewed row-group-major window over the last two deliveries.
    // Delivery n-2: only row groups [0, skew) before delivery n-1 is waited; then both slots fronted, row group m
    // accumulates (m >= skew: n-2's K, then) n-1's K in one DEST pass and is streamed out. Row groups become final
    // ~skew row-group-units earlier than with the plain last-delivery stream.
    constexpr uint32_t skew = GM_RG_SKEW;
    constexpr bool skewed = stream_out && skew > 0 && skew < in0_num_subblocks && KS::n >= 3;
    // One subblock's K accumulation from a fronted delivery (a_off / b_off: its slot's tile offset from the read
    // pointers; w: sb_w, or the column-clip tail width).
    [[maybe_unused]] auto acc_k =
        [&](uint32_t a_off, uint32_t b_off, uint32_t inner, uint32_t a_stride, uint32_t m, uint32_t col, uint32_t w) {
            uint32_t in0_index = a_off + m * sb_h * a_stride;
            uint32_t in1_index = b_off + col;
            for (uint32_t k = 0; k < inner; ++k) {
#ifndef SKIP_COMPUTE
                UNPACK((llk_unpack_AB_matmul(in0_cb, in1_cb, in0_index, in1_index, w, sb_h, block_k)));
                if constexpr (sb_h == 1 && sb_w > 1) {
                    if (w != sb_w) {
                        MATH((math_tail<sb_w - 1>(w, in0_cb, in1_cb)));
                    } else {
                        MATH((math_call<sb_h, sb_w>(in0_cb, in1_cb)));
                    }
                } else {
                    MATH((math_call<sb_h, sb_w>(in0_cb, in1_cb)));
                }
#endif
                in0_index++;
                in1_index += block_n;
            }
        };
    // Pack one subblock (w columns) at partials offset base (relative to the moving write pointer).
    [[maybe_unused]] auto pack_sb = [&](uint32_t base, uint32_t w) {
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t r = 0; r < sb_h; ++r) {
            for (uint32_t c = 0; c < w; ++c) {
                pack_tile<true>(r * w + c, partials_cb, base + r * block_n + c);
            }
        }
        tile_regs_release();
    };
    // Streamed copy of the previous row group (one behind the walk), back to the walk after.
    [[maybe_unused]] auto stream_prev = [&]() {
        cb_wait_front(partials_cb, rg_tiles);
        reconfig_data_format_srca(in1_cb, partials_cb);
        copy_init(partials_cb);
        PACK((pack_reconfig_data_format(out_cb)));
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_reserve_back(out_cb, rg_tiles);
        copy_tiles<copy_batch, Act>(partials_cb, out_cb, 0, 0, rg_tiles);
        cb_push_back(out_cb, rg_tiles);
        cb_pop_front(partials_cb, rg_tiles);
        reconfig_data_format_srca(partials_cb, in1_cb);
        PACK((pack_reconfig_data_format(partials_cb)));
        PACK((llk_pack_reconfig_l1_acc(1)));
        matmul_block_init(in0_cb, in1_cb, /*transpose=*/0, sb_w, sb_h, block_k);
        MATH((set_addrmods()));
    };
    for (uint32_t kb = 0; kb < KS::n; ++kb) {
        if constexpr (skewed) {
            if (kb == KS::n - 2) {
                // pre-phase: row groups [0, skew) of delivery n-2; its slots stay fronted (no pop)
                const uint32_t inner = KS::kv(kb);
                const uint32_t a_stride = gm_ks::compact_a ? inner : block_k;
                cb_wait_front(in0_cb, in0_block_tiles);
                cb_wait_front(in1_cb, in1_block_tiles);
                if (kb == 1) {
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
                for (uint32_t m = 0; m < skew; ++m) {
                    for (uint32_t n = 0; n < n_full; ++n) {
                        tile_regs_acquire();
                        MATH((pass_begin<sb_h, sb_w>(in0_cb, in1_cb)));
                        acc_k(0, 0, inner, a_stride, m, n * sb_w, sb_w);
                        pack_sb(m * rg_tiles + n * sb_w, sb_w);
                    }
                    if constexpr (sb_h == 1 && sb_w > 1) {
                        if (n_tail != 0) {
                            tile_regs_acquire();
                            MATH((pass_begin<sb_h, sb_w>(in0_cb, in1_cb)));
                            acc_k(0, 0, inner, a_stride, m, n_full * sb_w, n_tail);
                            pack_sb(m * rg_tiles + n_full * sb_w, n_tail);
                        }
                    }
                }
                continue;
            }
            if (kb == KS::n - 1) {
                const uint32_t kv1 = KS::kv(kb - 1), kv2 = KS::kv(kb);
                const uint32_t as1 = gm_ks::compact_a ? kv1 : block_k, as2 = gm_ks::compact_a ? kv2 : block_k;
                cb_wait_front(in0_cb, 2 * in0_block_tiles);
                cb_wait_front(in1_cb, 2 * in1_block_tiles);
                // delivery n-1's slot: one slot past n-2's, wrapped at the ring end (uint32 wrap of the index)
                uint32_t off_a = in0_block_tiles, off_b = in1_block_tiles;
                UNPACK(({
                    const auto& ia = get_local_cb_interface(get_operand_id(in0_cb));
                    if (ia.fifo_rd_ptr + in0_block_tiles * ia.fifo_page_size >= ia.fifo_limit) {
                        off_a -= ia.fifo_size / ia.fifo_page_size;
                    }
                    const auto& ib = get_local_cb_interface(get_operand_id(in1_cb));
                    if (ib.fifo_rd_ptr + in1_block_tiles * ib.fifo_page_size >= ib.fifo_limit) {
                        off_b -= ib.fifo_size / ib.fifo_page_size;
                    }
                }));
                for (uint32_t m = 0; m < in0_num_subblocks; ++m) {
                    const uint32_t pushed = m * rg_tiles;
                    for (uint32_t n = 0; n < n_full; ++n) {
                        tile_regs_acquire();
                        MATH((pass_begin<sb_h, sb_w>(in0_cb, in1_cb)));
                        if (m >= skew) {
                            acc_k(0, 0, kv1, as1, m, n * sb_w, sb_w);
                        }
                        acc_k(off_a, off_b, kv2, as2, m, n * sb_w, sb_w);
                        pack_sb(m * rg_tiles + n * sb_w - pushed, sb_w);
                    }
                    if constexpr (sb_h == 1 && sb_w > 1) {
                        if (n_tail != 0) {
                            tile_regs_acquire();
                            MATH((pass_begin<sb_h, sb_w>(in0_cb, in1_cb)));
                            if (m >= skew) {
                                acc_k(0, 0, kv1, as1, m, n_full * sb_w, n_tail);
                            }
                            acc_k(off_a, off_b, kv2, as2, m, n_full * sb_w, n_tail);
                            pack_sb(m * rg_tiles + n_full * sb_w - pushed, n_tail);
                        }
                    }
                    cb_push_back(partials_cb, rg_tiles);
                    if (m > 0) {
                        stream_prev();
                    }
                }
                cb_pop_front(in0_cb, 2 * in0_block_tiles);
                cb_pop_front(in1_cb, 2 * in1_block_tiles);
                post_k_block(kb - 1, KS::n, false);
                post_k_block(kb, KS::n, true);
                break;
            }
        }
        const uint32_t inner = KS::kv(kb);
        const uint32_t a_stride = gm_ks::compact_a ? inner : block_k;  // A slot row stride (tiles)
        const uint32_t a_cb = in0_source(kb, in0_cb);
        const bool last_kb = kb == KS::n - 1;
        cb_wait_front(a_cb, in0_block_tiles);
        cb_wait_front(in1_cb, in1_block_tiles);
        if (kb == 1) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        for (uint32_t m = 0; m < in0_num_subblocks; ++m) {
            for (uint32_t n = 0; n < n_full; ++n) {
                tile_regs_acquire();
                MATH((pass_begin<sb_h, sb_w>(in0_cb, in1_cb)));
                uint32_t in0_index = m * sb_h * a_stride;
                uint32_t in1_index = n * sb_w;
                for (uint32_t k = 0; k < inner; ++k) {
#ifndef SKIP_COMPUTE
                    UNPACK((llk_unpack_AB_matmul(a_cb, in1_cb, in0_index, in1_index, sb_w, sb_h, block_k)));
                    MATH((math_call<sb_h, sb_w>(in0_cb, in1_cb)));
#endif
                    in0_index++;
                    in1_index += block_n;
                }
                tile_regs_commit();
                tile_regs_wait();
                // stream_out pushes row groups on the last K-block: offsets are relative to the moving write ptr
                const uint32_t pushed = (stream_out && last_kb) ? m * rg_tiles : 0;
                const uint32_t col_base = m * rg_tiles + n * sb_w - pushed;
                for (uint32_t r = 0; r < sb_h; ++r) {
                    for (uint32_t c = 0; c < sb_w; ++c) {
                        pack_tile<true>(r * sb_w + c, partials_cb, col_base + r * block_n + c);
                    }
                }
                tile_regs_release();
            }
            if constexpr (sb_h == 1 && sb_w > 1) {
                if (n_tail != 0) {  // the straddling subblock: 1 x n_tail (reuse-A row walk, unpack MOP ct = n_tail)
                    tile_regs_acquire();
                    MATH((pass_begin<sb_h, sb_w>(in0_cb, in1_cb)));
                    uint32_t in0_index = m * a_stride;
                    uint32_t in1_index = n_full * sb_w;
                    for (uint32_t k = 0; k < inner; ++k) {
#ifndef SKIP_COMPUTE
                        UNPACK((llk_unpack_AB_matmul(a_cb, in1_cb, in0_index, in1_index, n_tail, 1, block_k)));
                        MATH((math_tail<sb_w - 1>(n_tail, in0_cb, in1_cb)));
#endif
                        in0_index++;
                        in1_index += block_n;
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    const uint32_t pushed = (stream_out && last_kb) ? m * rg_tiles : 0;
                    const uint32_t col_base = m * rg_tiles + n_full * sb_w - pushed;
                    for (uint32_t c = 0; c < n_tail; ++c) {
                        pack_tile<true>(c, partials_cb, col_base + c);
                    }
                    tile_regs_release();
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
                        copy_tiles<copy_batch, Act>(partials_cb, out_cb, 0, 0, rg_tiles);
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
        post_k_block(kb, KS::n, last_kb);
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
        copy_tiles<copy_batch, Act>(partials_cb, out_cb, 0, 0, rg_tiles);
        cb_push_back(out_cb, rg_tiles);
        cb_pop_front(partials_cb, rg_tiles);
    } else {
        cb_push_back(partials_cb, block_tiles);
    }
}

}  // namespace kw
