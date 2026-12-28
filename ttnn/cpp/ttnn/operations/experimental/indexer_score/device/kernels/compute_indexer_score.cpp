// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute for indexer_score. Per work unit (QC q-rows x KC k-cols), per output plane:
//   acc = sum (or MSA max) over heads of act(q[h]@k^T)*w[h], causal mask, then untilize or pool.
//   act = relu when apply_relu, else identity (raw dot). Each output plane reduces one head group.
//   The gate is folded into a resident bf16 copy of q once per group.

#include "indexer_score_runtime_args.hpp"

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#ifdef TRISC_PACK
#include "ckernel_sfpu_binary_max_min.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#endif
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reduce.h"
#include "api/compute/reduce_custom.h"     // block-max-pool: batched reduce_block_max_row (scaler-resident)
#include "api/dataflow/circular_buffer.h"  // Device 2.0 CircularBuffer wrapper (cb ops)
#include "indexer_score_metadata.hpp"

#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "indexer_score_common.hpp"  // shared CB indices, compile-time dims, work-unit walk
#include "block_maxima_pool.hpp"
#include "pack_row_select.hpp"

// Shard-major physical -> logical causal mapping (fused ring only).
constexpr bool shard_block_cyclic = fused_ring_enabled && get_named_compile_time_arg_val("block_cyclic") != 0;
constexpr uint32_t shard_chunk_local = get_named_compile_time_arg_val("block_cyclic_run");
constexpr uint32_t shard_key_stripes = get_named_compile_time_arg_val("key_stripes");
constexpr uint32_t shard_physical_sp = get_named_compile_time_arg_val("physical_sp");
// Metadata-derived causal values arrive through a reader-produced mailbox because compute cannot issue
// NoC reads.
constexpr bool chunk_start_from_metadata = get_named_compile_time_arg_val("metadata_mode") != 0;
constexpr uint32_t cb_meta_derived = get_named_compile_time_arg_val("cb_meta_derived");
static_assert(!reduce_max || (!apply_relu && 2 * k_cols_per_pass <= 8));

// ---------------------------------------------------------------------------------------------------
// Gated q: the gate is folded into a bf16 copy of q once per group (cb_q_gated), so no pass multiplies by w.
//  - no relu: (w q).k = w (q.k). Sum heads in the packer (gated_row_to_acc) or keep a running
//    maximum in DEST.
//  - relu: the reader stores |w| and each (q tile-row, head)'s negative-w rows; relu(|w| x) = |w| relu(x),
//    so the packer relu-packs each matmul pass straight into two L1-accumulated sums: positive-w rows into
//    cb_qk[0, KC), negative-w rows into cb_qk[KC, 2 * KC), the other rows zeroed by row-select packing
//    (packer_gate_row). The score is their difference (combine_gate_sums).
// ---------------------------------------------------------------------------------------------------

// Negative-w rows per (q tile-row, head) of the resident group, from the reader's gate sign tile.
uint32_t gate_negative_rows[apply_relu ? q_tiles_per_unit : 1][apply_relu ? num_heads : 1];
static_assert(!apply_relu || q_tiles_per_unit * num_heads <= 512, "gate sign tile holds 512 (q row, head) words");

/** Once per group: cb_q_gated = w * q (|w| * q with relu; bf16, per query row), and load the gate signs. */
inline void fold_gate_into_q() {
    CircularBuffer q(cb_q);
    CircularBuffer w(cb_w);
    CircularBuffer q_gated(cb_q_gated);
    q.wait_front(q_group_tiles);
    w.wait_front(w_group_tiles);
    if constexpr (apply_relu) {
        for (uint32_t r = 0; r < q_tiles_per_unit; ++r) {
            for (uint32_t head = 0; head < num_heads; ++head) {
                gate_negative_rows[r][head] = read_tile_value(cb_w, w_sign_tile, r * num_heads + head);
            }
        }
    }
    q_gated.reserve_back(q_group_tiles);
    pack_relu_config(ReluConfig::none());
    pack_reconfig_l1_acc(0);
    // All heads are resident, so grid row r * num_heads + head is both q's (q_row, head) row of head_dim_tiles
    // tiles and that row's gate tile in cb_w.
    namespace ckl = compute_kernel_lib;
    DataflowBuffer q_dfb(cb_q), w_dfb(cb_w), q_gated_dfb(cb_q_gated);
    ckl::eltwise_chain(
        ckl::IterationShape::grid(q_tiles_per_unit * num_heads, head_dim_tiles).block_size(head_dim_tiles),
        ckl::BinaryFpu<
            ckl::BinaryFpuOp::Mul,
            ckl::input(cb_q, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::InputTileMapping::Block),
            ckl::input(
                cb_w, ckl::BroadcastDim::Col, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::InputTileMapping::Col)>{
            q_dfb, w_dfb},
        ckl::PackTile<ckl::output(
            cb_q_gated,
            ckl::ReservePolicy::None,
            ckl::PushPolicy::None,
            ckl::DataFormatReconfig::Enabled,
            ckl::TileAddressing::Offset)>{q_gated_dfb, 0u});
    q_gated.push_back(q_group_tiles);
    q_gated.wait_front(q_group_tiles);
}

/** Matmul setup for gated q (srcB) against the k chunk (srcA), one head x k_cols_per_pass columns per pass. */
inline void gated_matmul_init(uint32_t pack_cb) {
    reconfig_data_format(cb_k, cb_q_gated);  // matmul: srcA <- k (in1), srcB <- q (in0)
    pack_reconfig_data_format(pack_cb);
    pack_reconfig_l1_acc(0);
    matmul_block_init<true /*row_mop*/>(
        cb_q_gated, cb_k, 1 /*transpose k*/, k_cols_per_pass /*ct_dim*/, 1 /*rt_dim*/, head_dim_tiles /*kt_dim*/);
}

/** DEST += gated q (row r, head) . k columns [c0, + k_cols_per_pass)^T. */
inline void gated_matmul_pass(uint32_t r, uint32_t head, uint32_t c0, uint32_t dst = 0) {
    matmul_block_k<true /*row_mop*/>(
        cb_q_gated,
        cb_k,
        (r * num_heads + head) * head_dim_tiles,
        k_chunk_tile(c0, 0),
        dst,
        1 /*transpose k*/,
        k_cols_per_pass,
        1,
        head_dim_tiles,
        head_dim_tiles /*k_steps*/,
        k_tiles_per_unit /*in1_k_stride*/);
}

// Matmul accumulates into DEST. Clear only the scratch tiles after SFPU has read them.
// On Blackhole CLR_16 selects the bank from the DEST offset. Keep it at the bank base and
// use bank-relative face indices with zero advance (ADDR_MOD_7) to avoid crossing banks (#53693).
inline void clear_head_scratch() {
#ifdef TRISC_MATH
    using namespace ckernel;
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    for (uint32_t face = 4 * k_cols_per_pass; face < 8 * k_cols_per_pass; ++face) {
        TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, face);
    }
#endif
}

// PACK runs the SFPU on the committed half while MATH works on the other.
// Extend tile_regs_wait to cover the SFPU and its address setup. On intermediate
// heads return the half without clearing it so the next matmul can reuse scratch.
inline void max_on_pack(bool last) {
#ifdef TRISC_PACK
    using namespace ckernel;
    TTI_SEMWAIT(p_stall::STALL_THREAD, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    for (uint32_t i = 0; i < k_cols_per_pass; ++i) {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binary_max_min, (true), i, k_cols_per_pass + i, i, VectorMode::RC);
    }
    if (last) {
        TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
    } else {
        TTI_STALLWAIT(p_stall::STALL_SYNC | p_stall::STALL_TDMA, p_stall::WAIT_SFPU);
        _llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false /* clear_dest */>();
    }
#endif
}

// Pair consecutive matmul passes in the output plane. A pair can span two q rows or
// two strips of one row. Each pass keeps its own DEST half until its last head.
inline void max_group_to_acc(uint32_t head_base) {
    constexpr uint32_t passes_per_row = k_tiles_per_unit / k_cols_per_pass;
    constexpr uint32_t passes = q_tiles_per_unit * passes_per_row;
    pack_relu_config(ReluConfig::none());
    gated_matmul_init(cb_acc_strip);
    PACK(SFPU_BINARY_INIT_FN(max, ckernel::sfpu::binary_max_min_init, (true)));
    for (uint32_t base = 0; base < passes; base += 2) {
        for (uint32_t h = 1; h < reduce_heads; ++h) {
            const bool last = h + 1 == reduce_heads;
            for (uint32_t pass = base; pass < base + 2; ++pass) {
                tile_regs_acquire();
                if (passes % 2 != 0 && pass == passes) {
                    // Rotate past the unused half so the next head sees the same running max.
                    tile_regs_commit();
                    tile_regs_wait();
                    tile_regs_release();
                    continue;
                }
                const uint32_t row = pass / passes_per_row;
                const uint32_t col = (pass % passes_per_row) * k_cols_per_pass;
                if (h == 1) {
                    gated_matmul_pass(row, head_base, col);  // Seed with head zero, even if all scores are negative.
                } else {
                    clear_head_scratch();
                }
                gated_matmul_pass(row, head_base + h, col, k_cols_per_pass);
                tile_regs_commit();
                max_on_pack(last);
                if (last) {
                    for (uint32_t i = 0; i < k_cols_per_pass; ++i) {
                        pack_tile<true>(i, cb_acc_strip, pass * k_cols_per_pass + i);
                    }
                    tile_regs_release();
                }
            }
        }
    }
    reconfig_data_format_srca(cb_k, cb_mask);
}

/** No relu: acc_cb[slot_base + c] = sum over heads [head_base, +reduce_heads) of gated q . k^T (head 0
 *  overwrites, later heads L1-accumulate). */
inline void gated_row_to_acc(uint32_t r, uint32_t head_base, uint32_t slot_base) {
    pack_relu_config(ReluConfig::none());
    gated_matmul_init(cb_acc_strip);
    for (uint32_t hl = 0; hl < reduce_heads; ++hl) {
        if (hl == 1) {
            pack_reconfig_l1_acc(1);
        }
        for (uint32_t c0 = 0; c0 < k_tiles_per_unit; c0 += k_cols_per_pass) {
            tile_regs_acquire();
            gated_matmul_pass(r, head_base + hl, c0);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < k_cols_per_pass; ++i) {
                PACK((llk_matmul_pack<DST_ACCUM_MODE, true /*out_of_order*/, PackMode::Default>(
                    i, cb_acc_strip, 1, slot_base + c0 + i)));
            }
            tile_regs_release();
        }
    }
    pack_reconfig_l1_acc(0);
    // The mask stamps copy a bf16 tile through srcA.
    reconfig_data_format_srca(cb_k, cb_mask);
}

/** Relu: matmul q-row r's heads [head_base, +reduce_heads) against the k chunk, relu-packing each pass's
 *  positive-w rows into cb_qk[0, KC) and negative-w rows into cb_qk[KC, 2 * KC) (head 0 overwrites, later
 *  heads L1-accumulate). */
inline void packer_gate_row(uint32_t r, uint32_t head_base) {
    constexpr uint32_t all_rows = 0xFFFFFFFFu;
    CircularBuffer qk(cb_qk);
    gated_matmul_init(cb_qk);
    pack_relu_config(ReluConfig::zero());
    pack_row_select_init();
    qk.reserve_back(2 * k_tiles_per_unit);
    // Side 0 keeps positive-w rows (packs into cb_qk[0, KC)), side 1 negative-w rows (cb_qk[KC, 2 * KC)).
    uint32_t side_in_use = 0;  // pack_row_select_init selects side 0
    uint32_t loaded_negative_rows = 0;
    for (uint32_t hl = 0; hl < reduce_heads; ++hl) {
        if (hl == 1) {
            pack_reconfig_l1_acc(1);
        }
        const uint32_t head = head_base + hl;
        const uint32_t negative_rows = gate_negative_rows[r][head];
        if (hl == 0 || negative_rows != loaded_negative_rows) {
            pack_row_select_load(negative_rows);
            loaded_negative_rows = negative_rows;
        }
        // Head 0 writes both sums whole (zero rows included); later heads skip an empty side.
        const bool pack_side[2] = {hl == 0 || negative_rows != all_rows, hl == 0 || negative_rows != 0};
        for (uint32_t c0 = 0; c0 < k_tiles_per_unit; c0 += k_cols_per_pass) {
            tile_regs_acquire();
            gated_matmul_pass(r, head, c0);
            tile_regs_commit();
            tile_regs_wait();
            // Start on the side in use: each switch waits for the packer to drain.
            for (const uint32_t side : {side_in_use, side_in_use ^ 1}) {
                if (!pack_side[side]) {
                    continue;
                }
                if (side != side_in_use) {
                    pack_row_select_use(side != 0);
                    side_in_use = side;
                }
                for (uint32_t i = 0; i < k_cols_per_pass; ++i) {
                    PACK((llk_matmul_pack<DST_ACCUM_MODE, true /*out_of_order*/, PackMode::Default>(
                        i, cb_qk, 1, side * k_tiles_per_unit + c0 + i)));
                }
            }
            tile_regs_release();
        }
    }
    pack_reconfig_l1_acc(0);
    pack_row_select_uninit();
    qk.push_back(2 * k_tiles_per_unit);
}

/** Relu: acc_cb[slot_base + c] = cb_qk[c] - cb_qk[KC + c] for the row's KC columns. */
inline void combine_gate_sums(uint32_t slot_base) {
    CircularBuffer qk(cb_qk);
    pack_relu_config(ReluConfig::none());
    reconfig_data_format(cb_qk, cb_qk);
    pack_reconfig_data_format(cb_acc_strip);
    sub_init(cb_qk, cb_qk);
    qk.wait_front(2 * k_tiles_per_unit);
    for (uint32_t c0 = 0; c0 < k_tiles_per_unit; c0 += k_cols_per_pass) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < k_cols_per_pass; ++i) {
            sub_tiles(cb_qk, cb_qk, c0 + i, k_tiles_per_unit + c0 + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < k_cols_per_pass; ++i) {
            pack_tile<true>(i, cb_acc_strip, slot_base + c0 + i);
        }
        tile_regs_release();
    }
    qk.pop_front(2 * k_tiles_per_unit);
}

/** Stamp the causal mask for absolute column `k_tile` onto acc slot `slot` (in place, no repush):
 *   - diagonal (k_tile == diag_tile): L1-ACCUMULATE the strict-upper -inf tile, keeping the lower tri.
 *   - past diagonal (incl. pad cols >= Tt): OVERWRITE with -inf, so stale-k garbage is discarded rather
 *     than turned to nan by `garbage + -inf`. */
inline void stamp_mask_tile(uint32_t slot, uint32_t k_tile, uint32_t partial_tile, uint32_t partial_mask_idx) {
    const bool is_partial = (k_tile == partial_tile);
    const uint32_t midx = is_partial ? partial_mask_idx : key_compression_ratio;
    copy_init(cb_mask);
    pack_reconfig_l1_acc(is_partial ? 1 : 0);  // partial accumulates (keeps score); full -inf overwrites
    tile_regs_acquire();
    copy_tile(cb_mask, midx, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_acc_strip, slot);
    tile_regs_release();
    pack_reconfig_l1_acc(0);
}

#ifdef TRISC_PACK
namespace ckernel::sfpu {
// A face stores each four-row band in two vectors, even then odd columns. First
// compare adjacent columns, then adjacent pairs. Odd lanes of the even vector
// (columns 2, 6, 10, 14) now contain independent maxima of four contiguous keys.
inline void indexer_pool_four() {
#pragma GCC unroll 16
    for (uint32_t v = 0; v < 32; v += 2) {
        const sfpi::vFloat even = sfpi::dst_reg[v];
        const sfpi::vFloat odd = sfpi::dst_reg[v + 1];
        const sfpi::vFloat pair = sfpi::max(even, odd);
        const sfpi::vFloat previous = sfpi::subvec_shflror1(pair);
        sfpi::dst_reg[v] = sfpi::max(pair, previous);
    }
}
}  // namespace ckernel::sfpu
#endif

inline void pool_four_keys() {
    CircularBuffer acc(cb_acc_strip);
    CircularBuffer out(cb_out_strip);
    acc.wait_front(q_tiles_per_unit * k_tiles_per_unit);
    copy_init(cb_acc_strip);
    pack_reconfig_data_format(cb_out_strip);
    // Keep both SFPU reductions on PACK. MATH can reach this point while PACK is
    // still comparing the final heads, so it must not reconfigure the SFPU here.
    if constexpr (!reduce_max) {
        PACK(SFPU_UNARY_INIT(unused));
    }
    for (uint32_t r = 0; r < q_tiles_per_unit; ++r) {
        out.reserve_back(k_tiles_per_unit);
        tile_regs_acquire();
        for (uint32_t c = 0; c < k_tiles_per_unit; ++c) {
            copy_tile(cb_acc_strip, r * k_tiles_per_unit + c, c);
        }
        tile_regs_commit();
#ifdef TRISC_PACK
        using namespace ckernel;
        TTI_SEMWAIT(p_stall::STALL_THREAD, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
        for (uint32_t c = 0; c < k_tiles_per_unit; ++c) {
            SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, indexer_pool_four, c, VectorMode::None);
        }
        TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
        for (uint32_t c = 0; c < k_tiles_per_unit; ++c) {
            pack_tile(c, cb_out_strip);
        }
        tile_regs_release();
        out.push_back(k_tiles_per_unit);
    }
}

/** Row-max reduce each q-row of a masked unit in blocks of `tiles_per_block` k-tiles: block b's 32 row maxima land
 *  in column 0 of tile b of that row's push to out_cb (reduce_init's packer mask). One reduce_block_max_row per
 *  block folds its k-tiles into one DEST register with the 1.0 scaler resident in srcB, and up to a DEST's worth of
 *  blocks share an acquire (half-sync bf16 DEST, validated on the host). acc stays at the front. */
template <uint32_t acc_cb, uint32_t scaler_cb, uint32_t out_cb, uint32_t tiles_per_block>
inline void row_block_maxima() {
    constexpr uint32_t blocks = k_tiles_per_unit / tiles_per_block;
    constexpr uint32_t dest_tiles = 8;
    CircularBuffer acc(acc_cb);
    CircularBuffer out(out_cb);
    acc.wait_front(q_tiles_per_unit * k_tiles_per_unit);
    reduce_block_max_row_init<tiles_per_block>(acc_cb, scaler_cb, out_cb);
    for (uint32_t r = 0; r < q_tiles_per_unit; ++r) {
        out.reserve_back(blocks);
        for (uint32_t b0 = 0; b0 < blocks; b0 += dest_tiles) {
            const uint32_t n = blocks - b0 < dest_tiles ? blocks - b0 : dest_tiles;
            tile_regs_acquire();
            for (uint32_t b = 0; b < n; ++b) {
                reduce_block_max_row<tiles_per_block>(
                    acc_cb, scaler_cb, r * k_tiles_per_unit + (b0 + b) * tiles_per_block, b);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < n; ++b) {
                pack_tile<true>(b, out_cb, b0 + b);
            }
            tile_regs_release();
        }
        out.push_back(blocks);
    }
    reduce_block_max_row_uninit(acc_cb);
}

/** Block maxima of each q-row of a masked unit: k-tile c's 32 row maxima at block_max_datum(c, r) of that row's
 *  block_max_pooled_tiles push to out_cb. acc stays at the front. */
template <uint32_t acc_cb, uint32_t scaler_cb, uint32_t out_cb>
inline void pooled_block_maxima() {
    constexpr uint32_t out_tiles = indexer_ring_schedule::block_max_pooled_tiles(k_tiles_per_unit);
    static_assert(out_tiles <= 8, "indexer_score: a q-row's pooled block maxima must fit in half-sync bf16 DEST");
    CircularBuffer acc(acc_cb);
    CircularBuffer out(out_cb);
    acc.wait_front(q_tiles_per_unit * k_tiles_per_unit);
    indexer_block_maxima::init<k_tiles_per_unit>();
    for (uint32_t r = 0; r < q_tiles_per_unit; ++r) {
        out.reserve_back(out_tiles);
        tile_regs_acquire();
        indexer_block_maxima::pool<k_tiles_per_unit>(acc_cb, scaler_cb, r * k_tiles_per_unit, 0);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < out_tiles; ++t) {
            pack_tile(t, out_cb);
        }
        tile_regs_release();
        out.push_back(out_tiles);
    }
    indexer_block_maxima::uninit();
}

/** Stamp the causal -inf mask onto q row `q_row`'s masked columns of the unit in place. Contiguous units mask
 *  the suffix past the valid prefix. Shard-major (fused ring) units map each physical column to its logical
 *  tile: a monotonic prefix walk for contiguous/SP-only layouts, while TP-striped logical tile ids can reset
 *  at stripe-capacity boundaries, so every column is classified independently there. The straddle bounds
 *  shift the diagonal on the mid-slab boundary chip (0 elsewhere); see causal_diag_tile. */
template <typename Span>
inline void stamp_masked_row(
    const Span& span, uint32_t q_row, uint32_t k_tiles_in_unit, const IndexerScoreMetadataBounds& bounds) {
    const uint32_t slot_base = q_row * k_tiles_per_unit;
    const uint32_t q_row_abs = span.q_tile_start() + q_row;
    const uint32_t partial_tile = iscore::causal_partial_tile(
        q_row_abs, bounds.chunk_start_tiles, bounds.straddle_q_tile, bounds.straddle_jump_tiles, key_compression_ratio);
    const uint32_t partial_mask_idx = iscore::causal_mask_index(
        q_row_abs, bounds.chunk_start_tiles, bounds.straddle_q_tile, bounds.straddle_jump_tiles, key_compression_ratio);
    const auto stamp = [&](uint32_t k_col, uint32_t k_tile) {
        stamp_mask_tile(slot_base + k_col, k_tile, partial_tile, partial_mask_idx);
    };
    if constexpr (!fused_ring_enabled) {
        const uint32_t k_tile0 = span.k_tile_start();
        const uint32_t valid = row_valid_prefix(
            q_row_abs,
            k_tile0,
            k_tiles_in_unit,
            bounds.chunk_start_tiles,
            bounds.straddle_q_tile,
            bounds.straddle_jump_tiles);
        for (uint32_t k_col = valid; k_col < k_tiles_per_unit; ++k_col) {
            stamp(k_col, k_tile0 + k_col);
        }
    } else {
        const uint32_t capacity = span.capacity_tiles();
        const auto logical_tile = [&](uint32_t k_col) {
            return k_col < capacity ? span.logical_tile(k_col) : 0xFFFFFFFFu;
        };
        if constexpr (!shard_block_cyclic || shard_key_stripes == shard_physical_sp) {
            uint32_t valid = 0;
            while (valid < k_tiles_in_unit && span.logical_tile(valid) < partial_tile) {
                ++valid;
            }
            for (uint32_t k_col = valid; k_col < k_tiles_per_unit; ++k_col) {
                stamp(k_col, logical_tile(k_col));
            }
        } else {
            for (uint32_t k_col = 0; k_col < k_tiles_per_unit; ++k_col) {
                const uint32_t tile = logical_tile(k_col);
                if (k_col >= k_tiles_in_unit || tile >= span.valid_k_len_tiles || tile >= partial_tile) {
                    stamp(k_col, tile);
                }
            }
        }
    }
}

void kernel_main() {
    const auto schedule = core_schedule();
    const uint32_t row_group0 = schedule.row_group;
    const uint32_t band0 = schedule.band_start;
    const uint32_t num_bands = schedule.band_count;
    // Causal bounds (tiles), runtime so distinct values reuse one program: the valid KV length caps each
    // cell's valid columns (full when unset); the per-device chunk start; and the mid-slab boundary-chip
    // diagonal straddle (q rows >= straddle_q_tile jump by straddle_jump_tiles; both 0 elsewhere).
    IndexerScoreMetadataBounds bounds{
        .kv_len_tiles = get_common_arg_val<uint32_t>(indexer_common::compute::KvLength),
        .chunk_start_tiles = get_common_arg_val<uint32_t>(indexer_common::compute::ChunkStart),
        .straddle_q_tile = get_common_arg_val<uint32_t>(indexer_common::compute::StraddleQ),
        .straddle_jump_tiles = get_common_arg_val<uint32_t>(indexer_common::compute::StraddleJump),
    };
    const uint32_t block_max_from_tiles = get_common_arg_val<uint32_t>(indexer_common::compute::BlockMaxFrom);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_acc_strip);

    if constexpr (chunk_start_from_metadata) {
        // Consume the unconditional mailbox publication before the zero-work return.
        CircularBuffer cb_derived(cb_meta_derived);
        cb_derived.wait_front(1);
        const auto word = [](uint32_t i) { return ckernel::read_tile_value(cb_meta_derived, 0, i); };
        bounds.kv_len_tiles = word(indexer_score_kv_len_tiles_word);
        bounds.chunk_start_tiles = word(indexer_score_chunk_start_tiles_word);
        bounds.straddle_q_tile = word(indexer_score_straddle_q_tile_word);
        bounds.straddle_jump_tiles = word(indexer_score_straddle_jump_tiles_word);
        cb_derived.pop_front(1);
    }
    if (group_phases == 0 || num_bands == 0) {
        return;
    }

    CircularBuffer(cb_mask).wait_front(num_mask_tiles);  // never popped
    if constexpr (block_tiles || block_max_out) {
        CircularBuffer(cb_scaler).wait_front(1);  // 1.0 reduce-MAX scaler, reused, never popped
    }

    CircularBuffer k(cb_k);
    CircularBuffer acc(cb_acc_strip);

    WorkUnitSpan span;
    span.set_valid_k_len_tiles(bounds.kv_len_tiles);
    ShardMajorWorkUnitSpan<shard_block_cyclic, shard_chunk_local, shard_key_stripes, shard_physical_sp> shard_span;
    shard_span.set_valid_k_len_tiles(bounds.kv_len_tiles);

    constexpr uint32_t unit_strip = q_tiles_per_unit * k_tiles_per_unit;  // QC x KC accumulator slots

    // group-OUTER, band-INNER: q/w resident for a group's whole band run; each band is one QC x KC unit.
    // A partial last band (valid < KC) is masked by the stamp below.
    for (uint32_t phase = 0; phase < group_phases; ++phase) {
        auto ring_schedule = indexer_ring_schedule::
            for_lane<shard_physical_sp, k_len_tiles, k_tiles_per_unit, schedule_blocks, schedule_cols>(band0);
        const uint32_t group = row_group0 + phase * group_stride;
        bool q_gated = false;  // gated q is folded at the group's first unit with work
        for (uint32_t band = 0; band < num_bands; ++band) {
            uint32_t k_tiles_in_unit = 0;
            if constexpr (fused_ring_enabled) {
                uint32_t physical_start = 0;
                ring_schedule.next(
                    [](uint32_t shard) { return get_common_arg_val<uint32_t>(indexer_common::compute::Count + shard); },
                    physical_start);
                shard_span.set(group, physical_start, k_len_tiles / shard_physical_sp);
                k_tiles_in_unit = shard_span.k_tiles();
            } else {
                span.set(group, band0 + band);
                k_tiles_in_unit = span.k_tiles();
            }
            // kv_len is runtime-variable while the work split is compiled for K capacity. Cells
            // wholly past that prefix have no K/output work.
            if (k_tiles_in_unit == 0) {
                continue;
            }
            k.wait_front(k_chunk_tiles);
            if constexpr (pool_four) {
                if (span.wholly_future(bounds.chunk_start_tiles, bounds.straddle_q_tile, bounds.straddle_jump_tiles)) {
                    k.pop_front(k_chunk_tiles);
                    continue;  // Writer fills these blocks without consuming an output strip.
                }
            }
            if (!q_gated) {
                fold_gate_into_q();
                q_gated = true;
            }

            // Each group reduces its own heads, then untilizes or pools its plane. k/q/w stay resident.
            for (uint32_t g = 0; g < num_out_groups; ++g) {
                const uint32_t head_base = g * reduce_heads;
                acc.reserve_back(unit_strip);
                if constexpr (reduce_max) {
                    max_group_to_acc(head_base);
                }
                for (uint32_t r = 0; r < q_tiles_per_unit; ++r) {
                    const uint32_t slot_base = r * k_tiles_per_unit;
                    if constexpr (apply_relu) {
                        packer_gate_row(r, head_base);
                        combine_gate_sums(slot_base);
                    } else if constexpr (!reduce_max) {
                        gated_row_to_acc(r, head_base, slot_base);
                    }
                    if constexpr (fused_ring_enabled) {
                        stamp_masked_row(shard_span, r, k_tiles_in_unit, bounds);
                    } else {
                        stamp_masked_row(span, r, k_tiles_in_unit, bounds);
                    }
                }
                acc.push_back(unit_strip);

                // Pool the masked scores or untilize all query rows together.
                if constexpr (block_pool) {
                    if constexpr (pool_four) {
                        pool_four_keys();
                    } else {
                        row_block_maxima<cb_acc_strip, cb_scaler, cb_out_strip, block_tiles>();
                    }
                    acc.pop_front(unit_strip);
                } else {
                    if constexpr (block_max_out) {
                        if (bounds.kv_len_tiles >= block_max_from_tiles) {
                            reconfig_data_format(cb_acc_strip, cb_scaler);
                            pack_reconfig_data_format(cb_block_max);
                            pooled_block_maxima<cb_acc_strip, cb_scaler, cb_block_max>();
                        }
                    }
                    compute_kernel_lib::untilize<k_tiles_per_unit, cb_acc_strip, cb_out_strip>(q_tiles_per_unit);
                }
            }

            k.pop_front(k_chunk_tiles);
        }
        // Group's units are done: release its resident q/w block. The reader always pushes the group; wait for
        // it even when every unit was kv-empty, so the pop never runs ahead of the reader's push.
        CircularBuffer w(cb_w);
        CircularBuffer q(cb_q);
        w.wait_front(w_group_tiles);
        q.wait_front(q_group_tiles);
        w.pop_front(w_group_tiles);
        q.pop_front(q_group_tiles);
        if (q_gated) {
            CircularBuffer(cb_q_gated).pop_front(q_group_tiles);
        }
    }
}
