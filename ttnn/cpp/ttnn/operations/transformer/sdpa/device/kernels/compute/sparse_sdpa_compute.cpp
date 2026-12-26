// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// sparse_sdpa compute: flash/online-softmax over k_chunks (compute_streaming primitives).
// Per token: tilize Q. Per chunk: tilize K to [Skt,DHt] (both matmuls read it directly, no Kᵀ/V copies; scaled
// KV dequantizes the latent field into [Skt,vDHt] and tilizes RoPE separately), then for each query group of
// qsb<=dst_size tile-rows (so DST never caps H):
//   Phase 1: Q@Kᵀ -> cb_qk_im (held wr_ptr), boundary mask add, running row-max.
//   Phase 2: sub_exp in place (exp((s-max)*scale)) + partial row-sum (L1-acc into cur.sum), probs@V -> cur.out,
//            then the SALAD flash combine: correction exp(prev_max-cur_max) applied to prev.out/prev.sum.
// The partial row-sum is finalized once on the last chunk (normalize_row_streaming). num_active_chunks==1
// degenerates to a plain single-chunk softmax (no SALAD). Split-K: a HEAD segment hands its unnormalized state
// to the writer; a TAIL segment merges the neighbour's HEAD state before normalizing.

#include <algorithm>
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"                            // mul_tiles_bcast_cols (SALAD, normalize)
#include "api/compute/eltwise_unary/binop_with_scalar.h"  // fused-dequant Q prescale
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"
constexpr bool EXP_APPROX_MODE = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::MATH_APPROX_MODE) != 0;
// compute_streaming.hpp needs declarations from compute_common.hpp (LightweightMaskContext, reduce helpers,
// DEST_AUTO_LIMIT); include it first. Only compute_streaming primitives are used.
#include "compute_common.hpp"
#include "compute_streaming.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "api/dataflow/circular_buffer.h"  // CircularBuffer: COMPILE_FOR_TRISC-aware CB lifecycle
#include "api/tile_constants.h"            // tt::constants::TILE_HEIGHT
#include "sparse_sdpa_fused_dequant.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "api/compute/experimental/matmul_custom.h"
#include "api/compute/experimental/indexer_mul_custom.h"
#include "api/compute/pack_untilize.h"

namespace ckl = compute_kernel_lib;

// Measurement only: SPARSE_SDPA_PHASE_ZONES adds per-chunk profiler zones; SPARSE_SDPA_ABLATE skips phases (bit 0
// K tilize, 1 Q@K^T, 2 probs@V, 3 SALAD combine; not for scaled KV): timing, not results.
#ifdef SPARSE_SDPA_PHASE_ZONES
#define SDPA_PHASE_ZONE(name) DeviceZoneScopedN(name)
#else
#define SDPA_PHASE_ZONE(name)
#endif
#ifndef SPARSE_SDPA_ABLATE
#define SPARSE_SDPA_ABLATE 0
#endif
constexpr uint32_t sdpa_ablate = SPARSE_SDPA_ABLATE;

// In place: score tiles [col, col + cols) of rows [row, row + rows) += row-broadcast of the persistent mask tile.
// The caller holds scores_cb (hold_wr_ptr) and has every operand's format on BF16 already.
// Only a token's last chunk is masked: cold (see normalize_rows_untilize).
template <uint32_t scores_cb, uint32_t mask_cb, uint32_t row_tiles>
__attribute__((cold, noinline)) void add_row_mask(uint32_t row, uint32_t rows, uint32_t col, uint32_t cols) {
    using sparse_sdpa::fused_dequant::held_input, sparse_sdpa::fused_dequant::held_output;
    constexpr auto off = ckl::DataFormatReconfig::Disabled;
    constexpr auto mask_in =
        ckl::input(mask_cb, ckl::BroadcastDim::Row, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, off);
    configure_single_tile_pack(scores_cb);
    DataflowBuffer scores(scores_cb), mask(mask_cb);
    const ckl::StridedTileRange range{row * row_tiles + col, row_tiles};
    ckl::eltwise_chain(
        ckl::IterationShape::grid(rows, cols),
        ckl::BinaryFpu<ckl::BinaryFpuOp::Add, held_input(scores_cb, off), mask_in>{scores, mask, range},
        ckl::PackTile<held_output(scores_cb, off)>{scores, range});
}

// Equal-width batches avoid a packer or matmul reinit for a short final batch.
constexpr uint32_t column_batch_width(uint32_t columns, uint32_t capacity) {
    uint32_t width = std::min(columns, capacity);
    while (columns % width != 0) {
        --width;
    }
    return width;
}

// A full DEST batch of adjacent output columns uses the same row correction.
template <uint32_t rows, uint32_t cols, uint32_t width>
void sparse_salad_correct(uint32_t in, uint32_t sum, uint32_t corr, uint32_t out, uint32_t out_sum, uint32_t group) {
    if constexpr (cols % width != 0) {
        salad_correct_fused<rows, cols, width>(in, sum, corr, out, out_sum, 0, group, group);
    } else {
        CircularBuffer(in).wait_front(rows * cols);
        CircularBuffer(corr).wait_front(rows);
        mul_bcast_cols_init_short_custom(in, corr);
        configure_row_pack_width(out, width);
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t col = 0; col < cols; col += width) {
                tile_regs_acquire();
                mul_tiles_bcast_cols_custom(in, corr, row * cols + col, row, 0, width);
                tile_regs_commit();
                tile_regs_wait();
                pack_contiguous_rows_nocfg(out, group * rows + row, 1, cols, col, width);
                tile_regs_release();
            }
        }
        CircularBuffer(sum).wait_front((group + 1) * rows);
        mul_bcast_cols_init(sum, corr);
        tile_regs_acquire();
        for (uint32_t row = 0; row < rows; ++row) {
            mul_tiles_bcast_cols(sum, corr, group * rows + row, row, row);
        }
        tile_regs_commit();
        tile_regs_wait();
        configure_single_tile_pack(out_sum);
        for (uint32_t row = 0; row < rows; ++row) {
            sdpa_pack_tile_ooo(row, out_sum, group * rows + row);
        }
        tile_regs_release();
    }
}

// The online update and both split-K terms share one implementation. Keep the queue
// ids and accumulation mode as arguments so the compiler does not duplicate the tile loops.
// One online-softmax rescale term for a group of query rows: corr = exp((in_max - new_max) * scale) in corr's first
// column, then out (+)= in * corr and out_sum (+)= in_sum * corr, L1-accumulating when `accumulate`. corr is reserved,
// pushed and popped here. Re-inits the PACK-thread exp at unit scale (sub_exp_first_col_blocks applies the scale).
template <uint32_t rows, uint32_t cols, uint32_t pack_width, uint32_t scale_fp32>
__attribute__((noinline, noclone)) void rescale_term(
    uint32_t in_max,
    uint32_t new_max,
    uint32_t corr,
    uint32_t in,
    uint32_t in_sum,
    uint32_t out,
    uint32_t out_sum,
    uint32_t group,
    bool accumulate) {
    CircularBuffer corr_cb(corr);
    exp_packthread_tile_init<EXP_APPROX_MODE>();
    corr_cb.reserve_back(rows);
    sub_exp_first_col_blocks<false, scale_fp32>(in_max, new_max, corr, group, rows);
    sdpa_cb_push_back_out_of_line(corr, rows);
    // The products pack adjacent output columns: full Default packer init (earlier pack-width changes reprogram only
    // the MOP, and the untilize and single-tile packs change its geometry).
    PACK((llk_pack_init<ckernel::PackMode::Default, false, false, false>(out, pack_width)));
    pack_reconfig_l1_acc(accumulate);
    sparse_salad_correct<rows, cols, pack_width>(in, in_sum, corr, out, out_sum, group);
    pack_reconfig_l1_acc(0);
    sdpa_cb_pop_front_out_of_line(corr, rows);
}

// Make in-place PACK writes to a held CB visible to the next UNPACK read (after the in-place mask/sub_exp
// writes to cb_qk_im and the V-matmul writes to out_cur, none of which do a cb_push_back).
ALWI void pack_to_unpack_sync() {
    PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
    UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
    UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
}

// Compute exp((score - row_max) * scale) in place and accumulate each row into reduce_cb.
template <uint32_t scale_fp32>
void sub_exp_block_bcast_cols_math(
    uint32_t inout_cb, uint32_t max_cb, uint32_t reduce_cb, uint32_t cols_in_row, uint32_t sbh, uint32_t sbw) {
    sub_bcast_cols_init_short_custom(inout_cb, max_cb, sbw);
    exp_tile_init<true, scale_fp32, InputClamping::None>();
    CircularBuffer(max_cb).wait_front(sbh);
    for (uint32_t row = 0; row < sbh; ++row) {
        for (uint32_t col = 0; col < cols_in_row; col += sbw) {
            tile_regs_acquire();
            sub_tiles_bcast_cols_custom(inout_cb, max_cb, row * cols_in_row + col, row, 0, sbw);
            for (uint32_t d = 0; d < sbw; ++d) {
                exp_tile<true, false, InputClamping::None, 32>(d, VectorMode::None);
            }
            tile_regs_commit();
            tile_regs_wait();
            PACK((llk_pack_relu_config(ReluConfig::zero())));
            pack_contiguous_rows(inout_cb, row, 1, cols_in_row, col, sbw);
            configure_single_tile_pack(reduce_cb);
            if (col > 0) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
            for (uint32_t d = 0; d < sbw; ++d) {
                pack_tile<true>(d, reduce_cb, row);
                if (col == 0 && d == 0) {
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
            }
            // The next in-place probability pack must overwrite its logits.
            PACK((llk_pack_reconfig_l1_acc(0)));
            tile_regs_release();
        }
    }
    PACK((llk_pack_relu_config(ReluConfig::none())));
}

// blocked_matmul_and_pack (compute_streaming.hpp) at an explicit fidelity: one DEST batch of subblock_h x subblock_w
// tiles accumulated over inner_dim, then packed at its rows of out_cb (whose pack width the caller configured).
// The no-MOP matmul encodes a replay length derived from the input CBs' tile geometry as an instruction immediate:
// the CBs are template arguments and the matmul is flattened in, so it folds to a constant however the rest inlines.
template <
    MathFidelity fidelity,
    bool transpose,
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t in1_stride,
    uint32_t out_num_cols>
__attribute__((flatten)) void blocked_matmul_and_pack_at(
    uint32_t out_cb,
    uint32_t in0_index_start,
    uint32_t in1_index_start,
    uint32_t output_row,
    uint32_t out_col_offset,
    uint32_t subblock_w,
    uint32_t subblock_h,
    uint32_t inner_dim,
    uint32_t matmul_stride) {
    tile_regs_acquire();
    uint32_t in0_index = in0_index_start;
    uint32_t in1_index = in1_index_start;
    for (uint32_t inner = 0; inner < inner_dim; ++inner) {
        matmul_block_no_mop_fidelity<fidelity>(
            in0_cb, in1_cb, in0_index, in1_index, /*idst=*/0, transpose, subblock_w, subblock_h, matmul_stride);
        in0_index++;
        in1_index += in1_stride;
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_contiguous_rows_nocfg(out_cb, output_row, subblock_h, out_num_cols, out_col_offset, subblock_w);
    tile_regs_release();
}

// Accumulate Q times one transposed K field. Consecutive keys are field_width
// tiles apart in K, while successive rows of Q always use its full row stride.
// The field's first `skip` columns are left out (zero in Q).
// q and k are template arguments for the same reason as in blocked_matmul_and_pack_at.
template <MathFidelity fidelity, uint32_t q, uint32_t k, uint32_t keys, uint32_t rows, uint32_t cols>
void qk_field(
    uint32_t scores,
    uint32_t q_stride,
    uint32_t q_col,
    uint32_t field_width,
    uint32_t row_base,
    uint32_t group_rows,
    uint32_t skip = 0) {
    mm_no_mop_init_short_fidelity<fidelity>(q, k, true, cols, rows, q_stride);
    if constexpr (cols > 1) {
        matmul_set_in1_column_stride(k, field_width);
    }
    for (uint32_t row = row_base; row < row_base + group_rows; row += rows) {
        for (uint32_t key = 0; key < keys; key += cols) {
            blocked_matmul_and_pack_at<fidelity, true, q, k, 1, keys>(
                scores,
                row * q_stride + q_col + skip,
                key * field_width + skip,
                row,
                key,
                cols,
                rows,
                field_width - skip,
                q_stride);
        }
    }
    if constexpr (cols > 1) {
        matmul_set_in1_column_stride(k, 1);
    }
}

// normalize_row_streaming (sdpa_streaming_common.hpp) without an attention sink, packing the normalized rows straight
// from DEST into row-major out_rm_cb: per 32-row tile row, 1/sum via the column-identity matmul, then
// out * bcast_cols(1/sum) in DEST batches of `batch` tiles, each pack-untilized into its columns of the row. Pops the
// sum and output tiles and pushes one row-major tile row (head_dim_t pages) per tile row.
// Once per token, so built for size (cold): the kernel config buffer holds every kernel's text.
template <uint32_t head_dim_t, uint32_t dst_size, uint32_t col_identity_cb, uint32_t scratch_cb, uint32_t out_rm_cb>
__attribute__((cold, noinline)) void normalize_rows_untilize(uint32_t cur_sum_cb, uint32_t cur_out_cb, uint32_t sbh) {
    // Pack untilize needs equal column blocks: the largest divisor of head_dim_t that DEST holds.
    constexpr uint32_t batch = column_batch_width(head_dim_t, dst_size);
    // The caller's last ops vary; later rows switch between this function's own operands.
    reconfig_data_format(col_identity_cb, cur_sum_cb);  // matmul: in1 -> srcA, in0 -> srcB
    pack_reconfig_data_format(scratch_cb);
    for (uint32_t s = 0; s < sbh; s++) {
        // 1/sum (first column) -> scratch_cb.
        matmul_block_init(cur_sum_cb, col_identity_cb, 0, 1, 1, 1);
        if (s > 0) {
            reconfig_data_format(cur_out_cb, col_identity_cb, scratch_cb, cur_sum_cb);
            pack_reconfig_data_format(out_rm_cb, scratch_cb);
        }
        configure_single_tile_pack(scratch_cb);
        CircularBuffer(col_identity_cb).wait_front(1);
        CircularBuffer(cur_sum_cb).wait_front(1);
        CircularBuffer(scratch_cb).reserve_back(1);
        tile_regs_acquire();
        matmul_block(cur_sum_cb, col_identity_cb, 0, 0, 0, 0, 1, 1, 1);
        recip_tile_init();
        MATH((recip_tile(0, VectorMode::C)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, scratch_cb);
        tile_regs_release();
        sdpa_cb_push_back_out_of_line(scratch_cb, 1);
        sdpa_cb_pop_front_out_of_line(cur_sum_cb, 1);

        // out * bcast_cols(1/sum), untilized from DEST into this tile row of out_rm_cb.
        reconfig_data_format(col_identity_cb, cur_out_cb, cur_sum_cb, scratch_cb);
        mul_bcast_cols_init(cur_out_cb, scratch_cb);
        pack_reconfig_data_format(scratch_cb, out_rm_cb);
        pack_untilize_dest_init<batch, head_dim_t>(out_rm_cb);
        CircularBuffer(cur_out_cb).wait_front(head_dim_t);
        CircularBuffer(scratch_cb).wait_front(1);
        CircularBuffer(out_rm_cb).reserve_back(head_dim_t);
        for (uint32_t block = 0; block < head_dim_t / batch; ++block) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < batch; ++j) {
                mul_tiles_bcast_cols(cur_out_cb, scratch_cb, block * batch + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<batch, head_dim_t>(out_rm_cb, 1, block);
            tile_regs_release();
        }
        pack_untilize_uninit(out_rm_cb);
        sdpa_cb_push_back_out_of_line(out_rm_cb, head_dim_t);
        sdpa_cb_pop_front_out_of_line(scratch_cb, 1);
        sdpa_cb_pop_front_out_of_line(cur_out_cb, head_dim_t);
    }
    pack_reconfig_data_format(out_rm_cb, scratch_cb);
}

ALWI void swap_cb(CircularBuffer& a, CircularBuffer& b) {
    const CircularBuffer t = a;
    a = b;
    b = t;
}

// Tilize a field from consecutive packed slabs. Only the owner advances the FIFO. For a
// BF16 RoPE alias, point UNPACK at the field within each slab and restore it after the group.
template <
    uint32_t owner_cb,
    uint32_t input_cb,
    uint32_t output_cb,
    uint32_t physical_ct_dim,
    uint32_t field_ct_dim,
    uint32_t field_offset_16b,
    uint32_t slabs>
ALWI void tilize_packed_field() {
    static_assert(owner_cb != input_cb || (slabs == 1 && field_offset_16b == 0));
    CircularBuffer out(output_cb);
    out.reserve_back(slabs * field_ct_dim);
    reconfig_data_format_srca(input_cb);
    pack_reconfig_data_format(output_cb);
    tilize_init(input_cb, physical_ct_dim, output_cb);
    for (uint32_t slab = 0; slab < slabs; ++slab) {
        if constexpr (owner_cb != input_cb) {
            constexpr uint32_t slab_units = tt::constants::TILE_HW * physical_ct_dim * sizeof(uint16_t) /
                                            sparse_sdpa::PACKED_FIELD_ADDRESS_UNIT_BYTES;
            UNPACK(get_local_cb_interface(input_cb).fifo_rd_ptr =
                       get_local_cb_interface(owner_cb).fifo_rd_ptr + slab * slab_units + field_offset_16b;);
        }
        tilize_block(input_cb, field_ct_dim, output_cb);
        sdpa_cb_push_back_out_of_line(output_cb, field_ct_dim);
    }
    if constexpr (owner_cb != input_cb) {
        UNPACK(get_local_cb_interface(input_cb).fifo_rd_ptr = get_local_cb_interface(owner_cb).fifo_rd_ptr;);
    }
    tilize_uninit(input_cb, output_cb);
}

// compute_kernel_hw_startup for the kernel's first operation, the Q tilize (raw Q -> tiled Q). Not cold: GCC treats
// everything after an unconditional cold call as never executed, and this call is on kernel_main's entry path.
template <uint32_t q_rm_cb, uint32_t q_cb>
void hw_startup() {
    compute_kernel_hw_startup(q_rm_cb, q_cb);
}

// Tilize a token's H Q rows -> [H / 32, DHt] tiles. With the fused dequant, which keeps K latent scaled by
// 2^FUSED_DEQUANT_EXP_OFFSET, also scale Q's RoPE to match (the host folds the inverse into the softmax scale). Not
// cold: every non-empty segment calls it (see hw_startup).
template <uint32_t q_rm_cb, uint32_t q_cb, uint32_t H, uint32_t DHt, uint32_t vDHt, bool fused_dequant>
void tilize_q() {
    constexpr uint32_t Sqt = H / tt::constants::TILE_HEIGHT;
    compute_kernel_lib::tilize<DHt, q_rm_cb, q_cb>(/*num_blocks=*/Sqt, /*total_input_pages=*/H);
    if constexpr (fused_dequant) {
        sparse_sdpa::fused_dequant::prescale_q_rope<q_cb, Sqt, DHt, vDHt>();
        pack_to_unpack_sync();  // in-place Q packs must be visible to the QK unpack
    }
}

// split-K TAIL: merge core i+1's HEAD state X into ours R (the cur buffers) into the free prev buffers, one term at a
// time through cb_corr:
//   m = max(m_R, m_X); c_R = exp((m_R-m)*s); c_X = exp((m_X-m)*s)
//   out = out_R*c_R + out_X*c_X; sum = sum_R*c_R + sum_X*c_X
// Returns false, merging nothing, if core i+1 sent no state (an empty HEAD). Once per split token: cold (see
// normalize_rows_untilize).
template <
    uint32_t Sqt,
    uint32_t qsb,
    uint32_t vDHt,
    uint32_t max_pack_width,
    uint32_t scale_fp32,
    uint32_t cb_merge_ctrl,
    uint32_t cb_recv_out,
    uint32_t cb_recv_max,
    uint32_t cb_recv_sum,
    uint32_t cb_qk_im,
    uint32_t cb_corr>
__attribute__((cold, noinline)) bool merge_split_tail(
    CircularBuffer& max_prev,
    CircularBuffer& max_cur,
    CircularBuffer& sum_prev,
    CircularBuffer& sum_cur,
    CircularBuffer& out_prev,
    CircularBuffer& out_cur) {
    CircularBuffer merge_ctrl(cb_merge_ctrl);
    merge_ctrl.wait_front(1);
    const uint32_t partial = ckernel::read_tile_value(cb_merge_ctrl, 0, 0);
    sdpa_cb_pop_front_out_of_line(cb_merge_ctrl, 1);
    if (partial != sparse_sdpa::SPLIT_PARTIAL_VALID) {
        return false;
    }
    CircularBuffer recv_max(cb_recv_max);
    // max_prev / out_prev / sum_prev are empty here (consumed by this chunk, or never filled).
    recv_max.wait_front(Sqt);
    max_cur.wait_front(Sqt);
    // The last chunk left both sources and the packer on BF16 intermediates (as cb_qk_im).
    reconfig_data_format_srca(cb_qk_im, cb_recv_max);
    pack_reconfig_data_format(cb_qk_im, max_prev.get_cb_id());
    pack_reconfig_l1_acc(0);
    configure_single_tile_pack(max_prev.get_cb_id());
    max_block_sfpi(max_cur.get_cb_id(), cb_recv_max, max_prev.get_cb_id(), Sqt);
    out_prev.reserve_back(Sqt * vDHt);
    sum_prev.reserve_back(Sqt);
    reconfig_data_format(cb_recv_max, out_cur.get_cb_id(), cb_qk_im, cb_corr);
    rescale_term<qsb, vDHt, max_pack_width, scale_fp32>(
        max_cur.get_cb_id(),
        max_prev.get_cb_id(),
        cb_corr,
        out_cur.get_cb_id(),
        sum_cur.get_cb_id(),
        out_prev.get_cb_id(),
        sum_prev.get_cb_id(),
        0,
        /*accumulate=*/false);
    pack_to_unpack_sync();  // first-term packs land before the L1-accumulated second term
    rescale_term<qsb, vDHt, max_pack_width, scale_fp32>(
        cb_recv_max,
        max_prev.get_cb_id(),
        cb_corr,
        cb_recv_out,
        cb_recv_sum,
        out_prev.get_cb_id(),
        sum_prev.get_cb_id(),
        0,
        /*accumulate=*/true);
    sdpa_cb_push_back_out_of_line(out_prev.get_cb_id(), Sqt * vDHt);
    sdpa_cb_push_back_out_of_line(sum_prev.get_cb_id(), Sqt);
    sdpa_cb_pop_front_out_of_line(out_cur.get_cb_id(), Sqt * vDHt);
    sdpa_cb_pop_front_out_of_line(sum_cur.get_cb_id(), Sqt);
    sdpa_cb_pop_front_out_of_line(cb_recv_out, Sqt * vDHt);
    sdpa_cb_pop_front_out_of_line(cb_recv_max, Sqt);
    sdpa_cb_pop_front_out_of_line(cb_recv_sum, Sqt);
    sdpa_cb_pop_front_out_of_line(max_prev.get_cb_id(), Sqt);
    pack_to_unpack_sync();  // merged packs must be visible to normalize's unpack
    return true;
}

void kernel_main() {
    constexpr bool sink_per_row = true;  // sparse query rows represent different heads
    constexpr bool use_attention_sink = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::USE_ATTENTION_SINK) != 0;
    constexpr uint32_t cb_attention_sink = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_ATTENTION_SINK);
    constexpr uint32_t H = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::H);
    constexpr uint32_t DHt = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::DHT);
    constexpr uint32_t vDHt = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::V_DHT);
    constexpr uint32_t Skt = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::SKT);
    constexpr uint32_t scale_fp32 = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::SCALE);

    // CB ids from the factory (the SparseCB enum is the single source). They feed the templates + format
    // helpers; the CB objects below wrap them.
    constexpr uint32_t cb_q_rm = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_Q_RM);
    constexpr uint32_t cb_q_in = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_Q_IN);
    constexpr uint32_t cb_k_rm = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_K_RM);
    constexpr uint32_t cb_k_in = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_K_IN);
    constexpr uint32_t cb_neginf = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_NEGINF);
    constexpr uint32_t cb_mask_part = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_MASK_PART);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_SCALE);
    constexpr uint32_t cb_qk_im = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_QK_IM);
    constexpr uint32_t cb_max_a = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_MAX_A);
    constexpr uint32_t cb_max_b = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_MAX_B);
    constexpr uint32_t cb_sum_a = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_SUM_A);
    constexpr uint32_t cb_sum_b = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_SUM_B);
    constexpr uint32_t cb_out_a = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_OUT_A);
    constexpr uint32_t cb_out_b = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_OUT_B);
    constexpr uint32_t cb_corr = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_CORR);
    constexpr uint32_t cb_out_im = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_OUT_IM);
    constexpr uint32_t cb_out_rm = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_OUT_RM);
    constexpr uint32_t cb_ctrl = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_CTRL);
    constexpr uint32_t cb_col_identity = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_COL_IDENTITY);
    constexpr uint32_t cb_recip_scratch = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_RECIP_SCRATCH);
    constexpr bool scaled_kv = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::SCALED_KV) != 0;
    constexpr bool fused_dequant = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::FUSED_DEQUANT) != 0;
    constexpr uint32_t dq_slab_group = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::DQ_SLAB_GROUP);
    constexpr MathFidelity k_fidelity =
        static_cast<MathFidelity>(get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::K_MATMUL_FIDELITY));
    constexpr uint32_t cb_k_rope_rm = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_K_ROPE_RM);
    constexpr uint32_t cb_k_scale_bcast = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_K_SCALE_BCAST);
    constexpr uint32_t cb_k_latent_tile = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_K_LATENT_TILE);
    constexpr uint32_t cb_k_rope_tile = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_K_ROPE_TILE);
    constexpr bool split_k = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::SPLIT_K) != 0;
    constexpr uint32_t cb_head_ready = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_HEAD_READY);
    constexpr uint32_t cb_head_ack = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_HEAD_ACK);
    constexpr uint32_t cb_recv_out = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_RECV_OUT);
    constexpr uint32_t cb_recv_max = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_RECV_MAX);
    constexpr uint32_t cb_recv_sum = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_RECV_SUM);
    constexpr uint32_t cb_merge_ctrl = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::CB_MERGE_CTRL);

    constexpr uint32_t qsb =
        get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::QUERY_SUBBLOCK);  // query tile-rows per DST group
    constexpr uint32_t packed_row_bytes = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::PACKED_ROW_BYTES);
    constexpr bool k_helpers = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::K_HELPERS) != 0;
    // q's leading zero tiles along the head dim: QK^T starts after them (their products are exact zeros)
    constexpr uint32_t qk_skip_tiles = get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::QK_SKIP_TILES);
    // This core's output columns: V tiles [v_offset, v_offset + vDHt_out).
    constexpr uint32_t vDHt_out = vDHt / get_compile_time_arg_val(sparse_sdpa::compute_ct_arg::V_SPLIT);
    constexpr uint32_t Sqt = H / tt::constants::TILE_HEIGHT;  // total query tile-rows (32 heads each)
    constexpr uint32_t q_groups = Sqt / qsb;                  // DST-bound work runs in this many query-row passes
    static_assert(!split_k || qsb == Sqt, "split-K merges all query rows in one DST group");
    constexpr uint32_t KT_stride = Skt;  // cb_qk_im physical row width
    constexpr uint32_t k_chunk_keys = Skt * tt::constants::TILE_WIDTH;
    // Scaled KV: cb_k_in holds only the latent (= V) columns; RoPE lives in cb_k_rope_tile.
    constexpr uint32_t rope_DHt = DHt - vDHt;
    constexpr uint32_t k_in_row_tiles = scaled_kv ? vDHt : DHt;
    constexpr uint32_t dst_size = compute_kernel_lib::DEST_AUTO_LIMIT;
    // sub_exp packs qsb*sbw tiles into DST: full Skt width when one group fits, else one key-tile column at a time.
    constexpr uint32_t exp_sbw = (qsb * Skt <= dst_size) ? Skt : 1;
    // A contiguous pack supports at most four FP32 or eight FP16 tiles, including in full-sync mode.
    constexpr uint32_t max_pack_width = compute_kernel_lib::get_fp32_dest_acc_enabled() ? 4 : 8;
    constexpr uint32_t key_cols_per_row = column_batch_width(Skt, max_pack_width);
    constexpr uint32_t key_cols_per_group = column_batch_width(Skt, std::min(dst_size / qsb, max_pack_width));
    // For three query rows in half-DEST, batching one row of V columns uses all four slots.
    constexpr uint32_t pv_rows = dst_size % qsb == 0 ? qsb : 1;
    constexpr uint32_t pv_cols = column_batch_width(vDHt_out, std::min(dst_size / pv_rows, max_pack_width));

    // CB wrappers for the fixed (non-ping-pong) buffers' lifecycle verbs.
    CircularBuffer q_in_cb(cb_q_in), k_in_cb(cb_k_in), qk_cb(cb_qk_im), scale_cb(cb_scale), ctrl_cb(cb_ctrl);
    CircularBuffer k_rm_cb(cb_k_rm), scale_bcast_cb(cb_k_scale_bcast);
    CircularBuffer rope_tile_cb(cb_k_rope_tile);

    const uint32_t tok_count = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TOK_COUNT);
    const uint32_t head_c0 = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::HEAD_C0);
    const uint32_t tail_c1 = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TAIL_C1);
    const uint32_t n_segs = (head_c0 != 0 ? 1u : 0u) + tok_count + (tail_c1 != 0 ? 1u : 0u);

    // Q tilize is the first operation, so startup must configure raw-Q -> tiled-Q.
    hw_startup<cb_q_rm, cb_q_in>();

    scale_cb.wait_front(1);  // persistent reduce scaler; the streaming reduce assumes it is ready

    bool fed = false;
    uint32_t v_offset = 0;
    if constexpr (k_helpers) {
        const uint32_t role = get_arg_val<uint32_t>(sparse_sdpa::k_helper::compute_arg::ROLE);
        fed = role == sparse_sdpa::k_helper::FED;
        v_offset = get_arg_val<uint32_t>(sparse_sdpa::k_helper::compute_arg::V_OFFSET);
        if (role == sparse_sdpa::k_helper::HELPER) {
            // Tilize the partners' K chunks; the writer forwards them.
            for (uint32_t tok = 0; tok < tok_count; ++tok) {
                ctrl_cb.wait_front(1);
                const uint32_t chunks = ckernel::read_tile_value(
                    cb_ctrl, /*tile=*/0, /*element_offset=*/sparse_sdpa::control_message::ACTIVE_CHUNKS);
                ctrl_cb.pop_front(1);
                for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
                    compute_kernel_lib::tilize<DHt, cb_k_rm, cb_k_in>(
                        /*num_blocks=*/Skt, /*total_input_pages=*/Skt * tt::constants::TILE_HEIGHT);
                }
            }
            return;
        }
    }

    for (uint32_t seg = 0; seg < n_segs; ++seg) {
        // Per-segment control from the reader: num_active_chunks (all-sentinel chunks are skipped; 0 for an empty
        // split-K HEAD) and num_valid_keys (the token's mask boundary). read_tile_value mailbox-distributes the
        // UNPACK read so all three threads see the same loop bound / mask branches.
        ctrl_cb.wait_front(1);
        const uint32_t num_active_chunks = ckernel::read_tile_value(
            cb_ctrl, /*tile=*/0, /*element_offset=*/sparse_sdpa::control_message::ACTIVE_CHUNKS);
        const uint32_t num_valid_keys =
            ckernel::read_tile_value(cb_ctrl, /*tile=*/0, /*element_offset=*/sparse_sdpa::control_message::VALID_KEYS);
        const uint32_t chunk_base =
            ckernel::read_tile_value(cb_ctrl, /*tile=*/0, /*element_offset=*/sparse_sdpa::control_message::CHUNK_BASE);
        const uint32_t seg_kind =
            ckernel::read_tile_value(cb_ctrl, /*tile=*/0, /*element_offset=*/sparse_sdpa::control_message::SEG_KIND);
        sdpa_cb_pop_front_out_of_line(cb_ctrl, 1);
        // Whole-token active chunk count: the boundary mask lives on the token's last active chunk.
        const uint32_t token_chunks = (num_valid_keys + k_chunk_keys - 1) / k_chunk_keys;
        if (num_active_chunks == 0) {  // empty split-K HEAD: nothing to compute or send
            continue;
        }
        const bool split_head = split_k && seg_kind == sparse_sdpa::seg_kind::HEAD;
        const bool split_tail = split_k && seg_kind == sparse_sdpa::seg_kind::TAIL;

        tilize_q<cb_q_rm, cb_q_in, H, DHt, vDHt, fused_dequant>();

        // Flash running state, ping-pong. Reset every token; all buffers start empty. A split-K HEAD starts so that
        // its last chunk lands in the b buffers, which the writer sends from.
        const bool cur_a = split_head && num_active_chunks % 2 == 0;
        CircularBuffer max_prev(cur_a ? cb_max_b : cb_max_a), max_cur(cur_a ? cb_max_a : cb_max_b);
        CircularBuffer sum_prev(cur_a ? cb_sum_b : cb_sum_a), sum_cur(cur_a ? cb_sum_a : cb_sum_b);
        CircularBuffer out_prev(cur_a ? cb_out_b : cb_out_a), out_cur(cur_a ? cb_out_a : cb_out_b);

        for (uint32_t chunk = 0; chunk < num_active_chunks; ++chunk) {
            if constexpr (scaled_kv) {
                // Reconstruct only the scaled latent field (vDHt tiles) into persistent BFP8 tiles. RoPE stays in
                // its separate BF16 tiled buffer, avoiding both a full BF16 K and the RoPE copy into it.
                constexpr uint32_t latent_width = vDHt * tt::constants::TILE_WIDTH;
                static_assert(
                    sparse_sdpa::SCALE_BLOCK_WIDTH % tt::constants::TILE_WIDTH == 0,
                    "scaled KV scale blocks must span an exact number of tiles");
                constexpr uint32_t tiles_per_scale_block = sparse_sdpa::SCALE_BLOCK_WIDTH / tt::constants::TILE_WIDTH;
                constexpr uint32_t scale_blocks = sparse_sdpa::scale_block_count(latent_width);
                static_assert(
                    !scaled_kv || scale_blocks * tiles_per_scale_block == vDHt,
                    "scale blocks must tile the latent exactly");
                constexpr uint32_t scale_bytes = sparse_sdpa::scaled_kv_scale_bytes(latent_width);
                static_assert(
                    !scaled_kv || sparse_sdpa::scaled_kv_rope_offset_is_aligned(latent_width),
                    "scaled KV scale/RoPE boundary must be addressable in 16-byte units");
                static_assert(
                    packed_row_bytes % (tt::constants::TILE_WIDTH * sizeof(uint16_t)) == 0,
                    "scaled KV physical row stride must be an exact number of BF16 tile rows");
                constexpr uint32_t latent_physical_ct = packed_row_bytes / tt::constants::TILE_WIDTH;
                constexpr uint32_t rope_physical_ct = packed_row_bytes / (tt::constants::TILE_WIDTH * sizeof(uint16_t));
                constexpr uint32_t rope_offset_16b =
                    (latent_width + scale_bytes) / sparse_sdpa::PACKED_FIELD_ADDRESS_UNIT_BYTES;

                k_in_cb.reserve_back(Skt * k_in_row_tiles);
                static_assert(Skt % dq_slab_group == 0, "dequant slab groups must split the chunk");
                for (uint32_t row_tile = 0; row_tile < Skt; row_tile += dq_slab_group) {
                    k_rm_cb.wait_front(dq_slab_group * tt::constants::TILE_HEIGHT);
                    if constexpr (fused_dequant) {
                        scale_bcast_cb.wait_front(dq_slab_group * scale_blocks);
                        sparse_sdpa::fused_dequant::latent_slabs<
                            cb_k_rm,
                            cb_k_scale_bcast,
                            cb_k_in,
                            latent_physical_ct,
                            scale_blocks,
                            tiles_per_scale_block,
                            vDHt>(row_tile, dq_slab_group);
                        sdpa_cb_pop_front_out_of_line(cb_k_scale_bcast, dq_slab_group * scale_blocks);
                    } else {
                        static_assert(fused_dequant || dq_slab_group == 1, "two-pass dequant consumes one slab");
                        tilize_packed_field<
                            cb_k_rm,
                            cb_k_rm,
                            cb_k_latent_tile,
                            latent_physical_ct,
                            vDHt,
                            /*field_offset_16b=*/0,
                            1>();

                        // latent * bcast_cols(its block's scale) -> this slab's tile row of cb_k_in.
                        constexpr auto latent_in = ckl::input(
                            cb_k_latent_tile,
                            ckl::WaitPolicy::Upfront,
                            ckl::PopPolicy::AtEnd,
                            ckl::InputTileMapping::Block);
                        constexpr auto scale_in = ckl::input(
                            cb_k_scale_bcast,
                            ckl::BroadcastDim::Col,
                            ckl::WaitPolicy::Upfront,
                            ckl::PopPolicy::AtEnd,
                            ckl::InputTileMapping::Col);
                        constexpr auto k_in_out = ckl::output(
                            cb_k_in,
                            ckl::ReservePolicy::None,
                            ckl::PushPolicy::None,
                            ckl::DataFormatReconfig::Enabled,
                            ckl::TileAddressing::Offset);
                        DataflowBuffer latent(cb_k_latent_tile), scales(cb_k_scale_bcast), k_in(cb_k_in);
                        ckl::eltwise_chain(
                            ckl::IterationShape::grid(scale_blocks, tiles_per_scale_block),
                            ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, latent_in, scale_in>{latent, scales},
                            ckl::PackTile<k_in_out>{k_in, row_tile * vDHt});
                    }
                    tilize_packed_field<
                        cb_k_rm,
                        cb_k_rope_rm,
                        cb_k_rope_tile,
                        rope_physical_ct,
                        rope_DHt,
                        rope_offset_16b,
                        dq_slab_group>();
                    sdpa_cb_pop_front_out_of_line(cb_k_rm, dq_slab_group * tt::constants::TILE_HEIGHT);
                }
                sdpa_cb_push_back_out_of_line(cb_k_in, Skt * k_in_row_tiles);
            } else if (fed) {
                // the reader pushed this chunk's tiles from a helper core
            } else if constexpr (sdpa_ablate & 1) {
                k_rm_cb.wait_front(Skt * tt::constants::TILE_HEIGHT);
                k_rm_cb.pop_front(Skt * tt::constants::TILE_HEIGHT);
                k_in_cb.reserve_back(Skt * DHt);
                k_in_cb.push_back(Skt * DHt);
            } else {
                SDPA_PHASE_ZONE("sdpa-tilize");
                // tilize K rows -> [Skt, DHt] (waits on reader cb_k_rm -> absorbs the K-read stall)
                compute_kernel_lib::tilize<DHt, cb_k_rm, cb_k_in>(
                    /*num_blocks=*/Skt, /*total_input_pages=*/Skt * tt::constants::TILE_HEIGHT);
            }
            // fp8 K tilize leaves srcA in fp8. QK reads K (transposed -> srcA) and Q (srcB), so restore
            // srcA=cb_k_in (bfp8 for fp8 K), srcB=cb_q_in. Reconfigure the tiled descriptor geometry/strides;
            // mm_no_mop_init_short only programs the matmul MOP.
            reconfig_full_operand(cb_k_in, cb_q_in);
            // K tilize also leaves the packer on its last output: cb_k_in (bfp8 for fp8 K), or the BF16 RoPE tiles for
            // scaled KV. Restore bf16 once per chunk for the downstream packs (cb_qk_im/max/sum/out share its
            // geometry); configure_pack_width in the qg loop refreshes only the MOP.
            // Without a K tilize here the packer's last output varies.
            if (fed || (sdpa_ablate & 1)) {
                pack_reconfig_data_format(cb_qk_im);
            } else {
                pack_reconfig_data_format(scaled_kv ? cb_k_rope_tile : cb_k_in, cb_qk_im);
            }

            const bool is_first = (chunk == 0);
            const bool is_last = (chunk == num_active_chunks - 1);
            const bool has_mask = (chunk_base + chunk) == token_chunks - 1;  // only the token's last active chunk

            // cb_qk_im / sum_cur / out_cur span all Sqt rows; the qg loop fills them band-by-band (sub_exp & PV
            // pack at absolute row offsets; reduce/corr reserve+push per band).
            qk_cb.reserve_back(Sqt * KT_stride);
            sum_cur.reserve_back(Sqt);
            out_cur.reserve_back(Sqt * vDHt_out);
            k_in_cb.wait_front(Skt * k_in_row_tiles);  // shared by every query group (QK + PV)
            if constexpr (scaled_kv) {
                rope_tile_cb.wait_front(Skt * rope_DHt);
            }
            q_in_cb.wait_front(Sqt * DHt);

            // Boundary geometry (last chunk, same for every row): keys [valid_last, k_chunk) are sentinels ->
            // -inf. Key tiles [full_start, Skt) are fully masked (cb_neginf); a mid-tile boundary masks the
            // straddling tile part_t via cb_mask_part.
            const uint32_t valid_last = num_valid_keys - (token_chunks - 1) * k_chunk_keys;
            const uint32_t full_start = (valid_last + tt::constants::TILE_WIDTH - 1) / tt::constants::TILE_WIDTH;
            const uint32_t part_t = valid_last / tt::constants::TILE_WIDTH;
            const bool has_part_mask = has_mask && (valid_last % tt::constants::TILE_WIDTH != 0);

            // DST holds qsb query tile-rows; process Sqt rows in q_groups passes (one pass when qsb==Sqt).
            for (uint32_t qg = 0; qg < q_groups; ++qg) {
                const uint32_t row_base = qg * qsb;  // first query tile-row of this group

                // Several query groups: PACK runs the softmax exp at the softmax scale (salad's correction below
                // re-inits it to unit scale). One group runs it on MATH (sub_exp_block_bcast_cols_math inits it).
                if constexpr (q_groups != 1) {
                    exp_packthread_tile_init<true, scale_fp32, InputClamping::None>();
                }

                // ===== Phase 1: Q@Kᵀ -> cb_qk_im band, mask, running row-max =====
                {
                    SDPA_PHASE_ZONE("sdpa-qk");
                    // QK reads K into srcA and Q into srcB. The first group follows reconfig_full_operand above; a
                    // later group follows the previous group's BF16 intermediates.
                    if constexpr (q_groups > 1) {
                        if (qg > 0) {
                            reconfig_data_format(cb_qk_im, cb_k_in, cb_qk_im, cb_q_in);
                        }
                    }
                    if constexpr (scaled_kv) {
                        // The unpacker's 16-bit step counts 16-byte words. Both fields fit the
                        // BF16 upper bound of 128 words/tile. Wider fields keep single-column QK.
                        constexpr bool stride_fits = vDHt <= 0xffff / 128 && rope_DHt <= 0xffff / 128;
                        constexpr uint32_t qk_rows =
                            stride_fits && key_cols_per_group < qsb && key_cols_per_row > 1 ? 1 : qsb;
                        constexpr uint32_t qk_cols =
                            stride_fits ? (qk_rows == 1 ? key_cols_per_row : key_cols_per_group) : 1;
                        configure_row_pack_width(cb_qk_im, qk_cols);
                        qk_field<k_fidelity, cb_q_in, cb_k_in, Skt, qk_rows, qk_cols>(
                            cb_qk_im, DHt, 0, vDHt, row_base, qsb);
                        pack_reconfig_l1_acc(1);
                        // Only MATH receives the JIT fidelity and uses it in the matmul.
#ifdef TRISC_MATH
                        constexpr auto rope_fidelity = MATH_FIDELITY;
#else
                        constexpr auto rope_fidelity = k_fidelity;
#endif
                        reconfig_data_format_srca(cb_k_in, cb_k_rope_tile);
                        qk_field<rope_fidelity, cb_q_in, cb_k_rope_tile, Skt, qk_rows, qk_cols>(
                            cb_qk_im, DHt, vDHt, rope_DHt, row_base, qsb);
                        pack_reconfig_l1_acc(0);
                    } else if constexpr (!(sdpa_ablate & 2)) {
                        configure_row_pack_width(cb_qk_im, 1);
                        qk_field<k_fidelity, cb_q_in, cb_k_in, Skt, qsb, 1>(
                            cb_qk_im, DHt, 0, DHt, row_base, qsb, qk_skip_tiles);
                    }
                    // Publish the band to UNPACK while holding wr_ptr (for the in-place mask/sub_exp).
                    cb_push_back_hold_wr_ptr(cb_qk_im, qsb * KT_stride);
                }

                {
                    SDPA_PHASE_ZONE("sdpa-softmax");
                    // QK left srcA on K (its RoPE tiles for scaled KV), srcB on Q. The mask/reduce/sub_exp read
                    // cb_qk_im (srcA) + bf16 scalers (srcB); restore both to bf16.
                    reconfig_data_format(scaled_kv ? cb_k_rope_tile : cb_k_in, cb_qk_im, cb_q_in, cb_scale);
                    if (has_mask) {
                        qk_cb.wait_front((qg + 1) * qsb * KT_stride);  // band visible before the in-place mask
                        // Same mask for every query row of this group. cb_mask_part stays until popped after the group
                        // loop.
                        if (full_start < Skt) {
                            add_row_mask<cb_qk_im, cb_neginf, KT_stride>(row_base, qsb, full_start, Skt - full_start);
                        }
                        if (has_part_mask) {
                            add_row_mask<cb_qk_im, cb_mask_part, KT_stride>(row_base, qsb, part_t, 1);
                        }
                        pack_to_unpack_sync();  // mask PACK writes must be visible to the row-max UNPACK
                    }
                    // running row-max (MAX-only; eltwise-max against prev on chunk>0)
                    max_cur.reserve_back(qsb);
                    configure_single_tile_pack(max_cur.get_cb_id());
                    reduce_c_row_group<cb_qk_im, cb_scale, KT_stride>(
                        max_cur.get_cb_id(),
                        max_prev.get_cb_id(),
                        /*row_group_index=*/qg,
                        /*do_eltwise_max=*/!is_first,
                        qsb,
                        Skt);
                    sdpa_cb_push_back_out_of_line(max_cur.get_cb_id(), qsb);

                    // sub_exp in place: cb_qk_im = exp((cb_qk_im - max)*scale); partial row-sum -> sum_cur (L1-acc).
                    if constexpr (q_groups == 1) {
                        sub_exp_block_bcast_cols_math<scale_fp32>(
                            cb_qk_im, max_cur.get_cb_id(), sum_cur.get_cb_id(), Skt, qsb, key_cols_per_row);
                    } else {
                        for (uint32_t kc = 0; kc < Skt; kc += exp_sbw) {
                            sub_exp_block_bcast_cols<false, scale_fp32>(
                                cb_qk_im,
                                max_cur.get_cb_id(),
                                sum_cur.get_cb_id(),
                                /*cols_in_row=*/Skt,
                                /*q_subblock=*/qg,
                                /*global_col_base=*/kc,
                                /*sbh=*/qsb,
                                /*sbw=*/exp_sbw);
                        }
                    }
                    pack_to_unpack_sync();  // sub_exp PACK writes must be visible to the V-matmul UNPACK
                }

                // ===== Phase 2: probs@V -> out_cur band =====
                if constexpr (!(sdpa_ablate & 4)) {
                    SDPA_PHASE_ZONE("sdpa-pv");
                    qk_cb.wait_front((qg + 1) * qsb * KT_stride);
                    // out[q,vd]=Σprobs·K, V = the latent feature cols. PV reads V into srcA and
                    // probs (cb_qk_im) into srcB (operands swap); set srcA=cb_k_in, srcB=cb_qk_im.
                    reconfig_data_format(cb_qk_im, cb_k_in, cb_scale, cb_qk_im);
                    mm_no_mop_init_short_fidelity<k_fidelity>(
                        cb_qk_im, cb_k_in, /*transpose=*/false, pv_cols, pv_rows, Skt);
                    configure_row_pack_width(out_cur.get_cb_id(), pv_cols);
                    for (uint32_t row = 0; row < qsb; row += pv_rows) {
                        for (uint32_t vd = 0; vd < vDHt_out; vd += pv_cols) {
                            blocked_matmul_and_pack_at<
                                k_fidelity,
                                false,
                                cb_qk_im,
                                cb_k_in,
                                /*in1_stride=*/k_in_row_tiles,
                                /*out_num_cols=*/vDHt_out>(
                                out_cur.get_cb_id(),
                                /*in0_index_start=*/(row_base + row) * Skt,
                                /*in1_index_start=*/v_offset + vd,
                                /*output_row=*/row_base + row,
                                /*out_col_offset=*/vd,
                                /*subblock_w=*/pv_cols,
                                /*subblock_h=*/pv_rows,
                                /*inner_dim=*/Skt,
                                /*matmul_stride=*/Skt);
                        }
                    }
                    // Flush PV's HELD out_cur packs (push_back deferred to after the group loop) so SALAD's
                    // L1-accumulate (!is_first) reads them; normalize reads post-push_back, so it is covered.
                    pack_to_unpack_sync();
                    reconfig_data_format_srca(cb_k_in, cb_qk_im);  // PV left srcA in cb_k_in's format; restore bf16
                }

                // ===== SALAD flash combine (skip on the first chunk) =====
                if (!is_first && (sdpa_ablate & 8)) {
                    sum_prev.wait_front(Sqt);
                    out_prev.wait_front(qsb * vDHt_out);
                    sdpa_cb_pop_front_out_of_line(out_prev.get_cb_id(), qsb * vDHt_out);
                } else if (!is_first) {
                    SDPA_PHASE_ZONE("sdpa-salad");
                    // cur += prev * exp((prev_max - cur_max) * scale). out_prev is consumed front-first per group
                    // (popped below); sum_prev is indexed cumulatively by qg.
                    rescale_term<qsb, vDHt_out, max_pack_width, scale_fp32>(
                        max_prev.get_cb_id(),
                        max_cur.get_cb_id(),
                        cb_corr,
                        out_prev.get_cb_id(),
                        sum_prev.get_cb_id(),
                        out_cur.get_cb_id(),
                        sum_cur.get_cb_id(),
                        qg,
                        /*accumulate=*/true);
                    // This band consumed the previous output.
                    sdpa_cb_pop_front_out_of_line(out_prev.get_cb_id(), qsb * vDHt_out);
                }
            }  // query groups

            // Pop cb_mask_part once: every group bcast-added the same straddling-tile mask.
            if (has_part_mask) {
                sdpa_cb_pop_front_out_of_line(cb_mask_part, 1);
            }
            // prev max/sum consumed into cur (out_prev popped per band above).
            if (!is_first) {
                sdpa_cb_pop_front_out_of_line(max_prev.get_cb_id(), Sqt);
                sdpa_cb_pop_front_out_of_line(sum_prev.get_cb_id(), Sqt);
            }

            // Publish cur.sum / cur.out (running state for the next chunk, or the final result).
            sdpa_cb_push_back_out_of_line(sum_cur.get_cb_id(), Sqt);
            sdpa_cb_push_back_out_of_line(out_cur.get_cb_id(), Sqt * vDHt_out);

            if (is_last && split_head) {
                // split-K HEAD: the writer sends the unnormalized state from these buffers to core i-1 (which merges
                // it). Pop them only after its ack, so the next segment cannot overwrite them first.
                CircularBuffer head_ready(cb_head_ready), head_ack(cb_head_ack);
                head_ready.reserve_back(1);
                sdpa_cb_push_back_out_of_line(cb_head_ready, 1);
                head_ack.wait_front(1);
                sdpa_cb_pop_front_out_of_line(cb_head_ack, 1);
                sdpa_cb_pop_front_out_of_line(out_cur.get_cb_id(), Sqt * vDHt_out);
                sdpa_cb_pop_front_out_of_line(sum_cur.get_cb_id(), Sqt);
                sdpa_cb_pop_front_out_of_line(max_cur.get_cb_id(), Sqt);
            } else if (is_last) {
                // Finalize: row-sum (matmul vs col-identity) -> recip -> out *= 1/sum -> row-major cb_out_rm (with an
                // attention sink: -> cb_out_im, untilized at the end of the token).
                // normalize_row_streaming is DST-safe for any sbh, so it does all Sqt rows in one call.
                uint32_t fin_sum = sum_cur.get_cb_id(), fin_out = out_cur.get_cb_id();
                if (split_tail && merge_split_tail<
                                      Sqt,
                                      qsb,
                                      vDHt_out,
                                      max_pack_width,
                                      scale_fp32,
                                      cb_merge_ctrl,
                                      cb_recv_out,
                                      cb_recv_max,
                                      cb_recv_sum,
                                      cb_qk_im,
                                      cb_corr>(max_prev, max_cur, sum_prev, sum_cur, out_prev, out_cur)) {
                    fin_sum = sum_prev.get_cb_id();
                    fin_out = out_prev.get_cb_id();
                }
                if constexpr (use_attention_sink) {
                    normalize_row_streaming<
                        /*profiling_enabled=*/false,
                        vDHt_out,
                        dst_size,
                        cb_col_identity,
                        cb_recip_scratch,
                        cb_out_im,
                        scale_fp32,
                        use_attention_sink,
                        cb_attention_sink,
                        sink_per_row>(fin_sum, fin_out, Sqt, max_cur.get_cb_id());
                } else {
                    // Normalized rows go straight from DEST to row-major cb_out_rm (no cb_out_im untilize pass).
                    normalize_rows_untilize<vDHt_out, dst_size, cb_col_identity, cb_recip_scratch, cb_out_rm>(
                        fin_sum, fin_out, Sqt);
                }
                sdpa_cb_pop_front_out_of_line(max_cur.get_cb_id(), Sqt);  // running max no longer needed
            }

            // Release the held cb_qk_im rows + this chunk's K (consumed by QK and PV).
            sdpa_cb_pop_front_out_of_line(cb_qk_im, Sqt * KT_stride);
            sdpa_cb_pop_front_out_of_line(cb_k_in, Skt * k_in_row_tiles);
            if constexpr (scaled_kv) {
                sdpa_cb_pop_front_out_of_line(cb_k_rope_tile, Skt * rope_DHt);
            }

            swap_cb(max_prev, max_cur);  // prev <-> cur for the next chunk
            swap_cb(sum_prev, sum_cur);
            swap_cb(out_prev, out_cur);
        }

        // All chunks have consumed Q for this token.
        sdpa_cb_pop_front_out_of_line(cb_q_in, Sqt * DHt);

        // Only the attention-sink normalization produces tiled output.
        if constexpr (use_attention_sink) {
            if (!split_head) {
                compute_kernel_lib::untilize<vDHt_out, cb_out_im, cb_out_rm>(/*num_blocks=*/Sqt);
            }
        }
    }
}
