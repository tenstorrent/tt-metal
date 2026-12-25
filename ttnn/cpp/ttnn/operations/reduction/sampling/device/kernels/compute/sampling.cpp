// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/topk.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rand.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rounding.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "ckernel_sfpu.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#ifdef SAMPLING_TOP64
#include "ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/compute/topk_common_funcs.hpp"
#endif /* SAMPLING_TOP64 */

#define DEBUG_PRINT 0
using namespace ckernel;

namespace {

template <typename ObjDFB>
void generate_rand_tile(ObjDFB& dfb_obj, const uint32_t seed) {
    const uint32_t dfb_id = dfb_obj.get_id();
    compute_kernel_hw_startup(dfb_id, dfb_id);
    copy_init(dfb_id);

    // The writer compares an FP32 cumulative probability against one threshold. This kernel keeps
    // 16-bit dest on Wormhole/Blackhole (the top-k index path is UInt16), so a Float32 pack of the
    // random tile would still round to BF16 and the threshold would sit on the 1/256 grid. Instead
    // each element is a digit in {0, ..., 255}: rand_tile's range is inclusive, so the scale is the
    // last FP32 value below 256 and the SFPU floor makes an integer. Integers through 255 are exact
    // in BF16, and the writer joins three of them into a uniform on k/2^24. That is the FP32 ulp on
    // [0.5, 1), not the BF16 grid and not the old 255/256 cap.
    constexpr uint32_t rand_scale = 0x437FFFFFU;  // nextafter(256.0f, 0.0f)
    constexpr uint32_t rand_from = 0;

    if (seed != 0) {
        rand_tile_init(seed);
    }
    dfb_obj.reserve_back(1);

    tile_regs_acquire();
    rand_tile(0, rand_from, rand_scale);
    rounding_op_tile_init();
    floor_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, dfb_id, 0);
    tile_regs_release();

    dfb_obj.push_back(1);
}

}  // namespace

template <uint32_t in0_dfb, uint32_t in1_dfb, uint32_t rows, uint32_t cols, typename In0DFB, typename In1DFB>
void sub_exp_block_bcast_cols_inplace(In0DFB& in0_dfb_obj, In1DFB& in1_dfb_obj) {
    ASSERT(in0_dfb_obj.get_id() == in0_dfb);
    ASSERT(in1_dfb_obj.get_id() == in1_dfb);
    // Precondition: in0_cb has rows*cols produced
    // Precondition: in1_cb has rows produced
    // Postcondition: in0_cb has rows*cols produced
    // Postcondition: in1_cb has rows produced

    sub_bcast_cols_init(in0_dfb, in1_dfb);
    exp_tile_init<true>();
    in0_dfb_obj.wait_front(rows * cols);
    in1_dfb_obj.wait_front(rows);

    constexpr uint32_t dst_tiles = 1;       // SUB_EXP_GRANULARITY;
    constexpr uint32_t granularity = cols;  // #>> LOG2_SUB_EXP_GRANULARITY;
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t u = 0; u < granularity; u++) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                sub_tiles_bcast_cols(in0_dfb, in1_dfb, j, i, j);
                exp_tile<true>(j);
            }
            tile_regs_commit();

            in0_dfb_obj.pop_front(dst_tiles);
            in0_dfb_obj.reserve_back(dst_tiles);

            tile_regs_wait();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                pack_tile(j, in0_dfb);
            }
            tile_regs_release();

            in0_dfb_obj.push_back(dst_tiles);
        }
    }
}

namespace {

template <typename In0DFB, typename In1DFB>
void add_block_inplace(In0DFB& in0_dfb_obj, In1DFB& in1_dfb_obj, uint32_t num_tiles) {
    // Precondition: in0_cb and in1_cb have num_tiles produced
    // Postcondition: in0_cb has num_tiles produced
    // Postcondition: in1_cb has num_tiles produced
    const uint32_t in0_dfb = in0_dfb_obj.get_id();
    const uint32_t in1_dfb = in1_dfb_obj.get_id();

    reconfig_data_format(in0_dfb, in1_dfb);
    add_init(in0_dfb, in1_dfb);
    in0_dfb_obj.wait_front(static_cast<uint16_t>(num_tiles));
    in1_dfb_obj.wait_front(static_cast<uint16_t>(num_tiles));
    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        add_tiles(in0_dfb, in1_dfb, 0, i, 0);
        tile_regs_commit();

        in0_dfb_obj.pop_front(1);
        in0_dfb_obj.reserve_back(1);

        tile_regs_wait();
        pack_reconfig_data_format(in0_dfb);
        pack_tile(0, in0_dfb);
        tile_regs_release();

        in0_dfb_obj.push_back(1);
    }
}

template <typename In0DFB, typename In1DFB, typename OutDFB>
void mul_block_bcast_cols(
    In0DFB& in0_dfb_obj, In1DFB& in1_dfb_obj, OutDFB& out_dfb_obj, uint32_t rows, uint32_t cols) {
    // Precondition: in0_cb has rows*cols produced
    // Precondition: in1_cb has rows produced
    // Postcondition: in0_cb has rows*cols produced
    // Postcondition: in1_cb has rows consumed

    const uint32_t in0_dfb = in0_dfb_obj.get_id();
    const uint32_t in1_dfb = in1_dfb_obj.get_id();
    const uint32_t out_dfb = out_dfb_obj.get_id();

    const uint32_t num_tiles = rows * cols;
    mul_bcast_cols_init(in0_dfb, in1_dfb);
    in0_dfb_obj.wait_front(static_cast<uint16_t>(num_tiles));
    in1_dfb_obj.wait_front(static_cast<uint16_t>(rows));
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            tile_regs_acquire();
            mul_tiles_bcast_cols(in0_dfb, in1_dfb, 0, i, 0);
            tile_regs_commit();

            in0_dfb_obj.pop_front(1);
            out_dfb_obj.reserve_back(1);

            tile_regs_wait();
            pack_tile(0, out_dfb);
            tile_regs_release();

            out_dfb_obj.push_back(1);
        }
    }
    in1_dfb_obj.pop_front(static_cast<uint16_t>(rows));
}

template <typename InDFB>
void recip_block_inplace(InDFB& in_dfb_obj, uint32_t num_tiles) {
    // Precondition: in_cb has num_tiles produced
    // Postcondition: in_cb has num_tiles produced
    const uint32_t in_dfb = in_dfb_obj.get_id();

    copy_init(in_dfb);
    recip_tile_init();

    in_dfb_obj.wait_front(static_cast<uint16_t>(num_tiles));
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        copy_tile(in_dfb, 0, 0);
        recip_tile(0);
        tile_regs_commit();

        in_dfb_obj.pop_front(1);
        in_dfb_obj.reserve_back(1);

        tile_regs_wait();
        pack_tile(0, in_dfb);
        tile_regs_release();

        in_dfb_obj.push_back(1);
    }
}

}  // namespace

template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t in0_dfb,
    uint32_t scale_dfb,
    uint32_t out_dfb,
    uint32_t rows,
    uint32_t cols,
    typename In0DFB,
    typename ScaleDFB,
    typename OutDFB>
void reduce_c(In0DFB& in0, ScaleDFB& scale, OutDFB& out) {
    // Postcondition: in0_cb has rows*cols produced (WaitUpfrontNoPop — tiles not consumed)
    // Postcondition: out_cb has rows produced
    compute_kernel_lib::reduce<
        pool_type,
        reduce_dim,
        in0_dfb,
        scale_dfb,
        out_dfb,
        compute_kernel_lib::ReduceInputPolicy::WaitUpfrontNoPop,
        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT>(
        in0, scale, out, compute_kernel_lib::ReduceInputBlockShape::of(rows, cols));
}

template <
    uint32_t Ht,
    uint32_t Wt,
    uint32_t K,
    uint32_t logWt,
    uint32_t logk,
    uint32_t input_dfb_index,
    uint32_t index_dfb_index,
    uint32_t input_transposed_dfb_index,
    uint32_t index_transposed_dfb_index,
    uint32_t values_dfb_index,
    uint32_t output_ind_dfb_index,
    uint32_t tile_width,
    bool first_call,
    bool stable_sort,
    typename InputDFB,
    typename IndexDFB,
    typename InputTransposedDFB,
    typename IndexTransposedDFB,
    typename ValuesDFB,
    typename OutputIndDFB>
void top_k(
    InputDFB& input_dfb,
    IndexDFB& index_dfb,
    InputTransposedDFB& input_transposed_dfb,
    IndexTransposedDFB& index_transposed_dfb,
    ValuesDFB& values_dfb,
    OutputIndDFB& output_ind_dfb) {
#ifndef SAMPLING_TOP64
    // dest indices for where to unpack the tiles for the llk
    // the input goes in index 0,1 and the index goes in index 2,3
    constexpr uint32_t input_dest_start = 0;
    constexpr uint32_t index_dest_start = 2;
    constexpr uint32_t input_dest_end = 1;
    constexpr uint32_t index_dest_end = 3;
#else /* SAMPLING_TOP64 */
    static_assert(K == 32 || K == 64);
    static_assert(K <= Wt * tile_width);
    constexpr uint32_t Kt = K / tile_width;
    constexpr bool switch_dir = K == 64;
#endif /* SAMPLING_TOP64 */
    ckernel::topk_tile_init();

#ifndef SAMPLING_TOP64
    if (first_call) {
        transpose_init(input_dfb_index);
    }
#endif /* ! SAMPLING_TOP64 */
    for (uint32_t ht = 0; ht < Ht; ++ht) {
#ifndef SAMPLING_TOP64
        const bool ascending = false;
        input_transposed_dfb.reserve_back(Wt);
        index_transposed_dfb.reserve_back(Wt);

        // streaming in input and index tiles to transpose and bitonic local sort them, two tiles at a time
        for (uint32_t wt = 0; wt < Wt; wt += 2) {
            // local sort into k groups
            input_dfb.wait_front(2);
            index_dfb.wait_front(2);

            tile_regs_acquire();
            reconfig_data_format_srca(input_dfb_index);
            transpose_init(input_dfb_index);
            transpose_tile(input_dfb_index, 0, 0);
            transpose_tile(input_dfb_index, 1, 1);

            reconfig_data_format_srca(index_dfb_index);
            transpose_init(index_dfb_index);
            transpose_tile(index_dfb_index, 0, 2);
            transpose_tile(index_dfb_index, 1, 3);

            // llk_topk_sort -> inplace
            // stable_sort: equal values keep their original (lowest) position, so the candidate the
            // top-k keeps for a tie does not depend on how the bitonic network happens to swap.
            if constexpr (stable_sort) {
                ckernel::topk_canonicalize_negzero_values(0);
            }
            ckernel::topk_local_sort<
                stable_sort,
                DST_ACCUM_MODE,
                /*fused=*/false,
                /*rank_stamped=*/false,
                ckernel::TopkTieOrder::Descending>(0, static_cast<int>(ascending), logk - 1);

            tile_regs_commit();

            input_dfb.pop_front(2);
            index_dfb.pop_front(2);

            tile_regs_wait();
            // pack value tiles into cb_intermed0
            pack_reconfig_data_format(input_transposed_dfb_index);
            pack_tile(0, input_transposed_dfb_index);
            pack_tile(1, input_transposed_dfb_index);

            // pack index tiles into cb_intermed1
            pack_reconfig_data_format(index_transposed_dfb_index);
            pack_tile(2, index_transposed_dfb_index);
            pack_tile(3, index_transposed_dfb_index);
            tile_regs_release();
        }

        input_transposed_dfb.push_back(Wt);
        index_transposed_dfb.push_back(Wt);

        // iterative divide and conquer on pairs of tiles (bitonic topk merge and rebuild)
        // first iteration we compare 0th and 1st tile, then 2nd and 3rd, etc. We get the sorted top 32 values in each
        // pair. second iteration we compare 0th and 2nd tile, then 4th and 6th, etc. logWt iteration we compare 0th and
        // Wt/2 tile single buffer as we can pack tiles back in-place
#else /* SAMPLING_TOP64 */
        bool ascending = false;
        // Use the same merge schedule as ttnn.topk. The former sampling-only
        // schedule retained one tile from every pair, irreversibly discarding
        // ranks 32..63 before the writer could sample them.
        process_and_sort_tiles<stable_sort, false, true, ckernel::TopkTieOrder::Descending>(
            input_dfb,
            index_dfb,
            input_transposed_dfb,
            index_transposed_dfb,
            Wt,
            switch_dir,
            ascending,
            logk - 1);
        uint32_t num_k_sequences = Wt * tile_width / K;
        uint32_t seq_per_2tiles = 2;
#endif /* SAMPLING_TOP64 */
        for (uint32_t m_iter = 0; m_iter < logWt; ++m_iter) {
#ifndef SAMPLING_TOP64
            bool a = false;
            input_transposed_dfb.wait_front(Wt);
            index_transposed_dfb.wait_front(Wt);

            for (uint32_t left_ind = 0; left_ind < Wt - (1u << m_iter); left_ind += 2u << m_iter) {
                const uint32_t right_ind = left_ind + (1u << m_iter);
                tile_regs_acquire();

                reconfig_data_format_srca(index_transposed_dfb_index, input_transposed_dfb_index);
                copy_init(input_transposed_dfb_index);
                copy_tile(input_transposed_dfb_index, left_ind, input_dest_start);
                copy_tile(input_transposed_dfb_index, right_ind, input_dest_end);

                // unpack indices into dest
                reconfig_data_format_srca(input_transposed_dfb_index, index_transposed_dfb_index);
                copy_init(index_transposed_dfb_index);
                copy_tile(index_transposed_dfb_index, left_ind, index_dest_start);
                copy_tile(index_transposed_dfb_index, right_ind, index_dest_end);

                // merge values - move larger 32 values into 0th dest and lower 32 values into 1st dest
                ckernel::topk_merge<
                    /*idir=*/false,
                    stable_sort,
                    DST_ACCUM_MODE,
                    /*fused=*/false,
                    /*rank_stamped=*/false,
                    ckernel::TopkTieOrder::Descending>(0, static_cast<int>(m_iter), K);
                // sort within the larger 32 values
                ckernel::topk_rebuild<
                    stable_sort,
                    DST_ACCUM_MODE,
                    /*fused=*/false,
                    /*rank_stamped=*/false,
                    ckernel::TopkTieOrder::Descending>(
                    0, static_cast<uint32_t>(a), static_cast<int>(m_iter), K, logk, true);

                tile_regs_commit();
                tile_regs_wait();
                // pack value tiles in-place in the single-buffered cb_intermed0, we only need the upper 32 values for
                // topk, which was in input_dest_start
                pack_reconfig_data_format(input_transposed_dfb_index);
                pack_tile<true>(input_dest_start, input_transposed_dfb_index, left_ind);

                // pack index tiles in-place in the single-buffered cb_intermed1, we only need the upper 32 values for
                // topk, which was in index_dest_start
                pack_reconfig_data_format(index_transposed_dfb_index);
                pack_tile<true>(index_dest_start, index_transposed_dfb_index, left_ind);
                tile_regs_release();
                a = !a;
            }

            input_transposed_dfb.reserve_back(Wt);
            index_transposed_dfb.reserve_back(Wt);

            input_transposed_dfb.pop_front(Wt);
            index_transposed_dfb.pop_front(Wt);

            input_transposed_dfb.push_back(Wt);
            index_transposed_dfb.push_back(Wt);
        }

        constexpr uint32_t Kt = K % tile_width == 0 ? K / tile_width : (K / tile_width) + 1;

        // transpose value tiles and pack into output buffer
        reconfig_data_format_srca(input_transposed_dfb_index);
        transpose_init(input_transposed_dfb_index);
        pack_reconfig_data_format(input_transposed_dfb_index);
        input_transposed_dfb.wait_front(Wt);
        for (uint32_t i = 0; i < Kt; ++i) {
            tile_regs_acquire();
            transpose_tile(input_transposed_dfb_index, i, 0);
            tile_regs_commit();

            values_dfb.reserve_back(1);

            tile_regs_wait();
            pack_tile(0, values_dfb_index);
            tile_regs_release();

            values_dfb.push_back(1);
        }
        input_transposed_dfb.pop_front(Wt);

        // transpose index tiles and pack into output buffer
        reconfig_data_format_srca(index_transposed_dfb_index);
        transpose_init(index_transposed_dfb_index);
        pack_reconfig_data_format(index_transposed_dfb_index);
        index_transposed_dfb.wait_front(Wt);
        for (uint32_t i = 0; i < Kt; ++i) {
            tile_regs_acquire();
            transpose_tile(index_transposed_dfb_index, i, 0);
            tile_regs_commit();

            output_ind_dfb.reserve_back(1);

            tile_regs_wait();
            pack_tile(0, output_ind_dfb_index);
            tile_regs_release();

            output_ind_dfb.push_back(1);
#else /* SAMPLING_TOP64 */
            process_iteration<stable_sort, false, ckernel::TopkTieOrder::Descending>(
                m_iter,
                K,
                Wt,
                num_k_sequences,
                Kt,
                input_transposed_dfb,
                index_transposed_dfb,
                0,
                1,
                2,
                3,
                true,
                switch_dir,
                logk,
                seq_per_2tiles,
                true);
#endif /* SAMPLING_TOP64 */
        }
#ifndef SAMPLING_TOP64
        index_transposed_dfb.pop_front(Wt);
#else /* SAMPLING_TOP64 */
        transpose_and_pack(input_transposed_dfb, values_dfb, Kt, Wt);
        transpose_and_pack(index_transposed_dfb, output_ind_dfb, Kt, Wt);
#endif /* SAMPLING_TOP64 */
    }
    sfpu::_init_sfpu_config_reg();
}

template <uint32_t in0_dfb, uint32_t in1_scalar_dfb, uint32_t num_tiles, typename In0DFB, typename In1ScalarDFB>
void mul_block_bcast_scalar_inplace(In0DFB& in0_dfb_obj, In1ScalarDFB& in1_scalar_dfb_obj) {
    ASSERT(in0_dfb_obj.get_id() == in0_dfb);
    ASSERT(in1_scalar_dfb_obj.get_id() == in1_scalar_dfb);
    // Precondition: in0_cb has num_tiles produced
    // Precondition: in1_scalar_cb has 1 produced
    // Postcondition: in0_cb has num_tiles produced
    // Postcondition: in1_scalar_cb has 1 produced

    const uint32_t dst_tiles = num_tiles;
    const uint32_t granularity = 1;

    reconfig_data_format(in0_dfb, in1_scalar_dfb);
    mul_bcast_scalar_init(in0_dfb, in1_scalar_dfb);
    in0_dfb_obj.wait_front(num_tiles);
    in1_scalar_dfb_obj.wait_front(1);

    for (uint32_t g = 0; g < granularity; ++g) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < dst_tiles; ++i) {
            mul_tiles_bcast_scalar(in0_dfb, in1_scalar_dfb, i, 0, i);
        }
        tile_regs_commit();

        in0_dfb_obj.pop_front(static_cast<uint16_t>(dst_tiles));
        in0_dfb_obj.reserve_back(static_cast<uint16_t>(dst_tiles));

        tile_regs_wait();
        for (uint32_t i = 0; i < dst_tiles; ++i) {
            pack_tile(i, in0_dfb);
        }
        tile_regs_release();

        in0_dfb_obj.push_back(static_cast<uint16_t>(dst_tiles));
    }
}

void kernel_main() {
    constexpr auto Ht = get_arg(args::Ht);
    constexpr auto Wt = get_arg(args::Wt);
    constexpr auto logWt = get_arg(args::logWt);
    constexpr auto seed = get_arg(args::seed);
    constexpr auto tile_width = get_arg(args::tile_width);
    // Stable top-k: on exact value ties the candidate at the lowest position wins, so the sampled
    // token does not depend on how the bitonic network happens to swap equal values.
    constexpr bool stable_sort = get_arg(args::stable_sort) == 1;

    DataflowBuffer rand_tile_dfb(dfb::rand_tile);
    DataflowBuffer input_values_dfb(dfb::input_values);
    DataflowBuffer index_dfb(dfb::index);
    DataflowBuffer input_transposed_dfb(dfb::input_transposed);
    DataflowBuffer index_transposed_dfb(dfb::index_transposed);
    DataflowBuffer values_dfb(dfb::values);
    DataflowBuffer output_ind_dfb(dfb::output_ind);
    DataflowBuffer topk_mask_dfb(dfb::topk_mask);
    DataflowBuffer temp_dfb(dfb::temp);
    DataflowBuffer scaler_max_dfb(dfb::scaler_max);
    DataflowBuffer scaler_sum_dfb(dfb::scaler_sum);
    DataflowBuffer cur_max_dfb(dfb::cur_max);
    DataflowBuffer cur_sum_dfb(dfb::cur_sum);
    DataflowBuffer local_vals_dfb(dfb::local_vals);

    generate_rand_tile(rand_tile_dfb, seed);

#ifndef SAMPLING_TOP64
    const uint32_t nearest32_K = 32;
    const uint32_t logk = 5;  // log(32)
#else /* SAMPLING_TOP64 */
    constexpr uint32_t nearest32_K = get_arg(args::max_k);
    constexpr uint32_t logk = nearest32_K == 64 ? 6 : 5;
#endif /* SAMPLING_TOP64 */

    // top-k
    top_k<
        Ht,
        Wt,
        nearest32_K,
        logWt,
        logk,
        dfb::input_values,
        dfb::index,
        dfb::input_transposed,
        dfb::index_transposed,
        dfb::values,
        dfb::output_ind,
        tile_width,
        true,
        stable_sort>(
        input_values_dfb, index_dfb, input_transposed_dfb, index_transposed_dfb, values_dfb, output_ind_dfb);
    constexpr uint32_t Kt = nearest32_K / tile_width;

    // scale temperature

    // mask out all values except the top-k
    topk_mask_dfb.wait_front(Kt);
    add_block_inplace(values_dfb, topk_mask_dfb, Ht * Kt);
    mul_block_bcast_scalar_inplace<dfb::values, dfb::temp, Ht * Kt>(values_dfb, temp_dfb);
    // softmax
    reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, dfb::values, dfb::scaler_max, dfb::cur_max, Ht, Kt>(
        values_dfb, scaler_max_dfb, cur_max_dfb);

    sub_exp_block_bcast_cols_inplace<dfb::values, dfb::cur_max, Ht, Kt>(values_dfb, cur_max_dfb);
    reduce_c<PoolType::SUM, ReduceDim::REDUCE_ROW, dfb::values, dfb::scaler_sum, dfb::cur_sum, Ht, Kt>(
        values_dfb, scaler_sum_dfb, cur_sum_dfb);
    recip_block_inplace(cur_sum_dfb, Ht);
    mul_block_bcast_cols(values_dfb, cur_sum_dfb, local_vals_dfb, Ht, Kt);

    // Buffers this kernel waited and left unpopped, popped here so they are left balanced.
    // sub_exp_block_bcast_cols_inplace waits Ht tiles of dfb::cur_max, which is produced and
    // consumed entirely within this kernel. add_block_inplace waits Ht * Kt tiles of
    // dfb::topk_mask, and mul_block_bcast_scalar_inplace waits 1 tile of dfb::temp.
    cur_max_dfb.pop_front(Ht);
    topk_mask_dfb.pop_front(Ht * Kt);
    temp_dfb.pop_front(1);

    // dfb::scaler_max and dfb::scaler_sum are pushed once by the writer and waited inside
    // compute_kernel_lib::reduce, which leaves them unpopped so one pushed tile serves every reduce
    // call. Pop both here so they are left balanced.
    scaler_max_dfb.pop_front(1);
    scaler_sum_dfb.pop_front(1);
}
