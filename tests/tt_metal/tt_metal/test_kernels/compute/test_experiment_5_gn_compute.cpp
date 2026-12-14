// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"

void kernel_main() {
    constexpr std::uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr std::uint32_t tile_cols = get_arg(args::tile_cols);
    constexpr std::uint32_t chunk_cols = get_arg(args::chunk_cols);
    constexpr std::uint32_t num_nodes = get_arg(args::num_nodes);
    constexpr std::uint32_t inv_n_bits = get_arg(args::inv_n_bits);
    static_assert(
        2 * chunk_cols <= compute_kernel_lib::DEST_AUTO_LIMIT, "sum x and sum x^2 of a chunk must fit in Dest");
    const std::uint32_t num_neos = get_num_threads();
    const std::uint32_t my_neo = get_my_thread_id();
    const std::uint32_t rows_per_neo = tile_rows / num_neos;

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_scaler(dfb::scaler);
    DataflowBuffer dfb_partial(dfb::partial);
    DataflowBuffer dfb_bcast(dfb::bcast);
    DataflowBuffer dfb_cluster(dfb::cluster);
    DataflowBuffer dfb_fold(dfb::fold);
    DataflowBuffer dfb_consts(dfb::consts);
    DataflowBuffer dfb_group(dfb::group);
    DataflowBuffer dfb_xc(dfb::xc);
    DataflowBuffer dfb_ab(dfb::ab);
    DataflowBuffer dfb_abx(dfb::abx);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup(dfb_in.get_id(), dfb_scaler.get_id(), dfb_partial.get_id());
    dfb_scaler.wait_front(1);

    for (std::uint32_t first_col = 0; first_col < tile_cols; first_col += chunk_cols) {
        const std::uint32_t num_cols = std::min(chunk_cols, tile_cols - first_col);
        const std::uint32_t num_stat_tiles = 2 * num_cols;

        // S1: this Neo's [column sums of x | elementwise sums of x*x] over its tile-rows.
        // reduce_init does not program the unpacker's source format, so each input switch reconfigures SrcA.
        reconfig_data_format_srca(dfb_in.get_id());
        tile_regs_acquire();
        for (std::uint32_t j = 0; j < rows_per_neo; ++j) {
            // Quasar unpack ignores the STRIDED entry stride for tile index > 0, so read one tile at a time.
            for (std::uint32_t c = 0; c < num_cols; ++c) {
                dfb_in.wait_front(1);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(
                    dfb_in.get_id(), dfb_scaler.get_id(), dfb_partial.get_id());
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(dfb_in.get_id(), dfb_scaler.get_id(), 0, 0, c);
                reduce_uninit(dfb_in.get_id());
                mul_init(dfb_in.get_id(), dfb_in.get_id(), true);
                mul_tiles(dfb_in.get_id(), dfb_in.get_id(), 0, 0, num_cols + c);
                dfb_in.pop_front(1);
            }
        }
        tile_regs_commit();

        dfb_partial.reserve_back(num_stat_tiles);
        tile_regs_wait();
        // Quasar programs the packer for one output DFB at a time, so switching outputs needs pack_init.
        pack_init(dfb_partial.get_id());
        pack_block(0, dfb_partial.get_id(), num_stat_tiles);
        tile_regs_release();
        dfb_partial.push_back(num_stat_tiles);

        // S2: every Neo sees all partials (4 per statistic tile, one per Neo); Neo k combines tiles t = k mod 4.
        // The column reduce adds the 4 partials and also sums the 32 rows of the elementwise x*x tiles.
        for (std::uint32_t t = 0; t < num_stat_tiles; ++t) {
            if (t % num_neos != my_neo) {
                for (std::uint32_t p = 0; p < num_neos; ++p) {
                    dfb_bcast.wait_front(1);
                    dfb_bcast.pop_front(1);
                }
                continue;
            }
            reconfig_data_format_srca(dfb_bcast.get_id());
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(
                dfb_bcast.get_id(), dfb_scaler.get_id(), dfb_cluster.get_id());
            tile_regs_acquire();
            for (std::uint32_t p = 0; p < num_neos; ++p) {
                dfb_bcast.wait_front(1);
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(dfb_bcast.get_id(), dfb_scaler.get_id(), 0, 0, 0);
                dfb_bcast.pop_front(1);
            }
            tile_regs_commit();
            reduce_uninit(dfb_bcast.get_id());

            dfb_cluster.reserve_back(1);
            tile_regs_wait();
            pack_init(dfb_cluster.get_id());
            pack_tile(0, dfb_cluster.get_id());
            tile_regs_release();
            dfb_cluster.push_back(1);
        }
    }

    dfb_scaler.pop_front(1);

    // S3: every Neo folds all cluster tiles. F maps the sum x columns to output columns 0..3 and the sum x^2
    // columns to 4..7, so row 0 of the result is [sum x per group | sum x^2 per group].
    const std::uint32_t num_cluster_tiles = 2 * tile_cols;
    reconfig_data_format(dfb_consts.get_id(), dfb_fold.get_id());
    matmul_init(dfb_fold.get_id(), dfb_consts.get_id());
    tile_regs_acquire();
    for (std::uint32_t t = 0; t < num_cluster_tiles; ++t) {
        dfb_fold.wait_front(1);
        dfb_consts.wait_front(1);
        matmul_tiles(dfb_fold.get_id(), dfb_consts.get_id(), 0, 0, 0);
        dfb_consts.pop_front(1);
        dfb_fold.pop_front(1);
    }
    tile_regs_commit();

    dfb_group.reserve_back(1);
    tile_regs_wait();
    pack_init(dfb_group.get_id());
    pack_tile(0, dfb_group.get_id());
    tile_regs_release();
    dfb_group.push_back(1);

    // S5 + S6 per column tile: Dest 0 = mean, 1 = rstd, 2 = a = gamma * rstd, 3 = b = beta - mean * a.
    // The 4 slots of dfb_xc are the cluster column's group tiles; the expansion matmuls add them on the way.
    dfb_xc.wait_front(num_nodes);
    for (std::uint32_t k = 0; k < tile_cols; ++k) {
        reconfig_data_format(dfb_consts.get_id(), dfb_xc.get_id());
        matmul_init(dfb_xc.get_id(), dfb_consts.get_id());
        tile_regs_acquire();
        for (std::uint32_t stat = 0; stat < 2; ++stat) {
            dfb_consts.wait_front(1);
            for (std::uint32_t node = 0; node < num_nodes; ++node) {
                matmul_tiles(dfb_xc.get_id(), dfb_consts.get_id(), node, 0, stat);
            }
            dfb_consts.pop_front(1);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_n_bits);
        mul_unary_tile(1, inv_n_bits);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 2);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 1);

        // Quasar has no add_unary_tile, so eps arrives as a tile.
        copy_init(dfb_consts.get_id());
        dfb_consts.wait_front(1);
        copy_tile(dfb_consts.get_id(), 0, 2);
        dfb_consts.pop_front(1);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        rsqrt_tile_init();
        rsqrt_tile(1);

        copy_init(dfb_consts.get_id());
        dfb_consts.wait_front(1);
        copy_tile(dfb_consts.get_id(), 0, 2);
        dfb_consts.pop_front(1);
        mul_binary_tile_init();
        mul_binary_tile(2, 1, 2);
        mul_binary_tile(0, 2, 1);

        copy_init(dfb_consts.get_id());
        dfb_consts.wait_front(1);
        copy_tile(dfb_consts.get_id(), 0, 3);
        dfb_consts.pop_front(1);
        sub_binary_tile_init();
        sub_binary_tile(3, 1, 3);
        tile_regs_commit();

        dfb_ab.reserve_back(2);
        tile_regs_wait();
        pack_init(dfb_ab.get_id());
        pack_block(2, dfb_ab.get_id(), 2);
        tile_regs_release();
        dfb_ab.push_back(2);
    }
    dfb_xc.pop_front(num_nodes);

    // S7: y = x * a + b. dfb_abx holds [a_k, b_k] per column tile with row 0 copied to every row;
    // seeding Dest with b and multiply-accumulating x * a keeps one FPU pass per tile.
    constexpr std::uint32_t num_ab_tiles = 2 * tile_cols;
    constexpr std::uint32_t block_tiles = compute_kernel_lib::DEST_AUTO_LIMIT;
    dfb_abx.wait_front(num_ab_tiles);
    for (std::uint32_t col = 0; col < tile_cols; ++col) {
        for (std::uint32_t first_j = 0; first_j < rows_per_neo; first_j += block_tiles) {
            const std::uint32_t num_tiles = std::min(block_tiles, rows_per_neo - first_j);
            tile_regs_acquire();
            reconfig_data_format_srca(dfb_abx.get_id());
            copy_init(dfb_abx.get_id());
            for (std::uint32_t i = 0; i < num_tiles; ++i) {
                copy_tile(dfb_abx.get_id(), 2 * col + 1, i);
            }
            reconfig_data_format(dfb_in.get_id(), dfb_abx.get_id());
            mul_init(dfb_in.get_id(), dfb_abx.get_id(), true);
            for (std::uint32_t i = 0; i < num_tiles; ++i) {
                dfb_in.wait_front(1);
                mul_tiles(dfb_in.get_id(), dfb_abx.get_id(), 0, 2 * col, i);
                dfb_in.pop_front(1);
            }
            tile_regs_commit();

            dfb_out.reserve_back(num_tiles);
            tile_regs_wait();
            pack_init(dfb_out.get_id());
            pack_block(0, dfb_out.get_id(), num_tiles);
            tile_regs_release();
            dfb_out.push_back(num_tiles);
        }
    }
    dfb_abx.pop_front(num_ab_tiles);

    dfb_in.finish();
    dfb_scaler.finish();
    dfb_partial.finish();
    dfb_bcast.finish();
    dfb_cluster.finish();
    dfb_fold.finish();
    dfb_consts.finish();
    dfb_group.finish();
    dfb_xc.finish();
    dfb_ab.finish();
    dfb_abx.finish();
    dfb_out.finish();
}
