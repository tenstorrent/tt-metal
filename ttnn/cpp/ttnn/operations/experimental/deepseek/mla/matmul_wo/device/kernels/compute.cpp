// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "matmul_wo_ring_common.h"
#include "api/tile_constants.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Run-time arguments
    const uint32_t dram_bank_id = get_arg(args::dram_bank_id);

    // DFBs. s2c_in is the input's shard, read in place: the matmul indexes it from its read pointer.
    DataflowBuffer cb_r2c_w(dfb::r2c_w);
    DataflowBuffer cb_s2c_in(dfb::s2c_in);
    DataflowBuffer cb_c2w_out(dfb::c2w_out);
    const uint32_t cb_r2c_w_id = cb_r2c_w.get_id();
    const uint32_t cb_s2c_in_id = cb_s2c_in.get_id();
    const uint32_t cb_c2w_out_id = cb_c2w_out.get_id();

    // Constants for the kernel
    constexpr uint32_t num_w_tiles_w = matmul_wo_ring::NUM_W_TILES_W;
    constexpr uint32_t num_n_tiles_per_iter = matmul_wo_ring::N_TILES_PER_ITER;
    constexpr uint32_t max_num_tiles_h = matmul_wo_ring::MAX_K_TILES_PER_CORE;
    constexpr uint32_t num_iters = num_w_tiles_w / num_n_tiles_per_iter;
    const uint32_t num_tiles_h = matmul_wo_ring::K_TILES_PER_CORE_A[dram_bank_id];

    //-------------------------------------------------------------------------
    // W reading constants
    //-------------------------------------------------------------------------
    constexpr uint32_t w_txns_per_block = matmul_wo_ring::W_TXNS_PER_BLOCK;
    constexpr uint32_t w_tiles_per_txn = matmul_wo_ring::W_TILES_PER_TXN;
    constexpr uint32_t w_tiles_per_block = w_tiles_per_txn * w_txns_per_block;
    const uint32_t num_blocks_per_iter =
        (num_tiles_h * num_n_tiles_per_iter + w_tiles_per_block - 1) / w_tiles_per_block;
    const uint32_t w_total_blocks = num_blocks_per_iter * num_iters;

    //-------------------------------------------------------------------------
    // Compute
    //-------------------------------------------------------------------------
    // Pack is always configured to Float16_b
    pack_reconfig_data_format(cb_c2w_out_id);

    // Unpacker B is for input/activation and eltiwse inputs, so Float16_b
    reconfig_data_format_srcb(cb_s2c_in_id);

    // Unpacker A is for W, so Bf8_b
    reconfig_data_format_srca(cb_r2c_w_id);

    // Initialize matmul
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s2c_in_id, cb_r2c_w_id, cb_c2w_out_id);
    matmul_block_init(cb_s2c_in_id, cb_r2c_w_id, /*transpose=*/false, /*ct_dim=*/7, /*rt_dim=*/1, /*kt_dim=*/1);

    //---------------------------------------------------------------------
    // Compute in @ W
    //---------------------------------------------------------------------
    uint32_t in0_index_base = 0;

    // We should read in0 at an offset that corresponds to the range of K that this core uses.
    for (uint32_t core_id = 0; core_id < dram_bank_id; ++core_id) {
        in0_index_base += matmul_wo_ring::K_TILES_PER_CORE_A[core_id];
    }

    for (uint32_t iter_id = 0; iter_id < num_iters; ++iter_id) {
        uint32_t in0_index = in0_index_base;

        tile_regs_acquire();
        for (uint32_t block_id = 0; block_id < num_blocks_per_iter; ++block_id) {
            cb_r2c_w.wait_front(w_tiles_per_block);

            for (uint32_t k = 0; k < w_tiles_per_block; k += 7) {
                matmul_block(
                    cb_s2c_in_id,
                    cb_r2c_w_id,
                    in0_index++,
                    /*in1_tile_index=*/k,
                    /*idst=*/0,
                    /*transpose=*/false,
                    /*ct_dim=*/7,
                    /*rt_dim=*/1,
                    /*kt_dim=*/1);
            }
            cb_r2c_w.pop_front(w_tiles_per_block);
        }

        tile_regs_commit();
        tile_regs_wait();

        cb_c2w_out.reserve_back(num_n_tiles_per_iter);
        pack_block(0, cb_c2w_out_id, num_n_tiles_per_iter);
        cb_c2w_out.push_back(num_n_tiles_per_iter);
        tile_regs_release();
    }

    // Drain the pipeline - the last dummy push
    cb_r2c_w.wait_front(w_tiles_per_block);
#ifdef ARCH_QUASAR
    dummy_unpack(cb_r2c_w_id);  // orders the POP after its WAIT on Quasar
#endif
    cb_r2c_w.pop_front(w_tiles_per_block);
}
