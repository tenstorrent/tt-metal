// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

using std::uint32_t;

// Phase 1: partial matmul per K-block. Phase 2 (base core): sum K_blocks partials.
// full_in0 is sender-major; matmul_block does not reduce over kt_dim.
using namespace ckernel;
void kernel_main() {
    constexpr uint32_t M_tiles = get_arg(args::M_tiles);
    constexpr uint32_t K_tiles = get_arg(args::K_tiles);
    constexpr uint32_t Kc_tiles = get_arg(args::Kc_tiles);
    constexpr uint32_t Nc_tiles = get_arg(args::Nc_tiles);
    constexpr uint32_t K_blocks = get_arg(args::K_blocks);
    constexpr uint32_t inA_K_tiles_per_core = get_arg(args::inA_K_tiles_per_core);

    constexpr uint32_t full_in0_num_tiles = M_tiles * K_tiles;
    constexpr uint32_t in1_num_tiles = Kc_tiles * Nc_tiles;
    constexpr uint32_t block_num_tiles = M_tiles * Nc_tiles;
    constexpr uint32_t reduce_num_tiles = K_blocks * block_num_tiles;
    constexpr uint32_t sender_slice_tiles = M_tiles * inA_K_tiles_per_core;

    constexpr uint32_t out_block_h = M_tiles;
    constexpr uint32_t out_block_w = 1;
    constexpr uint32_t in0_block_w = inA_K_tiles_per_core;

    DataflowBuffer full_in0(dfb::full_in0);
    DataflowBuffer in1(dfb::in1);
#ifdef DRAIN_ONLY
    // A core of the broadcast rectangle off the B grid: it only receives the gathered A.
    compute_kernel_hw_startup(dfb::full_in0, dfb::in1);
    full_in0.wait_front(full_in0_num_tiles);
    in1.wait_front(in1_num_tiles);
    dummy_unpack(dfb::full_in0);
    full_in0.pop_front(full_in0_num_tiles);
    in1.pop_front(in1_num_tiles);
#else
    const uint32_t k_idx = get_arg(args::k_idx);
    const uint32_t is_base = get_arg(args::is_base);

    DataflowBuffer out(dfb::out);
    DataflowBuffer partial(dfb::partial);
    DataflowBuffer reduce(dfb::reduce);

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::full_in0, dfb::in1, dfb::partial);

    full_in0.wait_front(full_in0_num_tiles);
    in1.wait_front(in1_num_tiles);

    matmul_block_init(dfb::full_in0, dfb::in1, false, out_block_w, out_block_h, in0_block_w);

    const uint32_t k_offset = k_idx * Kc_tiles;
    partial.reserve_back(block_num_tiles);
    for (uint32_t nc = 0; nc < Nc_tiles; ++nc) {
        tile_regs_acquire();
        for (uint32_t kc = 0; kc < Kc_tiles; ++kc) {
            const uint32_t k_global = k_offset + kc;
            const uint32_t sender = k_global / inA_K_tiles_per_core;
            const uint32_t kc_local = k_global - sender * inA_K_tiles_per_core;
            const uint32_t in0_tile = sender * sender_slice_tiles + kc_local;
            const uint32_t in1_tile = kc * Nc_tiles + nc;
            matmul_block(dfb::full_in0, dfb::in1, in0_tile, in1_tile, 0, false, out_block_w, out_block_h, in0_block_w);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t mt = 0; mt < out_block_h; ++mt) {
            pack_tile<true>(mt, dfb::partial, mt * Nc_tiles + nc);
        }
        tile_regs_release();
    }
    partial.push_back(block_num_tiles);
    full_in0.pop_front(full_in0_num_tiles);
#ifdef ARCH_QUASAR
    // Quasar firmware waits at exit until every bound DFB is empty.
    in1.pop_front(in1_num_tiles);
#endif

    if (is_base == 0) {
        return;
    }

    reduce.wait_front(reduce_num_tiles);

    reconfig_data_format(dfb::reduce, dfb::reduce);
    pack_reconfig_data_format(dfb::out);
    add_init(dfb::reduce, dfb::reduce, true /* acc_to_dest */);

    out.reserve_back(block_num_tiles);
    for (uint32_t mt = 0; mt < M_tiles; ++mt) {
        for (uint32_t nc = 0; nc < Nc_tiles; ++nc) {
            const uint32_t tile_in_block = mt * Nc_tiles + nc;
            tile_regs_acquire();
            for (uint32_t block = 0; block < K_blocks; block += 2) {
                add_tiles(
                    dfb::reduce,
                    dfb::reduce,
                    block * block_num_tiles + tile_in_block,
                    (block + 1) * block_num_tiles + tile_in_block,
                    0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, dfb::out, tile_in_block);
            tile_regs_release();
        }
    }
    out.push_back(block_num_tiles);
    reduce.pop_front(reduce_num_tiles);
#ifdef ARCH_QUASAR
    // out is the output shard and has no other consumer.
    out.wait_front(block_num_tiles);
    dummy_unpack(dfb::out);
    out.pop_front(block_num_tiles);
#endif
#endif
}
