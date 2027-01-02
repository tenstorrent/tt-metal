// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

using std::uint32_t;

// C = A @ B per core. full_in0 is sender-major. matmul_block does not reduce over kt_dim; K is accumulated in the loop.
using namespace ckernel;
void kernel_main() {
    constexpr uint32_t out_block_w = 1;

    constexpr uint32_t M_tiles = get_arg(args::M_tiles);
    constexpr uint32_t K_tiles = get_arg(args::K_tiles);
    constexpr uint32_t N_tiles_per_core = get_arg(args::N_tiles_per_core);
    constexpr uint32_t inA_K_tiles_per_core = get_arg(args::inA_K_tiles_per_core);

    constexpr uint32_t out_block_h = M_tiles;
    constexpr uint32_t in0_block_w = inA_K_tiles_per_core;

    constexpr uint32_t in0_num_tiles = M_tiles * K_tiles;
    constexpr uint32_t in1_num_tiles = K_tiles * N_tiles_per_core;
    constexpr uint32_t out_num_tiles = M_tiles * N_tiles_per_core;
    constexpr uint32_t num_senders = K_tiles / inA_K_tiles_per_core;
    constexpr uint32_t sender_slice_tiles = M_tiles * inA_K_tiles_per_core;

    DataflowBuffer in0(dfb::full_in0);
    DataflowBuffer in1(dfb::in1);
#ifdef DRAIN_ONLY
    // A core of the broadcast rectangle off the output grid: it only receives the gathered A.
    compute_kernel_hw_startup(dfb::full_in0, dfb::in1);
    in0.wait_front(in0_num_tiles);
    in1.wait_front(in1_num_tiles);
    dummy_unpack(dfb::full_in0);
    in0.pop_front(in0_num_tiles);
    in1.pop_front(in1_num_tiles);
#else
    DataflowBuffer out(dfb::out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::full_in0, dfb::in1, dfb::out);

    in0.wait_front(in0_num_tiles);
    in1.wait_front(in1_num_tiles);

    matmul_block_init(dfb::full_in0, dfb::in1, false, out_block_w, out_block_h, in0_block_w);

    out.reserve_back(out_num_tiles);
    for (uint32_t bw = 0; bw < N_tiles_per_core; ++bw) {
        tile_regs_acquire();
        for (uint32_t sender = 0; sender < num_senders; ++sender) {
            const uint32_t in0_base = sender * sender_slice_tiles;
            for (uint32_t kc = 0; kc < inA_K_tiles_per_core; ++kc) {
                const uint32_t in0_tile = in0_base + kc;
                const uint32_t k_global = sender * inA_K_tiles_per_core + kc;
                const uint32_t in1_tile = k_global * N_tiles_per_core + bw;
                matmul_block(
                    dfb::full_in0, dfb::in1, in0_tile, in1_tile, 0, false, out_block_w, out_block_h, in0_block_w);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t mt = 0; mt < out_block_h; ++mt) {
            pack_tile<true>(mt, dfb::out, mt * N_tiles_per_core + bw);
        }
        tile_regs_release();
    }
    out.push_back(out_num_tiles);

    in0.pop_front(in0_num_tiles);
#ifdef ARCH_QUASAR
    // Quasar firmware waits at exit until every bound DFB is empty; out is the output shard and has no other consumer.
    in1.pop_front(in1_num_tiles);
    out.wait_front(out_num_tiles);
    dummy_unpack(dfb::out);
    out.pop_front(out_num_tiles);
#endif
#endif
}
