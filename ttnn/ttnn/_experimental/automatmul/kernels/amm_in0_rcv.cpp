// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// GCL5 (C9, DESIGN.md 2.76): the 2D path's in0 receiver with the fused addcmul's operand reads. The handshake of
// tt-metal's reader_bmm_tile_layout_in0_receiver.cpp (one batch, one output block per core: reserve the K block, raise
// the sender's counter, wait for its VALID flag, push), as xrs_in0_receiver.cpp; after each K block's push this core's
// pieces of a / b (amm_tern.h), completed after the last block. Used only with AMM_TERN (program_2d keeps tt-metal's
// receiver otherwise). Compile-time args as tt_mm2d_in0_receiver.cpp (0 block tiles, 1 K blocks, 4 / 5 sender /
// receiver semaphore ids), then the operands' TensorAccessorArgs at AMM_TERN_CT. Runtime args: 0 / 1 the sender's NoC
// (x, y), then amm_tern.h's at AMM_TERN_RT.
// NAT29 (DESIGN.md 2.115): also the receiver of block 0 in two half-depth parts (AMM_HB0, without AMM_TERN): two
// handshake rounds for block 0, half a block pushed after each.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#ifdef AMM_TERN
#include "amm_tern.h"
#endif

void kernel_main() {
    const uint32_t sx = get_arg_val<uint32_t>(0);
    const uint32_t sy = get_arg_val<uint32_t>(1);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t nblocks = get_compile_time_arg_val(1);
    constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in0");
    const uint32_t sem_s_addr = get_semaphore(get_compile_time_arg_val(4));
    volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_compile_time_arg_val(5)));
    const uint64_t sender = get_noc_addr(sx, sy, sem_s_addr);
#ifdef AMM_TERN
    auto tern = amm_tern::make_reader();
#endif
#ifdef AMM_HB0
    static_assert(nblocks >= 2 && block_tiles % 2 == 0, "AMM_HB0: block 0 in two halves");
#endif
    for (uint32_t blk = 0; blk < nblocks; ++blk) {
        cb_reserve_back(cb_in0, block_tiles);
        noc_semaphore_set(sem_r, INVALID);
        noc_semaphore_inc(sender, 1);
        noc_semaphore_wait(sem_r, VALID);
#ifdef AMM_HB0
        if (blk == 0) {  // part a pushed; part b's round
            cb_push_back(cb_in0, block_tiles / 2);
            noc_semaphore_set(sem_r, INVALID);
            noc_semaphore_inc(sender, 1);
            noc_semaphore_wait(sem_r, VALID);
            cb_push_back(cb_in0, block_tiles / 2);
            continue;
        }
#endif
        cb_push_back(cb_in0, block_tiles);
#ifdef AMM_TERN
        tern.after_block(blk);
#endif
    }
#ifdef AMM_TERN
    tern.finish();
#endif
    noc_async_atomic_barrier();
}
