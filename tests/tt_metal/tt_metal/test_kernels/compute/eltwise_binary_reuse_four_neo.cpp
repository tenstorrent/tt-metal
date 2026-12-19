// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute kernel for the four-Neo binary destination-reuse tests. One compute kernel runs as four threads, one per Neo
// of a Tensix. Every DFB is strided, so a thread sees every fourth tile: Neo n works on tiles n, n + 4, n + 8, ...
//
// Per block of per_core_block_size tiles: copy the in2 tiles into Dest, run the op's init once, then run the op on each
// tile of the block:
//   - the Neo selected by ODD_NEO (when defined) runs another binary op on in0 and in1:
//       ODD_MODE_ADD:    add_init + add_tiles               (Elwadd, always LoFi)      Dest = in0 + in1
//       ODD_MODE_MULACC: mul_init (acc_to_dest) + mul_tiles (Elwmul at MATH_FIDELITY)  Dest = in0 * in1 + in2
//   - every other Neo runs mul_reuse_dest_init + mul_reuse_dest_tiles<ELTWISE_DEST_REUSE_TYPE> on in0:
//       Dest = in0 * in2
// The init of a block comes before all of its executes, so the state a Neo's init stores has to survive the other Neos'
// inits for the whole block. sync_threads() starts every block on the four Neos together, because the Neos of a Tensix
// are otherwise released one after another and one may finish before the next starts.

#include "api/compute/eltwise_binary.h"
#include "api/kernel_thread_globals.h"

#include <cstdint>

#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ckernel.h"
#include "experimental/kernel_args.h"

// The init and the executes sit in functions the compiler does not inline, so the state a Neo's init stores in a kernel
// global reaches its executes through memory, as it does when an init and its executes are in different functions of a
// real kernel. Inlined into one function, the compiler can carry the stored value to the loads and hide a shared
// global.
#define FOUR_NEO_NOINLINE __attribute__((noinline))

FOUR_NEO_NOINLINE void init_reuse_multiply() { mul_reuse_dest_init<ELTWISE_DEST_REUSE_TYPE>(dfb::in0); }

FOUR_NEO_NOINLINE void reuse_multiply_tile(uint32_t tile) {
    mul_reuse_dest_tiles<ELTWISE_DEST_REUSE_TYPE>(dfb::in0, tile, tile);
}

FOUR_NEO_NOINLINE void init_odd_op() {
#if defined(ODD_MODE_ADD)
    add_init(dfb::in0, dfb::in1);
#elif defined(ODD_MODE_MULACC)
    mul_init(dfb::in0, dfb::in1, true /* acc_to_dest */);
#endif
}

FOUR_NEO_NOINLINE void odd_op_tile(uint32_t tile) {
#if defined(ODD_MODE_ADD)
    add_tiles(dfb::in0, dfb::in1, tile, tile, tile);
#elif defined(ODD_MODE_MULACC)
    mul_tiles(dfb::in0, dfb::in1, tile, tile, tile);
#endif
}

void kernel_main() {
    const uint32_t per_core_block_cnt = get_arg(args::per_core_block_cnt);
    const uint32_t per_core_block_size = get_arg(args::per_core_block_size);
    const uint32_t neo_id = ckernel::csr_read<ckernel::CSR::NEO_ID>();
#ifdef ODD_NEO
    const bool odd_neo = neo_id == ODD_NEO;
#else
    const bool odd_neo = false;
#endif

    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_in2(dfb::in2);
    DataflowBuffer dfb_out(dfb::out);
    compute_kernel_hw_startup(dfb::in0, dfb::in1, dfb::out);

    for (uint32_t block = 0; block < per_core_block_cnt; ++block) {
        dfb_in0.wait_front(per_core_block_size);
        dfb_in1.wait_front(per_core_block_size);
        dfb_in2.wait_front(per_core_block_size);
        dfb_out.reserve_back(per_core_block_size);
        // Start every block on all four Neos together, so one Neo's init lands among the others' inits and executes.
        sync_threads();
        tile_regs_acquire();

        copy_init(dfb::in2);
        for (uint32_t i = 0; i < per_core_block_size; ++i) {
            copy_tile(dfb::in2, i, i);
        }
        dfb_in2.pop_front(per_core_block_size);

        if (odd_neo) {
            init_odd_op();
            for (uint32_t i = 0; i < per_core_block_size; ++i) {
                odd_op_tile(i);
            }
        } else {
            init_reuse_multiply();
            for (uint32_t i = 0; i < per_core_block_size; ++i) {
                reuse_multiply_tile(i);
            }
        }
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t i = 0; i < per_core_block_size; ++i) {
            pack_tile(i, dfb::out);
        }
        tile_regs_release();

        dfb_in0.pop_front(per_core_block_size);
        if (!odd_neo) {
            // Dest reuse reads only in0, so no unpack touched in1 since its wait_front. On Quasar a pop with no unpack
            // between it and the wait can retire before the tiles are available, and the tile-counter guard assert
            // fires with LLK asserts on, so order the pop with a dummy unpack.
            dummy_unpack(dfb::in1);
        }
        dfb_in1.pop_front(per_core_block_size);
        dfb_out.push_back(per_core_block_size);
    }
}
