// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 three-operand SFPU kernel for the llk2::vec_ternary tests (pattern "eltwise", 3 inputs). Per chunk of
// `chunk` tiles: the in0 tiles copied to Dest 0..chunk-1, in1 to chunk..2*chunk-1, in2 to 2*chunk..3*chunk-1, the
// op's init, the op on each triple (result in the in0 tile, as the DiT ternary kernels' (0, 1, 2) -> 0), packed.
// Its 2.0 twin is vec_ternary_op_llk2.cpp.
// Defines (one of): VT_ADDCMUL (addcmul_tile<VT_DF>(a, b, c, a, value)), VT_LERP (lerp_tile<VT_DF>(a, b, c, a));
//   VT_DF          the op's DataFormat template argument (Float16_b, Float32)
//   VT_W_TILE      in2 is one tile (role "tile", never popped), copied for every triple (the traced lerp's scalar
//                  weight, broadcast by its reader)
//   VT_PERMUTED    in1 at Dest 0.., in2 at chunk.., in0 at 2*chunk.. (a above b and c)
//   VT_SKIP_OP     no op: the copies and the pack only (timing attribution)
// Named args: num_tiles (harness), chunk, value (addcmul's FP32 bits; laundered so it is a run-time value, as the
// DiT kernel's scalar_arg). CBs: in0 = c_0, in1 = c_1, in2 = c_2, out = c_16.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/lerp.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t num_tiles = get_named_compile_time_arg_val("num_tiles");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
    static_assert(num_tiles % chunk == 0, "the chunk divides the core's tiles");
    uint32_t value = get_named_compile_time_arg_val("value");
    asm volatile("" : "+r"(value));

#ifdef VT_PERMUTED
    constexpr uint32_t a0 = 2 * chunk, b0 = 0, c0 = chunk;
#else
    constexpr uint32_t a0 = 0, b0 = chunk, c0 = 2 * chunk;
#endif

    constexpr uint32_t cb_in0 = 0;
    constexpr uint32_t cb_in1 = 1;
    constexpr uint32_t cb_in2 = 2;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in0);
    DataflowBuffer in1(cb_in1);
    DataflowBuffer in2(cb_in2);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in0, cb_in1, cb_out);
    copy_init(cb_in0);
#ifdef VT_W_TILE
    in2.wait_front(1);
#endif

    for (uint32_t n = 0; n < num_tiles / chunk; ++n) {
        in0.wait_front(chunk);
        in1.wait_front(chunk);
#ifndef VT_W_TILE
        in2.wait_front(chunk);
#endif
        out.reserve_back(chunk);
        tile_regs_acquire();
        for (uint32_t j = 0; j < chunk; ++j) {
            copy_tile(cb_in0, j, a0 + j);
            copy_tile(cb_in1, j, b0 + j);
#ifdef VT_W_TILE
            copy_tile(cb_in2, 0, c0 + j);
#else
            copy_tile(cb_in2, j, c0 + j);
#endif
        }
#if defined(VT_SKIP_OP)
#elif defined(VT_ADDCMUL)
        addcmul_tile_init();
        for (uint32_t j = 0; j < chunk; ++j) {
            addcmul_tile<DataFormat::VT_DF>(a0 + j, b0 + j, c0 + j, a0 + j, value);
        }
#elif defined(VT_LERP)
        lerp_tile_init();
        for (uint32_t j = 0; j < chunk; ++j) {
            lerp_tile<DataFormat::VT_DF>(a0 + j, b0 + j, c0 + j, a0 + j);
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < chunk; ++j) {
            pack_tile<true>(a0 + j, cb_out, j);
        }
        tile_regs_release();
        out.push_back(chunk);
        in0.pop_front(chunk);
        in1.pop_front(chunk);
#ifndef VT_W_TILE
        in2.pop_front(chunk);
#endif
    }
}
