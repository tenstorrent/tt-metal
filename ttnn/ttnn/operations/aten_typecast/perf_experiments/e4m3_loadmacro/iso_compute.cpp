// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// e4m3_loadmacro isolated SFPU bench: one core, one tile resident in L1 (sharded), copied into DEST once, then the
// E4m3Sel element (E4M3_IMPL) applied `reps` times on the math thread (idempotent: e4m3(e4m3(x)) == e4m3(x)), packed
// once. Kernel duration at reps = R minus reps = 1, over R - 1, is the per-tile SFPU cost of the element.
// CT arg 0: re-run the element's init before every exec (models the chain's per-DEST-group re-init).
// CT arg 1: chain mode — 0: E4m3 only; 1: Typecast<Int32, Float32> + E4m3 per rep, both re-initialised (the
//           int32 -> float8 two-element chain with a non-uniform SFPU cohort; only reps = 1 is value-checked).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/ttnn/operations/aten_typecast/perf_experiments/e4m3_loadmacro/e4m3_variants.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t reinit = get_compile_time_arg_val(0);
    constexpr uint32_t chain_i2f = get_compile_time_arg_val(1);
    const uint32_t reps = get_arg_val<uint32_t>(0);

    using E = aten_typecast::E4m3Sel<>;

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    if constexpr (chain_i2f) {
        typecast_tile_init<static_cast<uint32_t>(DataFormat::Int32), static_cast<uint32_t>(DataFormat::Float32)>();
    }
    E::init();

    cb_reserve_back(cb_in, 1);
    cb_push_back(cb_in, 1);  // the sharded input is already resident
    cb_wait_front(cb_in, 1);

    tile_regs_acquire();
    copy_tile(cb_in, 0, 0);
    for (uint32_t r = 0; r < reps; ++r) {
        if constexpr (chain_i2f) {
            typecast_tile_init<static_cast<uint32_t>(DataFormat::Int32), static_cast<uint32_t>(DataFormat::Float32)>();
            typecast_tile<static_cast<uint32_t>(DataFormat::Int32), static_cast<uint32_t>(DataFormat::Float32)>(0);
            E::init();
        } else if constexpr (reinit) {
            E::init();
        }
        E::exec_impl(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, 1);
    pack_tile(0, cb_out, 0);
    cb_push_back(cb_out, 1);
    tile_regs_release();
    cb_pop_front(cb_in, 1);
}
