// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 Welford kernel for the llk2::vec_welford tests (pattern "row_stats"): per tile row of in0 (Wt tiles), the
// DiT layernorm's PRE phase (dit_layernorm_fused_compute.cpp): welford_init, each tile transposed into Dest 0 and
// folded in with welford_update, then welford_finalize_to_row into Dest 1 (mean) and 2 (variance), packed as two
// Float32 tiles. Its 2.0 twin is vec_welford_llk2.cpp.
// Named args: Ht, Wt (harness); lut_words (the table's size, when WELFORD_LUT); start0 (samples before the row).
// Defines:
//   WELFORD_LUT            reciprocals from the table in c_1 (get_pointer_to_cb_data, the DiT kernel's helper);
//                          else 1.0's float division
//   WELFORD_NO_TRANSPOSE   copy_tile instead of transpose_tile
//   WELFORD_RESTORE        the starting state from the two Float32 tiles in the next input CB (copy_tile +
//                          welford_restore_state, as the DiT kernel reloads its zero state), samples from start0
//   WELFORD_SAVE_STATE     welford_save_state instead of the finalize: the raw state tiles are the output
// CBs: in0 = c_0 (bf16), table c_1, state c_1 or c_2, out = c_16 (Float32).

#include <array>
#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/welford.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/operations/normalization/kernel_util/compute/memory.h"

namespace {
constexpr uint32_t Ht = get_named_compile_time_arg_val("Ht");
constexpr uint32_t Wt = get_named_compile_time_arg_val("Wt");
constexpr uint32_t start0 = get_named_compile_time_arg_val("start0");
#ifdef WELFORD_LUT
constexpr uint32_t lut_words = get_named_compile_time_arg_val("lut_words");
constexpr uint32_t cb_lut = 1;
constexpr uint32_t cb_state = 2;
#else
constexpr uint32_t lut_words = 0;
constexpr uint32_t cb_state = 1;
#endif
constexpr uint32_t cb_in = 0;
constexpr uint32_t cb_out = 16;
constexpr uint32_t x_dst = 0;
constexpr uint32_t mean_dst = 1;
constexpr uint32_t var_dst = 2;
}  // namespace

void kernel_main() {
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);
    compute_kernel_hw_startup(cb_in, cb_in, cb_out);

    [[maybe_unused]] constexpr std::array<uint32_t, 0> no_lut{};
    const std::array<uint32_t, lut_words>* p_recip = nullptr;
#ifdef WELFORD_LUT
    DataflowBuffer lut(cb_lut);
    lut.wait_front(lut_words / 1024);
    p_recip = norm::kernel_util::compute::memory::get_pointer_to_cb_data<std::array<uint32_t, lut_words>>(cb_lut, 0);
#endif
#ifdef WELFORD_RESTORE
    DataflowBuffer state(cb_state);
    state.wait_front(2);
#endif

    for (uint32_t row = 0; row < Ht; ++row) {
        in0.wait_front(Wt);
        tile_regs_acquire();
        welford_init();
#ifdef WELFORD_RESTORE
        reconfig_data_format_srca(cb_state);
        copy_init(cb_state);
        copy_tile(cb_state, 0, mean_dst);
        copy_tile(cb_state, 1, var_dst);
        welford_restore_state(mean_dst);
        reconfig_data_format_srca(cb_state, cb_in);
#endif
#ifdef WELFORD_NO_TRANSPOSE
        copy_init(cb_in);
#else
        transpose_init(cb_in);
#endif
        uint32_t start_n = start0;
        for (uint32_t col = 0; col < Wt; ++col) {
#ifdef WELFORD_NO_TRANSPOSE
            copy_tile(cb_in, col, x_dst);
#else
            transpose_tile(cb_in, col, x_dst);
#endif
#ifdef WELFORD_LUT
            welford_update<lut_words>(x_dst, start_n, *p_recip);
#else
            welford_update<0>(x_dst, start_n, no_lut);
#endif
            start_n += 32;
        }
#if defined(WELFORD_SAVE_STATE)
        welford_save_state(mean_dst);
#elif defined(WELFORD_LUT)
        welford_finalize_to_row<lut_words>(mean_dst, start_n - 1, *p_recip);
#else
        welford_finalize_to_row<0>(mean_dst, start_n - 1, no_lut);
#endif
        tile_regs_commit();
        out.reserve_back(2);
        tile_regs_wait();
        pack_tile(mean_dst, cb_out);
        pack_tile(var_dst, cb_out);
        tile_regs_release();
        out.push_back(2);
        in0.pop_front(Wt);
    }
}
