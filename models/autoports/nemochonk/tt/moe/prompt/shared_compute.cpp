// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "projection.hpp"
#ifdef NEMO_SIDE_SHORTCUT
#include "../../terminal/readout.hpp"
#endif
void kernel_main() {
#ifdef NEMO_SIDE_SHORTCUT
    const auto count = get_arg_val<uint32_t>(4);
    for (uint32_t r = 0; r < count; ++r) {
        normalize_residual<1, false, 1, true>();
    }
    cb_pop_front(5, 3);
    cb_pop_front(6, 1);
#if defined(NEMO_STREAM_SHARED) && (!defined(NEMO_ASSIST_INPUT) || NEMO_SPLIT_SHARED == 2)
    compute_kernel_hw_startup(25, 25, 24);
    fast_tilize_init_with_dt<true>(25, 6, 24);
#ifdef NEMO_HIDDEN_L1
    constexpr uint32_t initial = hidden_l1::inputs * hidden_l1::panel;
#else
    constexpr uint32_t initial = NEMO_STREAM_SHARED;
#endif
    for (uint32_t row = shared_prefix; row < initial; row += 32) {
        cb_wait_front(25, 8);
        cb_reserve_back(24, 6);
        fast_tilize_block<true>(25, 6, 24);
        cb_push_back(24, 6);
        cb_pop_front(25, 8);
    }
    fast_tilize_uninit<true>(25, 24, 6);
#endif
#endif
    projection::run();
}
