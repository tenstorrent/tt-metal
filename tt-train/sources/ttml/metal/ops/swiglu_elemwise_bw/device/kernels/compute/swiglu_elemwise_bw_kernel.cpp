// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// SwiGLU elemwise backward on two separate [.,I] tensors: linear1 is the gate branch (silu'd) and,
// by this op's legacy naming, `gate` is the up branch.
// Per-block math shared with swiglu_packed_bw via swiglu_gate_bw_compute.hpp; with the swigluoai activation, the
// block of swigluoai_gate_bw_compute.hpp.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "tt-train/sources/ttml/metal/common/swiglu_gate_bw_compute.hpp"
#include "tt-train/sources/ttml/metal/common/swigluoai_gate_bw_compute.hpp"

constexpr uint32_t num_rows_per_core = get_compile_time_arg_val(0);
constexpr uint32_t block_size = get_compile_time_arg_val(1);
constexpr uint32_t Wt = get_compile_time_arg_val(2);
constexpr uint32_t activation = get_compile_time_arg_val(3);  // ttml::metal::GluActivationKind: 0 SiLU, 1 swigluoai
constexpr uint32_t alpha_bits = get_compile_time_arg_val(4);
constexpr uint32_t limit_bits = get_compile_time_arg_val(5);
constexpr uint32_t kSwigluOai = 1U;

constexpr uint32_t cb_linear1 = tt::CBIndex::c_0;  // gate branch (silu'd)
constexpr uint32_t cb_gate = tt::CBIndex::c_1;     // up branch
constexpr uint32_t cb_dL_dprod = tt::CBIndex::c_2;
constexpr uint32_t cb_dL_dlinear1 = tt::CBIndex::c_3;
constexpr uint32_t cb_dL_dgate = tt::CBIndex::c_4;

// swigluoai's two numbers, as swigluoai_gate_bw_tile reads them.
struct Constants {
    static constexpr float alpha = __builtin_bit_cast(float, alpha_bits);
    static constexpr float limit = __builtin_bit_cast(float, limit_bits);
};

void kernel_main() {
    compute_kernel_hw_startup(cb_linear1, cb_gate, cb_dL_dlinear1);
    copy_init(cb_linear1);

    for (uint32_t row = 0; row < num_rows_per_core; ++row) {
        for (uint32_t col = 0; col < Wt; col += block_size) {
            cb_wait_front(cb_linear1, block_size);
            cb_wait_front(cb_gate, block_size);
            cb_wait_front(cb_dL_dprod, block_size);

            // linear1 is the silu'd (gate) branch; cb_gate here is the up branch.
            if constexpr (activation == kSwigluOai) {
                swigluoai_gate_bw_block<
                    Constants,
                    cb_linear1,
                    cb_gate,
                    cb_dL_dprod,
                    cb_dL_dlinear1,
                    cb_dL_dgate,
                    block_size>();
            } else {
                swiglu_gate_bw_block<cb_linear1, cb_gate, cb_dL_dprod, cb_dL_dlinear1, cb_dL_dgate, block_size>();
            }

            cb_pop_front(cb_linear1, block_size);
            cb_pop_front(cb_gate, block_size);
            cb_pop_front(cb_dL_dprod, block_size);
        }
    }
}
