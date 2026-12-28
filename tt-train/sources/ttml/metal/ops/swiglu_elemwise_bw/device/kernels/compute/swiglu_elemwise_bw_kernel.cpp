// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// SwiGLU elemwise backward on two separate [.,I] tensors: gate, the branch that goes through the sigmoid, and up.
// Per-block math shared with swiglu_packed_bw via swiglu_gate_bw_compute.hpp (glu_gate_bw_block). With the swigluoai
// activation the same block runs swigluoai_gate_bw_sfpu.h's pass: both gradients from gate, dL/dh and up in a BF16
// DEST, in fp32, each rounded to BF16 once.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "tt-train/sources/ttml/metal/common/glu/glu_activation_common.hpp"
#include "tt-train/sources/ttml/metal/common/glu/swiglu_gate_bw_compute.hpp"
#include "tt-train/sources/ttml/metal/common/glu/swigluoai_gate_bw_sfpu.h"

constexpr uint32_t num_rows_per_core = get_compile_time_arg_val(0);
constexpr uint32_t block_size = get_compile_time_arg_val(1);
constexpr uint32_t Wt = get_compile_time_arg_val(2);
constexpr auto activation = static_cast<ttml::metal::GluActivationKind>(get_compile_time_arg_val(3));
constexpr uint32_t alpha_bits = get_compile_time_arg_val(4);  // swigluoai's two constants
constexpr uint32_t limit_bits = get_compile_time_arg_val(5);

constexpr uint32_t cb_gate = tt::CBIndex::c_0;
constexpr uint32_t cb_up = tt::CBIndex::c_1;
constexpr uint32_t cb_dL_dh = tt::CBIndex::c_2;
constexpr uint32_t cb_dgate = tt::CBIndex::c_3;
constexpr uint32_t cb_dup = tt::CBIndex::c_4;

using Constants = ttml::metal::SwigluOaiConstants<alpha_bits, limit_bits>;

// The SFPU pass of the swigluoai gradients, for glu_gate_bw_block.
struct SwigluOaiGateBwPass {
    static ALWI void init() {
        swigluoai_gate_bw_tile_init<Constants>();
    }
    static ALWI void tile(uint32_t idst) {
        swigluoai_gate_bw_tile<Constants>(idst);
    }
};

void kernel_main() {
    compute_kernel_hw_startup(cb_gate, cb_up, cb_dgate);
    copy_init(cb_gate);

    for (uint32_t row = 0; row < num_rows_per_core; ++row) {
        for (uint32_t col = 0; col < Wt; col += block_size) {
            cb_wait_front(cb_gate, block_size);
            cb_wait_front(cb_up, block_size);
            cb_wait_front(cb_dL_dh, block_size);

            if constexpr (activation == ttml::metal::GluActivationKind::SwigluOai) {
                glu_gate_bw_block<SwigluOaiGateBwPass, cb_gate, cb_up, cb_dL_dh, cb_dgate, cb_dup, block_size>();
            } else {
                swiglu_gate_bw_block<cb_gate, cb_up, cb_dL_dh, cb_dgate, cb_dup, block_size>();
            }

            cb_pop_front(cb_gate, block_size);
            cb_pop_front(cb_up, block_size);
            cb_pop_front(cb_dL_dh, block_size);
        }
    }
}
