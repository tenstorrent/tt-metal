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
#endif
    projection::run();
}
