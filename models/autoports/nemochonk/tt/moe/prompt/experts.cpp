// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

#ifdef MOE_PAYLOAD
#include "projection.hpp"
#endif
#ifndef NEMO_INPUT_GROUPS
#define NEMO_INPUT_GROUPS 0
#endif

void kernel_main() {
#ifdef MOE_PAYLOAD
    projection::run();
#endif
    constexpr uint32_t k = get_compile_time_arg_val(0);
    constexpr uint32_t y = k == 24 ? 16 : 17;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, y);
#ifdef MOE_PAYLOAD
    pack_reconfig_data_format(y);
#endif
    uint32_t groups;
    UNPACK(groups = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(groups = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(groups = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    matmul_init(0, 1, NEMO_INPUT_GROUPS);
    for (uint32_t g = 0; g < groups; ++g) {
        cb_wait_front(0, k);
        cb_wait_front(1, k);
        tile_regs_acquire();
#ifdef NEMO_PROBE_MATH
#ifdef MOE_PAYLOAD
#error Timing only
#endif
        if (g < 4) {
#endif
            for (uint32_t i = 0; i < k; ++i) {
                matmul_tiles(0, 1, i, i, 0);
            }
#ifdef NEMO_PROBE_MATH
        }
#endif
        cb_pop_front(0, k);
        cb_pop_front(1, k);
        if constexpr (k == 24) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, 0x3d800000);
            tanh_tile_init();
            tanh_tile(0);
            relu_tile_init();
            relu_tile(0);
            mul_binary_tile_init();
            mul_binary_tile(0, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, 0x43800000);
        }
        tile_regs_commit();
        cb_reserve_back(y, 1);
        tile_regs_wait();
        pack_tile(0, y);
        tile_regs_release();
        cb_push_back(y, 1);
        if constexpr (k == 24) {
            matmul_init(0, 1, NEMO_INPUT_GROUPS);
        }
    }
}
