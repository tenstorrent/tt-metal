// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t k = get_compile_time_arg_val(0);
constexpr uint32_t mode = get_compile_time_arg_val(1);

template <uint32_t operand>
void dot() {
    cb_wait_front(operand, k);
    for (uint32_t j = 0; j < k; ++j) {
        matmul_tiles(0, operand, j, j, 0);
    }
    cb_pop_front(operand, k);
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    cb_wait_front(0, k);
    matmul_init(0, 1, 1);
    cb_reserve_back(16, 10);
    for (uint32_t e = 0; e < 10; ++e) {
        tile_regs_acquire();
        if constexpr (mode == 0) {
            dot<1>();
        } else if (mode == 2 && (e & 1)) {
            dot<2>();
            reconfig_data_format<SrcOrder::Reverse>(0, 1);
            matmul_init(0, 1, 1);
            dot<1>();
        } else {
            if (mode == 1 && e) {
                reconfig_data_format<SrcOrder::Reverse>(0, 1);
                matmul_init(0, 1, 1);
            }
            dot<1>();
            reconfig_data_format<SrcOrder::Reverse>(0, 2);
            matmul_init(0, 2, 1);
            dot<2>();
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
    }
    cb_push_back(16, 10);
    cb_pop_front(0, k);
}
