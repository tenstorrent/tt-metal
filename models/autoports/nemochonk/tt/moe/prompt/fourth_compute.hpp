// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "dual_math.hpp"
#include "activation.hpp"

namespace fourth {
// Exactly the fast split path of partition_compute. Only the high-plane
// storage differs (96 live tiles without the 32 projection alias pages).
template <uint32_t k>
inline void compute() {
    constexpr uint32_t y = k == 24 ? 16 : 17, cols = 96 / k;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, y);
    pack_reconfig_data_format(y);
    uint32_t groups;
    UNPACK(groups = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(groups = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(groups = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    auto init = []() {
        matmul_init(0, 1, 1);
        dual_math::init<2>(0, 1);
    };
    init();
    if constexpr (k == 32) {
        pack_untilize_dest_init<3>(y);
    }
    for (uint32_t g = 0; g < groups; ++g) {
        cb_wait_front(0, k);
        cb_wait_front(1, 96);
        tile_regs_acquire();
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t i = 0; i < k; ++i) {
                dual_math::tile<2>(0, 1, i, j * k + i, j);
            }
        }
        cb_pop_front(1, 96);
        cb_wait_front(2, 96);
        reconfig_data_format_srca_skip_int8(2);
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t i = 0; i < k; ++i) {
                dual_math::tile<2>(0, 2, i, j * k + i, j);
            }
        }
        cb_pop_front(2, 96);
        cb_pop_front(0, k);
        if constexpr (k == 24) {
            tanh_tile_init();
            for (uint32_t j = 0; j < cols; ++j) {
                activate_prompt<32>(j);
            }
        }
        tile_regs_commit();
        cb_reserve_back(y, cols);
        tile_regs_wait();
        if constexpr (k == 32) {
            pack_untilize_dest<3>(y);
        } else {
            for (uint32_t j = 0; j < cols; ++j) {
                pack_tile(j, y);
            }
        }
        tile_regs_release();
        cb_push_back(y, cols);
        reconfig_data_format_srca_skip_int8(1);
        if constexpr (k == 24) {
            init();
        }
    }
    if constexpr (k == 32) {
        pack_untilize_uninit(y);
    }
}
}  // namespace fourth
