// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#if defined(TRISC_PACK) && defined(__riscv_vector)
#include <riscv_vector.h>
#elif defined(TRISC_PACK)
#error "RVV support missing"
#endif

void kernel_main() {
    DataflowBuffer src(0), out(16);
    src.wait_front(1);
    out.reserve_back(1);
    const uint32_t ptr = src.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    const float* input = reinterpret_cast<const float*>(ptr);
    float* result = reinterpret_cast<float*>(out.get_write_ptr() << 4);
    for (uint32_t i = 0; i < 1024;) {
        size_t vl = __riscv_vsetvl_e32m4(1024 - i);
        auto x = __riscv_vle32_v_f32m4(input + i, vl);
        auto y = __riscv_vfmul_vv_f32m4(x, x, vl);
        __riscv_vse32_v_f32m4(result + i, y, vl);
        i += vl;
    }
    size_t vl = __riscv_vsetvl_e32m4(32);
    auto row = __riscv_vle32_v_f32m4(result, vl);
    auto zero = __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vmv_v_x_u32m1(0, 1));
    __riscv_vse32_v_f32m1(result, __riscv_vfredusum_vs_f32m4_f32m1(row, zero, vl), 1);
    reinterpret_cast<uint32_t*>(result)[1] = vl;
#endif
    out.push_back(1);
    src.pop_front(1);
}
