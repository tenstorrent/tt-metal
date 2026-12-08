// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Reshape [T,1,1,D] -> [1,1,T,D] of fp32 tile tensors (DSV41_HEAD_COLLTAIL: the hc_pre collapse; DSV41_SPEC_TAPCAT: the NSRC hidden taps,
// concatenated along the last dim), reader (NCRISC). Output column tile j reads source j / NT, column j % NT: row 0 of its tile (t, j % NT)
// becomes row t (faces 0 / 1 hold rows 0..15, faces 2 / 3 rows 16..31); the rows >= T are zero.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t T = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);  // column tiles per source row (D / 32)
    constexpr uint32_t NSRC = get_compile_time_arg_val(3);
    constexpr auto y_args = TensorAccessorArgs<4>();  // every source has the same layout
    const uint32_t j0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    static_assert(NSRC >= 1);
    Noc noc;
    experimental::CB cin(cb_in);
    for (uint32_t k = 0; k < nt; ++k) {
        const uint32_t j = j0 + k;
        const uint32_t s = j / NT;
        const uint32_t col = j - s * NT;
        const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(s), 4096);
        cin.reserve_back(1);
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cin.get_write_ptr());
        for (uint32_t i = 0; i < 1024; ++i) {
            d[i] = 0;
        }
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t row = ((t >> 4) << 11) + ((t & 15) << 6);
            const uint32_t page = t * NT + col;
            noc.async_read(y_acc, cin, 64, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = row});
            noc.async_read(y_acc, cin, 64, {.page_id = page, .offset_bytes = 1024}, {.offset_bytes = row + 1024});
        }
        noc.async_read_barrier();
        cin.push_back(1);
    }
}
