// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Hidden tap (DSV41_SPEC_TAPMEAN), reader (NCRISC). The stock ttnn.mean(x, dim=2) of the [T,1,4,D] fp32 streams clones x, sets the tile
// padding (rows 4..31) to 0.0 and reduces whole tiles; here every input CB page is zeroed once and only rows 0..3 of each tile are read
// (face 0 / face 1 bytes 0..255), so the pages the compute reduces equal the stock ones at 1/8 of the bytes. Per column tile j of this core,
// the T tiles (t, j), page t * NT + j. Also the scaler tile the reduce helper waits on (unused by the fp32 SFPU reduce; 1.0 in row 0 of each
// face as the stock reader's unit scaler).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(1);
    constexpr uint32_t T = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t CAP = get_compile_time_arg_val(4);  // pages of cb_in (a multiple of T)
    constexpr auto x_args = TensorAccessorArgs<5>();
    const uint32_t j0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    Noc noc;
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), 4096);
    experimental::CB cin(cb_in), csc(cb_sc);

    // zero every page of cb_in (CAP x 4 KB) from the L1 zeros region; nothing writes rows 4..31 afterwards
    cin.reserve_back(CAP);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t base = cin.get_write_ptr();
    for (uint32_t off = 0; off < CAP * 4096; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, base + off, MEM_ZEROS_SIZE);
    }
    csc.reserve_back(1);
    {
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(csc.get_write_ptr());
        for (uint32_t i = 0; i < 1024; ++i) {
            s[i] = 0;
        }
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t c = 0; c < 16; ++c) {
                s[f * 256 + c] = 0x3F800000u;
            }
        }
    }
    csc.push_back(1);
    noc_async_read_barrier();

    static_assert(CAP % T == 0 && CAP >= T);
    for (uint32_t k = 0; k < nt; ++k) {
        const uint32_t j = j0 + k;
        cin.reserve_back(T);  // CAP is a multiple of T: the T pages of a column never wrap
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t page = t * NT + j;
            noc.async_read(x_acc, cin, 256, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = t * 4096});
            noc.async_read(x_acc, cin, 256, {.page_id = page, .offset_bytes = 1024}, {.offset_bytes = t * 4096 + 1024});
        }
        noc.async_read_barrier();
        cin.push_back(T);
    }
}
