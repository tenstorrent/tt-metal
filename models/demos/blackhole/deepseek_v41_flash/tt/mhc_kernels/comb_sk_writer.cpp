// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Deferred mHC comb Sinkhorn (tt/comb_defer.py), writer: the comb part of mhc_post4_writer.cpp, unchanged (SFPU layout
// -> one zero-padded fp32 tile page per token, tokens tok0 .. tok0 + nv - 1).

#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_comb = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);  // TB scratch pages
    constexpr uint32_t T = get_compile_time_arg_val(2);       // tokens per front post core
    constexpr auto comb_args = TensorAccessorArgs<3>();
    constexpr uint32_t TILE = 4096;
    const uint32_t tok0 = get_arg_val<uint32_t>(1);
    const uint32_t nv = get_arg_val<uint32_t>(2);

    DeviceZoneScopedN("CS_W");
    Noc noc;
    const auto comb_acc = TensorAccessor(comb_args, get_common_arg_val<uint32_t>(0), TILE);
    experimental::CB ccomb(cb_comb), cout(cb_out);
    constexpr uint32_t TB = T < 8 ? T : 8;
    cout.reserve_back(TB);
    noc.async_write_zeros(cout, TB * TILE, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cout.get_write_ptr());

    ccomb.wait_front(1);
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ccomb.get_read_ptr());
    for (uint32_t tb0 = 0; tb0 < T; tb0 += TB) {
        for (uint32_t tl = 0; tl < TB; ++tl) {
            const uint32_t t = tb0 + tl;
            volatile tt_l1_ptr uint32_t* ocomb = o + tl * (TILE / 4);
            const uint32_t dw = ((t >> 3) << 4) + ((t & 7) << 1);
            for (uint32_t i = 0; i < 4; ++i) {
                for (uint32_t j = 0; j < 4; ++j) {
                    const uint32_t e = 4 * i + j;  // SFPU layout, see mhc_sinkhorn_sfpu.h
                    ocomb[i * 16 + j] = sc[(e >> 3) * 256 + (((e & 7) >> 1) << 6) + dw + (e & 1)];
                }
            }
        }
        for (uint32_t tl = 0; tl < TB; ++tl) {
            const uint32_t t = tb0 + tl;
            if (t >= nv) {
                break;
            }
            noc.async_write(
                cout, comb_acc, TILE, {.offset_bytes = tl * TILE}, {.page_id = tok0 + t, .offset_bytes = 0});
        }
        noc.async_write_barrier();
    }
    ccomb.pop_front(1);
}
