// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

// neighbor_pad_halo padded-output mode: copies this core's interior sticks into the padded output.
void kernel_main() {
    const uint32_t stick_start = get_arg(args::stick_start);
    const uint32_t stick_count = get_arg(args::stick_count);

    constexpr uint32_t page_size = get_arg(args::page_size);
    constexpr uint32_t Hp = get_arg(args::Hp);
    constexpr uint32_t Wp = get_arg(args::Wp);
    constexpr uint32_t Hd = get_arg(args::Hd);
    constexpr uint32_t Wd = get_arg(args::Wd);
    constexpr uint32_t pH = get_arg(args::pH);
    constexpr uint32_t pW = get_arg(args::pW);
    constexpr uint32_t batch = get_arg(args::batch);  // sticks per barrier batch (= staging entries)

    const auto x_src = TensorAccessor(tensor::input);
    const auto dst = TensorAccessor(tensor::padded);

    auto dst_page = [&](uint32_t gi) -> uint32_t {
        const uint32_t t = gi / (Hd * Wd);
        const uint32_t rem = gi - t * (Hd * Wd);
        const uint32_t h = rem / Wd;
        const uint32_t w = rem - h * Wd;
        return t * (Hp * Wp) + (h + pH) * Wp + (pW + w);
    };

    Noc noc;
    Scratchpad<uint8_t> staging(scratch::staging);
    const uint32_t end = stick_start + stick_count;
    for (uint32_t gi = stick_start; gi < end; gi += batch) {
        const uint32_t n = (end - gi < batch) ? (end - gi) : batch;
        for (uint32_t k = 0; k < n; k++) {
            noc.async_read(x_src, staging, page_size, {.page_id = gi + k}, {.offset_bytes = k * page_size});
        }
        noc.async_read_barrier();
        for (uint32_t k = 0; k < n; k++) {
            noc.async_write(staging, dst, page_size, {.offset_bytes = k * page_size}, {.page_id = dst_page(gi + k)});
        }
        noc.async_write_barrier();
    }
}
