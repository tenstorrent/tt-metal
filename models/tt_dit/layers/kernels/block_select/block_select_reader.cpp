// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_select reader. Once per core: the request page (for compute) and the selector tiles. Per unit (head h, W tile
// row it): the NBGT fp32 tiles of that row of W [1, H, NBP, NBG], pushed in batches so compute sorts as they arrive.
//
// Named compile-time args: as the compute kernel, plus N_SEL. Compile-time args: TensorAccessorArgs of W, request and
// selectors. Common runtime args: 0 W address, 1 request address, 2 selectors address.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_s = 0, cb_sel = 1, cb_req = 2;
constexpr uint32_t BF16_TILE = 2048, FP32_TILE = 4096, REQ_BYTES = 64;
constexpr uint32_t BATCH = 4;
}  // namespace

void kernel_main() {
    constexpr uint32_t NBGT = get_named_compile_time_arg_val("NBGT");
    constexpr uint32_t NX = get_named_compile_time_arg_val("NX");
    constexpr uint32_t UNITS = get_named_compile_time_arg_val("UNITS");
    constexpr uint32_t NCORES = get_named_compile_time_arg_val("NCORES");
    constexpr uint32_t N_SEL = get_named_compile_time_arg_val("N_SEL");
    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto req_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sel_args = TensorAccessorArgs<req_args.next_compile_time_args_offset()>();
    static_assert(NBGT % BATCH == 0);

    const uint32_t ci = static_cast<uint32_t>(get_absolute_logical_y()) * NX + get_absolute_logical_x();
    const uint32_t unit_start = ci * UNITS / NCORES;
    const uint32_t unit_count = (ci + 1) * UNITS / NCORES - unit_start;
    if (unit_count == 0) {
        return;
    }
    const auto weights = TensorAccessor(w_args, get_common_arg_val<uint32_t>(0));
    const auto request = TensorAccessor(req_args, get_common_arg_val<uint32_t>(1));
    const auto selectors = TensorAccessor(sel_args, get_common_arg_val<uint32_t>(2));

    Noc noc;
    auto read_pages = [&](const auto& acc, uint32_t cb_id, uint32_t page_bytes, uint32_t first, uint32_t count) {
        CircularBuffer cb(cb_id);
        cb.reserve_back(count);
        for (uint32_t i = 0; i < count; ++i) {
            noc.async_read(acc, cb, page_bytes, {.page_id = first + i}, {.offset_bytes = i * page_bytes});
        }
        noc.async_read_barrier();
        cb.push_back(count);
    };

    read_pages(request, cb_req, REQ_BYTES, 0, 1);
    read_pages(selectors, cb_sel, BF16_TILE, 0, N_SEL);
    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        for (uint32_t c = 0; c < NBGT; c += BATCH) {
            read_pages(weights, cb_s, FP32_TILE, u * NBGT + c, BATCH);
        }
    }
}
