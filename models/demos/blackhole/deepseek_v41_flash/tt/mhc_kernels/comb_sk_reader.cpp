// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Deferred mHC comb Sinkhorn (tt/comb_defer.py), reader: page g of the permuted comb logits that the front's post core
// g wrote (mhc_post2/4_writer.cpp with DEFER_COMB) into cb_skin.

#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_skin = get_compile_time_arg_val(0);
    constexpr auto s_args = TensorAccessorArgs<1>();
    constexpr uint32_t TILE = 4096;
    const uint32_t g = get_arg_val<uint32_t>(0);

    DeviceZoneScopedN("CS_R");
    Noc noc;
    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(0), TILE);
    experimental::CB cbk(cb_skin);
    cbk.reserve_back(1);
    noc.async_read(s_acc, cbk, TILE, {.page_id = g, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    cbk.push_back(1);
}
