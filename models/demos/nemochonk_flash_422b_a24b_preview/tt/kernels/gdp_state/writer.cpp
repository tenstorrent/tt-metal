// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "models/demos/nemochonk_flash_422b_a24b_preview/tt/kernels/gdp_state/record.hpp"

void kernel_main() {
    const uint32_t i = get_arg(args::index);
    DataflowBuffer data(dfb::data);
    data.wait_front(2);
    Noc noc;
#ifdef PUBLISH
    const uint32_t owner = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(data.get_read_ptr())[1024];
#ifdef DEVICE_RECORD
    if (owner == INACTIVE_SLOT) {
        data.pop_front(2);
        return;
    }
#endif
    if (i < 24) {
        const auto slab = TensorAccessor(tensor::slab);
        noc.async_write(data, slab, 4096, {}, {.page_id = owner * 24 + i});
    } else {
        const auto history = TensorAccessor(tensor::history);
        const uint32_t page = owner * 33 + flash_gdp::owner_record(i - 24);
        noc.async_write(data, history, 384, {}, {.page_id = page});
    }
#else
#ifdef RELAY_BOUNDS
    if (i == 0) {
        const auto conv_start = TensorAccessor(tensor::conv_start);
        const auto conv_end = TensorAccessor(tensor::conv_end);
        const auto scan_start = TensorAccessor(tensor::scan_start);
        const auto scan_end = TensorAccessor(tensor::scan_end);
        noc.async_write(data, conv_start, 4, {.offset_bytes = 4096 + 32}, {.page_id = 0});
        noc.async_write(data, conv_end, 4, {.offset_bytes = 4096 + 64}, {.page_id = 0});
        noc.async_write(data, scan_start, 4, {.offset_bytes = 4096 + 96}, {.page_id = 0});
        noc.async_write(data, scan_end, 4, {.offset_bytes = 4096 + 128}, {.page_id = 0});
    }
#endif
    if (i < 24) {
        const auto initial = TensorAccessor(tensor::initial);
        noc.async_write(data, initial, 4096, {}, {.page_id = i});
    } else {
        const auto taps = TensorAccessor(tensor::taps);
        noc.async_write(data, taps, 384, {}, {.page_id = i - 24});
    }
#endif
    noc.async_write_barrier();
    data.pop_front(2);
}
