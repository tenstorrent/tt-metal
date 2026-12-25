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
    data.reserve_back(2);
    Noc noc;
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data.get_write_ptr());
    auto* record = words + 1024;
#ifdef DEVICE_RECORD
    const auto metadata = TensorAccessor(tensor::metadata);
    noc.async_read(metadata, data, 12, {.page_id = 0}, {.offset_bytes = 4096});
    noc.async_read_barrier();
    const uint32_t slot = record[0];
    // An empty F4 lane carries Blaze's invalid acknowledgment. Run a
    // zero-initialized temporary scan without addressing a user slab.
    const bool inactive = slot == INACTIVE_SLOT;
    if (inactive) {
        record[1] = 0;
        record[2] = FULL_CHUNK;
    }
#else
    const uint32_t slot = get_arg(args::slot);
    record[1] = get_arg(args::start);
    record[2] = get_arg(args::end);
#endif
    const uint32_t owner = get_arg(args::layer_base) + slot * get_arg(args::layers);
#ifdef DEVICE_RECORD
    record[0] = inactive ? INACTIVE_SLOT : owner;
#else
    record[0] = owner;
#endif
#ifdef PUBLISH
    if (i < 24) {
        const auto carry = TensorAccessor(tensor::carry);
        noc.async_read(carry, data, 4096, {.page_id = i}, {});
        noc.async_read_barrier();
    } else {
        const auto taps = TensorAccessor(tensor::taps);
        noc.async_read(taps, data, 384, {.page_id = i - 24}, {});
        noc.async_read_barrier();
    }
#else
    const bool reset = record[1] == 0;
#ifdef RELAY_BOUNDS
    // The recurrence executes three rows per token. Keep both intervals in the trace.
    // Every scalar goes to a distinct DRAM page, with matching source and destination alignment.
    record[8] = record[1];
    record[16] = record[2];
    record[24] = 3 * record[1];
    record[32] = 3 * record[2];
#endif
    if (reset) {
        noc.async_write_zeros(data, i < 24 ? 4096 : 384);
        noc.write_zeros_l1_barrier();
    } else {
        if (i < 24) {
            const auto slab = TensorAccessor(tensor::slab);
            noc.async_read(slab, data, 4096, {.page_id = owner * 24 + i}, {});
        } else {
            const auto history = TensorAccessor(tensor::history);
            noc.async_read(history, data, 384, {.page_id = owner * 33 + flash_gdp::owner_record(i - 24)}, {});
        }
        noc.async_read_barrier();
    }
#endif
    data.push_back(2);
}
