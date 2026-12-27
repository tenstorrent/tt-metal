// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

// One task per FP32 carry tile or BF16 history page. The two-dimensional
// address is (slot * layers + layer, page within the local state).
void kernel_main() {
    constexpr uint32_t tiles = get_arg(args::tiles);
    constexpr uint32_t pages = get_arg(args::pages);
    constexpr uint32_t page_bytes = get_arg(args::page_bytes);
    constexpr uint32_t workers = get_arg(args::workers);
    constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
    const auto slab = TensorAccessor(tensor::slab);
    const auto history = TensorAccessor(tensor::history);
    const auto carry = TensorAccessor(tensor::carry);
    const auto taps = TensorAccessor(tensor::taps);
    Scratchpad<volatile uint32_t> buffer(scratch::buffer);
    Noc noc;
    const uint32_t index = get_arg(args::index);
#ifdef DEVICE_RECORD
    const auto metadata = TensorAccessor(tensor::metadata);
    noc.async_read(metadata, buffer, 3 * sizeof(uint32_t), {.page_id = 0}, {});
    noc.async_read_barrier();
    const uint32_t slot = buffer[0];
    // Padded lanes never address a slab. Treat all out-of-range device slots
    // as inactive so an invalid record cannot corrupt another allocation.
    const bool inactive = slot >= get_arg(args::slots);
    const uint32_t start = inactive ? 0 : buffer[1];
    const uint32_t end = inactive ? get_arg(args::chunk) : buffer[2];
#else
    const uint32_t slot = get_arg(args::slot);
    constexpr bool inactive = false;
    const uint32_t start = get_arg(args::start);
    const uint32_t end = get_arg(args::end);
#endif
    const uint32_t batch = slot * get_arg(args::layers) + get_arg(args::layer);
#ifdef STORE_STATE
    if (inactive) {
        return;
    }
#else
    if (index == 0) {
        // Keep scalar writes aligned to their distinct DRAM pages.
        constexpr uint32_t updates = get_arg(args::updates);
        buffer[0] = start;
        buffer[8] = end;
        buffer[16] = start * updates;
        buffer[24] = end * updates;
        noc.async_write(buffer, TensorAccessor(tensor::conv_start), 4, {}, {.page_id = 0});
        noc.async_write(buffer, TensorAccessor(tensor::conv_end), 4, {.offset_bytes = 32}, {.page_id = 0});
        noc.async_write(buffer, TensorAccessor(tensor::scan_start), 4, {.offset_bytes = 64}, {.page_id = 0});
        noc.async_write(buffer, TensorAccessor(tensor::scan_end), 4, {.offset_bytes = 96}, {.page_id = 0});
        noc.async_write_barrier();
    }
#endif
    for (uint32_t i = index; i < tiles + pages; i += workers) {
        const bool recurrent = i < tiles;
        const uint32_t row = recurrent ? i : i - tiles;
        const uint32_t stored_page = recurrent ? batch * tiles + row : batch * pages + get_arg(args::order)[row];
        const uint32_t bytes = recurrent ? tile_bytes : page_bytes;
#ifdef STORE_STATE
        if (recurrent) {
            noc.async_read(carry, buffer, bytes, {.page_id = row}, {});
        } else {
            noc.async_read(taps, buffer, bytes, {.page_id = row}, {});
        }
        noc.async_read_barrier();
        if (recurrent) {
            noc.async_write(buffer, slab, bytes, {}, {.page_id = stored_page});
        } else {
            noc.async_write(buffer, history, bytes, {}, {.page_id = stored_page});
        }
#else
        if (start == 0) {
            noc.async_write_zeros(buffer, bytes);
            noc.write_zeros_l1_barrier();
        } else {
            if (recurrent) {
                noc.async_read(slab, buffer, bytes, {.page_id = stored_page}, {});
            } else {
                noc.async_read(history, buffer, bytes, {.page_id = stored_page}, {});
            }
            noc.async_read_barrier();
        }
        if (recurrent) {
            noc.async_write(buffer, carry, bytes, {}, {.page_id = row});
        } else {
            noc.async_write(buffer, taps, bytes, {}, {.page_id = row});
        }
#endif
        noc.async_write_barrier();
    }
}
