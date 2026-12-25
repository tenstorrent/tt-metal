// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Streams this core's rows to its three workers, a chunk at a time (see scan_select_common.hpp).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/operations/experimental/topk_large_indices/device/kernels/scan_select_common.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/dataflow/metadata_scalar_read.hpp"

void kernel_main() {
    using namespace scan_select;
    constexpr uint32_t cb_block = get_compile_time_arg_val(0);
    constexpr uint32_t cb_writer_go = get_compile_time_arg_val(1);
    constexpr bool has_length_tensor = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t length_offset = get_compile_time_arg_val(3);
    constexpr auto input_args = TensorAccessorArgs<4>();
    constexpr auto length_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    constexpr auto end_args = TensorAccessorArgs<length_args.next_compile_time_args_offset()>();

    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    uint32_t search_len = get_common_arg_val<uint32_t>(1);
    const uint32_t input_row_bytes = get_common_arg_val<uint32_t>(2);
    const uint32_t start_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    const auto input = TensorAccessor(input_args, input_addr, input_row_bytes);

    const uint32_t base = get_write_ptr(cb_block);
    if constexpr (has_length_tensor) {
        // The same derivation as reader.cpp's, including its fallback to the whole row on malformed metadata. The
        // ring is still empty, so it stages the reads.
        Noc noc;
        const uint32_t scratch = worker_base(base, 0) + ring_offset;
        const uint32_t width = input_row_bytes / sizeof(uint16_t);
        const uint32_t length =
            trace_metadata::read_metadata_scalar_u32(noc, length_args, get_common_arg_val<uint32_t>(3), scratch);
        const bool valid =
            length_offset <= width && length <= width - length_offset && (length != 0 || length_offset != 0);
        ASSERT(valid);
        search_len = valid ? length + length_offset : width;
        const uint32_t end_addr = get_common_arg_val<uint32_t>(4);
        if (end_addr != 0) {
            const uint32_t end = trace_metadata::read_metadata_scalar_u32(noc, end_args, end_addr, scratch);
            const uint32_t capped = (end + 31) / 32 * 32;
            search_len = capped < search_len ? capped : search_len;
        }
    }

    // The counters must be zero before anyone polls them, so the workers and the writer start on these pushes.
    volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    for (uint32_t w = 0; w < hdr_words; ++w) {
        hdr[w] = 0;
    }
    hdr[hdr_search_len] = search_len;
    (void)hdr[hdr_search_len];
    cb_push_back(cb_block, 1);
    cb_push_back(cb_writer_go, 1);

    const uint32_t num_chunks = (search_len + chunk_keys - 1) / chunk_keys;
    const uint32_t sampled = num_sampled(num_chunks);
    uint32_t produced[num_workers] = {};
    for (uint32_t first = 0; first < num_rows; first += num_workers) {
        const uint32_t active = num_rows - first < num_workers ? num_rows - first : num_workers;
        for (uint32_t step = 0; step < num_chunks + sampled; ++step) {
            const uint32_t chunk = chunk_at(step, num_chunks, sampled);
            const uint32_t left = (search_len - chunk * chunk_keys) * sizeof(uint16_t);
            const uint32_t bytes = left < chunk_bytes ? left : chunk_bytes;
            for (uint32_t w = 0; w < active; ++w) {
                while (produced[w] - hdr[hdr_consumed + w] == ring_slots) {
                }
                noc_async_read(
                    input.get_noc_addr(start_row + first + w, chunk * chunk_bytes),
                    worker_base(base, w) + ring_offset + (produced[w] % ring_slots) * chunk_bytes,
                    bytes);
            }
            noc_async_read_barrier();
            for (uint32_t w = 0; w < active; ++w) {
                hdr[hdr_produced + w] = ++produced[w];
            }
        }
    }
}
