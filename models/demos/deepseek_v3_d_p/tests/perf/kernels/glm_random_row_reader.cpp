// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// Read-service probe: the production scaled-K gather helper, eight transaction IDs per NoC.
// Index generation and final-batch validation are outside GLM-704B-read-loop.
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sparse_sdpa_gather.hpp"

void kernel_main() {
    constexpr uint32_t half = get_compile_time_arg_val(0);
    constexpr auto input_args = TensorAccessorArgs<1>();
    constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    const auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(0));
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(1));
    const uint32_t rows = get_arg_val<uint32_t>(2);
    const uint32_t repeats = get_arg_val<uint32_t>(3);
    const uint32_t output_row = get_arg_val<uint32_t>(4);
    uint32_t state = get_arg_val<uint32_t>(5);
    constexpr uint32_t batch_rows = 64, index_count = 8192, row_bytes = 704;
    constexpr uint32_t data_cb = half, result_cb = 2 + half, indices_cb = 4 + half;
    cb_reserve_back(data_cb, batch_rows);
    cb_reserve_back(result_cb, 1);
    cb_reserve_back(indices_cb, 1);
    const uint32_t scratch = get_write_ptr(data_cb);
    auto* indices = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(indices_cb));
    auto* result = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(result_cb));
    for (uint32_t i = 0; i < 16; ++i) { result[i] = 0; }
    result[0] = input.get_aligned_page_size();
    result[1] = output.get_aligned_page_size();
    // Fail on host without issuing unsafe reads if the accessor does not describe 704-byte rows.
    if (result[0] == row_bytes && result[1] == 64) {
        for (uint32_t i = 0; i < index_count; ++i) {
            state = state * 1664525u + 1013904223u;
            indices[i] = state % rows;
        }
        Noc noc;
        {
            DeviceZoneScopedN("GLM-704B-read-loop");
            for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
                for (uint32_t base = 0; base < index_count; base += batch_rows) {
                    sparse_sdpa::trid_ring_gather<false, 0, 1, 0, 0, sparse_sdpa::SCALED_K_TRID_RING>(
                        noc, input, scratch, indices, base, 0, batch_rows, row_bytes, 0);
                }
            }
        }
        uint32_t checksum = 0;
        auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        for (uint32_t row = 0; row < batch_rows; ++row) {
            checksum += data[row * (row_bytes / sizeof(uint32_t))];
        }
        result[2] = checksum;
        result[3] = state;
        result[4] = repeats * index_count;
        result[5] = sparse_sdpa::SCALED_K_TRID_RING;
        result[6] = half;
        result[7] = rows;
    } else {
        for (uint32_t i = 2; i < 8; ++i) { result[i] = 0; }
    }
    noc_async_write(get_write_ptr(result_cb), output.get_noc_addr(output_row), 64);
    noc_async_write_barrier();
}
