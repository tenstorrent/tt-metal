// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writes the index rows the workers finish, and is itself the last worker (see scan_select_common.hpp).

#include "api/dataflow/dataflow_api.h"
#include "ttnn/operations/experimental/topk_large_indices/device/kernels/scan_select_rank.hpp"

void kernel_main() {
    using namespace scan_select;
    constexpr uint32_t cb_block = get_compile_time_arg_val(0);
    constexpr uint32_t cb_writer_go = get_compile_time_arg_val(1);
    constexpr uint32_t k = get_compile_time_arg_val(2);
    constexpr auto output_args = TensorAccessorArgs<3>();
    constexpr uint32_t row_bytes = k * sizeof(uint32_t);

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    const auto output = TensorAccessor(output_args, output_addr, row_bytes);

    cb_wait_front(cb_writer_go, 1);
    const uint32_t base = get_read_ptr(cb_block);
    volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);

    uint32_t sent[num_workers] = {};
    uint32_t left = num_rows;
    const auto send_finished = [&] {
        for (uint32_t w = 0; w < num_workers; ++w) {
            if (hdr[hdr_out_ready + w] == sent[w]) {
                continue;
            }
            const uint32_t row = start_row + sent[w] * num_workers + w;
            noc_async_write(worker_base(base, w) + out_offset, output.get_noc_addr(row), row_bytes);
            noc_async_writes_flushed();
            hdr[hdr_out_taken + w] = ++sent[w];
            --left;
        }
    };
    run_worker<k>(base, num_workers - 1, num_rows, send_finished);
    while (left != 0) {
        send_finished();
    }
    noc_async_write_barrier();
    cb_pop_front(cb_writer_go, 1);
}
