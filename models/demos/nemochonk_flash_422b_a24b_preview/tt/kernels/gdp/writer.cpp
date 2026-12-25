// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "models/demos/nemochonk_flash_422b_a24b_preview/tt/kernels/gdp/expand.hpp"

void kernel_main() {
    const uint32_t start = get_arg(args::start);
    const uint32_t count = get_arg(args::count);
    const uint32_t length = get_arg(args::length);
    const auto queries = TensorAccessor(tensor::out_q);
    const auto keys = TensorAccessor(tensor::out_k);
    const auto values = TensorAccessor(tensor::out_v);
    const auto decay = TensorAccessor(tensor::out_gate);
    const auto beta = TensorAccessor(tensor::out_beta);
    DataflowBuffer data(dfb::data);
    const uint32_t bytes = data.get_tile_size();
    Noc noc;
    for (uint32_t i = start; i < start + count; ++i) {
        const uint32_t t = i / flash_scan::tiles;
        const uint32_t col = flash_scan::column(i);
        data.wait_front(6);
        flash_scan::pack(data.get_read_ptr(), 1, t, col, length);
        auto write = [&](const auto& tensor_arg, uint32_t tiles, uint32_t index) {
            for (uint32_t j = 0; j < 3; ++j) {
                const uint32_t page = (t * 3 + j) * tiles + index;
                noc.async_write(data, tensor_arg, bytes, {.offset_bytes = (3 + j) * bytes}, {.page_id = page});
            }
        };
        if (col < flash_scan::k_start) {
            write(queries, flash_scan::q_tiles, col);
        } else if (col < flash_scan::v_start) {
            write(keys, flash_scan::q_tiles, col - flash_scan::k_start);
        } else if (col < flash_scan::decay_start) {
            write(values, flash_scan::v_tiles, col - flash_scan::v_start);
        } else if (col < flash_scan::beta_start) {
            write(decay, 1, 0);
        } else {
            write(beta, 1, 0);
        }
        noc.async_write_barrier();
        data.pop_front(6);
    }
}
