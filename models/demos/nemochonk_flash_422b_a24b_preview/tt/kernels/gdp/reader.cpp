// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "models/demos/nemochonk_flash_422b_a24b_preview/tt/kernels/gdp/expand.hpp"

// A packet holds up to three source tiles and workspace for three output tiles.
// Storage order is Q, K, V, log decay, beta. Interleave the work across workers.
void kernel_main() {
    const uint32_t start = get_arg(args::start);
    const uint32_t count = get_arg(args::count);
    const uint32_t length = get_arg(args::length);
    const auto queries = TensorAccessor(tensor::q);
    const auto keys = TensorAccessor(tensor::k);
    const auto values = TensorAccessor(tensor::v);
    const auto decay = TensorAccessor(tensor::gate);
    const auto beta = TensorAccessor(tensor::beta);
    DataflowBuffer data(dfb::data);
    const uint32_t bytes = data.get_tile_size();
    Noc noc;
    for (uint32_t i = start; i < start + count; ++i) {
        const uint32_t t = i / flash_scan::tiles;
        const uint32_t col = flash_scan::column(i);
        data.reserve_back(6);
        // A full K, live V or beta packet overwrites every lane on the two
        // RISCs. Q and log decay only populate one update per token.
        const bool empty = t * 32 >= length || flash_scan::pad_value(col);
        const bool clear =
            empty || (t + 1) * 32 > length || col < flash_scan::k_start || col == flash_scan::decay_start;
        if (clear) {
            noc.async_write_zeros(data, 3 * bytes, {.offset_bytes = 3 * bytes});
            if (empty) {
                noc.write_zeros_l1_barrier();
                data.push_back(6);
                continue;
            }
        }
        auto read = [&](const auto& tensor_arg, uint32_t width, uint32_t index, uint32_t updates, uint32_t group) {
            for (uint32_t u = 0; u < updates; ++u) {
                // The SP history is sharded by contiguous groups of three heads per branch.
                const uint32_t page = t * width * updates + (index / group * updates + u) * group + index % group;
                noc.async_read(tensor_arg, data, bytes, {.page_id = page}, {.offset_bytes = u * bytes});
            }
        };
        if (col < flash_scan::k_start) {
            read(queries, flash_scan::q_tiles, col, 1, 12);
        } else if (col < flash_scan::v_start) {
            read(keys, flash_scan::q_tiles, col - flash_scan::k_start, 3, 12);
        } else if (col < flash_scan::decay_start) {
            const uint32_t j = col - flash_scan::v_start;
            read(values, 24, j / 4 * 2 + j % 4, 3, 6);
        } else if (col < flash_scan::beta_start) {
            read(decay, 1, 0, 1, 1);
        } else {
            read(beta, 1, 0, 3, 1);
        }
        noc.async_read_barrier();
        if (clear) {
            noc.write_zeros_l1_barrier();
        }
        flash_scan::pack(data.get_write_ptr(), 0, t, col, length);
        data.push_back(6);
    }
}
