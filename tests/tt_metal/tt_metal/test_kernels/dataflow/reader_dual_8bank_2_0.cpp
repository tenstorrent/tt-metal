// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 host-API version of reader_dual_8bank.cpp. Reads two interleaved (one page per tile) tensors, bound
// with accessor names "src0_tensor" / "src1_tensor", one tile at a time into the DataflowBuffers bound with
// accessor names "in0" / "in1" (producer). The two sources may have different lengths.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t src0_num_tiles = get_arg(args::src0_num_tiles);
    uint32_t src1_num_tiles = get_arg(args::src1_num_tiles);

    constexpr uint32_t onetile = 1;

    Noc noc;
    DataflowBuffer dfb0(dfb::in0);
    DataflowBuffer dfb1(dfb::in1);
    // single-tile ublocks
    const uint32_t tile_bytes_0 = dfb0.get_entry_size();
    const uint32_t tile_bytes_1 = dfb1.get_entry_size();

    const auto s0 = TensorAccessor(tensor::src0_tensor);
    const auto s1 = TensorAccessor(tensor::src1_tensor);

    uint32_t num_tiles = src0_num_tiles > src1_num_tiles ? src0_num_tiles : src1_num_tiles;

    // read ublocks from src0/src1 to DFB0/DFB1, then push ublocks to compute (unpacker)
    for (uint32_t i = 0; i < num_tiles; i += onetile) {
        if (i < src0_num_tiles) {
            dfb0.reserve_back(onetile);
            noc.async_read(s0, dfb0, tile_bytes_0, {.page_id = i}, {.offset_bytes = 0});
            noc.async_read_barrier();
            dfb0.push_back(onetile);
        }

        if (i < src1_num_tiles) {
            dfb1.reserve_back(onetile);
            noc.async_read(s1, dfb1, tile_bytes_1, {.page_id = i}, {.offset_bytes = 0});
            noc.async_read_barrier();
            dfb1.push_back(onetile);
        }
    }
}
