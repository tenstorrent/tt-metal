// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    Noc noc;

    constexpr uint32_t DATA_FORMAT_BYTES = 2;
    constexpr uint32_t FACE_WIDTH = 16;
    constexpr uint32_t FACE_WIDTH_BYTES = FACE_WIDTH * DATA_FORMAT_BYTES;
    constexpr uint32_t FACE_SIZE = 16 * 16;
    constexpr uint32_t FACE_SIZE_BYTES = FACE_SIZE * DATA_FORMAT_BYTES;

    uint32_t num_output_blocks_w_per_core = get_arg(args::num_output_blocks_w_per_core);
    uint32_t start_id = get_arg(args::start_id);
    uint32_t out_num_blocks_h = get_arg(args::out_num_blocks_h);
    uint32_t out_num_blocks_w = get_arg(args::out_num_blocks_w);

    DataflowBuffer cb_intermed1(dfb::intermed1);
    DataflowBuffer cb_intermed2(dfb::intermed2);
    DataflowBuffer cb_output(dfb::output);

    // Faces are gathered from cb_intermed1 into cb_intermed2 L1->L1 via a NoC loopback to this
    // core's own coordinates.
    UnicastEndpoint local_src;
    const uint32_t local_noc_x = my_x[noc.get_noc_id()];
    const uint32_t local_noc_y = my_y[noc.get_noc_id()];

    constexpr uint32_t onetile = 1;
    const auto s = TensorAccessor(tensor::output);
    const uint32_t output_tile_bytes = cb_output.get_tile_size();

    const uint32_t end_id = start_id + num_output_blocks_w_per_core;

    for (uint32_t block_h_id = 0; block_h_id < out_num_blocks_h; block_h_id++) {
        for (uint32_t i = start_id; i < end_id; ++i) {
            cb_intermed2.reserve_back(onetile);
            uint32_t dst_offset = 0;

            // Manually unroll copying into destination face 1+2 and 3+4 to avoid conditional inside loop
            for (uint32_t j = 0; j < FACE_WIDTH; ++j) {
                cb_intermed1.wait_front(onetile);
                const uint32_t src_addr = cb_intermed1.get_read_ptr();

                noc.async_read(
                    local_src,
                    cb_intermed2,
                    FACE_WIDTH_BYTES,
                    {.noc_x = local_noc_x, .noc_y = local_noc_y, .addr = src_addr},
                    {.offset_bytes = dst_offset});
                noc.async_read(
                    local_src,
                    cb_intermed2,
                    FACE_WIDTH_BYTES,
                    {.noc_x = local_noc_x, .noc_y = local_noc_y, .addr = src_addr + FACE_SIZE_BYTES},
                    {.offset_bytes = dst_offset + FACE_SIZE_BYTES});
                noc.async_read_barrier();

                cb_intermed1.pop_front(onetile);

                dst_offset += FACE_WIDTH_BYTES;
            }
            dst_offset += FACE_SIZE_BYTES;

            // Copy face 3/4 into the destination
            for (uint32_t j = 0; j < FACE_WIDTH; ++j) {
                cb_intermed1.wait_front(onetile);
                const uint32_t src_addr = cb_intermed1.get_read_ptr();

                noc.async_read(
                    local_src,
                    cb_intermed2,
                    FACE_WIDTH_BYTES,
                    {.noc_x = local_noc_x, .noc_y = local_noc_y, .addr = src_addr},
                    {.offset_bytes = dst_offset});
                noc.async_read(
                    local_src,
                    cb_intermed2,
                    FACE_WIDTH_BYTES,
                    {.noc_x = local_noc_x, .noc_y = local_noc_y, .addr = src_addr + FACE_SIZE_BYTES},
                    {.offset_bytes = dst_offset + FACE_SIZE_BYTES});
                noc.async_read_barrier();

                cb_intermed1.pop_front(onetile);

                dst_offset += FACE_WIDTH_BYTES;
            }
            cb_intermed2.push_back(onetile);

            cb_output.wait_front(onetile);
            noc.async_write(
                cb_output,
                s,
                output_tile_bytes,
                {.offset_bytes = 0},
                {.page_id = (block_h_id * out_num_blocks_w) + i, .offset_bytes = 0});
            noc.async_write_barrier();
            cb_output.pop_front(onetile);
        }
    }
}
