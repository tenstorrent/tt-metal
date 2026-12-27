// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"

// Each segment is two varargs: the tile count and the output shard it lands in (storage core i holds output shard i).
template <uint32_t worker_core_stride_w_bytes, uint32_t storage_core_stride_w_bytes, typename OutDFB, typename Accessor>
inline void write_minimal_resharded_data(
    Noc& noc,
    OutDFB& cb_out_obj,
    const Accessor& output,
    uint32_t num_segments_to_write_back,
    uint32_t storage_core_start_offset) {
    const uint32_t out_single_tile_size_bytes = cb_out_obj.get_tile_size();
    uint32_t args_idx = 0;
    uint32_t worker_core_read_offset = 0;
    const ShardView output_shards(output);

    uint32_t cb_out_read_base_addr = cb_out_obj.get_read_ptr();

    for (uint32_t i = 0; i < num_segments_to_write_back; ++i) {
        uint32_t write_size = get_vararg(args_idx++);
        const auto storage_shard = output_shards.shard(get_vararg(args_idx++), noc.get_noc_id());

        uint32_t num_tiles_to_write_in_current_segment = write_size;

        uint32_t worker_core_read_addr = cb_out_read_base_addr + worker_core_read_offset;
        uint32_t local_storage_core_write_addr = 0;
        if (i == 0) {  // For the first segment we need to add the start offset; the following segments will start at 0
                       // offset
            local_storage_core_write_addr += storage_core_start_offset;
        }

        for (uint32_t w = 0; w < num_tiles_to_write_in_current_segment; ++w) {
            cb_out_obj.wait_front(1);
            noc.async_write(
                CoreLocalMem<uint8_t>(worker_core_read_addr),
                storage_shard,
                out_single_tile_size_bytes,
                {},
                {.offset_bytes = local_storage_core_write_addr});
            worker_core_read_addr += out_single_tile_size_bytes;
            local_storage_core_write_addr += out_single_tile_size_bytes;
            cb_out_obj.pop_front(1);
        }
        worker_core_read_addr += worker_core_stride_w_bytes;
        local_storage_core_write_addr += storage_core_stride_w_bytes;
        worker_core_read_offset += write_size * out_single_tile_size_bytes;
    }
    noc.async_write_barrier();
}
