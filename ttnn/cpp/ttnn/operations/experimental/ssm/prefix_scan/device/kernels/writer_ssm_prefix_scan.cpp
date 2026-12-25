// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

constexpr uint32_t NUM_TILES_IN_TILIZED_CHUNK = 32;
constexpr uint32_t NUM_BYTES_IN_BFLOAT16 = 2;
constexpr uint32_t TILE_WIDTH = 32;
constexpr uint32_t NUM_BYTES_IN_TILIZED_CHUNK = NUM_TILES_IN_TILIZED_CHUNK * TILE_WIDTH * NUM_BYTES_IN_BFLOAT16;

void kernel_main() {
    Noc noc;

    uint32_t num_tiles_per_core = get_arg(args::num_tiles_per_core);
    const uint32_t hidden_state_len = get_arg(args::hidden_state_len);
    const uint32_t num_chunks_per_row = get_arg(args::num_chunks_per_row);

    DataflowBuffer cb_out_obj(dfb::out);
    DataflowBuffer cb_h_final_obj(dfb::h_final);

    const uint32_t hidden_state_len_bytes = hidden_state_len * NUM_BYTES_IN_BFLOAT16;

    cb_out_obj.wait_front(num_tiles_per_core);

    // Write accumulated hidden state back to the h_prev shard (in-place update).
    // The shard lives in this core's own L1, so the write is a loopback NoC write.
    const LocalTensorAccessor<uint32_t> h_shard(tensor::h_prev);
    cb_h_final_obj.wait_front(num_chunks_per_row);
    noc.async_write(cb_h_final_obj, h_shard, hidden_state_len_bytes, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_write_barrier();
    cb_h_final_obj.pop_front(num_chunks_per_row);

    // cb_out is waited only as an output-ready handshake (the write above sources from h_final);
    // pop it so the DFB is left balanced.
    cb_out_obj.pop_front(num_tiles_per_core);
}
