// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes main tail, the KV core's reader: the value tiles (0..7) from the v projection window and the key cores'
// rotated and normalized tiles (8..15) into cb_pack, then the whole 16-tile row to the compute, which untilizes it.
// Compile-time args: TensorAccessorArgs v.  Runtime args: 0 v address, 1 first tile of the value, 2-5 the key norm and
// key rope cores' NoC (x, y).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "../../qsa_block/kernels/main_tail_cbs.h"
#include "../../qsa_block/kernels/main_tail_started.h"
using namespace main_tail;

void kernel_main() {
    const uint32_t value_first_tile = get_arg_val<uint32_t>(1);
    constexpr auto value_args = TensorAccessorArgs<0>();
    const auto value = TensorAccessor(value_args, get_arg_val<uint32_t>(0));
    const Noc noc;
    Semaphore<> key_rotated_handoff(key_rotated_semaphore_id), key_normalized_handoff(key_normalized_semaphore_id);
    CircularBuffer(cb_pack).reserve_back(pack_tiles);
    for (uint32_t k = 0; k < 2; ++k) {  // started: the key cores write into cb_pack
        started_raise(get_arg_val<uint32_t>(2 + 2 * k), get_arg_val<uint32_t>(3 + 2 * k));
    }
    for (uint32_t c = 0; c < head_tiles; ++c) {
        noc.async_read(
            value,
            CircularBuffer(cb_pack),
            value.get_aligned_page_size(),
            {.page_id = value_first_tile + c},
            {.offset_bytes = c * tile_bytes});
    }
    noc.async_read_barrier();
    key_rotated_handoff.wait_min(1);
    key_normalized_handoff.wait_min(1);
    CircularBuffer(cb_pack).push_back(pack_tiles);
    noc.async_atomic_barrier();  // the started raises
}
