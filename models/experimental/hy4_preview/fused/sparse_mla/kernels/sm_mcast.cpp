// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Sparse-MLA K sender (data movement, one per S-block, on the reader core): multicasts every converted chunk of K
// tiles to the S-block's attention cores. cb_k has the same L1 address and the same FIFO history on the sender
// and on every receiver, so a chunk goes from address A here to address A there. Slabs past the valid ones were
// not converted: slab 0 of the chunk is sent in their place, which is finite data under the mask.
//
// Per chunk: wait for the converter, wait until all receivers have reserved the space (`sem_ready`, counted up by
// them), send, then publish the chunk count through `sem_data`.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

#include "sm_dm.hpp"

void kernel_main() {
    constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");
    constexpr uint32_t cb_hdr = get_named_compile_time_arg_val("cb_hdr");
    constexpr uint32_t USERS = get_named_compile_time_arg_val("users");
    constexpr uint32_t GROUPS = get_named_compile_time_arg_val("groups");
    constexpr uint32_t CHUNK = get_named_compile_time_arg_val("chunk_rows");
    constexpr uint32_t DHt = get_named_compile_time_arg_val("dht");
    constexpr uint32_t DESTS = get_named_compile_time_arg_val("head_groups");
    constexpr uint32_t sem_ready = get_named_compile_time_arg_val("sem_ready");
    constexpr uint32_t sem_data = get_named_compile_time_arg_val("sem_data");
    constexpr uint32_t sem_err = get_named_compile_time_arg_val("sem_err");
    constexpr uint32_t SLABS = CHUNK / sm::TILE_ROWS;

    constexpr auto sel_args = TensorAccessorArgs<0>();

    const uint32_t block = get_arg_val<uint32_t>(0);
    const uint32_t x0 = get_arg_val<uint32_t>(1);
    const uint32_t y0 = get_arg_val<uint32_t>(2);
    const uint32_t x1 = get_arg_val<uint32_t>(3);
    const uint32_t y1 = get_arg_val<uint32_t>(4);
    const uint32_t sel_addr = get_common_arg_val<uint32_t>(0);

    const auto sel = TensorAccessor(sel_args, sel_addr);
    uint32_t counts[sm::MAX_USERS];
    sm::read_counts<USERS>(sel, cb_hdr, counts);

    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready));
    volatile tt_l1_ptr uint32_t* sent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_data));
    const uint64_t rect = get_noc_multicast_addr(x0, y0, x1, y1, 0);
    const uint32_t slab_bytes = DHt * get_tile_size(cb_k);

    uint32_t chunks = 0;
    sm::for_each_chunk<USERS, GROUPS, CHUNK>(counts, block, [&](uint32_t, uint32_t, uint32_t valid) {
        cb_wait_front(cb_k, SLABS * DHt);
        const uint32_t src = get_read_ptr(cb_k);
        const uint32_t slabs = sm::ceil_div(valid, sm::TILE_ROWS);
        ++chunks;
        if (!sm::wait_min_bounded(ready, chunks * DESTS)) {
            // the receivers' I/O kernels report it in their status pages
            noc_semaphore_inc_multicast(rect | get_semaphore(sem_err), 16u, DESTS);
        }
        for (uint32_t slab = 0; slab < SLABS; ++slab) {
            noc_async_write_multicast(
                src + (slab < slabs ? slab : 0) * slab_bytes, rect | (src + slab * slab_bytes), slab_bytes, DESTS);
        }
        noc_semaphore_set(sent, chunks);
        noc_semaphore_set_multicast(reinterpret_cast<uint32_t>(sent), rect | reinterpret_cast<uint32_t>(sent), DESTS);
        noc_async_writes_flushed();
        cb_pop_front(cb_k, SLABS * DHt);
    });
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
