// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Feeder, writer: multicasts its chunks in the global chunk order. A chunk goes out when every attention core has freed
// its slot (credits counted here) and the previous chunk's feeder has handed over the turn; its arrival is the slot's
// semaphore set to chunk + 1, sent behind the data from the same core.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "attn_common.h"
void kernel_main() {
    const uint32_t position_addr = get_arg_val<uint32_t>(0), feeder = get_arg_val<uint32_t>(1),
                   next_x = get_arg_val<uint32_t>(2), next_y = get_arg_val<uint32_t>(3),
                   rects = get_arg_val<uint32_t>(4);  // then per rect x0 y0 x1 y1 cores
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows"),
                       feeders = get_named_compile_time_arg_val("feeders"),
                       attention_cores = get_named_compile_time_arg_val("attention_cores");
    constexpr uint32_t sem_credit = get_named_compile_time_arg_val("sem_credit"),
                       sem_turn = get_named_compile_time_arg_val("sem_turn"),
                       sem_slot = get_named_compile_time_arg_val("sem_slot");  // KV_SLOTS consecutive ids
    constexpr auto position_args = TensorAccessorArgs<0>();
    const auto position = TensorAccessor(position_args, position_addr);
    cb_reserve_back(cb_scratch2, 1);
    const uint32_t scratch = get_write_ptr(cb_scratch2);
    noc_async_read(position.get_noc_addr(0), scratch, 4);
    noc_async_read_barrier();
    const uint32_t chunks = chunks_of(*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch), rows);
    const uint32_t kv_base = get_write_ptr(cb_kv), tile_bytes = get_tile_size(cb_kv);
    auto* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_credit));
    auto* turn = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_turn));
    const uint64_t next_turn = get_noc_addr(next_x, next_y, get_semaphore(sem_turn));
    uint32_t k = 0;
    for (uint32_t c = feeder; c < chunks; c += feeders, ++k) {
        cb_wait_front(cb_tiles, KV_TILES);
        const uint32_t src = get_read_ptr(cb_tiles), slot = c % KV_SLOTS;
        noc_semaphore_wait_min(credit, (k + 1) * attention_cores);
        noc_semaphore_wait_min(turn, k + (feeder != 0));  // the first chunk needs no hand-over
        const uint32_t dst = kv_base + slot * KV_TILES * tile_bytes, sem = get_semaphore(sem_slot + slot);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = c + 1;
        for (uint32_t r = 0; r < rects; ++r) {
            const uint32_t a = 5 + 5 * r;
            const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1),
                           x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3),
                           n = get_arg_val<uint32_t>(a + 4);
            const auto rect = [&](uint32_t addr) {
                return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                                      : get_noc_multicast_addr(x1, y1, x0, y0, addr);
            };
            // The chunk's bursts and its mark are linked: one path, reserved once.  Reserving it for every burst took
            // twice as long as the bursts.  The rectangle before has acknowledged both (settle.h).
            noc_async_write_barrier();
            noc_async_write_multicast(src, rect(dst), KV_TILES * tile_bytes, n, /*linked=*/true);
            noc_async_writes_flushed();
            noc_semaphore_set_multicast(sem, rect(sem), n);
        }
        // The next feeder's multicast must not meet this one in the NoC (settle.h): acknowledged, not only sent.
        noc_async_write_barrier();
        if (c + 1 < chunks) {
            noc_semaphore_inc(next_turn, 1);
        }
        cb_pop_front(cb_tiles, KV_TILES);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
