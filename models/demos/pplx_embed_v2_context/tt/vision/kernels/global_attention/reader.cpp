// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of global_attention: per segment all keys of the head, chunk by chunk.
// A key chunk is stored transposed: tile [d][k].
// Compile-time args: St, Kc, TensorAccessorArgs(k)
// Runtime args: k_addr, first key tile, chain (6, see chain.h), segments, then {head, row, rows} per segment

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"
#include "chain.h"

#ifdef ZONES
#define ZONE(name) DeviceZoneScopedN(name)
#else
#define ZONE(name)
#endif

void kernel_main() {
    const uint32_t k_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_key = get_arg_val<uint32_t>(1);
    const uint32_t segments = get_arg_val<uint32_t>(8);
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t Kc = get_compile_time_arg_val(1);
    constexpr auto k_args = TensorAccessorArgs<2>();

    Noc noc;
    CircularBuffer cb_k(tt::CBIndex::c_1);
    const uint32_t k_bytes = get_tile_size(tt::CBIndex::c_1);
    const auto k = TensorAccessor(k_args, k_addr);

    Chain chain(2, 0, 1);
    uint32_t chunk = 0;
    for (uint32_t s = 0; s < segments; ++s) {
        const uint32_t head = get_arg_val<uint32_t>(9 + 3 * s);
        for (uint32_t n = 0, c = first_key; n < St; n += Kc, c = c + Kc == St ? 0 : c + Kc) {
            cb_k.reserve_back(2 * Kc);
            ZONE("K READ");
            const uint32_t slot = cb_k.get_write_ptr();
            ++chunk;
            if (chain.from) {
                chain.receive(chunk);
            } else {
                for (uint32_t i = 0; i < Kc; ++i) {
                    const uint32_t page = (head * St + c + i) * 2;
                    noc.async_read(k, cb_k, k_bytes, {.page_id = page}, {.offset_bytes = i * k_bytes});
                    noc.async_read(k, cb_k, k_bytes, {.page_id = page + 1}, {.offset_bytes = (Kc + i) * k_bytes});
                }
                noc.async_read_barrier();
            }
            cb_k.push_back(2 * Kc);
            if (chain.to) {
                chain.forward(chunk, slot, 2 * Kc * k_bytes);
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
