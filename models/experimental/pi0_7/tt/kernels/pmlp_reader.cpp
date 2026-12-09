// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prefix gate|up + geglu (fused_pmlp.py): reader (NCRISC, NOC0 = the faster DRAM-read NoC). Streams this core's weight
// pairs (each a contiguous [Kt, 2] bf8 block in one DRAM bank) into a ring CB holding two pairs, in chunks of KW K
// rows, with two chunks in flight (transaction ids 1..4: trid 0 barriers never return).
// The first PF chunks of the first pair may already sit at the start of the ring (prefetched by the attention program
// before this one into a CB at the same L1 address: fused_ex_attn(prefetch=), fused_pmlp.prefetch_spec).
// Compile-time args: Kt, KW. Runtime args: w_addr, n_pairs, PF, then per pair: bank, offset
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t CH = KW * 2;        // tiles per chunk
    constexpr uint32_t NC = Kt / KW;       // chunks per pair
    constexpr uint32_t RING = 2 * Kt * 2;  // CB tiles: two pairs
    constexpr uint32_t DEPTH = 2;          // chunks in flight
    constexpr uint32_t cb_w = 1;
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t n_pairs = get_arg_val<uint32_t>(1);
    const uint32_t pf = get_arg_val<uint32_t>(2);
    const uint32_t tb = get_tile_size(cb_w);
    const uint32_t chunk_bytes = CH * tb, ring_bytes = RING * tb;
    const uint32_t base = get_write_ptr(cb_w);

    const uint32_t total = n_pairs * NC;
    uint32_t pushed = pf, off = pf * chunk_bytes;
    if (pf) {
        cb_reserve_back(cb_w, pf * CH);
        cb_push_back(cb_w, pf * CH);
    }
    for (uint32_t i = pf; i < total; ++i) {
        const uint32_t p = i / NC, c = i % NC;
        const uint32_t bank = get_arg_val<uint32_t>(3 + 2 * p), boff = get_arg_val<uint32_t>(4 + 2 * p);
        cb_reserve_back(cb_w, (i - pushed + 1) * CH);
        noc_async_read_set_trid(1 + (i & 3));
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, w_addr + boff + c * chunk_bytes), base + off, chunk_bytes);
        off = off + chunk_bytes == ring_bytes ? 0 : off + chunk_bytes;
        if (i + 1 - pushed >= DEPTH) {
            noc_async_read_barrier_with_trid(1 + (pushed & 3));
            cb_push_back(cb_w, CH);
            ++pushed;
        }
    }
    while (pushed < total) {
        noc_async_read_barrier_with_trid(1 + (pushed & 3));
        cb_push_back(cb_w, CH);
        ++pushed;
    }
    noc_async_read_set_trid(0);
}
