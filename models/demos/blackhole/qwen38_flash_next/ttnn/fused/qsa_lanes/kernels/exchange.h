// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes: a call of lane_ccl's exchange with packets of other sizes. A link's hub core sends one packet to each of
// its four landing cores on every peer, also an empty one: all landing cores count the same calls. Runtime args of a
// hub: 0 rank, 1 landing addresses, 2-4 lane_ccl's counters, 5-12 the link's landing cores' NoC (x, y).
#pragma once
#include "../../lane_ccl/kernels/lane_ccl.h"

namespace exchange {
constexpr uint32_t HUB_ARGS = 13, EMPTY = 16;

// Packet p of this RISC's side: `bytes(p)` (or EMPTY) from `stage` + p x `pitch`; the call's count steps when both
// RISCs have read it (`read_sem`).
template <typename Bytes>
FORCE_INLINE void send(
    LineSender& line, const Counters& counters, uint32_t stage, uint32_t pitch, uint32_t read_sem, Bytes&& bytes) {
    const uint32_t call = counters.call();
    const uint32_t slot = landing_slot(get_arg_val<uint32_t>(1), call, get_arg_val<uint32_t>(0));
    for (uint32_t p = 0; line.has_peers && p < link_groups; ++p) {
        const uint32_t x = get_arg_val<uint32_t>(5 + 2 * p), y = get_arg_val<uint32_t>(6 + 2 * p), size = bytes(p);
        noc_async_writes_flushed();
        fabric_multicast_noc_fused_unicast_with_atomic_inc(
            &line.connection,
            line.header,
            stage + p * pitch,
            size == 0 ? EMPTY : size,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(x, y, slot, 0), safe_get_noc_addr(x, y, counters.arrivals[call & 1], 0), 1, true},
            1,
            static_cast<uint8_t>(line.range));
    }
    line.close();
    volatile tt_l1_ptr uint32_t* read = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(read_sem));
#if defined(COMPILE_FOR_BRISC)
    noc_semaphore_wait_min(read, 1);
    counters.step(call);
#else
    *read = 1;
#endif
    noc_async_full_barrier();
}
}  // namespace exchange
