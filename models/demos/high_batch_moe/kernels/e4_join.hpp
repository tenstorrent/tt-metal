// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// One home worker owns a stripe of one adder slice. Local and remote
// senders increment its counter only after their BF16 writes land.
FORCE_INLINE uint64_t join_counter(uint32_t t) {
    static constexpr uint16_t homes[] = JOIN_HOME;
    uint32_t i = t % JOIN_WIDTH;
    uint32_t v = homes[(t / JOIN_WIDTH) * JOIN_FAN + i % JOIN_FAN];
    return get_noc_addr(v & 255, v >> 8, JOIN_READY + (i / JOIN_FAN / JOIN_BATCH) * 16);
}

// Only self and the two neighbours can contribute a final partial.
// Interleave their pages across all workers. Shared stays in DRAM.
FORCE_INLINE uint64_t join_page(uint32_t t, uint32_t c, uint32_t h, uint32_t n) {
    static constexpr uint16_t cores[] = JOIN_CORES;
    constexpr uint32_t size = sizeof(cores) / sizeof(cores[0]);
    uint32_t p = t * 3 + (c == h ? 0 : ((c + 1) % n == h ? 1 : 2));
    uint32_t v = cores[p % size];
    return get_noc_addr(v & 255, v >> 8, JOIN_BASE + (p / size) * 7680);
}
