// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// One c_3 page from reader_combine to writer_combine for each remote row. The row itself stays in
// its untilizer's c_18 ring slot: the writer sends it over the fabric straight from slot_addr, then
// returns that slot's credit to the untilizer once the row's writes have left L1. The reader fills
// the page with 32-bit stores only (Blackhole baby-RISC sub-word L1 stores are unreliable), and the
// program factory sizes the c_3 pages from sizeof(CombineSendDescriptor).
struct CombineSendDescriptor {
    uint32_t route;            // 1D EDM direction, or ROUTE_INFO_SENTINEL
    uint32_t distance;         // 1D hop count
    uint32_t output_page_idx;  // destination output page
    uint32_t dst_chip;         // linearized destination chip (2D route)
    uint32_t slot_addr;        // row's c_18 slot L1 address
    uint32_t credit_noc_x;     // slot owner (untilizer) NoC x
    uint32_t credit_noc_y;     // slot owner (untilizer) NoC y
    uint32_t credit_addr;      // its credits semaphore L1 address
};
