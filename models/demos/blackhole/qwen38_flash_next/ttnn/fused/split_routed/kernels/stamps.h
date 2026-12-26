// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// split_routed stage stamps (measurement): 16 words per core, core page y * 12 + x of one single-page DRAM buffer
// (bank 0) at `base`; the reader owns words 0-7, the writer words 8-15, each staged in its half of the 64 B stamp CB.
// base 0 (the model) turns every call into nothing.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

struct Stamps {
    uint32_t base, l1, half;
    Stamps(uint32_t base_addr, uint32_t cb, uint32_t which) :
        base(base_addr), l1(base_addr ? get_write_ptr(cb) + which * 32 : 0), half(which) {}
    void set(uint32_t word) const {
        if (base) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1)[word - 8 * half] = get_timestamp_32b();
        }
    }
    void flush() const {
        if (base) {
            const uint32_t page = get_absolute_logical_y() * 12 + get_absolute_logical_x();
            noc_async_write(l1, get_noc_addr_from_bank_id<true>(0, base + page * 64 + half * 32), 32);
            noc_async_write_barrier();
        }
    }
};
