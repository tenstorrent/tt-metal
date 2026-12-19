// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "shared_width.hpp"
#if defined(NEMO_SPLIT_EXPAND) && NEMO_SPLIT_SHARED == 2
void read_projection(bool expansion_only = false) {
#else
void read_projection() {
#endif
    constexpr uint32_t role = get_compile_time_arg_val(0);
    constexpr uint32_t columns = role == 0 ? shared_pairs : 1;
    uint32_t bank = get_arg_val<uint32_t>(0), r = get_arg_val<uint32_t>(1);
    if (role == 24 && r >= 2) {
        return;
    }
#ifdef NEMO_PAIR_COLUMNS
    // Both readers of a pair keep the even and odd columns, including
    // the latent pair that spans two consecutive DRAM banks.
    static_assert(role == 24 || role == 32);
    constexpr uint32_t per_bank = role == 24 ? 2 : 3;
    const auto column = (bank * per_bank + r) & ~1u;
    auto source = [&](uint32_t j) {
        return get_noc_addr_from_bank_id<true>(j / per_bank, get_arg_val<uint32_t>(10)) + j % per_bank * 96 * 2048;
    };
    const auto base = source(column);
#else
    const auto base =
        get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(10)) + r * (role == 0 ? 264 : 96) * 2048;
#endif
    for (uint32_t pass = 0; pass < (role == 0 ? 3 : 1); ++pass) {
        if (!owns_projection(pass)) {
            continue;
        }
#if defined(NEMO_SPLIT_EXPAND) && NEMO_SPLIT_SHARED == 2
        // CB26 holds the complete W2 operand until the last hidden
        // panel has been consumed. The same reader feeds that panel.
        if (expansion_only != (pass == 2)) {
            continue;
        }
#endif
#ifdef NEMO_DUAL_EXPERT
        // CB26 aliases the high stream and CB3 the low stream. Six BF16
        // pages at the end of CB3 are padding for the 192 BFP2_B tiles.
        static_assert(role != 0 && columns == 1);
        cb_reserve_back(26, 72);
        cb_reserve_back(3, 30);
        for (uint32_t offset = 0; offset < 96 * 2048; offset += 8192) {
            const auto dst = offset < 72 * 2048 ? get_write_ptr(26) + offset : get_write_ptr(3) + offset - 72 * 2048;
            noc_async_read_one_packet(base + offset, dst, 8192);
        }
#ifdef NEMO_PAIR_COLUMNS
        // CB27 shares storage with the expert columns (CB16). The last
        // paired output retires both weights before planner release.
        cb_reserve_back(27, 96);
        const auto second = source(column + 1);
        for (uint32_t offset = 0; offset < 96 * 2048; offset += 8192) {
            noc_async_read_one_packet(second + offset, get_write_ptr(27) + offset, 8192);
        }
#endif
        noc_async_read_barrier();
#ifdef NEMO_PAIR_COLUMNS
        cb_push_back(27, 96);
#endif
        cb_push_back(26, 72);
        cb_push_back(3, 30);
#else
        uint32_t width = pass == 2 ? 72 : 96;
        cb_reserve_back(26, 96 * columns);
        const auto start = base + pass * 96 * 2048;
        for (uint32_t j = 0; j < columns; ++j) {
            for (uint32_t offset = 0; offset < width * 2048; offset += 8192) {
                noc_async_read_one_packet(
                    start + j * 264 * 2048 + offset, get_write_ptr(26) + j * width * 2048 + offset, 8192);
            }
        }
        noc_async_read_barrier();
        cb_push_back(26, 96 * columns);
#endif
    }
}
