// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../kernels/stream.hpp"
#include "api/semaphore.h"

namespace ink::moe {
// A wave has eight expert slots. Column c of row e in the 9x8 worker array
// owns channels 32*c..32*c+31 of the e-th expert. All 72 workers participate
// in the down projection, each owning one 32-channel output stripe.
template <bool Profile = false, typename Router, typename Bias, typename Pair, typename Down>
inline void reader(uint32_t worker, const Router& router, const Bias& bias, const Pair& pair, const Down& down) {
    const Noc noc;
    if (worker < 4) {
        DataflowBuffer b(43);
        b.reserve_back(1);
        noc.async_read(bias, b, 4096, {.page_id = worker}, {});
        noc.async_read_barrier();
        b.push_back(1);
        ink::stream<1, 72, 8>(router, worker * 72);
    }
    Semaphore<>(6).wait_min(2);
    const auto schedule = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(42).get_read_ptr() + 4096);
    const uint32_t waves = schedule[0];
    auto mark = [&](uint32_t index) {
        if constexpr (Profile) {
            (schedule - 256)[64 + index] = get_timestamp_32b();
        }
    };
    DataflowBuffer meta(50), weights(48);
    meta.reserve_back(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta.get_write_ptr()) = waves;
#ifdef INK_MOE_TRIM
    const uint32_t tail = schedule[129];
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta.get_write_ptr())[1] = tail;
#endif
    meta.push_back(1);
    for (uint32_t wave = 0; wave < waves; ++wave) {
        const auto slots = schedule + 1 + wave * 8;
#ifdef INK_MOE_TRIM
        const uint32_t live = wave + 1 == waves ? tail : 8;
#else
        constexpr uint32_t live = 8;
#endif
        const uint32_t expert = slots[worker / 9];
#ifdef INK_MOE_WRITER_ROWS
        if (worker >= 9 * INK_MOE_WRITER_ROWS && worker < 9 * live)
#elif defined(INK_MOE_TRIM)
        if (worker < 9 * live)
#endif
        {
            mark(3 * wave);
            ink::stream<1, 144, 8>(pair, (expert * 9 + worker % 9) * 144);
            mark(3 * wave + 1);
        }
        mark(48 + wave);
        // While the writer gathers the activations the reader can prefetch
        // a whole wave of down weights. Each 9-tile stripe starts on a
        // different bank for adjacent workers.
        for (uint32_t slot = 0; slot < live; ++slot) {
            const uint32_t start = (slots[slot] * 72 + worker) * 9;
            weights.reserve_back(9);
            for (uint32_t j = 0; j < 9; ++j) {
                noc.async_read(down, weights, 2048, {.page_id = start + j}, {.offset_bytes = 2048 * j});
            }
            noc.async_read_barrier();
            weights.push_back(9);
        }
        mark(3 * wave + 2);
    }
}
}  // namespace ink::moe
