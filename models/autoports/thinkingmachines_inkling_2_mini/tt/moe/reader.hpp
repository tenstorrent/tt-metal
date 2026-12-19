// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../kernels/stream.hpp"
#ifdef INK_MOE_FOLD_PAIR
#include "fold_pair.hpp"
#endif
#include "api/semaphore.h"
#if defined(INK_MOE_PUSH) || defined(INK_MOE_TANDEM) || defined(INK_MOE_TWIN)
#include "overlap.hpp"
#endif

namespace ink::moe {
template <typename Router, typename Bias>
inline void read_router(uint32_t worker, const Router& router, const Bias& bias) {
    const Noc noc;
    if (worker < 4) {
        DataflowBuffer b(43);
        b.reserve_back(1);
        noc.async_read(bias, b, 4096, {.page_id = worker}, {});
        noc.async_read_barrier();
        b.push_back(1);
#ifdef INK_MOE_GROUP
    }
    // Each group owns exactly two consecutive K classes. Keep the
    // ordinary expanded matrix layout and projection summation order.
    if (worker < 16) {
        const auto group = (worker % 4) * 4 + worker / 4;
        ink::stream<48, 144, 24>(router, group * 144);
#else
#ifdef INK_MOE_BLOCK
        // Down weights only arrive after the whole router has retired.
#ifdef INK_ROUTE_PLANES
        ink::stream<48, 72 * INK_ROUTE_PLANES, 24>(router, worker * 72 * INK_ROUTE_PLANES);
#else
        ink::stream<48, 72, 24>(router, worker * 72);
#endif
#else
#ifdef INK_ROUTE_PLANES
        ink::stream<1, 72 * INK_ROUTE_PLANES, 8>(router, worker * 72 * INK_ROUTE_PLANES);
#else
        ink::stream<1, 72, 8>(router, worker * 72);
#endif
#endif
#endif
    }
}

// A wave has eight expert slots. Column c of row e in the 9x8 worker array
// owns channels 32*c..32*c+31 of the e-th expert. All 72 workers participate
// in the down projection, each owning one 32-channel output stripe.
template <
    bool Profile = false,
    bool Preloaded = false,
    typename Router,
    typename Bias,
    typename Pair,
    typename Down,
    typename Factors = uint32_t>
inline void reader(
    uint32_t worker,
    const Router& router,
    const Bias& bias,
    const Pair& pair,
    const Down& down,
    [[maybe_unused]] const Factors& factors = {}) {
    const Noc noc;
    if constexpr (!Preloaded) {
        read_router(worker, router, bias);
    }
    DataflowBuffer meta(50), weights(48);
#ifdef INK_MOE_OUTER
    meta.reserve_back(1);
    // The top-left face carries interleaved gate/up and down factors,
    // 128 FP32 pairs. Leave room below for wave-local metadata.
    noc.async_read(factors, meta, 1024, {.page_id = 0}, {.offset_bytes = 2048});
    noc.async_read_barrier();
#endif
    Semaphore<>(6).wait_min(2);
    const auto schedule = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(42).get_read_ptr() + 4096);
    const uint32_t waves = schedule[0];
#ifdef INK_MOE_PUSH
    const uint32_t expert_row = (schedule[130] == 1 ? exchange_rows(worker) : worker) / 9;
#else
    const uint32_t expert_row = worker / 9;
#endif
    auto mark = [&](uint32_t index) {
        if constexpr (Profile) {
            (schedule - 256)[64 + index] = get_timestamp_32b();
        }
    };
#ifdef INK_MOE_OUTER
    auto* records = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta.get_write_ptr());
#ifdef INK_MOE_FOLD
    for (unsigned i = 0; i < waves * 8; ++i) {
        records[64 + i] = schedule[256 + 32 * i + 31];
    }
#endif
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t expert = schedule[1 + i * 8 + expert_row];
        records[2 + i * 2] = records[512 + expert * 2];
        records[3 + i * 2] = records[513 + expert * 2];
#if defined(INK_MOE_FOLD_KEEP) || defined(INK_MOE_FOLD_MATES)
#ifdef INK_MOE_FOLD_MATES
        records[35 + i] = schedule[131 + i] | (pair_role(schedule[131 + i], expert_row) << 16);
#else
        records[35 + i] = schedule[131 + i];
#endif
#endif
    }
#else
    meta.reserve_back(1);
#endif
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta.get_write_ptr()) = waves;
#ifdef INK_MOE_TRIM
    const uint32_t tail = schedule[129];
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta.get_write_ptr())[1] = tail;
#endif
#ifdef INK_MOE_SINGLE
    // Words 2..33 hold the factors for up to 16 waves.
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta.get_write_ptr())[34] = schedule[130];
#endif
    meta.push_back(1);
#ifdef INK_MOE_FOLD_MATES
    unsigned expected = worker < schedule[130] ? 4 : 0;
#endif
    for (uint32_t wave = 0; wave < waves; ++wave) {
        const auto slots = schedule + 1 + wave * 8;
#ifdef INK_MOE_TRIM
        const uint32_t live = wave + 1 == waves ? tail : 8;
#else
        constexpr uint32_t live = 8;
#endif
        const uint32_t expert = slots[expert_row];
#ifdef INK_MOE_FOLD_BOTH
        if (paired_fetch(worker) && worker < 9 * live)
#elif defined(INK_MOE_WRITER_ROWS)
        if (worker >= 9 * INK_MOE_WRITER_ROWS && worker < 9 * live)
#elif defined(INK_MOE_TRIM)
        if (worker < 9 * live)
#endif
        {
            mark(3 * wave);
#if defined(INK_MOE_TANDEM) || defined(INK_MOE_TWIN)
            if (split_w13(worker)) {
                // The up weights wrap this buffer once. W2 can advance
                // as soon as the first group is consumed.
                ink::stream<48, 72, 24>(pair, (expert * 9 + worker % 9) * 144 + 72);
            } else
#endif
            {
#ifdef INK_MOE_W13
                // The projection and its down weights have one producer
                // and one consumer in identical order. Both 72-tile halves
                // of the pair and each complete down wave wrap CB48 exactly.
                ink::stream<48, 144, 24>(pair, (expert * 9 + worker % 9) * 144);
#else
#ifdef INK_MOE_FOLD_PAIR
#ifdef INK_MOE_FOLD_MATES
                const unsigned role = pair_role(schedule[131 + wave], expert_row);
                if (role) {
                    share_pair<1>(pair, (expert * 9 + worker % 9) * 144, role, expected);
                } else
#endif
                {
                    stream_pair<1>(pair, (expert * 9 + worker % 9) * 144, worker);
                }
#else
                ink::stream<1, 144, 8>(pair, (expert * 9 + worker % 9) * 144);
#endif
#endif
            }
            mark(3 * wave + 1);
        }
        mark(48 + wave);
        // While the writer gathers the activations the reader can prefetch
        // a whole wave of down weights. Each 9-tile stripe starts on a
        // different bank for adjacent workers.
#ifdef INK_MOE_W2
        for (uint32_t slot = 0; slot < live; slot += 2) {
            const uint32_t count = slot + 1 < live ? 2 : 1;
            weights.reserve_back(9 * count);
            for (uint32_t part = 0; part < count; ++part) {
                const uint32_t start = (slots[slot + part] * 72 + worker) * 9;
                for (uint32_t j = 0; j < 9; ++j) {
                    noc.async_read(
                        down, weights, 2048, {.page_id = start + j}, {.offset_bytes = 2048 * (part * 9 + j)});
                }
            }
            noc.async_read_barrier();
            weights.push_back(9 * count);
        }
#else
#ifdef INK_MOE_FOLD_KEEP
        const unsigned skip = (schedule[131 + wave] << 1) | (wave ? (schedule[130 + wave] >> 7) & 1 : 0);
#endif
        for (uint32_t slot = 0; slot < live; ++slot) {
#ifdef INK_MOE_FOLD_KEEP
            if (skip & (1u << slot)) {
                continue;
            }
#endif
            const uint32_t start = (slots[slot] * 72 + worker) * 9;
            weights.reserve_back(9);
            for (uint32_t j = 0; j < 9; ++j) {
                noc.async_read(down, weights, 2048, {.page_id = start + j}, {.offset_bytes = 2048 * j});
            }
            noc.async_read_barrier();
            weights.push_back(9);
        }
#endif
        mark(3 * wave + 2);
    }
}
}  // namespace ink::moe
