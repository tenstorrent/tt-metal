// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Scan core of lm_tail (NCRISC): this core's contiguous range of the local bf16 logits tiles (core index from its
// position in the scan rectangle, range = an even split of the tiles), row 0 read as two 64-byte grains per tile, and
// its top `candidates` (value, local id) pairs in key order, lowest id first among equal keys (greedy_tail scan.cpp's
// insertion; entry 0 is the core's argmax pair).  Once the tail core has raised this core's started count (it runs this
// program, so its list outbox is free; kernels/started.h), the list [values (bf16 widened to fp32) | ids (0xFFFFFFFF:
// empty)] goes to slot `index` of the outbox and the tail's `lists` semaphore is raised.
// Compile-time args: 0 stage cb, 1 candidates, 2 unused, 3 lists sem id, 4.. accessor args (logits).
// Common runtime args: 0 logits addr, 1 tiles, 2 scan cores, 3 rect x0, 4 rect y0, 5 rect width, 6-7 tail NoC (x, y),
//   8 outbox addr (tail L1), 9 started count, 10 call count (global semaphores).

#include "../../halfprog/kernels/halfprog.h"
#include "../../kernels/started.h"

using namespace halfprog;

constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
constexpr uint32_t candidates = get_compile_time_arg_val(1);
constexpr uint32_t lists_sem = get_compile_time_arg_val(3);
constexpr auto logits_args = TensorAccessorArgs<4>();
constexpr uint32_t lanes_per_tile = 32;
constexpr uint32_t list_bytes = 8 * candidates;

FORCE_INLINE uint16_t canonical(uint16_t bits) { return (bits & 0x7FFFu) ? bits : uint16_t(0); }
FORCE_INLINE uint32_t key_of(uint16_t bits) { return (bits & 0x8000u) ? (~bits & 0xFFFFu) : (bits | 0x8000u); }

void kernel_main() {
    const uint32_t tiles = get_common_arg_val<uint32_t>(1);
    const uint32_t cores = get_common_arg_val<uint32_t>(2);
    const uint32_t index =
        (get_absolute_logical_y() - get_common_arg_val<uint32_t>(4)) * get_common_arg_val<uint32_t>(5) +
        (get_absolute_logical_x() - get_common_arg_val<uint32_t>(3));
    const uint32_t base = tiles / cores, extra = tiles % cores;
    const uint32_t count = base + (index < extra ? 1 : 0);
    const uint32_t first = index * base + (index < extra ? index : extra);
    const auto logits = TensorAccessor(logits_args, get_common_arg_val<uint32_t>(0));

    cb_reserve_back(cb_stage, 1);
    const uint32_t stage = get_write_ptr(cb_stage);
    for (uint32_t t = 0; t < count; ++t) {
        noc_async_read(logits.get_noc_addr(first + t, 0), stage + 128 * t, 64);
        noc_async_read(logits.get_noc_addr(first + t, 512), stage + 128 * t + 64, 64);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* halves = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage);
    uint32_t candidate_keys[candidates], candidate_ids[candidates];
    uint16_t candidate_bits[candidates];
    uint32_t kept = 0;
    for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t lane = 0; lane < lanes_per_tile; ++lane) {
            const uint16_t bits = canonical(halves[64 * t + (lane < 16 ? lane : 32 + (lane - 16))]);
            const uint32_t key = key_of(bits);
            if (kept == candidates && key <= candidate_keys[candidates - 1]) {
                continue;
            }
            uint32_t insert_at = kept < candidates ? kept : candidates - 1;
            while (insert_at > 0 && candidate_keys[insert_at - 1] < key) {
                candidate_keys[insert_at] = candidate_keys[insert_at - 1];
                candidate_bits[insert_at] = candidate_bits[insert_at - 1];
                candidate_ids[insert_at] = candidate_ids[insert_at - 1];
                --insert_at;
            }
            candidate_keys[insert_at] = key;
            candidate_bits[insert_at] = bits;
            candidate_ids[insert_at] = (first + t) * lanes_per_tile + lane;
            if (kept < candidates) {
                ++kept;
            }
        }
    }
    const uint32_t list = stage + ((128 * count + 63) & ~63u);
    volatile tt_l1_ptr uint32_t* out = word(list);
    for (uint32_t i = 0; i < candidates; ++i) {
        out[i] = i < kept ? static_cast<uint32_t>(candidate_bits[i]) << 16 : 0u;
        out[candidates + i] = i < kept ? candidate_ids[i] : 0xFFFFFFFFu;
    }
    fused_started::Started{get_common_arg_val<uint32_t>(9), get_common_arg_val<uint32_t>(10)}.begin_and_wait(1);
    const uint32_t tail_x = get_common_arg_val<uint32_t>(6), tail_y = get_common_arg_val<uint32_t>(7);
    noc_async_write(
        list, get_noc_addr(tail_x, tail_y, get_common_arg_val<uint32_t>(8) + index * list_bytes), list_bytes);
    noc_async_write_barrier();
    Flag(lists_sem).post(tail_x, tail_y);
    noc_async_atomic_barrier();
}
