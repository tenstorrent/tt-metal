// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Xa as ONE sender op a chip (fused/layer_attn/program.py AttnLayer(xa1=True) / HY4_P1_XA1=1): the fan-out on the
// query hub core's second data-movement processor (the hub's kernel is on the first).
//
// Every chip's sender sends ONE payload, the head of its Xa staging as the pre hub fills it
//     [ q_a's 2 tiles | pool tile | - | statistic tile (Float32) | on a full layer: the 4 index-query tiles ]
// into this core's slot of that chip (`slots` + chip x `slot_bytes`) and counts the arrival in that chip's OWN word
// (`counters` + 64 x chip: one word a source, so this kernel knows WHICH chips have landed; the collective's sender
// reports an op that was never handed over 12 words behind its counter, which is inside the same 64 bytes).
// This kernel polls the words and, as a chip lands, copies its pieces over the NoC to where the separate ops of the
// default form land them:
//     q_a            -> this core's x buffer (the query group's input), 2 tiles a chip
//     statistic tile -> this core's lane landing (the lane sum's circular buffer)
//     pool tile      -> the append core's / the key core's / the idx core's landing (chips that have one)
//     index tiles    -> the idx core's landing
// When every chip that takes part has landed and every copy is acknowledged it adds the arrival counts the
// consumers wait for (the query hub's A_QA and A_LANES first; then the pool and idx words), exactly the totals the
// fabric would have counted. So the hubs, the units, the append, key and idx kernels are the default form's.
//
// Waits: one, bounded: HY4L_WAIT_LIMIT polls without a new arrival. If it runs out the code goes into this core's
// status word with the sources still missing, nothing is counted, and the consumers run into their own bounded
// waits (attn_query_hub.cpp ST_QA, attn_append_dm.cpp ST_POOL, attn_idx_dm.cpp): the program ends.
// A source's word is set back to zero by a plain store after its copies are issued: its only writer is that chip's
// sender, once a launch.
//
// Stamps (HY4L_TIMING; words 4..7 of the counter block's first 64 bytes, read by the host from the arena):
// start, first arrival seen, last arrival's copies issued, counts added.
//
// HY4A_XA_ROW (program.py AttnLayer(qa_row) / HY4_P1_QA_ROW=1; its value S: the slots a source): Xa's payload of a
// mesh column comes from ONE chip, S slots back to back in ONE op. `n` is then the number of such sources, source c
// counts in cell c and lands at `slots` + c x S x `slot_bytes`, and the table has n x S entries, entry c x S + r for
// the chip whose payload slot r of source c holds: as a source lands, its S slots are copied to where the chips'
// own ops would have landed them. The counts are the same totals.
//
// Runtime args: sources n, slots address, slot bytes, counters address, x buffer address, lane landing address,
// q_a bytes, pool offset, pool bytes, statistic offset, statistic bytes, idx core NoC x | y << 16 (0xFFFFFFFF: no
// index tiles), idx landing address, index offset, index bytes, counts m;
// m x (core NoC x | y << 16, word address, amount); n x (chip, lane landing offset, pool core NoC x | y << 16 or
// 0xFFFFFFFF, pool landing address).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

#include "attn_common.hpp"

namespace {
constexpr uint32_t NONE = 0xFFFFFFFFu;
constexpr uint32_t ST_XA1 = 0xE2u << 24;  // the fan-out: chips' Xa payloads missing (bits 0..15: the missing chips' ids mod 16; above: how many)
constexpr uint32_t MAX_SOURCES = 32;
constexpr uint32_t CELL = 64;  // bytes of a source's counter cell

FORCE_INLINE uint64_t core_addr(uint32_t core, uint32_t address) {
    return get_noc_addr(core & 0xFFFF, core >> 16, address);
}
}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t n = get_arg_val<uint32_t>(arg++);
    const uint32_t slots = get_arg_val<uint32_t>(arg++);
    const uint32_t slot_bytes = get_arg_val<uint32_t>(arg++);
    const uint32_t counters = get_arg_val<uint32_t>(arg++);
    const uint32_t x_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t lanes = get_arg_val<uint32_t>(arg++);
    const uint32_t qa_bytes = get_arg_val<uint32_t>(arg++);
    const uint32_t pool_off = get_arg_val<uint32_t>(arg++);
    const uint32_t pool_bytes = get_arg_val<uint32_t>(arg++);
    const uint32_t stat_off = get_arg_val<uint32_t>(arg++);
    const uint32_t stat_bytes = get_arg_val<uint32_t>(arg++);
    const uint32_t idx_core = get_arg_val<uint32_t>(arg++);
    const uint32_t idx_land = get_arg_val<uint32_t>(arg++);
    const uint32_t idx_off = get_arg_val<uint32_t>(arg++);
    const uint32_t idx_bytes = get_arg_val<uint32_t>(arg++);
    const uint32_t n_counts = get_arg_val<uint32_t>(arg++);
    const uint32_t counts = arg;
    const uint32_t sources = counts + 3 * n_counts;

#if HY4L_TIMING
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + 16);
    stamps[0] = get_timestamp_32b();
    stamps[1] = 0;
#endif
#ifdef HY4A_XA_NOWAIT
    // HY4A_XA_NOWAIT (program.py HY4_ATTN_MEASURE=xa_nowait, A MEASUREMENT ONLY: wrong queries): the first two counts
    // (the query hub's q_a and statistic arrivals) are added AT ONCE instead of behind the last chip's landing: the
    // query group runs as if Xa's all-gather were not on its path. The pool and idx counts stay where they are.
    constexpr uint32_t early = 2;
    for (uint32_t i = 0; i < early && i < n_counts; ++i) {
        const uint32_t c = counts + 3 * i;
        noc_semaphore_inc(
            core_addr(get_arg_val<uint32_t>(c), get_arg_val<uint32_t>(c + 1)), get_arg_val<uint32_t>(c + 2));
    }
    noc_async_atomic_barrier();
#else
    constexpr uint32_t early = 0;
#endif
    // the sources still to come, as indices into the table (swap-removed as they land)
    uint8_t left[MAX_SOURCES];
    uint32_t n_left = n < MAX_SOURCES ? n : MAX_SOURCES;
    for (uint32_t i = 0; i < n_left; ++i) {
        left[i] = static_cast<uint8_t>(i);
    }
    uint32_t idle = 0;
    while (n_left != 0 && idle < HY4L_WAIT_LIMIT) {
        invalidate_l1_cache();
        bool moved = false;
        for (uint32_t k = 0; k < n_left;) {
#ifdef HY4A_XA_ROW
            const uint32_t source = left[k];
            volatile tt_l1_ptr uint32_t* cell =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + CELL * source);
            if (cell[0] == 0) {
                ++k;
                continue;
            }
            for (uint32_t r = 0; r < HY4A_XA_ROW; ++r) {
                const uint32_t entry = source * HY4A_XA_ROW + r;
                const uint32_t s = sources + 4 * entry;
                const uint32_t chip = get_arg_val<uint32_t>(s);
                const uint32_t slot = slots + entry * slot_bytes;
                noc_async_write(slot, get_noc_addr(x_addr + chip * qa_bytes), qa_bytes);
                noc_async_write(slot + stat_off, get_noc_addr(lanes + get_arg_val<uint32_t>(s + 1)), stat_bytes);
                const uint32_t pool_core = get_arg_val<uint32_t>(s + 2);
                if (pool_core != NONE) {
                    noc_async_write(slot + pool_off, core_addr(pool_core, get_arg_val<uint32_t>(s + 3)), pool_bytes);
                }
                if (idx_core != NONE) {
                    noc_async_write(slot + idx_off, core_addr(idx_core, idx_land + chip * idx_bytes), idx_bytes);
                }
            }
#else
            const uint32_t s = sources + 4 * left[k];
            const uint32_t chip = get_arg_val<uint32_t>(s);
            volatile tt_l1_ptr uint32_t* cell =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + CELL * chip);
            if (cell[0] == 0) {
                ++k;
                continue;
            }
            const uint32_t slot = slots + chip * slot_bytes;
            noc_async_write(slot, get_noc_addr(x_addr + chip * qa_bytes), qa_bytes);
            noc_async_write(slot + stat_off, get_noc_addr(lanes + get_arg_val<uint32_t>(s + 1)), stat_bytes);
            const uint32_t pool_core = get_arg_val<uint32_t>(s + 2);
            if (pool_core != NONE) {
                noc_async_write(slot + pool_off, core_addr(pool_core, get_arg_val<uint32_t>(s + 3)), pool_bytes);
            }
            if (idx_core != NONE) {
                noc_async_write(slot + idx_off, core_addr(idx_core, idx_land + chip * idx_bytes), idx_bytes);
            }
#endif
            cell[0] = 0;
#if HY4L_TIMING
            if (stamps[1] == 0) {
                stamps[1] = get_timestamp_32b();
            }
#endif
            left[k] = left[--n_left];
            moved = true;
        }
        idle = moved ? 0 : idle + 1;
    }
#if HY4L_TIMING
    stamps[2] = get_timestamp_32b();
#endif
    noc_async_write_barrier();
    if (n_left == 0) {
        for (uint32_t i = early; i < n_counts; ++i) {
            const uint32_t c = counts + 3 * i;
            noc_semaphore_inc(
                core_addr(get_arg_val<uint32_t>(c), get_arg_val<uint32_t>(c + 1)), get_arg_val<uint32_t>(c + 2));
        }
        noc_async_atomic_barrier();
    } else {
        uint32_t missing = 0;
        for (uint32_t k = 0; k < n_left; ++k) {
#ifdef HY4A_XA_ROW
            missing |= 1u << (left[k] & 15u);
#else
            missing |= 1u << (get_arg_val<uint32_t>(sources + 4 * left[k]) & 15u);
#endif
        }
        hy4a::fail(ST_XA1, missing | (n_left << 16));
    }
#if HY4L_TIMING
    stamps[3] = get_timestamp_32b();
#endif
}
