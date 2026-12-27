// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows rectangle core, reader (NCRISC): a helper's router run and its partial to the scan core, then the gate/up
// chunks of this core's units, first those of its guess.  The writer streams the down tiles: weight reads on both NoCs
// reach a sixth more DRAM bandwidth than on one. Compile-time args: 0 router tile bytes, 1 gate/up bank rows per
// expert, 2 rows. Common runtime args: 0 router, 1 gate/up addresses, 2-3 started (helpers), 4.. the scan cores' NoC
// (x, y), then per helper: bank | run row << 8. Runtime args: expert_rows.h.
#include "expert_rows.h"

constexpr uint32_t router_tile = get_compile_time_arg_val(0), gu_rows = get_compile_time_arg_val(1);
constexpr uint32_t rows = get_compile_time_arg_val(2), scan_first = 4, plan_first = scan_first + 2 * SCAN_CORES;

void kernel_main() {
    const uint32_t x = get_absolute_logical_x(), y = get_absolute_logical_y(), core = y * RECT_X + x;
    const uint32_t weights = get_common_arg_val<uint32_t>(1);
    if (x < 8) {
        const uint32_t plan = get_common_arg_val<uint32_t>(plan_first + 8 * y + x);
        cb_reserve_back(CB_RW, RUN_TILES);
        if constexpr (!staged) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(
                    plan & 0xFF, get_common_arg_val<uint32_t>(0) + (plan >> 8) * RUN_TILES * router_tile),
                get_write_ptr(CB_RW),
                RUN_TILES * router_tile);
            noc_async_read_barrier();
        }
        cb_push_back(CB_RW, RUN_TILES);
        // the partial leaves on this RISC's NoC: on the other one all cores read the hidden rows meanwhile
        const uint32_t h = 8 * y + x, column = h % SCAN_CORES, quarter = h / SCAN_CORES;
        const fused_started::Started started{get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3)};
        started.begin_and_wait(1);
        cb_wait_front(CB_RP, 1);
        *flag(SEM_REST) = 1;  // the writer reads the other hidden quarters now
        const uint32_t src = get_read_ptr(CB_RP), dst = get_write_ptr(CB_KSUM) + quarter * TILE_FP32;
        noc_async_write(src, core_addr(scan_first, column, dst), rows * ROW_FP32);
        noc_async_write(src + TILE_ROWS * ROW_FP32, core_addr(scan_first, column, dst + FACE_FP32), rows * ROW_FP32);
        noc_semaphore_inc(core_addr(scan_first, column, get_semaphore(SEM_PARTIALS)), 1);
        noc_async_writes_flushed();
        cb_pop_front(CB_RP, 1);
    }
#if defined(EXPERT_AHEAD)
    start_ahead(ARG_AHEAD);
#endif
    const uint32_t base = get_write_ptr(CB_W), guess_units = get_arg_val<uint32_t>(ARG_UNITS);
    uint32_t place = 0;  // the units before, those of the guess included: the buffer goes round every GU_DEPTH
    // `count` units, unit(u, to) starts the reads of the u-th, as many in flight as the buffer holds; landed(n): n of
    // them are in L1
    const auto stream = [&](uint32_t count, auto&& unit, auto&& landed) {
        uint32_t pushed = 0;
        const auto land = [&]() {
            noc_async_read_barrier_with_trid(1 + (place + pushed) % GU_DEPTH);
            cb_push_back(CB_W, GU_CHUNK);
            landed(++pushed);
        };
        for (uint32_t u = 0; u < count; ++u) {
            while (u - pushed == GU_DEPTH) {
                land();
            }
            while (!cb_pages_reservable_at_back(CB_W, (u - pushed + 1) * GU_CHUNK)) {
                if (pushed < u) {
                    land();
                }
            }
            const uint32_t at = (place + u) % GU_DEPTH;
            noc_async_read_set_trid(1 + at);
            unit(u, base + at * GU_CHUNK * TILE_BF4);
        }
        while (pushed < count) {
            land();
        }
        place += count;
    };
    if (get_arg_val<uint32_t>(ARG_LOADED)) {
        cb_reserve_back(CB_W, guess_units * GU_CHUNK);
        cb_push_back(CB_W, guess_units * GU_CHUNK);
        place = guess_units;
    } else if (guess_units != 0) {
        noc_semaphore_wait_min(flag(SEM_GUESS), 1);
        const uint32_t guess = *flag(SEM_GUESS) - 1, j0 = get_arg_val<uint32_t>(ARG_FIRST);
        stream(
            guess_units,
            [&](uint32_t u, uint32_t to) { read_gate_up<gu_rows>(weights, guess, j0 + u, to, core); },
            [](uint32_t) {});
    }
    noc_semaphore_wait_min(flag(SEM_ROUTE), 1);  // the writer has cleared the record's marks
    volatile tt_l1_ptr uint32_t* rec = words(get_write_ptr(CB_REC));
    const uint32_t units = (marked(rec + REC_COUNT) - 1) * INTER_TILES,
                   first = unit_at(get_arg_val<uint32_t>(ARG_SHARE), units);
    stream(
        unit_at(get_arg_val<uint32_t>(ARG_SHARE + 1), units) - first,
        [&](uint32_t u, uint32_t to) {
            const uint32_t unit = first + u;
            read_gate_up<gu_rows>(weights, rec[REC_UNION + unit / INTER_TILES], unit % INTER_TILES, to, core);
        },
        [&](uint32_t n) { *flag(SEM_LANDED) = n; });
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
#if defined(EXPERT_AHEAD)
    read_ahead(ARG_AHEAD);
    noc_semaphore_wait_min(flag(SEM_AHEAD), 1);  // the leader writes it on every core of the rectangle
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
