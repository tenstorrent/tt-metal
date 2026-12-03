// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 expert-parallel routed experts (expert_kernel.py), writer: per unit of this core's plan (written by the
// reader), each output tile-row (32 untilized bf16 rows) to rows g * n + row0 + 32 m + r of y, valid rows only.
// EX_STAMP (timing tests): this core's wall-clock stamps and work into page `core` of the stamp tensor.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experts_plan.hpp"
#include "store_fence.hpp"

#ifndef MEM_L1_ARC_FW_SCRATCH
#define MEM_L1_ARC_FW_SCRATCH 16  // Blackhole dev_mem_map.h
#endif

void kernel_main() {
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_plan = get_compile_time_arg_val(1);
    constexpr uint32_t cb_stamp = get_compile_time_arg_val(2);
    constexpr uint32_t cb_dn = get_compile_time_arg_val(3);
    constexpr auto dn_args = TensorAccessorArgs<4>();
    constexpr auto y_args = TensorAccessorArgs<dn_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW_BYTES = EX_DT * 32 * 2;
    const auto y_acc = TensorAccessor(y_args, y_addr, ROW_BYTES);

    Noc noc;
#if EX_PLAN2 && EX_WAUTO && !EX_DUO && !(EX_DIAG & 4)
    {
        // a44 PLAN2: the deal's w = 0 budget search here, while the reader runs the w = wcost one (reader_experts.cpp)
#if EX_GFOLD
#elif EX_STAMP
        constexpr auto s_args0 = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
        constexpr auto c_args = TensorAccessorArgs<s_args0.next_compile_time_args_offset()>();
#else
        constexpr auto c_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
#endif
        CircularBuffer cbmb(EX_CB_MBOX);
        const uint32_t mb_l1 = cbmb.get_write_ptr();
        volatile tt_l1_ptr uint32_t* mb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mb_l1);
#if EX_GFOLD  // the reader sums the counts from the scan's table into its counts page; semaphore 1 = done
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        do {
            invalidate_l1_cache();
        } while (*ready == 0);
        invalidate_l1_cache();
        CircularBuffer cbcnt(EX_CB_CNT);
        volatile tt_l1_ptr uint32_t* cnts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbcnt.get_write_ptr());
#else
        const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(3), EX_G * 4);
        noc.async_read(c_acc, CoreLocalMem<uint32_t>(mb_l1 + 64), EX_G * 4, {.page_id = 0}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* cnts = mb + 16;
#endif
        uint32_t st[2];
        const uint32_t b0 = experts_plan::search_one(cnts, EX_G, EX_N, EX_MTMAX, 0, EX_NCORES, st);
        mb[0] = b0;
        mb[1] = st[0];
        mb[2] = st[1];
        EX_STORE_FENCE();  // the results land in L1 before the flag
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(EX_PLAN2_SEM)) = 1;
        EX_STORE_FENCE();
    }
#endif
    CircularBuffer cbo(cb_out), cbplan(cb_plan);
    cbplan.wait_front(1);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_read_ptr());
    const uint32_t units = plan[0];
#if EX_DNW
    // EX_DNW: the down weights stream through this kernel (the writer's NoC) instead of the reader's: the reader and
    // writer read the two weight halves over both NoCs. Same blocks in the same order as the reader's gate / up.
    constexpr uint32_t TILE_BYTES = EX_WTILE;  // weight tile (bf16, or bfloat8_b / bfloat4_b in low precision)
    constexpr uint32_t DN_TILES = EX_NB * EX_DT;
    constexpr uint32_t HT = EX_NB * EX_J;
    const auto dn_acc = TensorAccessor(dn_args, get_common_arg_val<uint32_t>(2), TILE_BYTES);
    CircularBuffer cbdn(cb_dn);
    const uint32_t me_dn = get_absolute_logical_x() * EX_GRID_Y + get_absolute_logical_y();
#if EX_DUO
    static_assert(DN_TILES % 2 == 0, "DUO splits a down block in halves");
    constexpr uint32_t DN_HALF = DN_TILES / 2;
    const uint32_t rank = me_dn & 1;
    const uint32_t px = get_arg_val<uint32_t>(0), py = get_arg_val<uint32_t>(1);
    const uint32_t sem_free = get_semaphore(2), sem_arr = get_semaphore(3);
    const uint64_t partner_free = get_noc_addr(px, py, sem_free), partner_arr = get_noc_addr(px, py, sem_arr);
    volatile tt_l1_ptr uint32_t* free_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_free);
    volatile tt_l1_ptr uint32_t* arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr);
    uint32_t blocks = 0;
#endif
#endif
#if EX_STAMP
    const uint32_t t_plan_seen = get_timestamp_32b();
    uint32_t t_first = 0, tiles = 0;
    // the firmware's matmul throttle flag (odd: matmuls run the throttled MOP, api/compute/matmul.h), sampled while
    // this core waits for output
    volatile tt_l1_ptr uint32_t* throttle = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_L1_ARC_FW_SCRATCH);
    uint32_t samples = 0, throttled = 0;
#endif
    for (uint32_t u = 0; u < units; ++u) {
        volatile tt_l1_ptr uint32_t* unit = plan + 1 + u * 4;
        const uint32_t g = unit[0], row0 = unit[1], mt = unit[2], rows = unit[3];
#if EX_DNW
        {
#if EX_JROT
            const uint32_t jr = (me_dn + 3 * u) % EX_J;
#else
            constexpr uint32_t jr = 0;
#endif
            for (uint32_t j = 0; j < EX_J; ++j) {
                uint32_t jj = j + jr;
                jj = jj < EX_J ? jj : jj - EX_J;
                cbdn.reserve_back(DN_TILES);
#if EX_DUO
                // a39 DUO: this core reads its half of the block, sends it to the partner (same slot address), and
                // gets the other half from it (semaphores 2 / 3: partner's slot free / its half landed in ours)
                {
                    const uint32_t slot = cbdn.get_write_ptr();
                    noc_semaphore_inc(partner_free, 1);
                    const uint32_t h0 = rank * DN_HALF;
                    const uint32_t dn_page = (g * HT + jj * EX_NB) * EX_DT + h0;
                    for (uint32_t i = 0; i < DN_HALF; ++i) {
                        noc.async_read(dn_acc, cbdn, TILE_BYTES, {.page_id = dn_page + i},
                                       {.offset_bytes = (h0 + i) * TILE_BYTES});
                    }
                    noc.async_read_barrier();
                    ++blocks;
                    noc_semaphore_wait_min(free_ptr, blocks);
                    const uint32_t src = slot + h0 * TILE_BYTES;
                    noc_async_write(src, get_noc_addr(px, py, src), DN_HALF * TILE_BYTES);
                    noc_async_write_barrier();
                    noc_semaphore_inc(partner_arr, 1);
                    noc_semaphore_wait_min(arr_ptr, blocks);
                }
#elif !(EX_DIAG & 1)
                const uint32_t dn_page = (g * HT + jj * EX_NB) * EX_DT;
                for (uint32_t i = 0; i < DN_TILES; ++i) {
                    noc.async_read(dn_acc, cbdn, TILE_BYTES, {.page_id = dn_page + i}, {.offset_bytes = i * TILE_BYTES});
                }
                noc.async_read_barrier();
#endif
                cbdn.push_back(DN_TILES);
            }
        }
#endif
        for (uint32_t m = 0; m < mt; ++m) {
#if EX_STAMP
            while (!cbo.pages_available_at_front(EX_DT)) {
                if ((samples & 63) == 0) {
                    invalidate_l1_cache();
                }
                ++samples;
                throttled += *throttle & 1;
            }
#endif
            cbo.wait_front(EX_DT);
#if EX_STAMP
            if (t_first == 0) {
                t_first = get_timestamp_32b();
            }
#endif
            const uint32_t left = rows - m * 32;
            const uint32_t valid = left < 32 ? left : 32;
            const uint32_t base = g * EX_N + row0 + m * 32;
            for (uint32_t r = 0; r < valid; ++r) {
                noc.async_write(cbo, y_acc, ROW_BYTES, {.offset_bytes = r * ROW_BYTES}, {.page_id = base + r});
            }
            noc.async_write_barrier();
            cbo.pop_front(EX_DT);
        }
#if EX_STAMP
        tiles += mt;
#endif
    }
#if EX_STAMP
    // page: core, units, row tiles, reader start, plan done, writer saw the plan, first output, end
    const uint32_t t_end = get_timestamp_32b();
    const uint32_t stamp_addr = get_common_arg_val<uint32_t>(1);
    constexpr auto s_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();  // after dn, y
    const auto s_acc = TensorAccessor(s_args, stamp_addr, 64);
    CircularBuffer cbs(cb_stamp);
    cbs.reserve_back(1);
    const uint32_t s_l1 = cbs.get_write_ptr();
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_l1);
    const uint32_t me = get_absolute_logical_x() * EX_GRID_Y + get_absolute_logical_y();
    s[0] = me;
    s[1] = units;
    s[2] = tiles;
    s[3] = plan[1 + experts_plan::kUnitWords * EX_PLAN_CAP];
    s[4] = plan[2 + experts_plan::kUnitWords * EX_PLAN_CAP];
    s[5] = t_plan_seen;
    s[6] = t_first;
    s[7] = t_end;
    s[8] = samples;
    s[9] = throttled;
    s[10] = *throttle;
    s[11] = units > 0 ? plan[1] : 0xFFFFFFFFu;  // first unit's expert
    s[12] = units > 0 ? plan[1 + (units - 1) * 4] : 0xFFFFFFFFu;  // last unit's expert
    for (uint32_t i = 13; i < 16; ++i) {
        s[i] = 0;
    }
    noc.async_write(CoreLocalMem<uint32_t>(s_l1), s_acc, 64, {}, {.page_id = me});
    noc.async_write_barrier();
#endif
}
