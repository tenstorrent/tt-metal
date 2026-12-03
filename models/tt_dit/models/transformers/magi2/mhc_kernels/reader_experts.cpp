// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 expert-parallel routed experts (expert_kernel.py), reader. Reads the per-expert counts, deals the work
// (experts_plan.hpp) and writes this core's units into the plan page; then per unit (expert g, rows row0 ...):
// hidden block 0's weights, the unit's x rows (gathered by x_row_index, one tile-row of 32 row-major rows per push),
// then hidden blocks 1 .. EX_J - 1. A hidden block is EX_NB hidden tiles: the gate/up tiles [EX_DT k][2 * EX_NB]
// (gate and up interleaved per hidden tile) and the down tiles [EX_NB][EX_DT], each contiguous in its tensor.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/assert.h"
#include "experts_plan.hpp"
#include "store_fence.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t counts_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t gu_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t dn_addr = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t cb_xrm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gu = get_compile_time_arg_val(1);
    constexpr uint32_t cb_dn = get_compile_time_arg_val(2);
    constexpr uint32_t cb_plan = get_compile_time_arg_val(3);
    constexpr uint32_t cb_cnt = get_compile_time_arg_val(4);
    constexpr uint32_t cb_idx = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto idx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto cnt_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto gu_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
    constexpr auto dn_args = TensorAccessorArgs<gu_args.next_compile_time_args_offset()>();

    constexpr uint32_t ROW_BYTES = EX_DT * 32 * 2;  // one bf16 row of x / y
    constexpr uint32_t TILE_BYTES = EX_WTILE;  // weight tile: bf16 2048, bfloat8_b 1088 (low-precision configuration)
    constexpr uint32_t GU_TILES = EX_DT * 2 * EX_NB;
    constexpr uint32_t DN_TILES = EX_NB * EX_DT;
    constexpr uint32_t HT = EX_NB * EX_J;  // hidden tiles

    const auto x_acc = TensorAccessor(x_args, x_addr, ROW_BYTES);
#if EX_GFOLD
    // a44 GFOLD: no gather pass; idx = the index scan's cnt table [HL * P, 32] (page = one 128-byte row), counts =
    // its per-chunk lists [HL * P * 32, LMAX] (page (h * P + c) * 32 + e: expert e's token rows in chunk c)
    const auto tab_acc = TensorAccessor(idx_args, idx_addr, 128);
    const auto list_acc = TensorAccessor(cnt_args, counts_addr, IX_LMAX * 4);
    constexpr uint32_t TAB_ROWS = EX_G / 32 * IX_P;
#else
    const auto idx_acc = TensorAccessor(idx_args, idx_addr, EX_IDX_BYTES);
    const auto cnt_acc = TensorAccessor(cnt_args, counts_addr, EX_G * 4);
#endif
    const auto gu_acc = TensorAccessor(gu_args, gu_addr, TILE_BYTES);
    const auto dn_acc = TensorAccessor(dn_args, dn_addr, TILE_BYTES);

#if EX_STAMP
    const uint32_t t_start = get_timestamp_32b();
#endif
    Noc noc;
    CircularBuffer cbx(cb_xrm), cbgu(cb_gu), cbdn(cb_dn), cbplan(cb_plan), cbcnt(cb_cnt), cbidx(cb_idx);

    // counts -> plan
    cbcnt.reserve_back(1);
    const uint32_t cnt_l1 = cbcnt.get_write_ptr();
#if EX_GFOLD
    // counts page: [EX_G sums (padded to 64 B)][the cnt table, TAB_ROWS x 32 words]
    constexpr uint32_t TAB_OFF = (EX_G * 4 + 63) & ~63u;
    const uint32_t tab_l1 = cnt_l1 + TAB_OFF;
    for (uint32_t r = 0; r < TAB_ROWS; ++r) {
        noc.async_read(tab_acc, CoreLocalMem<uint32_t>(tab_l1 + r * 128), 128, {.page_id = r}, {});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t* tab = reinterpret_cast<const uint32_t*>(tab_l1);
    {
        uint32_t* sums = reinterpret_cast<uint32_t*>(cnt_l1);
        for (uint32_t g = 0; g < EX_G; ++g) {
            const uint32_t* col = tab + (g / 32) * IX_P * 32 + (g % 32);
            uint32_t s = 0;
            for (uint32_t c = 0; c < IX_P; ++c) {
                s += col[c * 32];
            }
            sums[g] = s;
        }
    }
    EX_STORE_FENCE();
#if EX_PLAN2 && EX_WAUTO && !EX_DUO && !(EX_DIAG & 4)
    // the writer's search reads the sums from this page: semaphore 1 = they are in L1
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)) = 1;
    EX_STORE_FENCE();
#endif
#else
    noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1), EX_G * 4, {.page_id = 0}, {});
    noc.async_read_barrier();
    // Blackhole: the RISC's L1 cache (write-through, 4 x 16 B lines) may still hold these addresses from an earlier
    // read (an earlier kernel on this core, or the previous unit): NoC writes do not update it, so invalidate before
    // reading data the NoC just wrote (tt-1xx/cache.h). Without it the plan can be made from stale counts / ids.
#if EX_INVAL
    invalidate_l1_cache();
#endif
#endif
    volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1);

    const uint32_t me = get_absolute_logical_x() * EX_GRID_Y + get_absolute_logical_y();
#if EX_SCATTER  // the deal's core d runs on core (d * EX_SCATTER) mod ncores (coprime): neighbours in the deal
                // (pieces of one hot expert, small experts) spread over the grid instead of filling columns
    const uint32_t deal_me = (me * EX_SCATTER_INV) % EX_NCORES;
#else
    const uint32_t deal_me = me;
#endif
    cbplan.reserve_back(1);
    volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_write_ptr());
#if EX_DUO
    // a39 DUO: cores me and me ^ 1 are a pair (deal core me / 2); each runs its half of every pair unit's row tiles
    // (rank 0 the first ceil(mt / 2), rank 1 the rest; possibly none) and reads half of each weight block
    const uint32_t rank = me & 1;
    uint32_t units = 0;
    if ((me >> 1) < EX_DEAL_CORES) {
        units = experts_plan::make_plan(
            counts, EX_G, EX_N, EX_UNIT_TILES, EX_WCOST, EX_DEAL_CORES, me >> 1, plan + 1);
    }
    // rank 0 takes ceil((T + mt) / 2) - ceil(T / 2) of a unit's mt row tiles (T: the pair's tiles before it), so the
    // odd units' extra tile alternates between the two cores (their totals differ by at most one)
    uint32_t before = 0;
    for (uint32_t u = 0; u < units; ++u) {
        volatile tt_l1_ptr uint32_t* p = plan + 1 + u * experts_plan::kUnitWords;
        const uint32_t mt = p[2], rows = p[3];
        const uint32_t m0 = ((before + mt + 1) >> 1) - ((before + 1) >> 1);
        before += mt;
        if (rank == 0) {
            p[2] = m0;
            p[3] = rows < m0 * 32 ? rows : m0 * 32;
        } else {
            p[1] = p[1] + m0 * 32;
            p[2] = mt - m0;
            p[3] = rows > m0 * 32 ? rows - m0 * 32 : 0;
        }
    }
#elif EX_PLAN2 && EX_WAUTO && !(EX_DIAG & 4)
    // a44 PLAN2: the writer RISC runs the w = 0 budget search (mailbox CB EX_CB_MBOX words 0-2, then semaphore
    // EX_PLAN2_SEM = 1) while this one runs the w = wcost search: the same plan as make_plan alone
    uint32_t ext_vals[3];
    const auto ext = [&]() -> const uint32_t* {
        volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(EX_PLAN2_SEM));
        do {
            invalidate_l1_cache();
        } while (*flag == 0);
        invalidate_l1_cache();
        CircularBuffer cbmb(EX_CB_MBOX);
        volatile tt_l1_ptr uint32_t* mb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbmb.get_write_ptr());
        ext_vals[0] = mb[0];
        ext_vals[1] = mb[1];
        ext_vals[2] = mb[2];
        return ext_vals;
    };
    const uint32_t units =
        experts_plan::make_plan(counts, EX_G, EX_N, EX_MTMAX, EX_WCOST, EX_NCORES, deal_me, plan + 1, ext);
#elif EX_DIAG & 4  // diagnostic: plan only
    const uint32_t units = 0 * experts_plan::make_plan(counts, EX_G, EX_N, EX_MTMAX, EX_WCOST, EX_NCORES, deal_me, plan + 1);
#else
    const uint32_t units = experts_plan::make_plan(counts, EX_G, EX_N, EX_MTMAX, EX_WCOST, EX_NCORES, deal_me, plan + 1);
#endif
    ASSERT(units <= EX_PLAN_CAP);
    plan[0] = units;
#if EX_STAMP
    plan[1 + experts_plan::kUnitWords * EX_PLAN_CAP] = t_start;
    plan[2 + experts_plan::kUnitWords * EX_PLAN_CAP] = get_timestamp_32b();
#endif
    EX_STORE_FENCE();  // the plan's stores land in L1 before the compute / writer can see the page
    cbplan.push_back(1);

    cbidx.reserve_back(1);
    const uint32_t idx_l1 = cbidx.get_write_ptr();

    // EX_ROT: each core issues a block's tile reads from a different starting tile (same data, same CB layout), so
    // the cores running pieces of one expert at the same time do not all hit the same DRAM bank at once.
#if EX_ROT
    const uint32_t gu_rot = (me * 11) % GU_TILES, dn_rot = (me * 5) % DN_TILES;
#else
    constexpr uint32_t gu_rot = 0, dn_rot = 0;
#endif
#if EX_DUO
    (void)deal_me;
    // the partner's NoC coordinates (runtime args); semaphores 0 / 1: the partner's gate / up slot free / its half
    // landed in ours, counted per block
    const uint32_t px = get_arg_val<uint32_t>(0), py = get_arg_val<uint32_t>(1);
    const uint32_t sem_free = get_semaphore(0), sem_arr = get_semaphore(1);
    const uint64_t partner_free = get_noc_addr(px, py, sem_free), partner_arr = get_noc_addr(px, py, sem_arr);
    volatile tt_l1_ptr uint32_t* free_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_free);
    volatile tt_l1_ptr uint32_t* arr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr);
    constexpr uint32_t GU_HALF = GU_TILES / 2;
    uint32_t blocks = 0;
    auto read_block = [&](uint32_t g, uint32_t j) {
        cbgu.reserve_back(GU_TILES);
        const uint32_t slot = cbgu.get_write_ptr();
        noc_semaphore_inc(partner_free, 1);  // our slot for this block is free: the partner may write its half
        const uint32_t h0 = rank * GU_HALF;
        const uint32_t gu_page = (g * EX_J + j) * GU_TILES + h0;
        for (uint32_t i = 0; i < GU_HALF; ++i) {
            noc.async_read(gu_acc, cbgu, TILE_BYTES, {.page_id = gu_page + i}, {.offset_bytes = (h0 + i) * TILE_BYTES});
        }
        noc.async_read_barrier();
        ++blocks;
        noc_semaphore_wait_min(free_ptr, blocks);  // the partner's slot (same address) is free
        const uint32_t src = slot + h0 * TILE_BYTES;
        noc_async_write(src, get_noc_addr(px, py, src), GU_HALF * TILE_BYTES);
        noc_async_write_barrier();
        noc_semaphore_inc(partner_arr, 1);
        noc_semaphore_wait_min(arr_ptr, blocks);  // the partner's half landed in our slot
        cbgu.push_back(GU_TILES);
    };
#else
    auto read_block = [&](uint32_t g, uint32_t j) {
        cbgu.reserve_back(GU_TILES);
#if !EX_DNW  // EX_DNW: the writer reads the down weights
        cbdn.reserve_back(DN_TILES);
#endif
#if !(EX_DIAG & 1)  // diagnostic: no weight reads
        const uint32_t gu_page = (g * EX_J + j) * GU_TILES;
        for (uint32_t k = 0; k < GU_TILES; ++k) {
            uint32_t i = k + gu_rot;
            i = i < GU_TILES ? i : i - GU_TILES;
            noc.async_read(gu_acc, cbgu, TILE_BYTES, {.page_id = gu_page + i}, {.offset_bytes = i * TILE_BYTES});
        }
#if !EX_DNW
        const uint32_t dn_page = (g * HT + j * EX_NB) * EX_DT;
        for (uint32_t k = 0; k < DN_TILES; ++k) {
            uint32_t i = k + dn_rot;
            i = i < DN_TILES ? i : i - DN_TILES;
            noc.async_read(dn_acc, cbdn, TILE_BYTES, {.page_id = dn_page + i}, {.offset_bytes = i * TILE_BYTES});
        }
#endif
        noc.async_read_barrier();
#endif
        cbgu.push_back(GU_TILES);
#if !EX_DNW
        cbdn.push_back(DN_TILES);
#endif
    };
#endif

    for (uint32_t u = 0; u < units; ++u) {
        volatile tt_l1_ptr uint32_t* unit = plan + 1 + u * experts_plan::kUnitWords;
        const uint32_t g = unit[0], row0 = unit[1], mt = unit[2], rows = unit[3];
        // EX_JROT: the hidden blocks in a per-core rotated order (the compute only sees "first block" / "next"): the
        // cores sharing an expert read different blocks at a time; changes the down's fp32 summation order only
#if EX_JROT
        const uint32_t jr = (me + 3 * u) % EX_J;
#else
        constexpr uint32_t jr = 0;
#endif
        read_block(g, jr);
#if EX_GFOLD
        // this unit's x row ids: the expert's rows row0 ... row0 + rows - 1 of the concatenated per-chunk lists. Each
        // overlapping chunk's piece is read (64-byte aligned) into a staging slot, then copied into place.
        uint32_t* ids = reinterpret_cast<uint32_t*>(idx_l1);
        if (rows > 0) {
            constexpr uint32_t STAGE_OFF = (EX_MTMAX * 32 * 4 + 63) & ~63u;
            const uint32_t stage_l1 = idx_l1 + STAGE_OFF;
            const uint32_t h = g / 32, e = g % 32;
            const uint32_t* col = tab + h * IX_P * 32 + e;
            uint32_t seg_a[IX_P], seg_n[IX_P];
            uint32_t nseg = 0, pos = 0, soff = 0;
            const uint32_t r1 = row0 + rows;
            for (uint32_t c = 0; c < IX_P && pos < r1; ++c) {
                const uint32_t k = col[c * 32];
                if (k > 0 && pos + k > row0) {
                    const uint32_t a = row0 > pos ? row0 - pos : 0;          // first entry of the chunk's list
                    const uint32_t b = r1 < pos + k ? r1 - pos : k;          // one past the last
                    const uint32_t start = (a * 4) & ~63u;
                    const uint32_t nbytes = ((b * 4 + 63) & ~63u) - start;
                    noc.async_read(list_acc, CoreLocalMem<uint32_t>(stage_l1 + soff), nbytes,
                                   {.page_id = (h * IX_P + c) * 32 + e, .offset_bytes = start}, {});  // fmt: skip
                    seg_a[nseg] = soff + (a * 4 - start);
                    seg_n[nseg] = b - a;
                    ++nseg;
                    soff += nbytes;
                }
                pos += k;
            }
            noc.async_read_barrier();
            invalidate_l1_cache();
            uint32_t q = 0;
            for (uint32_t s = 0; s < nseg; ++s) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(stage_l1 + seg_a[s]);
                for (uint32_t i = 0; i < seg_n[s]; ++i) {
                    ids[q + i] = src[i];
                }
                q += seg_n[s];
            }
        }
#else
        // this unit's x row ids: entries g * n + row0 ... (+ rows), read from a 64-byte aligned start
        const uint32_t first_byte = (g * EX_N + row0) * 4;
        const uint32_t start = first_byte & ~63u;
        uint32_t nbytes = (first_byte - start + rows * 4 + 63) & ~63u;
        if (start + nbytes > EX_IDX_BYTES) {
            nbytes = EX_IDX_BYTES - start;
        }
        if (rows > 0) {  // (DUO: a core's half of a pair unit may be empty)
            noc.async_read(idx_acc, CoreLocalMem<uint32_t>(idx_l1), nbytes, {.page_id = 0, .offset_bytes = start}, {});
            noc.async_read_barrier();
        }
#if EX_INVAL
        invalidate_l1_cache();  // the ids: same L1 page as the previous unit's
#endif
        volatile tt_l1_ptr uint32_t* ids =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1 + (first_byte - start));
#endif
        for (uint32_t m = 0; m < mt; ++m) {
            cbx.reserve_back(EX_DT);
            const uint32_t l1 = cbx.get_write_ptr();
            const uint32_t left = rows - m * 32;
            const uint32_t valid = left < 32 ? left : 32;
            for (uint32_t r = 0; r < valid; ++r) {
                const uint32_t id = ids[m * 32 + r];
                if (id >= EX_XN) {  // out-of-range row id: skip it, as the fused op does (its output row is unused)
                    continue;
                }
                noc.async_read(x_acc, CoreLocalMem<uint32_t>(l1 + r * ROW_BYTES), ROW_BYTES, {.page_id = id}, {});
            }
            noc.async_read_barrier();
            cbx.push_back(EX_DT);
        }
        for (uint32_t j = 1; j < EX_J; ++j) {
            const uint32_t jj = j + jr;
            read_block(g, jj < EX_J ? jj : jj - EX_J);
        }
    }
#if EX_DIAG & 8
    // diagnostic (cache test): leave zeros in this RISC's L1 cache for the counts page's first 64 bytes (experts
    // 0-15), as an earlier kernel's reads at these addresses would: the next call's counts read must not see them
    for (uint32_t i = 0; i < 16; ++i) {
        counts[i] = 0;
    }
    uint32_t sink = 0;
    for (uint32_t i = 0; i < 16; ++i) {
        sink += counts[i];
    }
    counts[16] = sink;  // keep the loads (the counts page is not read after the plan)
#endif
}
