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
#include "ring_seg.hpp"
#if defined(EX_MRW) && EX_MRW
#include "ring_rs_sched.hpp"
#endif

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
    CircularBuffer cbo(cb_out), cbplan(cb_plan);
#if EX_YBASE
    // a58 ring2: expert g's y rows start at info[EX_YBASE_OFF + g] (dense, prefix of the counts) instead of g * n
    constexpr auto info_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    const auto info_acc = TensorAccessor(info_args, get_common_arg_val<uint32_t>(3), EX_YBASE_BYTES);
    CircularBuffer cbinfo(EX_YBASE_CB);
    cbinfo.reserve_back(1);
    const uint32_t info_l1 = cbinfo.get_write_ptr();
    noc.async_read(info_acc, CoreLocalMem<uint32_t>(info_l1), EX_YBASE_BYTES, {.page_id = 0}, {});
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* ybase = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info_l1) + EX_YBASE_OFF;
#endif
#ifndef EX_RING
#define EX_RING 0
#endif
    // a70 ring (a48's): one plan page per hop (EX_RING pages, written by the reader in turn, never popped)
#if EX_RING
    static_assert(!EX_STAMP, "ring: no stamps");
#ifndef EX_HOPG
#define EX_HOPG 0xFE
#endif
#ifndef EX_NPLAN
#define EX_NPLAN EX_RING
#endif
#ifndef EX_LATE
#define EX_LATE 0
#endif
    // a70 EX_HOPG: a unit's rows are local rows of its deal's shards (as the reader's): mapped to list entries by
    // the shard offsets (soff, common arg 4) and the deal's shard mask; counts = info words 0 .. EX_G - 1
    constexpr uint32_t S = EX_RING;
#ifndef EX_MRING
#define EX_MRING 0
#endif
    // a70 s23 EX_MRING (moe_ring.py): half-shard segments (as the reader's); after each hop's y rows have landed, one
    // increment of the hub semaphore EX_YDONE_SEM on the gate core (common args 6, 7: its noc x, y): the gate tells the
    // combine cores when every expert core has written the hop's y
    constexpr uint32_t SOW = EX_MRING ? 32 : 16;
    constexpr uint32_t NSEG = EX_MRING ? 2 * S : S;
    constexpr uint32_t FULL = (1u << NSEG) - 1;
    constexpr auto so_args = TensorAccessorArgs<info_args.next_compile_time_args_offset()>();
    const auto so_acc = TensorAccessor(so_args, get_common_arg_val<uint32_t>(4), EX_G * SOW * 4);
    CircularBuffer cbso(EX_WSOFF_CB);
    cbso.reserve_back(1);
    const uint32_t so_l1 = cbso.get_write_ptr();
    noc.async_read(so_acc, CoreLocalMem<uint32_t>(so_l1), EX_G * SOW * 4, {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* soff = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(so_l1);
    volatile tt_l1_ptr uint32_t* cnts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info_l1);
    uint32_t gmask[S], glast[S];
#if EX_MRING
    ring_seg::mring_groups<S>(get_common_arg_val<uint32_t>(5), EX_HOPG, gmask, glast);
    // per-hop counters (a word per hop in the gate's persistent L1, common arg 8): a core may finish hop k + 1
    // before another finishes hop k, so one running count would not say that hop k's y is complete
    const uint32_t gx_ = get_common_arg_val<uint32_t>(6), gy_ = get_common_arg_val<uint32_t>(7);
    const uint32_t ydone_base = get_common_arg_val<uint32_t>(8);
#else
    ring_seg::groups<S>(get_common_arg_val<uint32_t>(5), EX_HOPG, gmask, glast);
#endif
#ifndef EX_MRW
#define EX_MRW 0
#endif
#ifndef EX_CSTAMP
#define EX_CSTAMP 0
#endif
#if EX_CSTAMP  // a70 s24: per-core wall-clock stamps: [0] start, [1 + k] deal k's y written, [17 + k] deal k combined
    uint32_t cst[64];
    for (uint32_t i = 0; i < 64; ++i) {
        cst[i] = 0;
    }
    cst[0] = get_timestamp_32b();
#endif
#ifndef EX_WS
#define EX_WS 0
#define EX_WS_RB 0
#endif
#if EX_WS && EX_WS_RB > 0  // ringx: resident down blocks (reader_experts.cpp EX_WS)
    CircularBuffer cbdnr(EX_WS_DNR_CB);
    cbdnr.reserve_back(EX_WS_RB * EX_NB * EX_DT);
    const uint32_t dnr_base = cbdnr.get_write_ptr();
    uint8_t dn_loaded[EX_WS_RB];
    for (uint32_t i = 0; i < EX_WS_RB; ++i) {
        dn_loaded[i] = 0;
    }
#endif
#if EX_MRW  // a70 s23: the combine's writes on the expert cores (deal k - 1's hops after deal k, as the reader)
#include "mrw_writer.inc"
    auto combine_deal = [&](uint32_t kd) {
        for (uint32_t h = kd == 0 ? 0 : glast[kd - 1] + 1; h <= glast[kd]; ++h) {
            cw_combine_hop(h);
        }
#if EX_CSTAMP
        cst[17 + kd] = get_timestamp_32b();
#endif
    };
#endif
    for (uint32_t hop = 0; hop < EX_NPLAN; ++hop) {
    cbplan.wait_front(hop + 1);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* plan =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_read_ptr() + hop * EX_PLAN_BYTES);
#else
    cbplan.wait_front(1);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_read_ptr());
#endif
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
        const uint32_t g = unit[0] & 0xFFFFu, row0 = unit[1], mt = unit[2], rows = unit[3];
        const uint32_t rslot = (unit[0] >> 16) & 0xFFu, rn = unit[0] >> 24;  // (EX_WS: resident down blocks)
        (void)rslot;
        (void)rn;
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
#if EX_WS && EX_WS_RB > 0
                if (jj < rn) {  // ringx EX_WS: resident down block (read from DRAM once per call)
                    const uint32_t slot = rslot + jj;
                    const uint32_t ra = dnr_base + slot * DN_TILES * TILE_BYTES;
                    if (!dn_loaded[slot]) {
                        const uint32_t dn_page0 = (g * HT + jj * EX_NB) * EX_DT;
                        for (uint32_t i = 0; i < DN_TILES; ++i) {
                            noc.async_read(dn_acc, CoreLocalMem<uint32_t>(ra + i * TILE_BYTES), TILE_BYTES,
                                           {.page_id = dn_page0 + i}, {});
                        }
                        noc.async_read_barrier();
                        dn_loaded[slot] = 1;
                    }
                    noc_async_read(get_noc_addr(ra), cbdn.get_write_ptr(), DN_TILES * TILE_BYTES);
                    noc_async_read_barrier();
                    cbdn.push_back(DN_TILES);
                    continue;
                }
#endif
#ifndef EX_WSKIP
#define EX_WSKIP 1
#endif
                if (jj % EX_WSKIP == 0) {  // (ringx diagnostic: only every EX_WSKIP-th block read)
                const uint32_t dn_page = (g * HT + jj * EX_NB) * EX_DT;
                for (uint32_t i = 0; i < DN_TILES; ++i) {
                    noc.async_read(dn_acc, cbdn, TILE_BYTES, {.page_id = dn_page + i}, {.offset_bytes = i * TILE_BYTES});
                }
                noc.async_read_barrier();
                }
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
#if EX_RING
            {
#ifndef EX_STAG
#define EX_STAG 0
#endif
#if EX_STAG
                const uint32_t em = cnts[g] == 0 ? 0u : ring_seg::stag_mask<S, EX_STAG>(get_common_arg_val<uint32_t>(5), g, hop);
#else
                const uint32_t em = cnts[g] == 0 ? 0u
                                    : (EX_LATE > 0 && cnts[g] <= EX_LATE * 32) ? (hop == EX_NPLAN - 1 ? FULL : 0u)
                                                                               : gmask[hop];
#endif
                ring_seg::Cursor<NSEG> cur;
                cur.start(soff + g * SOW, em, row0 + m * 32);
                for (uint32_t r = 0; r < valid;) {
                    uint32_t take = cur.run() < valid - r ? cur.run() : valid - r;
                    if (take == 0) {
                        break;
                    }
                    const uint32_t base = ybase[g] + cur.pos;
                    for (uint32_t i = 0; i < take; ++i, ++r) {
                        noc.async_write(cbo, y_acc, ROW_BYTES, {.offset_bytes = r * ROW_BYTES}, {.page_id = base + i});
                    }
                    cur.advance(take);
                }
            }
            noc.async_write_barrier();
            cbo.pop_front(EX_DT);
            continue;
#endif
#if EX_YBASE
            const uint32_t base = ybase[g] + row0 + m * 32;
#else
            const uint32_t base = g * EX_N + row0 + m * 32;
#endif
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
#if EX_RING
#if EX_MRING
    noc.async_write_barrier();  // this hop's y rows landed (each tile-row's writes were already barriered)
#if EX_STAG  // (stag: the hops completed by this deal, in order)
    for (uint32_t h = hop == 0 ? 0 : hop - 1; h <= hop; ++h) {
        if (ring_seg::stag_done<S, EX_STAG>(h) == hop) {
            noc_semaphore_inc(get_noc_addr(gx_, gy_, ydone_base + 4 * h), 1);
        }
    }
#else
    for (uint32_t h = hop == 0 ? 0 : glast[hop - 1] + 1; h <= glast[hop]; ++h) {  // the deal's hops
        noc_semaphore_inc(get_noc_addr(gx_, gy_, ydone_base + 4 * h), 1);
    }
#endif
    noc_async_atomic_barrier();
#endif
#if EX_CSTAMP
    cst[1 + hop] = get_timestamp_32b();
#endif
#if EX_MRW
    if (hop >= MRW_LAG) {
        combine_deal(hop - MRW_LAG);
    }
#endif
    }  // hop
#if EX_MRW
    for (uint32_t kd = EX_NPLAN > MRW_LAG ? EX_NPLAN - MRW_LAG : 0; kd < EX_NPLAN; ++kd) {
        combine_deal(kd);
    }
#endif
#if EX_CSTAMP
    {  // (the shard offsets' L1 is free now) page `core` of the stamp tensor
#if EX_MRW
        constexpr auto cst_args = TensorAccessorArgs<cw_buf_args.next_compile_time_args_offset()>();
        const auto cst_acc = TensorAccessor(cst_args, get_common_arg_val<uint32_t>(MRW_CA + 2 + 4 * CW_L), 256);
#else  // separate expert cores: after the writer's own args (common arg 9)
        constexpr auto cst_args = TensorAccessorArgs<so_args.next_compile_time_args_offset()>();
        const auto cst_acc = TensorAccessor(cst_args, get_common_arg_val<uint32_t>(9), 256);
#endif
        const uint32_t cst_core = get_absolute_logical_x() * EX_GRID_Y + get_absolute_logical_y();
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(so_l1);
        for (uint32_t i = 0; i < 64; ++i) {
            o[i] = cst[i];
        }
        noc_async_write(so_l1, cst_acc.get_noc_addr(cst_core), 256);
        noc_async_write_barrier();
    }
#endif
#endif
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
