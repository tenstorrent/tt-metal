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
#include "ring_seg.hpp"
#include "store_fence.hpp"
#ifndef EX_MRW
#define EX_MRW 0
#endif
#if EX_MRW  // a70 s23: the combine on the expert cores (moe_ring.py merged work cores)
#include "r2_common.hpp"
#include "ring_rs_sched.hpp"
#endif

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

#ifndef EX_XPACK
#define EX_XPACK 1
#endif
    // a67 EX_XPACK: EX_XPACK x rows per row-major page (the row-major all-gather's 2 KB pages): row id at page
    // id / EX_XPACK, byte offset (id % EX_XPACK) * ROW_BYTES
    const auto x_acc = TensorAccessor(x_args, x_addr, ROW_BYTES * EX_XPACK);
    const auto idx_acc = TensorAccessor(idx_args, idx_addr, EX_IDX_BYTES);
    const auto cnt_acc = TensorAccessor(cnt_args, counts_addr, EX_G * 4);
    const auto gu_acc = TensorAccessor(gu_args, gu_addr, TILE_BYTES);
    const auto dn_acc = TensorAccessor(dn_args, dn_addr, TILE_BYTES);

#if EX_STAMP
    const uint32_t t_start = get_timestamp_32b();
#endif
    Noc noc;
    CircularBuffer cbx(cb_xrm), cbgu(cb_gu), cbdn(cb_dn), cbplan(cb_plan), cbcnt(cb_cnt), cbidx(cb_idx);

#ifndef EX_RING
#define EX_RING 0
#endif
#ifndef EX_FASTPLAN
#define EX_FASTPLAN 0
#endif
#if EX_RING
    const uint32_t me = get_absolute_logical_x() * EX_GRID_Y + get_absolute_logical_y();
#else
    // counts -> plan
    cbcnt.reserve_back(1);
    const uint32_t cnt_l1 = cbcnt.get_write_ptr();
    noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1), EX_G * 4, {.page_id = 0}, {});
    noc.async_read_barrier();
    // Blackhole: the RISC's L1 cache (write-through, 4 x 16 B lines) may still hold these addresses from an earlier
    // read (an earlier kernel on this core, or the previous unit): NoC writes do not update it, so invalidate before
    // reading data the NoC just wrote (tt-1xx/cache.h). Without it the plan can be made from stale counts / ids.
#if EX_INVAL
    invalidate_l1_cache();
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
#endif  // !EX_RING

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
#ifndef EX_WS
#define EX_WS 0
#define EX_WS_RB 0
#endif
#if EX_WS && EX_WS_RB > 0
    // ringx EX_WS: resident gate / up blocks (EX_WS_RB per core, read from DRAM once per call, then copied into the
    // gate / up ring over the core's own NoC port for every unit that uses them)
    static_assert(EX_DNW, "ws: the writer reads (and keeps) the down blocks");
    CircularBuffer cbgur(EX_WS_GUR_CB);
    cbgur.reserve_back(EX_WS_RB * GU_TILES);
    const uint32_t gur_base = cbgur.get_write_ptr();
    uint8_t gu_loaded[EX_WS_RB];
    for (uint32_t i = 0; i < EX_WS_RB; ++i) {
        gu_loaded[i] = 0;
    }
#endif
    auto read_block = [&](uint32_t g, uint32_t j, uint32_t rslot = 0, uint32_t rn = 0) {
        cbgu.reserve_back(GU_TILES);
#if !EX_DNW  // EX_DNW: the writer reads the down weights
        cbdn.reserve_back(DN_TILES);
#endif
#if EX_WS && EX_WS_RB > 0
        if (j < rn) {
            const uint32_t slot = rslot + j;
            const uint32_t ra = gur_base + slot * GU_TILES * TILE_BYTES;
            if (!gu_loaded[slot]) {
                const uint32_t gu_page0 = (g * EX_J + j) * GU_TILES;
                for (uint32_t i = 0; i < GU_TILES; ++i) {
                    noc.async_read(gu_acc, CoreLocalMem<uint32_t>(ra + i * TILE_BYTES), TILE_BYTES,
                                   {.page_id = gu_page0 + i}, {});
                }
                noc.async_read_barrier();
                gu_loaded[slot] = 1;
            }
            noc_async_read(get_noc_addr(ra), cbgu.get_write_ptr(), GU_TILES * TILE_BYTES);
            noc_async_read_barrier();
            cbgu.push_back(GU_TILES);
            return;
        }
#else
        (void)rslot;
        (void)rn;
#endif
#ifndef EX_WSKIP
#define EX_WSKIP 1
#endif
#if !(EX_DIAG & 1)  // diagnostic: no weight reads
        if (j % EX_WSKIP == 0) {  // ringx diagnostic EX_WSKIP: only every EX_WSKIP-th block's weights read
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
        }
#endif
        cbgu.push_back(GU_TILES);
#if !EX_DNW
        cbdn.push_back(DN_TILES);
#endif
    };
#endif

#if EX_RING
    // a70 ring (a48's x ring on the a58 ring2 index): the x shards arrive during the call (the program's sender cores
    // move them around the SP ring), so the work runs in hops: hop k takes shard s_k of this device's hop order r,
    // r - 1, r + 1, r - 2, ... (the order they arrive in), as its own deal of every local expert's rows of that shard
    // into plan page k. Expert g's rows of shard s are the entries soff[g][s] ... soff[g][s + 1] of its x_row_index
    // list (token order; soff written by the ring2 gather). A unit's first row is its row in the expert's whole list,
    // so y is written exactly as without the ring (bit-identical rows). Hop k's x rows are read once READY >= k (the
    // gate's count of arrived shards); this device's own shard (hop 0) from x_local ([HL * R, d] row-major), the
    // others from x_all (EX_PR rows per page, row id h * N + t as in x_row_index).
    {
        static_assert(!EX_DUO && !EX_STAMP && !(EX_DIAG & ~3), "ring: no DUO / stamps / plan diagnostics");
        constexpr uint32_t S = EX_RING;
        constexpr auto xa_args = TensorAccessorArgs<dn_args.next_compile_time_args_offset()>();
        constexpr auto so_args = TensorAccessorArgs<xa_args.next_compile_time_args_offset()>();
#ifndef EX_MRING
#define EX_MRING 0
#endif
        // a70 s23 EX_MRING (moe_ring.py): segments are half shards (2 S + 1 boundaries, 32 words per expert), hop k
        // the forward half of shard r - k and the backward half of shard r + k (ring_seg::mring_groups)
        constexpr uint32_t SOW = EX_MRING ? 32 : 16;
        constexpr uint32_t NSEG = EX_MRING ? 2 * S : S;
        constexpr uint32_t SO_BYTES = EX_G * SOW * 4;  // soff: SOW words per local expert, one page
        constexpr uint32_t CNT_W = (EX_G + 15) & ~15u;
        const auto xa_acc = TensorAccessor(xa_args, get_common_arg_val<uint32_t>(5), EX_PR * ROW_BYTES);
        const auto so_acc = TensorAccessor(so_args, get_common_arg_val<uint32_t>(6), SO_BYTES);
        const uint32_t r = get_common_arg_val<uint32_t>(7);
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(EX_READY_SEM));

        CircularBuffer cbscr(EX_RSCR);
        cbscr.reserve_back(1);
        const uint32_t scr = cbscr.get_write_ptr();
        volatile tt_l1_ptr uint32_t* cnts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
        volatile tt_l1_ptr uint32_t* soff = cnts + CNT_W;
        volatile tt_l1_ptr uint32_t* hc = soff + EX_G * SOW;
        noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(scr), EX_G * 4, {.page_id = 0}, {});
        noc.async_read(so_acc, CoreLocalMem<uint32_t>(scr + CNT_W * 4), SO_BYTES, {.page_id = 0}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        // a70 EX_HOPG: hop groups. Hop k (shard k of the order above) starts a new deal when bit k is set; a deal
        // takes every local expert's rows of its shards at once (ring_seg.hpp maps its rows to list entries), so an
        // expert's weights are read once per deal instead of once per hop, with fewer partial row tiles. The deal
        // waits for the arrival of its last hop. 0xFE: a deal per hop (a70 s21).
#ifndef EX_HOPG
#define EX_HOPG 0xFE
#endif
#ifndef EX_NPLAN
#define EX_NPLAN EX_RING
#endif
        uint32_t gmask[S], glast[S];
#if EX_MRING
        const uint32_t ngroups = ring_seg::mring_groups<S>(r, EX_HOPG, gmask, glast);
#else
        const uint32_t ngroups = ring_seg::groups<S>(r, EX_HOPG, gmask, glast);
#endif
        ASSERT(ngroups == EX_NPLAN);
        (void)ngroups;
        // EX_LATE: experts with at most EX_LATE row tiles in all run whole in the last deal (all shards here by
        // then) instead of a small piece per deal: one weight read, no per-deal partial row tiles
#ifndef EX_LATE
#define EX_LATE 0
#endif
        constexpr uint32_t FULL = (1u << NSEG) - 1;
        const auto late = [&](uint32_t g) { return EX_LATE > 0 && cnts[g] <= EX_LATE * 32; };
#ifndef EX_STAG
#define EX_STAG 0
#endif
        const auto emask = [&](uint32_t g, uint32_t k) -> uint32_t {
#if EX_STAG
            static_assert(EX_MRING && EX_NPLAN == S && !EX_LATE, "stag: moe_ring, a deal per hop");
            return cnts[g] == 0 ? 0u : ring_seg::stag_mask<S, EX_STAG>(r, g, k);
#else
            return cnts[g] == 0 ? 0u : late(g) ? (k == EX_NPLAN - 1 ? FULL : 0u) : gmask[k];
#endif
        };
#if EX_MRW
#include "mrw_reader.inc"
        // after deal k: the combine of the previous deal's hops (their y is being finished by the other cores)
        auto combine_deal = [&](uint32_t kd) {
            for (uint32_t h = kd == 0 ? 0 : glast[kd - 1] + 1; h <= glast[kd]; ++h) {
                cr_combine_hop(h);
            }
        };
#endif
#if EX_WS
        // ringx EX_WS: expert affinity. One deal of the whole call's rows (all shards) over the expert cores, with no
        // weight cost: each core's pieces (expert g, rows [a, b) of its list) are fixed for the call, and every hop
        // the core runs the same fraction [a / cnt, b / cnt) of the hop's rows of g. The first EX_WS_RB blocks of
        // the core's pieces stay resident (read from DRAM once per call). Same rows, same math per row: bit-identical.
        static_assert(EX_NPLAN == S && !EX_STAG && !EX_LATE, "ws: a deal per hop");
        volatile tt_l1_ptr uint32_t* aff = hc + EX_G;  // (scratch after the hop counts, moe_ring.py sizes it)
        uint32_t naff = 0, aslot[EX_WS_CAP], ares[EX_WS_CAP];
        {
            const uint32_t me_ws = get_absolute_logical_x() * EX_GRID_Y + get_absolute_logical_y();
            if (me_ws < EX_NCORES) {
                // largest-first deal of whole experts: an expert above the per-core share T (row tiles) is cut into
                // ceil(tiles / T) equal row ranges; parts go, largest first, to the least loaded core (lowest
                // index on ties). Every core computes the same deal and keeps its own parts.
                uint32_t total = 0;
                for (uint32_t g = 0; g < EX_G; ++g) {
                    const uint32_t c = cnts[g] < EX_N ? cnts[g] : EX_N;
                    total += (c + 31) / 32;
                }
                const uint32_t T = (total + EX_NCORES - 1) / EX_NCORES;
                // (L1 scratch after the pieces: per-core loads, parts per expert, parts dealt)
                volatile tt_l1_ptr uint32_t* load = aff + EX_WS_CAP * 4;
                volatile tt_l1_ptr uint32_t* nparts = load + EX_NCORES;
                volatile tt_l1_ptr uint32_t* done_parts = nparts + EX_G;
                for (uint32_t i = 0; i < EX_NCORES; ++i) {
                    load[i] = 0;
                }
                for (uint32_t g = 0; g < EX_G; ++g) {
                    const uint32_t c = cnts[g] < EX_N ? cnts[g] : EX_N;
                    const uint32_t t = (c + 31) / 32;
                    nparts[g] = t == 0 ? 0 : (t + T - 1) / T;
                    done_parts[g] = 0;
                }
                while (true) {
                    // the largest remaining part (rows; ties: lowest g)
                    uint32_t best = 0xFFFFFFFFu, best_rows = 0;
                    for (uint32_t g = 0; g < EX_G; ++g) {
                        if (done_parts[g] >= nparts[g]) {
                            continue;
                        }
                        const uint32_t c = cnts[g] < EX_N ? cnts[g] : EX_N;
                        const uint32_t i = done_parts[g], p = nparts[g];
                        const uint32_t rows = (i + 1) * c / p - i * c / p;
                        if (best == 0xFFFFFFFFu || rows > best_rows) {
                            best = g;
                            best_rows = rows;
                        }
                    }
                    if (best == 0xFFFFFFFFu) {
                        break;
                    }
                    uint32_t core = 0;
                    for (uint32_t i = 1; i < EX_NCORES; ++i) {
                        if (load[i] < load[core]) {
                            core = i;
                        }
                    }
                    load[core] += (best_rows + 31) / 32;
                    const uint32_t c = cnts[best] < EX_N ? cnts[best] : EX_N;
                    const uint32_t i = done_parts[best], p = nparts[best];
                    if (core == me_ws && naff < EX_WS_CAP) {
                        aff[naff * 4] = best;
                        aff[naff * 4 + 1] = i * c / p;
                        aff[naff * 4 + 2] = 0;
                        aff[naff * 4 + 3] = (i + 1) * c / p - i * c / p;
                        ++naff;
                    }
                    done_parts[best] = i + 1;
                }
            }
            ASSERT(naff <= EX_WS_CAP);
            uint32_t left = EX_WS_RB;
            for (uint32_t u = 0; u < naff; ++u) {
                ares[u] = left < EX_J ? left : EX_J;
                aslot[u] = EX_WS_RB - left;
                left -= ares[u];
            }
        }
#endif
        for (uint32_t k = 0; k < EX_NPLAN; ++k) {
            for (uint32_t g = 0; g < EX_G; ++g) {
                hc[g] = ring_seg::count<NSEG>(soff + g * SOW, emask(g, k));
            }
            cbplan.reserve_back(1);
            volatile tt_l1_ptr uint32_t* hp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_write_ptr());
            uint32_t hunits = 0;
            // a70 s24 EX_PROW0: grid rows below EX_PROW0 run no experts (merged cores: combine only); the planner's
            // core index counts the other rows column by column
#ifndef EX_PROW0
#define EX_PROW0 0
#endif
            const uint32_t prow = get_absolute_logical_y();
            uint32_t pme = get_absolute_logical_x() * (EX_GRID_Y - EX_PROW0) + (prow - EX_PROW0);
            bool pin = prow >= EX_PROW0;
#if defined(EX_NFULL)  // (EX_SLOW_FROM = EX_NFULL): the rows below EX_PROW0 last in the deal, at a reduced budget
            if (!pin) {
                pme = EX_NFULL + get_absolute_logical_x() * EX_PROW0 + prow;
                pin = true;
            }
#endif
            uint32_t pn = EX_NCORES;
#if EX_STAG == 3
            // ringx stag 3: core classes too. Deal k (odd: class-A experts' windows) is planned over the odd cores,
            // even deals (class-B experts) over the even cores, the last deal over all: each core class has two hop
            // times per window, so its units hold ~2 hops of an expert's rows (half the weight reads per row)
            if (k != EX_NPLAN - 1) {
                const uint32_t cls = k & 1;
                pin = pin && (pme & 1) == cls;
                pn = (EX_NCORES + 1 - cls) / 2;
                pme = pme / 2;
            }
#endif
#if EX_WS
            (void)pin;
            (void)pn;
            for (uint32_t u = 0; u < naff; ++u) {
                const uint32_t g = aff[u * 4], a = aff[u * 4 + 1], b = a + aff[u * 4 + 3];
                uint32_t cnt = cnts[g];
                cnt = cnt < EX_N ? cnt : EX_N;
                const uint32_t hrows = hc[g];
                if (cnt == 0 || hrows == 0) {
                    continue;
                }
                const uint32_t r0 = (uint32_t)(((uint64_t)a * hrows) / cnt);
                const uint32_t r1 = (uint32_t)(((uint64_t)b * hrows) / cnt);
                for (uint32_t s0 = r0; s0 < r1; s0 += EX_MTMAX * 32) {
                    const uint32_t nr = r1 - s0 < EX_MTMAX * 32 ? r1 - s0 : EX_MTMAX * 32;
                    volatile tt_l1_ptr uint32_t* hu = hp + 1 + hunits * experts_plan::kUnitWords;
                    hu[0] = g | (aslot[u] << 16) | (ares[u] << 24);
                    hu[1] = s0;
                    hu[2] = (nr + 31) / 32;
                    hu[3] = nr;
                    ++hunits;
                }
            }
            if (false) {
#else
            if (pin && pme < pn) {
#endif
#if EX_FASTPLAN  // a70: one deal pass per hop, no budget search (EX_FASTPLAN - 1 slack row tiles)
                hunits = experts_plan::make_plan_fast(hc, EX_G, EX_N, EX_MTMAX, EX_WCOST, pn, pme,
                                                      EX_FASTPLAN - 1, hp + 1);
#else
                hunits = experts_plan::make_plan(hc, EX_G, EX_N, EX_MTMAX, EX_WCOST, pn, pme, hp + 1);
#endif
            }
            ASSERT(hunits <= EX_PLAN_CAP);
            hp[0] = hunits;  // (unit rows: local rows of the deal's shards, ring_seg::Cursor)
            EX_STORE_FENCE();
            cbplan.push_back(1);
#ifndef EX_NOWAIT
#define EX_NOWAIT 0
#endif
            if (!EX_NOWAIT && glast[k] > 0 && hunits > 0) {  // (a first deal over hops 0 and 1 waits for hop 1 as well)
                do {
                    invalidate_l1_cache();
                } while (*ready < glast[k]);
            }
            for (uint32_t u = 0; u < hunits; ++u) {
                volatile tt_l1_ptr uint32_t* unit = hp + 1 + u * experts_plan::kUnitWords;
                const uint32_t g = unit[0] & 0xFFFFu, row0 = unit[1], mt = unit[2], rows = unit[3];
                const uint32_t rslot = (unit[0] >> 16) & 0xFFu, rn = unit[0] >> 24;  // (EX_WS: resident blocks)
                const uint32_t hh = g / EX_SLOTSH;  // the expert's head: its token rows hh * N + t
                const uint32_t lbase = hh * EX_N + r * EX_R - hh * EX_R;  // id - lbase: x_local row
                read_block(g, 0, rslot, rn);
                // the unit's row ids: one read per run of list entries (a shard of the deal), each from a 64-byte
                // aligned start into the staging area after the ids, then packed in order
                volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
                {
                    constexpr uint32_t STAGE = EX_MTMAX * 32 * 4 + 64;
                    uint32_t piece_src[NSEG], piece_n[NSEG], np = 0, dst = idx_l1 + STAGE;
                    ring_seg::Cursor<NSEG> cur;
                    cur.start(soff + g * SOW, emask(g, k), row0);
                    for (uint32_t left = rows; left > 0 && np < NSEG;) {
                        const uint32_t take = cur.run() < left ? cur.run() : left;
                        if (take == 0) {
                            break;
                        }
                        const uint32_t first_byte = (g * EX_N + cur.pos) * 4;
                        const uint32_t start = first_byte & ~63u;
                        uint32_t nbytes = (first_byte - start + take * 4 + 63) & ~63u;
                        if (start + nbytes > EX_IDX_BYTES) {
                            nbytes = EX_IDX_BYTES - start;
                        }
                        noc.async_read(idx_acc, CoreLocalMem<uint32_t>(dst), nbytes, {.page_id = 0, .offset_bytes = start}, {});
                        piece_src[np] = dst + (first_byte - start);
                        piece_n[np++] = take;
                        dst += nbytes;
                        left -= take;
                        cur.advance(take);
                    }
                    noc.async_read_barrier();
                    invalidate_l1_cache();
                    uint32_t q = 0;
                    for (uint32_t p = 0; p < np; ++p) {
                        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(piece_src[p]);
                        for (uint32_t i = 0; i < piece_n[p]; ++i) {
                            ids[q++] = src[i];
                        }
                    }
                }
                for (uint32_t m = 0; m < mt; ++m) {
                    cbx.reserve_back(EX_DT);
                    const uint32_t l1 = cbx.get_write_ptr();
                    const uint32_t left = rows - m * 32;
                    const uint32_t valid = left < 32 ? left : 32;
                    for (uint32_t rr = 0; rr < valid; ++rr) {
                        const uint32_t id = ids[m * 32 + rr];
                        if (id >= EX_XN) {
                            continue;
                        }
                        const uint32_t tl = id - hh * EX_N;  // the row's token: this device's shard -> x_local
                        if (tl - r * EX_R < EX_R) {
                            noc.async_read(x_acc, CoreLocalMem<uint32_t>(l1 + rr * ROW_BYTES), ROW_BYTES,
                                           {.page_id = id - lbase}, {});
                        } else {
                            noc.async_read(xa_acc, CoreLocalMem<uint32_t>(l1 + rr * ROW_BYTES), ROW_BYTES,
                                           {.page_id = id / EX_PR, .offset_bytes = (id % EX_PR) * ROW_BYTES}, {});
                        }
                    }
                    noc.async_read_barrier();
                    cbx.push_back(EX_DT);
                }
                for (uint32_t j = 1; j < EX_J; ++j) {
                    read_block(g, j, rslot, rn);
                }
            }
#if EX_MRW
            if (k >= MRW_LAG) {  // E(k) pushed: now C(k - lag) (the other cores finish deal k - lag meanwhile)
                combine_deal(k - MRW_LAG);
            }
#endif
        }
#if EX_MRW
        for (uint32_t kd = EX_NPLAN > MRW_LAG ? EX_NPLAN - MRW_LAG : 0; kd < EX_NPLAN; ++kd) {
            combine_deal(kd);
        }
#endif
    }
#else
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
#if EX_XPACK > 1
                noc.async_read(x_acc, CoreLocalMem<uint32_t>(l1 + r * ROW_BYTES), ROW_BYTES,
                               {.page_id = id / EX_XPACK, .offset_bytes = (id % EX_XPACK) * ROW_BYTES}, {});
#else
                noc.async_read(x_acc, CoreLocalMem<uint32_t>(l1 + r * ROW_BYTES), ROW_BYTES, {.page_id = id}, {});
#endif
            }
            noc.async_read_barrier();
            cbx.push_back(EX_DT);
        }
        for (uint32_t j = 1; j < EX_J; ++j) {
            const uint32_t jj = j + jr;
            read_block(g, jj < EX_J ? jj : jj - EX_J);
        }
    }
#endif  // EX_RING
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
