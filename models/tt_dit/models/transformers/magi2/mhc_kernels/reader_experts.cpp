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
    const auto idx_acc = TensorAccessor(idx_args, idx_addr, EX_IDX_BYTES);
    const auto cnt_acc = TensorAccessor(cnt_args, counts_addr, EX_G * 4);
    const auto gu_acc = TensorAccessor(gu_args, gu_addr, TILE_BYTES);
    const auto dn_acc = TensorAccessor(dn_args, dn_addr, TILE_BYTES);

#if EX_STAMP
    const uint32_t t_start = get_timestamp_32b();
#endif
    Noc noc;
    CircularBuffer cbx(cb_xrm), cbgu(cb_gu), cbdn(cb_dn), cbplan(cb_plan), cbcnt(cb_cnt), cbidx(cb_idx);

#if EX_RING
    // a48 ring experts (ring_experts.py): the x shards arrive during the call (the program's sender cores move them
    // around the SP ring), so the work runs in hops: hop k takes shard s_k of this device's hop order r, r - 1, r + 1,
    // r - 2, ... (the order they arrive in), as its own deal of every expert's rows of that shard into plan page k.
    // Expert g's rows of shard s are the entries off[g][s] ... off[g][s + 1] of its x_row_index list (the lists are in
    // token order), from the routing index scan's per-chunk counts (cnt) and in-chunk prefixes (ltab) at the shard
    // boundaries. A unit's first row is its row in the expert's whole region, so y is written exactly as without the
    // ring (bit-identical rows). Hop k's x rows are read once READY >= k (the gate's count of arrived shards); this
    // device's own shard (hop 0) is read from x_local, the others from x_all (EX_PR rows per page).
    {
        (void)counts_addr;
        constexpr uint32_t S = EX_RING;
        constexpr auto xa_args = TensorAccessorArgs<dn_args.next_compile_time_args_offset()>();
        constexpr auto cn_args = TensorAccessorArgs<xa_args.next_compile_time_args_offset()>();
        constexpr auto lt_args = TensorAccessorArgs<cn_args.next_compile_time_args_offset()>();
        constexpr uint32_t META_ROW = 32 * 4;
        const auto xa_acc = TensorAccessor(xa_args, get_common_arg_val<uint32_t>(5), EX_PR * ROW_BYTES);
        const auto cn_acc = TensorAccessor(cn_args, get_common_arg_val<uint32_t>(6), META_ROW);
        const auto lt_acc = TensorAccessor(lt_args, get_common_arg_val<uint32_t>(7), META_ROW);
        const uint32_t r = get_common_arg_val<uint32_t>(8);
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(EX_READY_SEM));
        const uint32_t me = get_absolute_logical_x() * EX_GRID_Y + get_absolute_logical_y();

        CircularBuffer cbscr(EX_RSCR);
        cbscr.reserve_back(1);
        const uint32_t scr = cbscr.get_write_ptr();
        constexpr uint32_t CNT_ROWS = EX_HL * EX_IXP;
        volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
        volatile tt_l1_ptr uint32_t* lt = cnt + CNT_ROWS * 32;
        volatile tt_l1_ptr uint32_t* off = lt + EX_HL * (S - 1) * 32;
        volatile tt_l1_ptr uint32_t* hc = off + EX_G * (S + 1);
        for (uint32_t i = 0; i < CNT_ROWS; ++i) {
            noc.async_read(cn_acc, CoreLocalMem<uint32_t>(scr + i * META_ROW), META_ROW, {.page_id = i}, {});
        }
        for (uint32_t h = 0; h < EX_HL; ++h) {
            for (uint32_t s = 1; s < S; ++s) {
                const uint32_t row = h * (S - 1) + s - 1;
                noc.async_read(lt_acc, CoreLocalMem<uint32_t>(scr + (CNT_ROWS + row) * META_ROW), META_ROW,
                               {.page_id = h * EX_IXT + s * EX_TS}, {});
            }
        }
        noc.async_read_barrier();
        invalidate_l1_cache();
        // off[g][s]: expert g's routed tokens before shard s (chunk c of a head: tiles c * B + min(c, RM) ...)
        constexpr uint32_t CB_ = EX_IXT / EX_IXP, CR_ = EX_IXT % EX_IXP;
        auto chunk_start = [&](uint32_t c) { return c * CB_ + (c < CR_ ? c : CR_); };
        for (uint32_t h = 0; h < EX_HL; ++h) {
            uint32_t run[32];
            for (uint32_t e = 0; e < 32; ++e) {
                run[e] = 0;
                off[(h * 32 + e) * (S + 1)] = 0;
            }
            uint32_t c = 0;
            for (uint32_t s = 1; s < S; ++s) {
                const uint32_t tile = s * EX_TS;
                while (c + 1 < EX_IXP && chunk_start(c + 1) <= tile) {
                    for (uint32_t e = 0; e < 32; ++e) {
                        run[e] += cnt[(h * EX_IXP + c) * 32 + e];
                    }
                    ++c;
                }
                volatile tt_l1_ptr uint32_t* lrow = lt + (h * (S - 1) + s - 1) * 32;
                for (uint32_t e = 0; e < 32; ++e) {
                    off[(h * 32 + e) * (S + 1) + s] = run[e] + lrow[e];
                }
            }
            for (; c < EX_IXP; ++c) {
                for (uint32_t e = 0; e < 32; ++e) {
                    run[e] += cnt[(h * EX_IXP + c) * 32 + e];
                }
            }
            for (uint32_t e = 0; e < 32; ++e) {
                off[(h * 32 + e) * (S + 1) + S] = run[e];
            }
        }
        uint32_t hop_s[S];
        {
            uint32_t k = 0;
            hop_s[k++] = r;
            for (uint32_t d = 1; k < S; ++d) {
                const uint32_t a = (r + S - d) % S, b = (r + d) % S;
                hop_s[k++] = a;
                if (k < S && b != a) {
                    hop_s[k++] = b;
                }
            }
        }
        cbidx.reserve_back(1);
        const uint32_t idx_l1 = cbidx.get_write_ptr();
        auto read_block = [&](uint32_t g, uint32_t j) {
            cbgu.reserve_back(GU_TILES);
#if !EX_DNW
            cbdn.reserve_back(DN_TILES);
#endif
            const uint32_t gu_page = (g * EX_J + j) * GU_TILES;
            for (uint32_t i = 0; i < GU_TILES; ++i) {
                noc.async_read(gu_acc, cbgu, TILE_BYTES, {.page_id = gu_page + i}, {.offset_bytes = i * TILE_BYTES});
            }
#if !EX_DNW
            const uint32_t dn_page = (g * HT + j * EX_NB) * EX_DT;
            for (uint32_t i = 0; i < DN_TILES; ++i) {
                noc.async_read(dn_acc, cbdn, TILE_BYTES, {.page_id = dn_page + i}, {.offset_bytes = i * TILE_BYTES});
            }
#endif
            noc.async_read_barrier();
            cbgu.push_back(GU_TILES);
#if !EX_DNW
            cbdn.push_back(DN_TILES);
#endif
        };
        for (uint32_t k = 0; k < S; ++k) {
            const uint32_t s = hop_s[k];
            for (uint32_t g = 0; g < EX_G; ++g) {
                hc[g] = off[g * (S + 1) + s + 1] - off[g * (S + 1) + s];
            }
            cbplan.reserve_back(1);
            volatile tt_l1_ptr uint32_t* hp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_write_ptr());
            uint32_t hunits = 0;
            if (me < EX_NCORES) {
                hunits = experts_plan::make_plan(hc, EX_G, EX_N, EX_MTMAX, EX_WCOST, EX_NCORES, me, hp + 1);
            }
#if EX_RDIAG & 4  // timing diagnostic: transfers only (no expert work; the end waits for every arrival)
            hunits = 0;
            if (k == S - 1) {
                do {
                    invalidate_l1_cache();
                } while (*ready < S - 1);
            }
#endif
            ASSERT(hunits <= EX_PLAN_CAP);
            for (uint32_t u = 0; u < hunits; ++u) {
                volatile tt_l1_ptr uint32_t* unit = hp + 1 + u * experts_plan::kUnitWords;
                unit[1] = unit[1] + off[unit[0] * (S + 1) + s];
            }
            hp[0] = hunits;
            EX_STORE_FENCE();
            cbplan.push_back(1);
            if (k > 0 && hunits > 0 && !(EX_RDIAG & 3)) {  // (EX_RDIAG: timing diagnostics, wrong results)
                do {
                    invalidate_l1_cache();
                } while (*ready < k);
            }
            const bool local = s == r;
            for (uint32_t u = 0; u < hunits; ++u) {
                volatile tt_l1_ptr uint32_t* unit = hp + 1 + u * experts_plan::kUnitWords;
                const uint32_t g = unit[0], row0 = unit[1], mt = unit[2], rows = unit[3];
                const uint32_t hbase = (g / 32) * EX_N;  // the expert's head h: its token rows h * N + t
                read_block(g, 0);
                const uint32_t first_byte = (g * EX_N + row0) * 4;
                const uint32_t start = first_byte & ~63u;
                uint32_t nbytes = (first_byte - start + rows * 4 + 63) & ~63u;
                if (start + nbytes > EX_IDX_BYTES) {
                    nbytes = EX_IDX_BYTES - start;
                }
                if (rows > 0) {
                    noc.async_read(idx_acc, CoreLocalMem<uint32_t>(idx_l1), nbytes, {.page_id = 0, .offset_bytes = start}, {});
                    noc.async_read_barrier();
                }
                invalidate_l1_cache();
                volatile tt_l1_ptr uint32_t* ids =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1 + (first_byte - start));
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
                        if (local) {  // x_local row (g / 32) * R + (t - r * R), t = id - hbase
                            const uint32_t lid = id - hbase + (g / 32) * EX_R - r * EX_R;
                            noc.async_read(x_acc, CoreLocalMem<uint32_t>(l1 + rr * ROW_BYTES), ROW_BYTES,
                                           {.page_id = lid}, {});
                        } else {
                            noc.async_read(xa_acc, CoreLocalMem<uint32_t>(l1 + rr * ROW_BYTES), ROW_BYTES,
                                           {.page_id = id / EX_PR, .offset_bytes = (id % EX_PR) * ROW_BYTES}, {});
                        }
                    }
                    noc.async_read_barrier();
                    cbx.push_back(EX_DT);
                }
                for (uint32_t j = 1; j < EX_J; ++j) {
                    read_block(g, j);
                }
            }
        }
        return;
    }
#endif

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
