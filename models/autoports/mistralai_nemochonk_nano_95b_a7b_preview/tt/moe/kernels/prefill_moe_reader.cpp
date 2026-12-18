// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts v2, reader (NCRISC). This core owns expert group g = experts [e_lo, e_hi) on this chip's
// hidden slice, and reads the router's buckets (prefill_router_writer.cpp) instead of a host plan.
// Per owned expert: the expert's list (t*16+s, weight bits) is gathered over the router ranges into private scratch;
// then per chunk of <= MT_MAX row tiles:
//   list page -> cb_list: word 0 = rows of the chunk, entries from word 16 (the writer's scatter addresses);
//   ctl page {mt}; per row tile m: x rows (row-major [32 x 768] bf16, gathered by token) -> cb_xrm, routing-weight
//   tile (fp32 32x32, every element of row r = weight of row r) -> cb_wt (MT_MAX pages pushed per chunk);
//   W1 units h = perm(0..31) (24 tiles each, bank-interleaved order) -> cb_w1 (3 slots, 2 reads in flight); W2 n-blocks nb = 0..5: per h the 4 contiguous tiles
//   24+4nb.. of unit h -> cb_w2 (128 tiles per block, [h][n] order; 2 slots so reads overlap the compute).
// Ends with a list page {0} (writer) and ctl {0} (compute).
// CT: cb_list, cb_ctl, cb_xrm, cb_wt, cb_w1, cb_w2, tile_bytes, MT_MAX, LIST_CAP, G, cb_cnt,
//     CAPR, TensorAccessorArgs(counts, lists, x)
// RT: counts, lists, x, w addr, expert_stride, n_rc, g, (unused), (unused), dbg_addr (0: off; else 16 words of
//     wall-clock phase totals to page g of a [G, 16] uint32 row-major DRAM tensor)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t cb_list = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ctl = get_compile_time_arg_val(1);
    constexpr uint32_t cb_xrm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wt = get_compile_time_arg_val(3);
    constexpr uint32_t cb_w1 = get_compile_time_arg_val(4);
    constexpr uint32_t cb_w2 = get_compile_time_arg_val(5);
    constexpr uint32_t tb = get_compile_time_arg_val(6);
    constexpr uint32_t MT_MAX = get_compile_time_arg_val(7);
    constexpr uint32_t LIST_CAP = get_compile_time_arg_val(8);
    constexpr uint32_t G = get_compile_time_arg_val(9);
    constexpr uint32_t cb_cnt = get_compile_time_arg_val(10);
    constexpr uint32_t CAPR = get_compile_time_arg_val(11);  // max entries of one router bucket page
#ifndef PF_W2W
#define PF_W2W 2  // latent tiles per W2 n-block (prefill_moe_compute.cpp)
#endif
#ifndef PF_ABL_NOREAD
#define PF_ABL_NOREAD 0  // timing ablation only (wrong results): no expert weight reads
#endif
#ifndef PF_ABL_NOX
#define PF_ABL_NOX 0  // timing ablation only (wrong results): no x row gather
#endif
#ifndef PF_W1_EARLY
#define PF_W1_EARLY 1  // W1 units 0 and 1 issued before the chunk's x gather
#endif
#ifndef PF_PLAN
#define PF_PLAN 1
#endif
    constexpr uint32_t cb_plan = get_compile_time_arg_val(12);  // plan landing: [G][16] totals | [G][TE] table | items
    constexpr uint32_t TE = get_compile_time_arg_val(13);       // table words per core (1 + 2 * MAXI)
    constexpr uint32_t MAXI = (TE - 1) / 2;
    constexpr auto ca = TensorAccessorArgs<14>();
    constexpr auto la = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    constexpr uint32_t unit_bytes = 48 * tb;
    constexpr uint32_t XROW = 768 * 2;
    constexpr uint32_t E = 512;
    constexpr uint32_t LB = 8;          // bucket reads per barrier (prefill.py: cb_cnt landing of LB x CAPR entries)
    constexpr uint32_t W1_SLOTS = 3;    // cb_w1 = 3 units; 2 unit reads in flight (trids 1, 2)
    constexpr uint32_t PKT = 12 * tb;   // NoC packet: half a 24-tile unit
    const auto bcnt = TensorAccessor(ca, get_arg_val<uint32_t>(0));
    const auto blist = TensorAccessor(la, get_arg_val<uint32_t>(1));
    const auto xs = TensorAccessor(xa, get_arg_val<uint32_t>(2));
    const uint32_t w_addr = get_arg_val<uint32_t>(3);
    const uint32_t expert_stride = get_arg_val<uint32_t>(4);
    const uint32_t n_rc = get_arg_val<uint32_t>(5);
    const uint32_t g = get_arg_val<uint32_t>(6);
    const uint32_t dbg_addr = get_arg_val<uint32_t>(9);
    // phase totals (ticks): 0 counts, 1 list, 2 x+wt, 3 w1 wait for room, 4 w1 read, 5 w2 wait for room, 6 w2 read,
    // 7 total, 8 chunks, 9 rows, 10 experts touched
    uint32_t tk[16];
    for (uint32_t i = 0; i < 16; ++i) {
        tk[i] = 0;
    }
    const uint32_t t_start = wall();
    uint32_t t0 = t_start;

#if PF_PLAN
    // ---- load-balanced work items (one plan for all cores, built on core 0):
    // 1. core g sums the counts of its expert group over the router ranges -> core 0's plan_in[g] (16 words) + sem_in
    // 2. core 0: items = experts split into <= MT_MAX row-tile chunks (even parts), cost = max(A, rt) + 1 row tiles;
    //    LPT (largest first onto the least loaded core, binary heap); table[g] = {n, (e | r0 << 16, rows) x n};
    //    + sem_plan on every core
    // 3. every core reads its table entry
    cb_reserve_back(cb_cnt, 1);
    const uint32_t cnt_l1 = get_write_ptr(cb_cnt);
    auto* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1);
    const uint32_t plan_l1 = get_write_ptr(cb_plan);
    auto* plan_in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_l1);              // [G][16] totals
    auto* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_l1 + G * 64);       // [G][TE words]
    auto* items = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_l1 + G * 64 + G * TE * 4);  // scratch
    const uint32_t c0x = get_arg_val<uint32_t>(11), c0y = get_arg_val<uint32_t>(12);
    const uint32_t sem_in = get_semaphore(get_arg_val<uint32_t>(13));
    const uint32_t sem_plan = get_semaphore(get_arg_val<uint32_t>(14));
    const uint32_t A = get_arg_val<uint32_t>(10);
    {
        for (uint32_t rc = 0; rc < n_rc; ++rc) {
            noc_async_read(bcnt.get_noc_addr(rc, g * 64), cnt_l1 + rc * 64, 64);
        }
        noc_async_read_barrier();
        uint32_t tot[16];
        for (uint32_t k = 0; k < 16; ++k) {
            uint32_t v = 0;
            for (uint32_t rc = 0; rc < n_rc; ++rc) {
                v += cnt[rc * 16 + k];
            }
            tot[k] = v;
        }
        auto* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1 + n_rc * 64);
        for (uint32_t k = 0; k < 16; ++k) {
            o[k] = tot[k];
        }
        noc_async_write(cnt_l1 + n_rc * 64, get_noc_addr(c0x, c0y, plan_l1 + g * 64), 64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0x, c0y, sem_in), 1);
        noc_async_atomic_barrier();
    }
    if (g == 0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_in), G);
        invalidate_l1_cache();
        // items, bucketed by cost (descending pass below)
        constexpr uint32_t CMAX = 64;
        uint32_t nb_cost[CMAX];
        for (uint32_t c = 0; c < CMAX; ++c) {
            nb_cost[c] = 0;
        }
        uint32_t ni = 0;
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t ge = ((e + 1) * G + E - 1) / E - 1;
            const uint32_t n = plan_in[ge * 16 + (e - ge * E / G)];
            if (n == 0) {
                continue;
            }
            const uint32_t rt = (n + 31) / 32;
            const uint32_t parts = (rt + MT_MAX - 1) / MT_MAX;
            const uint32_t base = rt / parts, rem = rt % parts;
            uint32_t a0 = 0;
            for (uint32_t p = 0; p < parts; ++p) {
                const uint32_t len = base + (p < rem ? 1 : 0);
                const uint32_t r0 = a0 * 32;
                const uint32_t r1 = (a0 + len) * 32 < n ? (a0 + len) * 32 : n;
                uint32_t cost = (len > A ? len : A) + 1;
                cost = cost < CMAX ? cost : CMAX - 1;
                items[2 * ni] = e | (r0 << 16);
                items[2 * ni + 1] = (r1 - r0) | (cost << 24);
                ++ni;
                ++nb_cost[cost];
                a0 += len;
            }
        }
        // binary min-heap of (load << 8 | core) over the G cores
        uint32_t heap[G];
        for (uint32_t c = 0; c < G; ++c) {
            heap[c] = c;  // load 0
            table[c * TE] = 0;
        }
        for (uint32_t c = CMAX; c-- > 0;) {
            if (nb_cost[c] == 0) {
                continue;
            }
            for (uint32_t i = 0; i < ni; ++i) {
                if ((items[2 * i + 1] >> 24) != c) {
                    continue;
                }
                const uint32_t core = heap[0] & 0xFF;
                volatile tt_l1_ptr uint32_t* ent = table + core * TE;
                const uint32_t k = ent[0];
                ent[1 + 2 * k] = items[2 * i];
                ent[2 + 2 * k] = items[2 * i + 1] & 0xFFFFFF;
                ent[0] = k + 1;
                uint32_t load = (heap[0] >> 8) + c;
                if (k + 1 == MAXI) {
                    load = 0xFFFFFF;  // full
                }
                heap[0] = (load << 8) | core;
                // sift down
                uint32_t j = 0;
                while (true) {
                    const uint32_t l = 2 * j + 1, r = l + 1;
                    uint32_t m = j;
                    if (l < G && heap[l] < heap[m]) {
                        m = l;
                    }
                    if (r < G && heap[r] < heap[m]) {
                        m = r;
                    }
                    if (m == j) {
                        break;
                    }
                    const uint32_t t = heap[j];
                    heap[j] = heap[m];
                    heap[m] = t;
                    j = m;
                }
            }
        }
        // release every core (core coords from the args)
        for (uint32_t c = 1; c < G; ++c) {
            const uint32_t xy = get_arg_val<uint32_t>(15 + c);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, sem_plan), 1);
        }
        noc_async_atomic_barrier();
    } else {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_plan), 1);
        noc_async_read(get_noc_addr(c0x, c0y, plan_l1 + G * 64 + g * TE * 4), plan_l1 + G * 64 + g * TE * 4, TE * 4);
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint32_t* myplan = table + g * TE;
    const uint32_t ne = myplan[0];
#else
    // touched experts: OR of the router ranges' bitmaps (16 words after the G*16 count words of each counts page);
    // core g takes touched experts [g*nt/G, (g+1)*nt/G) in id order (balanced by expert count)
    cb_reserve_back(cb_cnt, 1);
    const uint32_t cnt_l1 = get_write_ptr(cb_cnt);
    for (uint32_t rc = 0; rc < n_rc; ++rc) {
        noc_async_read(bcnt.get_noc_addr(rc, G * 64), cnt_l1 + rc * 64, 64);
    }
    noc_async_read_barrier();
    auto* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1);
    uint32_t bm[16];
    for (uint32_t w = 0; w < 16; ++w) {
        bm[w] = 0;
    }
    for (uint32_t rc = 0; rc < n_rc; ++rc) {
        for (uint32_t w = 0; w < 16; ++w) {
            bm[w] |= cnt[rc * 16 + w];
        }
    }
    uint32_t nt = 0;
    for (uint32_t w = 0; w < 16; ++w) {
        nt += __builtin_popcount(bm[w]);
    }
    const uint32_t my0 = g * nt / G, my1 = (g + 1) * nt / G;
    uint32_t mine[16];
    uint32_t ne = 0;
    {
        uint32_t idx = 0;
        for (uint32_t e = 0; e < E && idx < my1; ++e) {
            if (bm[e >> 5] & (1u << (e & 31))) {
                if (idx >= my0 && ne < 16) {
                    mine[ne++] = e;
                }
                ++idx;
            }
        }
    }
#endif
    tk[0] = wall() - t0;

    // W1 ring: local write pointer (units are issued before they are pushed)
    cb_reserve_back(cb_w1, 24);
    const uint32_t w1_base = get_write_ptr(cb_w1);
    const uint32_t w1_end = w1_base + W1_SLOTS * 24 * tb;
    uint32_t w1_wr = w1_base;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    // private scratch after the counts: aligned bucket landing area (LB x CAPR entries), then the item's list window
    auto* scr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1 + n_rc * 64);
    auto* full = scr + 2 * CAPR * LB;
    // list gather of entries [g_lo, g_hi) of expert e (bucket order = token order) into full[0, g_hi - g_lo), as a
    // state machine (st 1: counts issued, 2: a bucket batch issued, 3: done), so the next item's gather can ride on
    // the barriers of the current item's W2 reads; each step assumes the reads it issued before have completed (a
    // barrier in between). Buckets wholly outside the window are not read.
    uint32_t g_st = 0, g_k = 0, g_rc = 0, g_off = 0, g_nb = 0, g_e = 0, g_lo = 0, g_hi = 0, g_n = 0;
    uint32_t g_cs[LB], g_co[LB];
    auto g_issue_batch = [&]() {
        g_nb = 0;
        for (; g_rc < n_rc && g_nb < LB && g_off < g_hi; ++g_rc) {
            const uint32_t c = cnt[g_rc * 16 + g_k];
            if (c && g_off + c > g_lo) {
                noc_async_read(blist.get_noc_addr(g_rc * E + g_e), cnt_l1 + n_rc * 64 + g_nb * CAPR * 8, c * 8);
                g_cs[g_nb] = c;
                g_co[g_nb++] = g_off;
            }
            g_off += c;
        }
        g_st = 2;
    };
    auto g_start = [&](uint32_t e, uint32_t lo, uint32_t hi) {
        g_e = e;
        g_lo = lo;
        g_hi = hi;
        const uint32_t ge = ((e + 1) * G + E - 1) / E - 1;
        g_k = e - ge * E / G;
        for (uint32_t rc = 0; rc < n_rc; ++rc) {
            noc_async_read(bcnt.get_noc_addr(rc, ge * 64), cnt_l1 + rc * 64, 64);
        }
        g_st = 1;
    };
    auto g_step = [&]() {
        if (g_st == 1) {
            uint32_t tot = 0;
            for (uint32_t rc = 0; rc < n_rc; ++rc) {
                tot += cnt[rc * 16 + g_k];
            }
            g_hi = g_hi < tot ? g_hi : tot;
            g_n = g_hi > g_lo ? g_hi - g_lo : 0;  // entries in the window (host sizes the window <= LIST_CAP)
            g_rc = 0;
            g_off = 0;
            if (g_n == 0) {
                g_st = 3;
            } else {
                g_issue_batch();
            }
        } else if (g_st == 2) {
            for (uint32_t b = 0; b < g_nb; ++b) {
                auto* src = scr + b * 2 * CAPR;
                const uint32_t o = g_co[b];
                const uint32_t i0 = g_lo > o ? g_lo - o : 0;
                const uint32_t i1 = g_hi - o < g_cs[b] ? g_hi - o : g_cs[b];
                for (uint32_t i = i0; i < i1; ++i) {
                    full[2 * (o + i - g_lo)] = src[2 * i];
                    full[2 * (o + i - g_lo) + 1] = src[2 * i + 1];
                }
            }
            if (g_rc < n_rc && g_off < g_hi) {
                g_issue_batch();
            } else {
                g_st = 3;
            }
        }
    };
    bool have_next = false;  // the next item's gather was started during the previous item's W2 reads
    for (uint32_t q = 0; q < ne; ++q) {
#if PF_PLAN
        const uint32_t e = myplan[1 + 2 * q] & 0xFFFF;
        const uint32_t i_r0 = myplan[1 + 2 * q] >> 16;
        const uint32_t i_rows = myplan[2 + 2 * q];
        const bool more = q + 1 < ne;
        const uint32_t next_e = more ? (myplan[3 + 2 * q] & 0xFFFF) : 0;
        const uint32_t next_r0 = more ? (myplan[3 + 2 * q] >> 16) : 0;
        const uint32_t next_rows = more ? myplan[4 + 2 * q] : 0;
#else
        const uint32_t e = mine[q];
        const uint32_t i_r0 = 0, i_rows = LIST_CAP;
        const bool more = false;
        const uint32_t next_e = 0, next_r0 = 0, next_rows = 0;
#endif
        t0 = wall();
        if (!have_next) {
            g_start(e, i_r0, i_r0 + i_rows);
        }
        have_next = false;
        while (g_st != 3) {
            noc_async_read_barrier();
            g_step();
        }
        if (g_n == 0) {
            continue;
        }
        tk[10] += 1;
        tk[1] += wall() - t0;
        const uint32_t c_lo = g_lo, c_hi = g_lo + g_n;  // full[] holds entries [g_lo, g_lo + g_n)
        tk[9] += c_hi - c_lo;
        const uint32_t ebase = w_addr + e * expert_stride;
        for (uint32_t r0 = c_lo; r0 < c_hi; r0 += MT_MAX * 32) {
            t0 = wall();
            const uint32_t rows = (c_hi - r0) < MT_MAX * 32 ? (c_hi - r0) : MT_MAX * 32;
            const uint32_t mt = (rows + 31) / 32;
            tk[8] += 1;
            auto* ent = full + 2 * (r0 - c_lo);
            cb_reserve_back(cb_list, 1);
            auto* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_list));
            list[0] = rows;
            for (uint32_t i = 0; i < 2 * rows; ++i) {
                list[16 + i] = ent[i];
            }
            cb_push_back(cb_list, 1);
            cb_reserve_back(cb_ctl, 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl)) = mt;
            cb_push_back(cb_ctl, 1);
            // W1 units in bank-interleaved order h = perm(i) (consecutive units on different banks), two in flight:
            // issue unit i, then wait for unit i-1 and push it (compute uses the same order). Units 0 and 1 are
            // issued before the x gather so that they arrive while the rows are gathered.
            auto w1_issue = [&](uint32_t i) {
                const uint32_t h = ((i & 7) << 2) | (i >> 3);
                const uint32_t trid = (i & 1) + 1;
                const uint64_t src = get_noc_addr_from_bank_id<true>(h >> 2, ebase + (h & 3) * unit_bytes);
                noc_async_read_one_packet_set_state<true>(src, PKT);
                noc_async_read_set_trid(trid);
#if !PF_ABL_NOREAD
                noc_async_read_one_packet_with_state_with_trid((uint32_t)src, 0, w1_wr, trid);
                noc_async_read_one_packet_with_state_with_trid((uint32_t)src, PKT, w1_wr + PKT, trid);
#endif
                noc_async_read_set_trid(0);
                w1_wr += 24 * tb;
                if (w1_wr >= w1_end) {
                    w1_wr = w1_base;
                }
            };
#if PF_W1_EARLY
            cb_reserve_back(cb_w1, 48);  // units 0 and 1 (the ring holds 3)
            w1_issue(0);
            w1_issue(1);
#endif
            cb_reserve_back(cb_wt, MT_MAX);
            auto* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wt));
            for (uint32_t m = 0; m < mt; ++m) {
                cb_reserve_back(cb_xrm, 1);
                const uint32_t xp = get_write_ptr(cb_xrm);
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t j = m * 32 + r;
                    if (j < rows && !PF_ABL_NOX) {
                        noc_async_read(xs.get_noc_addr(ent[2 * j] >> 4), xp + r * XROW, XROW);
                    }
                }
                volatile tt_l1_ptr uint32_t* w = wt + m * 1024;
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t j = m * 32 + r;
                    const uint32_t wb = j < rows ? ent[2 * j + 1] : 0;
                    const uint32_t off = (r >> 4) * 512 + (r & 15) * 16;
                    for (uint32_t c = 0; c < 16; ++c) {
                        w[off + c] = wb;
                        w[off + 256 + c] = wb;
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_xrm, 1);
            }
            cb_push_back(cb_wt, MT_MAX);
            uint32_t t1 = wall();
            tk[2] += t1 - t0;
#if PF_W1_EARLY
            for (uint32_t i = 2; i < 32; ++i) {
                noc_async_read_barrier_with_trid(((i - 2) & 1) + 1);  // unit i-2
                cb_push_back(cb_w1, 24);
                cb_reserve_back(cb_w1, 48);  // room for unit i-1 (in flight, not pushed) and unit i
                const uint32_t t2 = wall();
                tk[3] += t2 - t1;
                w1_issue(i);
                t1 = wall();
                tk[4] += t1 - t2;
            }
            noc_async_read_barrier_with_trid(1);  // unit 30
            cb_push_back(cb_w1, 24);
#else
            for (uint32_t i = 0; i < 32; ++i) {
                cb_reserve_back(cb_w1, i ? 48 : 24);  // room for unit i-1 (in flight, not pushed) and unit i
                const uint32_t t2 = wall();
                tk[3] += t2 - t1;
                w1_issue(i);
                if (i > 0) {
                    noc_async_read_barrier_with_trid(((i - 1) & 1) + 1);
                    cb_push_back(cb_w1, 24);
                }
                t1 = wall();
                tk[4] += t1 - t2;
            }
#endif
            noc_async_read_barrier_with_trid(2);  // unit 31
            cb_push_back(cb_w1, 24);
            t1 = wall();
            for (uint32_t nb = 0; nb < 24 / PF_W2W; ++nb) {
                cb_reserve_back(cb_w2, 32 * PF_W2W);
                const uint32_t t2 = wall();
                tk[5] += t2 - t1;
                uint32_t d = get_write_ptr(cb_w2);
                for (uint32_t h = 0; h < 32; ++h, d += PF_W2W * tb) {
#if !PF_ABL_NOREAD
                    noc_async_read(get_noc_addr_from_bank_id<true>(
                                       h >> 2, ebase + (h & 3) * unit_bytes + (24 + PF_W2W * nb) * tb), d, PF_W2W * tb);
#endif
                }
                if (r0 + MT_MAX * 32 >= c_hi && more) {
                    // the current item's list is consumed (list page, x rows, weights tiles): prefetch the next one
                    if (nb == 0) {
                        g_start(next_e, next_r0, next_r0 + next_rows);
                        have_next = true;
                    } else {
                        g_step();
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_w2, 32 * PF_W2W);
                t1 = wall();
                tk[6] += t1 - t2;
            }
        }
    }
    cb_reserve_back(cb_list, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_list))[0] = 0;
    cb_push_back(cb_list, 1);
    cb_reserve_back(cb_ctl, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl)) = 0;
    cb_push_back(cb_ctl, 1);
    tk[7] = wall() - t_start;
    if (dbg_addr) {
        // cb_cnt is private scratch: its first 64 B (counts) are no longer needed
        auto* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1);
        for (uint32_t i = 0; i < 16; ++i) {
            o[i] = tk[i];
        }
        noc_async_write(cnt_l1, get_noc_addr_from_bank_id<true>(g % 8, dbg_addr + (g / 8) * 128), 64);
        noc_async_write_barrier();
    }
}
