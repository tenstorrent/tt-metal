// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Split MoE half, reader (NCRISC). Roles from the logical coordinate:
// - router helper (x < 8, y < 8; h = 8y + x, column c = h % 16, K quarter q = h / 16): its 20-tile router run
//   from the bank the host's plan put it in (nearest to the helper) -> cb_rw.
// - gate/up core (rectangle index g = 10y + x < 50, column j = g % 5): after the router record lands, for each round k
//   with slot g / 5 + 10k inside the rows' expert union, that expert's gate column j and up column 5 + j as 4 + 4 bank
//   runs of 20 BF4 K tiles -> cb_w.
// - shared expert core (j, 8), j < 5: shared gate column j and up column 5 + j; (5, 8): the scalar column 10 (BF8).
// - scan core (s, 9), s < 8: collects its 8 router partials, keeps the top-10 of experts 64s..64s+63 and sends them to
//   the leader (0, 9), which merges and hands compute the softmax inputs and the record's ids (router_phase.h).
// Compile-time args: 0 cb w, 1 banks, 2 gate/up bank rows per expert, 3 cb shared w, 4 cb rw, 5 cb part, 6 cb log,
//   7 cb cand, 8 cb top, 9 cb shift, 10 cb scaler, 11 cb rec, 12 sem partials, 13 sem lists, 14 sem route,
//   15 router tile bytes, 16 router run already in cb_rw (1: an L1-resident router, prefetched before the program),
//   17 rows, 18 gate/up runs pushed one by one as they land (in run order, so compute starts on the first), 19 two-RISC
//   h pull (face 1 of the down cores' h rows here, face 0 on the writer), 20 cb h, 21 cb hall, 22 go sem, local flags
//   with the writer: 23 h round open (from the writer), 24 h round's face 1 landed; 25 fast route (scan top-10 on plain
//   loads, the leader's merge stops a list at its first candidate left out).
// Common runtime args: 0 router weights, 1 gate/up weights, 2 shared gate/up/scalar, 3-4 leader NoC (x, y),
//   5-68 per router helper h: bank | run row << 8, 69 stamps buffer (0: off), 70 stamp CB, 71-74 the shared cores'
//   NoC rectangle (x0, y0, x1, y1), 75 shared cores, global semaphores: 76 started, 77 reader calls; 78-87 NoC x of
//   logical columns 0-9, 88-97 NoC y of rows 0-9.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "router_phase.h"
#include "stamps.h"
#include "roles.h"

constexpr uint32_t cb_w = get_compile_time_arg_val(0);
constexpr uint32_t banks = get_compile_time_arg_val(1);
constexpr uint32_t rows_per_expert = get_compile_time_arg_val(2);
constexpr uint32_t cb_ws = get_compile_time_arg_val(3);
constexpr uint32_t cb_rw = get_compile_time_arg_val(4);
constexpr uint32_t cb_part = get_compile_time_arg_val(5);
constexpr uint32_t cb_log = get_compile_time_arg_val(6);
constexpr uint32_t cb_cand = get_compile_time_arg_val(7);
constexpr uint32_t cb_top = get_compile_time_arg_val(8);
constexpr uint32_t cb_shift = get_compile_time_arg_val(9);
constexpr uint32_t cb_scaler = get_compile_time_arg_val(10);
constexpr uint32_t cb_rec = get_compile_time_arg_val(11);
constexpr uint32_t sem_partials = get_compile_time_arg_val(12);
constexpr uint32_t sem_lists = get_compile_time_arg_val(13);
constexpr uint32_t sem_route = get_compile_time_arg_val(14);
constexpr uint32_t router_tile = get_compile_time_arg_val(15);    // bytes of one router tile (BF16 2048, BF8 1088)
constexpr bool router_in_l1 = get_compile_time_arg_val(16) == 1;  // cb_rw already holds the helper's run
constexpr uint32_t rows = get_compile_time_arg_val(17);           // decode rows in this program (1..8)
constexpr bool gu_stream = get_compile_time_arg_val(18) == 1;
// 1: each gate/up run's space is reserved as it is read (compute frees cb_w run by run), so the next union round's
// reads start while compute is still on this round's runs
constexpr bool gu_run_pop = get_compile_time_arg_val(35) == 1;
constexpr bool two_risc = get_compile_time_arg_val(19) == 1;
constexpr uint32_t cb_h = get_compile_time_arg_val(20);
constexpr uint32_t cb_hall = get_compile_time_arg_val(21);
constexpr uint32_t sem_go = get_compile_time_arg_val(22);
constexpr uint32_t sem_hall_open = get_compile_time_arg_val(23);
constexpr uint32_t sem_hall_half = get_compile_time_arg_val(24);
constexpr bool fast_route = get_compile_time_arg_val(25) == 1;
constexpr bool ids_first = get_compile_time_arg_val(26) == 1;  // the leader pushes the record before softmax inputs
constexpr bool shared_go_writer = get_compile_time_arg_val(27) == 1;  // the leader's writer sends shared go
constexpr bool scan_split = get_compile_time_arg_val(28) == 1;        // a scan core's writer takes logit column 1
constexpr uint32_t cb_scan = get_compile_time_arg_val(29);
constexpr bool lean_topk = get_compile_time_arg_val(30) == 1;   // scan columns: top-10 held in registers
constexpr bool kway_merge = get_compile_time_arg_val(31) == 1;  // the leader merges the eight lists' heads
constexpr bool kway_regs = get_compile_time_arg_val(32) == 1;   // ... with the heads in registers
constexpr bool union_net = get_compile_time_arg_val(33) == 1;   // the union by a sorting network / a bitmap
// with scan_split and more than one row: each scan RISC takes half the rows over both columns and the leader's RISCs
// merge their own rows
constexpr bool row_split = get_compile_time_arg_val(34) == 1 && scan_split && kway_merge && rows > 1;
// ... and with four rows its compute RISCs take two of them (router_lists.h compute_scan_row)
constexpr bool risc_split = get_compile_time_arg_val(36) == 1 && row_split && rows == router_phase::SPLIT_RISCS;
constexpr uint32_t split_rows = risc_split ? 1 : (rows + 1) / 2;  // this RISC's rows 0 .. split_rows - 1
constexpr uint32_t sem_shared_go =
    3;  // the leader starts the shared expert's weight reads once the router W has landed
constexpr uint32_t bf8_tile = 1088;
constexpr uint32_t run_tiles = 20;
constexpr uint32_t bf4_tile = 576;
constexpr uint32_t bf16_tile = 2048;
constexpr uint32_t half_row = 32;
constexpr uint32_t face = 512;
constexpr uint32_t gu_cores = 50;
constexpr uint32_t shared_cores = 5;
constexpr uint32_t union_slots = 10;

inline void set_flag(uint32_t sem, uint32_t value) { router_phase::words(get_semaphore(sem))[0] = value; }

// down core: face 1 of the routed and shared h rows into cb_hall, for a one-round union only (with more rounds a
// gate/up core's reads of round k + 1 wait for compute, which waits for round k's h rows: the writer then reads both
// faces)
inline void hall_face1() {
    using namespace router_phase;
    const uint32_t rec = route_wait<cb_rec, sem_route>();
    const uint32_t union_count = rec_union_count(rec), rounds = (union_count + union_slots - 1) / union_slots;
    if (rounds != 1) {
        return;
    }
    const uint32_t h_base = get_write_ptr(cb_h), hall_base = get_write_ptr(cb_hall);
    for (uint32_t k = 0; k < rounds; ++k) {
        const uint32_t n = union_count - union_slots * k < union_slots ? union_count - union_slots * k : union_slots;
        const uint32_t tiles = 5 * n + (k + 1 == rounds ? shared_cores : 0);
        noc_semaphore_wait_min(words(get_semaphore(sem_go)), k + 1);
        noc_semaphore_wait_min(words(get_semaphore(sem_hall_open)), k + 1);
        for (uint32_t t = 0; t < tiles; ++t) {
            const bool routed = t < 5 * n;
            const uint32_t src_x = routed ? t % 10 : t - 5 * n, src_y = routed ? t / 10 : 8;
            const uint32_t src = h_base + (routed ? k * bf16_tile : 0) + face;
            noc_async_read(
                get_noc_addr(get_common_arg_val<uint32_t>(78 + src_x), get_common_arg_val<uint32_t>(88 + src_y), src),
                hall_base + t * bf16_tile + face,
                rows * half_row);
        }
        noc_async_read_barrier();
        set_flag(sem_hall_half, k + 1);
    }
}

void kernel_main() {
    using namespace router_phase;
    const auto core = roles::here();
    const uint32_t x = core.x, y = core.y;
    const uint32_t g = y * 10 + x;
    // stamps (reader words): 0 start, 1 partials landed / W landed, 2 top-10, 3 list sent / merged, 4 inputs pushed,
    // 5 logits summed, 6 record seen (scan core: column 0 top-10), 7 gate/up weights landed (scan core: column 1's
    // lists in)
    const Stamps st(get_common_arg_val<uint32_t>(69), get_common_arg_val<uint32_t>(70), 0);
    st.set(0);
    if (y == 9 && x < SCAN_CORES) {
        const bool leader = x == 0;
        if constexpr (risc_split) {
            words(get_write_ptr(cb_scan))[SCAN_FLAGS + UNPACK_ROW] = 0;
            words(get_write_ptr(cb_scan))[SCAN_FLAGS + PACK_ROW] = 0;
            invalidate_l1_cache();
        }
        if (leader) {
            lead_prepare<cb_cand>();
            dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
                cb_scaler,
                ckernel::PoolType::SUM,
                ckernel::ReduceDim::REDUCE_ROW>();
        }
        {
            DeviceZoneScopedN("moe.scan.wait");
            scan_collect<cb_part, sem_partials>(rows);
        }
        st.set(1);
        if (leader && !shared_go_writer) {
            // the router W runs have landed (this core's partials are in): free the DRAM for the shared expert now,
            // which the router tail would otherwise leave idle
            const uint32_t go = get_semaphore(sem_shared_go);
            words(go)[0] = 1;
            settle(go);
            const uint32_t x0 = get_common_arg_val<uint32_t>(71), y0 = get_common_arg_val<uint32_t>(72);
            const uint32_t x1 = get_common_arg_val<uint32_t>(73), y1 = get_common_arg_val<uint32_t>(74);
            const uint64_t mc = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, go)
                                               : get_noc_multicast_addr(x1, y1, x0, y0, go);
            noc_async_write_barrier();
            noc_semaphore_set_multicast(go, mc, get_common_arg_val<uint32_t>(75));
            noc_async_write_barrier();
        }
        uint32_t bits[rows * TOP_K];
        uint16_t experts[rows * TOP_K];
        cb_wait_front(cb_log, COLS_PER_SCAN * rows);
        st.set(5);
        if constexpr (row_split) {
            // rows 0 .. split_rows - 1 here, the others on the writer (leader: merged; their lists land in cb_scan)
            set_flag(SEM_SCAN_OPEN, 1);
            invalidate_l1_cache();
            scan_rows<fast_route, lean_topk>(
                get_read_ptr(cb_log), x * COLS_PER_SCAN * 32, bits, experts, 0, split_rows);
            st.set(6);
            if (leader) {
                lead_wait_lists(get_write_ptr(cb_cand));
                lead_merge_rows<kway_regs>(get_write_ptr(cb_cand), bits, experts, 0, split_rows);
            }
            noc_semaphore_wait_min(words(get_semaphore(SEM_SCAN_DONE)), 1);
            if constexpr (risc_split) {
                noc_semaphore_wait_min(words(get_write_ptr(cb_scan)) + SCAN_FLAGS + UNPACK_ROW, 1);
                noc_semaphore_wait_min(words(get_write_ptr(cb_scan)) + SCAN_FLAGS + PACK_ROW, 1);
            }
            st.set(7);
            invalidate_l1_cache();
            load_lists(get_write_ptr(cb_scan), bits, experts, split_rows, rows);
            if (leader) {
                lead_clear_lists<cb_cand>();
            }
            cb_pop_front(cb_log, COLS_PER_SCAN * rows);
        } else if constexpr (scan_split) {
            // column 0 here, column 1 on the writer (its lists land in cb_scan), then the two merged
            set_flag(SEM_SCAN_OPEN, 1);
            invalidate_l1_cache();
            scan_top_column<fast_route, lean_topk>(
                get_read_ptr(cb_log), 0, x * COLS_PER_SCAN * 32, bits, experts, rows);
            st.set(6);
            noc_semaphore_wait_min(words(get_semaphore(SEM_SCAN_DONE)), 1);
            st.set(7);
            invalidate_l1_cache();
            merge_column_lists(get_write_ptr(cb_scan), bits, experts, rows);
            cb_pop_front(cb_log, COLS_PER_SCAN * rows);
        } else {
            scan_top<cb_log, fast_route>(x * COLS_PER_SCAN * 32, bits, experts, rows);
        }
        st.set(2);
        if (leader) {
            DeviceZoneScopedN("moe.lists.wait");
            if constexpr (row_split) {
                // merged above
            } else if constexpr (kway_merge) {
                lead_merge_kway<cb_cand, kway_regs>(bits, experts, rows);
            } else {
                lead_merge<cb_cand, sem_lists, fast_route>(bits, experts, rows);
            }
            st.set(3);
            lead_softmax_inputs<cb_top, cb_shift, cb_rec, ids_first, union_net>(bits, experts, rows);
            st.set(4);
        } else {
            // the leader runs this program: the started count (global, monotonic) has a raise per call so far; this
            // RISC counts its own calls
            volatile tt_l1_ptr uint32_t* calls = words(get_common_arg_val<uint32_t>(77));
            const uint32_t call = *calls + 1;
            *calls = call;
            noc_semaphore_wait_min(words(get_common_arg_val<uint32_t>(76)), call);
            scan_send<cb_cand, sem_lists>(
                x, get_common_arg_val<uint32_t>(3), get_common_arg_val<uint32_t>(4), bits, experts, rows);
            st.set(3);
        }
        st.flush();
        return;
    }
    if (y == 8 && x <= 5) {
        // shared expert: column pair (x, 5 + x), or the scalar column 10 on core (5, 8)
        DeviceZoneScopedN("moe.shared.w");
        const uint32_t runs = x < 5 ? 8 : 4;
        const uint32_t ws_addr = get_common_arg_val<uint32_t>(2);
        noc_semaphore_wait_min(words(get_semaphore(sem_shared_go)), 1);  // after the router W (leader's signal)
        cb_reserve_back(cb_ws, runs * run_tiles);
        const uint32_t l1 = get_write_ptr(cb_ws);
        for (uint32_t r = 0; r < runs; ++r) {
            const uint32_t c = x < 5 ? x + 5 * (r / 4) : 10, p = r % 4;
            const uint32_t q = 4 * c + p, bank = q % banks, row = q / banks;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, ws_addr + row * run_tiles * bf8_tile),
                l1 + r * run_tiles * bf8_tile,
                run_tiles * bf8_tile);
        }
        noc_async_read_barrier();
        cb_push_back(cb_ws, runs * run_tiles);
        return;
    }
    if (x >= 10 || y >= 8) {
        return;
    }
    if (x < 8) {
        // router helper: one 20-tile router run (BF8: 21.8 KB)
        DeviceZoneScopedN("moe.router.w");
        cb_reserve_back(cb_rw, K_TILES);
        if constexpr (!router_in_l1) {
            const uint32_t plan = get_common_arg_val<uint32_t>(5 + 8 * y + x);  // bank | run row << 8
            noc_async_read(
                get_noc_addr_from_bank_id<true>(
                    plan & 0xFF, get_common_arg_val<uint32_t>(0) + (plan >> 8) * K_TILES * router_tile),
                get_write_ptr(cb_rw),
                K_TILES * router_tile);
        }
        noc_async_read_barrier();
        st.set(1);
        cb_push_back(cb_rw, K_TILES);
    }
    if (g >= 50) {
        if constexpr (two_risc) {
            hall_face1();
        }
        st.flush();
        return;
    }
    // gate/up core g (column j = g % 5): slot g / 5 + 10k of the rows' expert union in round k
    const uint32_t j = g % 5;
    uint32_t rec;
    {
        DeviceZoneScopedN("moe.route.wait");
        rec = route_wait<cb_rec, sem_route>();
    }
    st.set(6);
    DeviceZoneScopedN("moe.gu.w");
    const uint32_t union_count = rec_union_count(rec);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);
    for (uint32_t slot = g / 5; slot < union_count; slot += 10) {
        const uint32_t expert = rec_union(rec, slot);
        if constexpr (!gu_run_pop) {
            cb_reserve_back(cb_w, 8 * run_tiles);
        }
        const uint32_t l1 = get_write_ptr(cb_w);
        for (uint32_t r = 0; r < 8; ++r) {
            if constexpr (gu_run_pop) {
                cb_reserve_back(cb_w, (r + 1) * run_tiles);
            }
            const uint32_t c = j + 5 * (r / 4), p = r % 4;
            const uint32_t q = 4 * c + p, bank = q % banks, row = q / banks;
            const uint32_t offset = (expert * rows_per_expert + row) * run_tiles * bf4_tile;
            if constexpr (gu_stream) {
                noc_async_read_set_trid(1 + r);
            }
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, w_addr + offset),
                l1 + r * run_tiles * bf4_tile,
                run_tiles * bf4_tile);
        }
        if constexpr (gu_stream) {
            noc_async_read_set_trid(0);
            if (st.base && slot == g / 5) {
                // stamps: each run's landing, cycles after the record seen (16 bits each, runs 2w and 2w + 1 in word
                // 2 + w); runs still reach compute in order
                volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st.l1);
                const uint32_t seen = w[6];
                for (uint32_t k = 2; k < 6; ++k) {
                    w[k] = 0;
                }
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                uint32_t landed = 0, pushed = 0;
                while (pushed < 8) {
                    for (uint32_t r = 0; r < 8; ++r) {
                        if (!((landed >> r) & 1) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + r)) {
                            landed |= 1u << r;
                            const uint32_t delta = get_timestamp_32b() - seen;
                            w[2 + r / 2] |= (delta < 0xFFFF ? delta : 0xFFFF) << (16 * (r & 1));
                        }
                    }
                    while (pushed < 8 && ((landed >> pushed) & 1)) {
                        cb_push_back(cb_w, run_tiles);
                        ++pushed;
                    }
                }
                invalidate_l1_cache();
            } else {
                for (uint32_t r = 0; r < 8; ++r) {
                    noc_async_read_barrier_with_trid(1 + r);
                    cb_push_back(cb_w, run_tiles);
                }
            }
        } else {
            noc_async_read_barrier();
            cb_push_back(cb_w, 8 * run_tiles);
        }
    }
    noc_async_read_barrier();
    st.set(7);
    if constexpr (two_risc) {
        hall_face1();
    }
    st.flush();
}
