// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Split MoE half, writer (BRISC). Roles from the logical coordinate (expert rectangle x 0-9, y 0-7; aggregator (10, 0);
// shared expert row 8 x 0-5; router scan row 9 x 0-7, leader (0, 9)), common runtime args only:
// - x row: router helpers (x < 8, y < 8), gate/up cores and shared cores read row 0 of the 80 hidden tiles straight
//   from the hidden tensor's pages (2 x 32 B per tile).
// - router helper: sends row 0 of its fp32 partial to scan core c / 2 (router_phase.h mm_send).
// - leader: publishes the router record (ids, fp32 weights) to the rectangle and raises `route` there.
// - gate/up core (g = 10y + x < 50, slot g / 5): after `route`, fills its score tile's row 0 with the slot's weight
//   (bf16, round to nearest even); once compute packed h, one increment of the aggregator's `ready`.
// - down core (every rectangle core, output column m = 10y + x): the shared down run of its column (BF8, prefetched
//   before routing), then after `route` W_down[ids[s]] column m for every slot s (5-tile runs from bank m % banks, row
//   m / banks); after the aggregator's `go`, pulls row 0 of the 50 routed and 5 shared h tiles into cb_hall and writes
//   its output tile (column m of this chip's partial).
// - shared expert cores: (j, 8), j < 5, wait for the sigmoid from (5, 8), fill their sigmoid tile's row 0 with it and,
//   once h is packed, raise `ready`; (5, 8) sends its sigmoid (row 0, element 0) to the five.
// - aggregator: after 55 `ready`, sets `go` on the rectangle by one semaphore multicast.
// cb_h, cb_hall, cb_rec and the router CBs have the same L1 address on every core (every core carries every CB).
// Compile-time args: 0 cb x, 1 cb score, 2 cb h, 3 cb hall, 4 cb wd, 5 cb out, 6 cb scratch, 7 ready sem, 8 go sem,
//   9 banks, 10 down bank rows per expert, 11 cb shared wd, 12 sig sem, 13 cb rp, 14 cb part, 15 cb wts, 16 cb rec,
//   17 sem partials, 18 sem route, 19 rows, 20 shared-ready sem, 21 cb ctl, 22 weights sem, 23 early publish (the
//   record's ids before its weights), 24 two-RISC h pull for a one-round union (this RISC issues face 0, the reader
//   face 1: local flags 25 the round may land (set here), 26 its face 1 landed), then accessors (hidden, out).
// Common runtime args: 0 hidden, 1 down weights, 2 out, 3 shared down weights, 4-5 aggregator NoC (x, y), 6-9 rectangle
//   NoC (x0, y0, x1, y1), 10 rectangle cores, 11-20 NoC x of logical columns 0-9, 21-30 NoC y of rows 0-9, 31 stamps
//   buffer (0: off), 32 stamp CB, global semaphores: 33 started, 34 writer calls, 35 pulled, 36 release.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"
#include "api/debug/kernel_profiler.hpp"
#include "router_phase.h"
#include "stamps.h"
#include "roles.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_score = get_compile_time_arg_val(1);
constexpr uint32_t cb_h = get_compile_time_arg_val(2);
constexpr uint32_t cb_hall = get_compile_time_arg_val(3);
constexpr uint32_t cb_wd = get_compile_time_arg_val(4);
constexpr uint32_t cb_out = get_compile_time_arg_val(5);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(6);
constexpr uint32_t ready_sem = get_compile_time_arg_val(7);
constexpr uint32_t go_sem = get_compile_time_arg_val(8);
constexpr uint32_t banks = get_compile_time_arg_val(9);
constexpr uint32_t d_rows_per_expert = get_compile_time_arg_val(10);
constexpr uint32_t cb_wds = get_compile_time_arg_val(11);
constexpr uint32_t sig_sem = get_compile_time_arg_val(12);
constexpr uint32_t cb_rp = get_compile_time_arg_val(13);
constexpr uint32_t cb_part = get_compile_time_arg_val(14);
constexpr uint32_t cb_wts = get_compile_time_arg_val(15);
constexpr uint32_t cb_rec = get_compile_time_arg_val(16);
constexpr uint32_t sem_partials = get_compile_time_arg_val(17);
constexpr uint32_t sem_route = get_compile_time_arg_val(18);
constexpr uint32_t rows = get_compile_time_arg_val(19);              // decode rows in this program (1..8)
constexpr uint32_t ready_shared_sem = get_compile_time_arg_val(20);  // the shared cores' h is packed
constexpr uint32_t cb_ctl = get_compile_time_arg_val(21);            // the union size, for compute
constexpr uint32_t sem_weights = get_compile_time_arg_val(22);       // early publish: the record's weights landed
constexpr bool early_route = get_compile_time_arg_val(23) != 0;
constexpr bool two_risc = get_compile_time_arg_val(24) != 0;
constexpr uint32_t sem_hall_open = get_compile_time_arg_val(25);
constexpr uint32_t sem_hall_half = get_compile_time_arg_val(26);
constexpr bool x_quarter_first = get_compile_time_arg_val(27) != 0;  // a helper lands its router K quarter first
constexpr bool packed_out = get_compile_time_arg_val(28) != 0;       // also the row reduce-scatter's packed rows
constexpr bool shared_go_here = get_compile_time_arg_val(29) != 0;   // the leader's writer starts the shared reads
constexpr bool scan_split = get_compile_time_arg_val(30) != 0;       // a scan core's writer takes logit column 1
constexpr uint32_t cb_log = get_compile_time_arg_val(31);
constexpr uint32_t cb_scan = get_compile_time_arg_val(32);
constexpr bool lean_topk = get_compile_time_arg_val(33) != 0;  // scan columns: top-10 held in registers
// the reader's row split (more than one row): this RISC scans rows split_rows .. rows - 1 over both columns
constexpr bool row_split = get_compile_time_arg_val(34) != 0 && scan_split && rows > 1;
constexpr bool kway_regs = get_compile_time_arg_val(35) != 0;
constexpr uint32_t cb_cand = get_compile_time_arg_val(36);  // the leader's scan list slots
// ... or row 1 alone (router_lists.h compute_scan_row)
constexpr bool risc_split = get_compile_time_arg_val(38) != 0 && row_split && rows == router_phase::SPLIT_RISCS;
constexpr uint32_t split_rows = risc_split ? 1 : (rows + 1) / 2, split_end = risc_split ? 2 : rows;
constexpr uint32_t sem_shared_go = 3;
constexpr uint32_t shared_cores = 5;
constexpr uint32_t RECT_CORES = 80;
constexpr uint32_t bf8_tile = 1088;
constexpr uint32_t k_tiles = 80;
constexpr uint32_t gu_cores = 50;
constexpr uint32_t slots = 10;
constexpr uint32_t d_k_tiles = 5;
// 1: the hidden rows lie in L1 already (cb_x), and the tiles made from them are 4 x 32 (256 B, no padding rows); the
// only output is the packed rows
constexpr bool staged = get_compile_time_arg_val(37) != 0;
constexpr uint32_t tile_rows = staged ? 4 : 16;  // of a face
constexpr uint32_t bf16_tile = staged ? 256 : 2048;
constexpr uint32_t bf4_tile = 576;
constexpr uint32_t half_row = 32;
constexpr uint32_t round_rows = gu_cores + shared_cores;  // h tiles of a union round (the shared ones in the last)
// staged: the h tiles of a round land on the aggregator (the shared cores' in its cb_wds), which multicasts them into
// the round's half of cb_hall; the down cores count the free halves there, one semaphore per round parity
constexpr uint32_t room_sem = 14;
constexpr uint32_t face = tile_rows * half_row;
// a down core's reads: the shared down run, two rounds of routed down runs (by parity), the h rows
constexpr uint32_t SHARED_TRID = 1, DOWN_TRID = 2, HALL_TRID = 4;

inline uint32_t vx(uint32_t col) { return get_common_arg_val<uint32_t>(11 + col); }
inline uint32_t vy(uint32_t row) { return get_common_arg_val<uint32_t>(21 + row); }

// row r (faces 0 and 1) of a bf16 tile at `at` = b16
inline void fill_row(uint32_t at, uint32_t r, uint32_t b16) {
    const uint32_t word = (b16 << 16) | b16;
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at + r * half_row);
    for (uint32_t w = 0; w < half_row / 4; ++w) {
        sc[w] = word;             // face 0, row r
        sc[face / 4 + w] = word;  // face 1, row r
    }
}

inline uint32_t bf16_rne(uint32_t bits) { return (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16; }

void kernel_main() {
    using namespace router_phase;
    constexpr auto hidden_args = TensorAccessorArgs<39>();
    constexpr auto out_args = TensorAccessorArgs<hidden_args.next_compile_time_args_offset()>();
    constexpr auto packed_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto core = roles::here();
    const uint32_t x = core.x, y = core.y;
    const uint32_t g = y * 10 + x;
    const bool is_down = x < 10 && y < 8, is_gu = is_down && g < gu_cores, is_agg = x == 10 && y == 0;
    const bool is_helper = x < 8 && y < 8;
    const bool is_shared = y == 8 && x < shared_cores, is_scalar = y == 8 && x == shared_cores;
    const bool is_leader = x == 0 && y == 9;
    const uint32_t hall_base = get_write_ptr(cb_hall), h_base = get_write_ptr(cb_h);
    const uint32_t scratch = get_write_ptr(cb_scratch), wds_base = get_write_ptr(cb_wds);
    // stamps (writer words): 8 start, 9 hidden row landed (a helper's router quarter with x_quarter_first), 10 partial
    // sent, 11 published, 12 record seen (scan core: logits open), 13 go (scan core: lists out; shared core: sigmoid
    // seen), 14 output written (shared core: h packed), 15 a gate/up helper's other hidden tiles landed
    const Stamps st(get_common_arg_val<uint32_t>(31), get_common_arg_val<uint32_t>(32), 1);
    st.set(8);
    // Started handshake (BRIEF "Cross-program peer writes"): a core may write into a peer's CB only once the peer runs
    // this program. Receivers raise `started` on their writers here; writers wait before their first CB write. The
    // words are global semaphores (persistent L1: a raise on a program semaphore can land before the writer's next
    // launch initialises it and be lost) and the counts are monotonic: every core counts its calls (`calls`, once per
    // call, here) and call n waits for n x (raises per call).
    const uint32_t started = get_common_arg_val<uint32_t>(33), pulled = get_common_arg_val<uint32_t>(35);
    const uint32_t release = get_common_arg_val<uint32_t>(36);
    volatile tt_l1_ptr uint32_t* calls = words(get_common_arg_val<uint32_t>(34));
    const uint32_t call = *calls + 1;
    *calls = call;
    if (is_down || is_agg) {
        noc_semaphore_inc(get_noc_addr(vx(0), vy(9), started), 1);  // the leader's record lands in my cb_rec
    }
    if (y == 9 && x < SCAN_CORES) {
        // my cb_part takes the partials of helpers c + 16q (c = 2x, 2x + 1); the leader's cb_cand the scan lists
        for (uint32_t q = 0; q < K_QUARTERS; ++q) {
            for (uint32_t c = COLS_PER_SCAN * x; c < COLS_PER_SCAN * (x + 1); ++c) {
                const uint32_t h = c + COLUMNS * q;
                noc_semaphore_inc(get_noc_addr(vx(h % 8), vy(h / 8), started), 1);
            }
        }
        if (is_leader) {
            for (uint32_t s = 1; s < SCAN_CORES; ++s) {
                noc_semaphore_inc(get_noc_addr(vx(s), vy(9), started), 1);
            }
        }
    }
    if (is_shared) {
        noc_semaphore_inc(get_noc_addr(vx(shared_cores), vy(8), started), 1);  // the scalar's sigmoid -> my scratch
    }
    if (is_agg) {
        for (uint32_t j = 0; j < shared_cores; ++j) {
            noc_semaphore_inc(get_noc_addr(vx(j), vy(8), started), 1);  // their h -> my cb_wds (staged)
        }
    }
    noc_async_atomic_barrier();
    // logit column 1's top-10 per row (the reader takes column 0 and merges these lists)
    const auto scan_column1 = [&]() {
        noc_semaphore_wait_min(words(get_semaphore(SEM_SCAN_OPEN)), 1);
        st.set(12);
        invalidate_l1_cache();
        uint32_t bits[rows * TOP_K];
        uint16_t experts[rows * TOP_K];
        scan_top_column<true, lean_topk>(get_read_ptr(cb_log), 1, x * COLS_PER_SCAN * 32, bits, experts, rows);
        const uint32_t lists = get_write_ptr(cb_scan);
        for (uint32_t r = 0; r < rows; ++r) {
            store_list(lists + r * LIST_WORDS * 4, bits + r * TOP_K, experts + r * TOP_K);
        }
        invalidate_l1_cache();  // a fence: the lists are in L1 before the flag
        words(get_semaphore(SEM_SCAN_DONE))[0] = 1;
        st.set(13);
    };
    // row split: rows split_rows .. rows - 1 over both columns (the leader merges them with the other cores' lists)
    const auto scan_rows_high = [&]() {
        noc_semaphore_wait_min(words(get_semaphore(SEM_SCAN_OPEN)), 1);
        st.set(12);
        invalidate_l1_cache();
        uint32_t bits[rows * TOP_K];
        uint16_t experts[rows * TOP_K];
        scan_rows<true, lean_topk>(get_read_ptr(cb_log), x * COLS_PER_SCAN * 32, bits, experts, split_rows, split_end);
        if (is_leader) {
            lead_wait_lists(get_write_ptr(cb_cand));
            lead_merge_rows<kway_regs>(get_write_ptr(cb_cand), bits, experts, split_rows, split_end);
        }
        const uint32_t lists = get_write_ptr(cb_scan);
        for (uint32_t r = split_rows; r < split_end; ++r) {
            store_list(lists + r * LIST_WORDS * 4, bits + r * TOP_K, experts + r * TOP_K);
        }
        invalidate_l1_cache();  // a fence: the lists are in L1 before the flag
        words(get_semaphore(SEM_SCAN_DONE))[0] = 1;
        st.set(13);
    };
    if (scan_split && y == 9 && x < SCAN_CORES && !is_leader) {
        if constexpr (row_split) {
            scan_rows_high();
        } else {
            scan_column1();
        }
    }
    if (is_leader) {
        if constexpr (shared_go_here) {
            // this core's partials have landed (the router W runs are in): the shared expert may read its weights
            noc_semaphore_wait_min(words(get_semaphore(sem_partials)), PARTIALS);
            const uint32_t go = get_semaphore(sem_shared_go);
            words(go)[0] = 1;
            settle(go);
            const uint32_t x0 = get_common_arg_val<uint32_t>(38), y0 = get_common_arg_val<uint32_t>(39);
            const uint32_t x1 = get_common_arg_val<uint32_t>(40), y1 = get_common_arg_val<uint32_t>(41);
            const uint64_t mc = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, go)
                                               : get_noc_multicast_addr(x1, y1, x0, y0, go);
            noc_async_write_barrier();
            noc_semaphore_set_multicast(go, mc, get_common_arg_val<uint32_t>(42));
            noc_async_write_barrier();
        }
        if constexpr (row_split) {
            scan_rows_high();
        } else if constexpr (scan_split) {
            scan_column1();
        }
        noc_semaphore_wait_min(words(started), call * (RECT_CORES + 1));  // the rectangle and the aggregator
        lead_publish<cb_wts, cb_rec, sem_route, sem_weights, early_route>(
            get_common_arg_val<uint32_t>(6),
            get_common_arg_val<uint32_t>(7),
            get_common_arg_val<uint32_t>(8),
            get_common_arg_val<uint32_t>(9),
            get_common_arg_val<uint32_t>(10),
            rows,
            get_common_arg_val<uint32_t>(4),
            get_common_arg_val<uint32_t>(5));
        st.set(11);
        st.flush();
        return;
    }
    // hidden rows 0..rows-1: the rows' halves in faces 0 and 1 of each of the 80 tiles (tile t at page t of cb_x)
    const uint32_t x_l1 = get_write_ptr(cb_x);
    const auto read_hidden = [&](uint32_t first, uint32_t count) {
        const auto hidden = TensorAccessor(hidden_args, get_common_arg_val<uint32_t>(0));
        for (uint32_t t = first; t < first + count; ++t) {
            const uint64_t src = hidden.get_noc_addr(t);
            noc_async_read(src, x_l1 + t * bf16_tile, rows * half_row);
            noc_async_read(src + face, x_l1 + t * bf16_tile + face, rows * half_row);
        }
    };
    constexpr uint32_t quarter_tiles = k_tiles / 4;
    const bool quarter_first = x_quarter_first && is_helper;
    if (is_helper || is_gu || is_shared || is_scalar) {
        DeviceZoneScopedN("moe.x");
        cb_reserve_back(cb_x, k_tiles);
        if constexpr (staged) {
            st.set(9);
            cb_push_back(cb_x, k_tiles);
        } else if (quarter_first) {
            // the router quarter (tiles 20q .. 20q + 19; compute reads them at their places) is pushed as the first
            // 20 pages; a gate/up helper lands the other 60 after its partial is sent
            read_hidden((8 * y + x) / 16 * quarter_tiles, quarter_tiles);
            noc_async_read_barrier();
            st.set(9);
            cb_push_back(cb_x, quarter_tiles);
        } else {
            read_hidden(0, k_tiles);
            noc_async_read_barrier();
            st.set(9);
            cb_push_back(cb_x, k_tiles);
        }
    }
    if (is_helper) {
        const uint32_t h = 8 * y + x, c = h % COLUMNS, q = h / COLUMNS;
        noc_semaphore_wait_min(words(started), call);  // my scan core runs this program
        mm_send<cb_rp, cb_part, sem_partials, 2 * face>(vx(c / COLS_PER_SCAN), vy(9), c % COLS_PER_SCAN, q, rows);
        st.set(10);
        if (quarter_first && is_gu) {
            read_hidden(0, q * quarter_tiles);
            read_hidden((q + 1) * quarter_tiles, k_tiles - (q + 1) * quarter_tiles);
            noc_async_read_barrier();
            st.set(15);
            cb_push_back(cb_x, k_tiles - quarter_tiles);
        }
    }
    if (is_scalar) {
        // sigmoid(x_r . w_scalar): element (r, 0) of the packed tile for each row -> each shared core's scratch (one
        // bf16 per row), then `sig`
        cb_wait_front(cb_h, 1);
        noc_semaphore_wait_min(words(started), call * shared_cores);  // the five shared cores run this program
        volatile tt_l1_ptr uint16_t* sig = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
        for (uint32_t r = 0; r < rows; ++r) {
            sig[r] = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(h_base + r * half_row);
        }
        for (uint32_t j = 0; j < shared_cores; ++j) {
            noc_async_write(scratch, get_noc_addr(vx(j), vy(8), scratch), 16);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < shared_cores; ++j) {
            noc_semaphore_inc(get_noc_addr(vx(j), vy(8), get_semaphore(sig_sem)), 1);
        }
        noc_async_atomic_barrier();
    }
    if (is_shared) {
        noc_semaphore_wait_min(words(get_semaphore(sig_sem)), 1);
        st.set(13);
        invalidate_l1_cache();
        cb_reserve_back(cb_score, 1);
        volatile tt_l1_ptr uint16_t* sig = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
        for (uint32_t r = 0; r < rows; ++r) {
            fill_row(get_write_ptr(cb_score), r, sig[r]);
        }
        cb_push_back(cb_score, 1);
        cb_wait_front(cb_h, 1);
        st.set(14);
        const uint32_t agg_x = get_common_arg_val<uint32_t>(4), agg_y = get_common_arg_val<uint32_t>(5);
        if constexpr (staged) {
            noc_semaphore_wait_min(words(started), call);  // the aggregator runs this program
            noc_async_write(h_base, get_noc_addr(agg_x, agg_y, wds_base + x * bf16_tile), bf16_tile);
            noc_async_write_barrier();
        }
        noc_semaphore_inc(get_noc_addr(agg_x, agg_y, get_semaphore(ready_shared_sem)), 1);
        noc_async_atomic_barrier();
    }
    if (is_agg) {
        // round k: the gate/up cores of its n_k union slots have packed h (and, in the last round, the shared cores):
        // `go` = k + 1 on the rectangle
        const uint32_t rec = route_wait<cb_rec, sem_route>();
        const uint32_t union_count = rec_union_count(rec), rounds = (union_count + slots - 1) / slots;
        const uint32_t go = get_semaphore(go_sem);
        const uint32_t x0 = get_common_arg_val<uint32_t>(6), y0 = get_common_arg_val<uint32_t>(7);
        const uint32_t x1 = get_common_arg_val<uint32_t>(8), y1 = get_common_arg_val<uint32_t>(9);
        const uint64_t mc =
            noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, go) : get_noc_multicast_addr(x1, y1, x0, y0, go);
        uint32_t ready_target = 0;
        for (uint32_t k = 0; k < rounds; ++k) {
            const uint32_t n = union_count - slots * k < slots ? union_count - slots * k : slots;
            ready_target += 5 * n;
            {
                DeviceZoneScopedN("moe.ready.wait");
                noc_semaphore_wait_min(words(get_semaphore(ready_sem)), ready_target);
                if (k + 1 == rounds) {
                    noc_semaphore_wait_min(words(get_semaphore(ready_shared_sem)), shared_cores);
                }
            }
            if constexpr (staged) {
                // the h rows are here: one multicast, once every down core has room for the round
                noc_semaphore_wait_min(words(get_semaphore(room_sem + (k & 1))), (k / 2 + 1) * RECT_CORES);
                const uint32_t half = hall_base + (k & 1) * round_rows * bf16_tile;
                const auto cast = [&](uint32_t from, uint32_t to, uint32_t tiles) {
                    const uint64_t at = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, to)
                                                       : get_noc_multicast_addr(x1, y1, x0, y0, to);
                    noc_async_write_barrier();
                    noc_async_write_multicast(from, at, tiles * bf16_tile, get_common_arg_val<uint32_t>(10));
                };
                cast(half, half, 5 * n);
                if (k + 1 == rounds) {
                    cast(wds_base, half + 5 * n * bf16_tile, shared_cores);
                }
                noc_async_writes_flushed();  // `go` follows them on the same path
            }
            words(go)[0] = k + 1;
            settle(go);
            noc_async_write_barrier();
            noc_semaphore_set_multicast(go, mc, get_common_arg_val<uint32_t>(10));
            noc_async_write_barrier();
        }
        if constexpr (staged) {
            st.flush();
            return;
        }
        // every down core has pulled the h rows: the gate/up and shared cores may leave (their cb_h is free)
        // (global semaphores: `pulled` counts every call's pulls; `release` carries the call number, the same on every
        // core since every core runs every call)
        noc_semaphore_wait_min(words(pulled), call * RECT_CORES);
        words(release)[0] = call;
        settle(release);
        const uint64_t rect_mc = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, release)
                                                : get_noc_multicast_addr(x1, y1, x0, y0, release);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(release, rect_mc, get_common_arg_val<uint32_t>(10));
        const uint64_t shared_mc = noc_index == 0
                                       ? get_noc_multicast_addr(vx(0), vy(8), vx(shared_cores - 1), vy(8), release)
                                       : get_noc_multicast_addr(vx(shared_cores - 1), vy(8), vx(0), vy(8), release);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(release, shared_mc, shared_cores);
        noc_async_write_barrier();
    }
    if (is_down) {
        // the shared down run does not depend on routing
        cb_reserve_back(cb_wds, d_k_tiles);
        noc_async_read_set_trid(SHARED_TRID);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(
                g % banks, get_common_arg_val<uint32_t>(3) + (g / banks) * d_k_tiles * bf8_tile),
            get_write_ptr(cb_wds),
            d_k_tiles * bf8_tile);
        uint32_t rec;
        {
            DeviceZoneScopedN("moe.route.wait");
            rec = route_wait<cb_rec, sem_route>();
        }
        st.set(12);
        const uint32_t union_count = rec_union_count(rec), rounds = (union_count + slots - 1) / slots;
        const bool split_pull =
            two_risc && rounds == 1;  // the reader lands face 1 (reader_split_routed.cpp hall_face1)
        cb_reserve_back(cb_ctl, 1);
        words(get_write_ptr(cb_ctl))[0] = union_count;
        settle(get_write_ptr(cb_ctl));
        cb_push_back(cb_ctl, 1);
        const uint32_t wd_addr = get_common_arg_val<uint32_t>(1);
        const uint32_t bank = g % banks, row = g / banks;
        // score tile row r = row r's fp32 weight for this core's slot expert of round k (0 if row r did not select
        // it), rounded to bf16 (nearest even)
        auto score = [&](uint32_t k) {
            if constexpr (early_route) {
                if (k == 0) {
                    noc_semaphore_wait_min(words(get_semaphore(sem_weights)), 1);
                    invalidate_l1_cache();
                }
            }
            const uint32_t expert = rec_union(rec, slots * k + g / 5);
            cb_reserve_back(cb_score, 1);
            for (uint32_t r = 0; r < rows; ++r) {
                fill_row(get_write_ptr(cb_score), r, bf16_rne(rec_weight_of(rec, r, expert)));
            }
            cb_push_back(cb_score, 1);
        };
        // h page k packed: count it at the aggregator
        auto publish = [&](uint32_t k) {
            cb_wait_front(cb_h, k + 1);
            const uint32_t agg_x = get_common_arg_val<uint32_t>(4), agg_y = get_common_arg_val<uint32_t>(5);
            if constexpr (staged) {
                const uint32_t to = hall_base + ((k & 1) * round_rows + g) * bf16_tile;
                noc_async_write(h_base + k * bf16_tile, get_noc_addr(agg_x, agg_y, to), bf16_tile);
                noc_async_write_barrier();
            }
            noc_semaphore_inc(get_noc_addr(agg_x, agg_y, get_semaphore(ready_sem)), 1);
            noc_async_atomic_barrier();
        };
        // round k's down runs, requested one round ahead: cb_wd holds two rounds, so that the bank reads of a round do
        // not wait for its own h rows. Whole-CB halves (50 pages, the unused tail untouched) keep a round's pages
        // contiguous.
        const auto slots_of = [&](uint32_t k) {
            return union_count - slots * k < slots ? union_count - slots * k : slots;
        };
        constexpr uint32_t round_tiles = slots * d_k_tiles;
        const uint32_t wd_base = get_write_ptr(cb_wd);
        const auto request_down = [&](uint32_t k, uint32_t held) {
            cb_reserve_back(cb_wd, (held + 1) * round_tiles);  // `held`: requested rounds not pushed yet
            const uint32_t l1 = wd_base + (k & 1) * round_tiles * bf4_tile;
            noc_async_read_set_trid(DOWN_TRID + (k & 1));
            for (uint32_t s = 0; s < slots_of(k); ++s) {
                const uint32_t expert = rec_union(rec, slots * k + s);
                const uint32_t offset = (expert * d_rows_per_expert + row) * d_k_tiles * bf4_tile;
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, wd_addr + offset),
                    l1 + s * d_k_tiles * bf4_tile,
                    d_k_tiles * bf4_tile);
            }
            noc_async_read_set_trid(HALL_TRID);
        };
        request_down(0, 0);
        const auto room = [&](uint32_t k, uint32_t held) {      // staged: round k may land in this core's cb_hall
            cb_reserve_back(cb_hall, (held + 1) * round_rows);  // `held`: as request_down's
            noc_semaphore_inc(
                get_noc_addr(
                    get_common_arg_val<uint32_t>(4),
                    get_common_arg_val<uint32_t>(5),
                    get_semaphore(room_sem + (k & 1))),
                1);
        };
        if constexpr (staged) {
            room(0, 0);
        }
        for (uint32_t k = 0; k < rounds; ++k) {
            const uint32_t n = slots_of(k);
            const bool last = k + 1 == rounds, scored = is_gu && g < 5 * n;
            if (scored) {
                score(k);  // while the down runs land
            }
            if (k > 0 && scored) {
                publish(k);  // compute runs round k's gate/up before round k - 1's down products
            }
            if (!last) {
                request_down(k + 1, 1);
                if constexpr (staged) {
                    room(k + 1, 1);
                }
            }
            {
                DeviceZoneScopedN("moe.down.w");
                noc_async_read_barrier_with_trid(DOWN_TRID + (k & 1));
                if (k == 0) {
                    noc_async_read_barrier_with_trid(SHARED_TRID);
                    cb_push_back(cb_wds, d_k_tiles);
                }
                cb_push_back(cb_wd, round_tiles);
            }
            if (k == 0 && scored) {
                publish(k);
            }
            {
                DeviceZoneScopedN("moe.go.wait");
                noc_semaphore_wait_min(words(get_semaphore(go_sem)), k + 1);
            }
            st.set(13);
            if constexpr (staged) {
                cb_push_back(cb_hall, round_rows);
                if (last) {  // nobody waits for it here, but the count is over every call
                    noc_semaphore_inc(
                        get_noc_addr(get_common_arg_val<uint32_t>(4), get_common_arg_val<uint32_t>(5), pulled), 1);
                }
                continue;
            }
            DeviceZoneScopedN("moe.out");
            // routed rows of this round's gate/up cores (h page k), then in the last round the shared rows
            const uint32_t tiles = 5 * n + (last ? shared_cores : 0);
            cb_reserve_back(cb_hall, gu_cores + shared_cores);  // whole-CB rounds, as cb_wd
            if (split_pull) {
                words(get_semaphore(sem_hall_open))[0] = k + 1;  // the reader may land round k's face 1 rows
            }
            for (uint32_t t = 0; t < tiles; ++t) {
                const bool routed = t < 5 * n;
                const uint32_t src_x = routed ? t % 10 : t - 5 * n, src_y = routed ? t / 10 : 8;
                const uint32_t src = h_base + (routed ? k * bf16_tile : 0);
                const uint32_t dst = hall_base + t * bf16_tile;
                noc_async_read(get_noc_addr(vx(src_x), vy(src_y), src), dst, staged ? bf16_tile : rows * half_row);
                if (!staged && !split_pull) {
                    noc_async_read(get_noc_addr(vx(src_x), vy(src_y), src + face), dst + face, rows * half_row);
                }
            }
            noc_async_read_barrier_with_trid(HALL_TRID);
            if (split_pull) {
                noc_semaphore_wait_min(words(get_semaphore(sem_hall_half)), k + 1);
            }
            if (last) {
                noc_semaphore_inc(
                    get_noc_addr(get_common_arg_val<uint32_t>(4), get_common_arg_val<uint32_t>(5), pulled), 1);
            }
            cb_push_back(cb_hall, gu_cores + shared_cores);
        }
        noc_async_read_set_trid(0);
        const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(2));
        cb_wait_front(cb_out, 1);
        if constexpr (staged) {
            // the packed row's tiles are these short tiles
            const auto packed = TensorAccessor(packed_args, get_common_arg_val<uint32_t>(37));
            noc_async_write(get_read_ptr(cb_out), packed.get_noc_addr(g / 20, (g % 20) * bf16_tile), bf16_tile);
        } else {
            noc_async_write(get_read_ptr(cb_out), out.get_noc_addr(g), bf16_tile);
        }
        if constexpr (packed_out && !staged) {
            // the rows' two face runs at packed_tile t and packed_tile t + piece of slice g / 20's page (row_ccl.h's
            // packed row)
            constexpr uint32_t slice_tiles = 20, piece = (rows * half_row + 63) / 64 * 64, packed_tile = 2 * piece;
            const auto packed = TensorAccessor(packed_args, get_common_arg_val<uint32_t>(37));
            const uint64_t at = packed.get_noc_addr(g / slice_tiles, (g % slice_tiles) * packed_tile);
            noc_async_write(get_read_ptr(cb_out), at, rows * half_row);
            noc_async_write(get_read_ptr(cb_out) + face, at + piece, rows * half_row);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
        st.set(14);
    }
    if (!staged && (is_gu || is_shared)) {
        // the down cores read my cb_h until the aggregator's release: stay in this program until then
        noc_semaphore_wait_min(words(release), call);
    }
    noc_async_atomic_barrier();
    st.flush();
}
