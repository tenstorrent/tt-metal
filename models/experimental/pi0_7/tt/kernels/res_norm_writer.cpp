// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused residual RMSNorm pair: writer (NOC0). Per norm phase:
//   1. sends row 0 of each partial tile (the core's 32 row sums of squares per tile row, as a row vector) to that tile
//      row's reducer core (tile row r: core r): into row c of its gather tiles (core c -> tile c / 32, row c % 32),
//      then bumps the reducer's semaphore
//   2. reducer r waits for all NC cores, hands its gather tiles to compute and writes the resulting rsqrt tile into
//      slot r of core 0's rsqrt CB; core 0 multicasts the Mt tiles to every core (one rectangle per contiguous run of
//      NoC columns: Blackhole's worker columns jump 7 -> 10) and sets their flag to the phase number. One reducer per
//      tile row: one core receiving every core's rows (160 rows x 80 cores: 800 small writes) and reducing them
//      serially cost ~5 us per phase.
//   3. every core waits for the flag
// Then writes h (the second norm's output) into the interleaved [M, NC * 32] tensor.
// Runtime args: h_addr, c, n_rects, then per rectangle x0, y0, x1, y1, n_cores, has_self (NoC coords), then the NoC
// (x, y) of the Mt reducers
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t Mt = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t HAS2 = get_compile_time_arg_val(2);
constexpr uint32_t EPS_W = get_compile_time_arg_val(3);  // bf16 bits of eps * W, twice
constexpr uint32_t NT = NC / 32 + 1;                     // gather tiles per tile row (always a spare row for eps)
constexpr uint32_t TB = 2048, FB = 512, RB = 32;         // bf16 tile, face, face row bytes
constexpr uint32_t cb_p = 25, cb_rr = 27, cb_h = 17;

struct Rect {
    uint32_t x0, y0, x1, y1, n, self;
};

// rows [k, 32) of the last gather tile of each tile row: zero, except row k = eps * W (Jw @ G then adds eps)
FORCE_INLINE void init_spare_rows(uint32_t cb_g) {
    constexpr uint32_t k = NC % 32;  // rows of the last gather tile written by cores
    Noc noc;
    for (uint32_t r = 0; r < Mt; ++r) {
        const uint32_t t = (r * NT + NT - 1) * TB;
        if (k < 16) {
            noc.async_write_zeros(CircularBuffer(cb_g), (16 - k) * RB, {.offset_bytes = t + k * RB});
            noc.async_write_zeros(CircularBuffer(cb_g), (16 - k) * RB, {.offset_bytes = t + FB + k * RB});
            noc.async_write_zeros(CircularBuffer(cb_g), 2 * FB, {.offset_bytes = t + 2 * FB});
        } else {
            noc.async_write_zeros(CircularBuffer(cb_g), (32 - k) * RB, {.offset_bytes = t + 2 * FB + (k - 16) * RB});
            noc.async_write_zeros(CircularBuffer(cb_g), (32 - k) * RB, {.offset_bytes = t + 3 * FB + (k - 16) * RB});
        }
    }
    noc.write_zeros_l1_barrier();
    for (uint32_t r = 0; r < Mt; ++r) {
        const uint32_t row = get_write_ptr(cb_g) + (r * NT + NT - 1) * TB + k / 16 * 2 * FB + (k % 16) * RB;
        for (uint32_t f = 0; f < 2; ++f) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row + f * FB);
            for (uint32_t i = 0; i < RB / 4; ++i) {
                p[i] = EPS_W;
            }
        }
    }
}

FORCE_INLINE void phase(
    uint32_t cb_g,
    uint32_t cb_r,
    uint32_t sem_p,
    uint32_t sem_c,
    uint32_t sem_r,
    uint32_t ph,
    uint32_t c,
    const uint32_t* rx,
    const uint32_t* ry,
    const Rect* rects,
    uint32_t n_rects) {
    // 1. partial row vectors -> each tile row's reducer
    const uint32_t gbase = get_write_ptr(cb_g);  // same address on every core
    cb_wait_front(cb_p, Mt);
    const uint32_t src = get_read_ptr(cb_p);
    const uint32_t row = (c % 32) / 16 * 2 * FB + (c % 16) * RB;
    for (uint32_t r = 0; r < Mt; ++r) {
        const uint32_t dst = gbase + (r * NT + c / 32) * TB + row;
        noc_async_write(src + r * TB, get_noc_addr(rx[r], ry[r], dst), RB);            // columns 0-15
        noc_async_write(src + r * TB + FB, get_noc_addr(rx[r], ry[r], dst + FB), RB);  // columns 16-31
    }
    noc_async_write_barrier();
    for (uint32_t r = 0; r < Mt; ++r) {
        noc_semaphore_inc(get_noc_addr(rx[r], ry[r], sem_p), 1);
    }
    cb_pop_front(cb_p, Mt);

    // 2. reducer of tile row c: its rsqrt tile -> slot c of core 0's rsqrt CB; core 0 multicasts all Mt (several
    //    reducers multicasting into the same rectangles at once serialize: 30.8 vs 19.9 us at 160 rows)
    const uint32_t rbase = get_write_ptr(cb_r);  // same address on every core
    if (c < Mt) {
        cb_reserve_back(cb_g, Mt * NT);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p), NC);
        cb_push_back(cb_g, Mt * NT);
        cb_wait_front(cb_rr, 1);
        noc_async_write(get_read_ptr(cb_rr), get_noc_addr(rx[0], ry[0], rbase + c * TB), TB);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx[0], ry[0], sem_c), 1);
        cb_pop_front(cb_rr, 1);
    }
    if (c == 0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_c), Mt * ph);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r) = ph;
        for (uint32_t i = 0; i < n_rects; ++i) {
            const Rect& q = rects[i];
            // NOC1 routes the other way round, so its multicast rectangle runs from the far corner
            const uint64_t md = noc_index == 0 ? get_noc_multicast_addr(q.x0, q.y0, q.x1, q.y1, rbase)
                                               : get_noc_multicast_addr(q.x1, q.y1, q.x0, q.y0, rbase);
            const uint64_t ms = noc_index == 0 ? get_noc_multicast_addr(q.x0, q.y0, q.x1, q.y1, sem_r)
                                               : get_noc_multicast_addr(q.x1, q.y1, q.x0, q.y0, sem_r);
            if (q.self) {
                noc_async_write_multicast_loopback_src(rbase, md, Mt * TB, q.n, true);
                noc_semaphore_set_multicast_loopback_src(sem_r, ms, q.n);
            } else {
                noc_async_write_multicast(rbase, md, Mt * TB, q.n, true);
                noc_semaphore_set_multicast(sem_r, ms, q.n);
            }
        }
        noc_async_write_barrier();  // sem_r reused (next phase) only after its multicasts read it
    }
    // 3. rsqrt tiles
    cb_reserve_back(cb_r, Mt);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r), ph);
    cb_push_back(cb_r, Mt);
}

void kernel_main() {
    constexpr auto ta_h = TensorAccessorArgs<4>();
    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t c = get_arg_val<uint32_t>(a++);
    const uint32_t n_rects = get_arg_val<uint32_t>(a++);
    Rect rects[2];
    for (uint32_t i = 0; i < n_rects; ++i) {
        rects[i] = {
            get_arg_val<uint32_t>(a),
            get_arg_val<uint32_t>(a + 1),
            get_arg_val<uint32_t>(a + 2),
            get_arg_val<uint32_t>(a + 3),
            get_arg_val<uint32_t>(a + 4),
            get_arg_val<uint32_t>(a + 5)};
        a += 6;
    }
    uint32_t rx[Mt], ry[Mt];
    for (uint32_t r = 0; r < Mt; ++r) {
        rx[r] = get_arg_val<uint32_t>(a++);
        ry[r] = get_arg_val<uint32_t>(a++);
    }
    constexpr uint32_t cb_g1 = 6, cb_g2 = 7, cb_r1 = 8, cb_r2 = 9;
#ifdef NORM_ONLY
    constexpr uint32_t PH2 = 1;  // the only phase
    if (c < Mt) {
        init_spare_rows(cb_g2);
    }
#else
    constexpr uint32_t PH2 = 2;
    if (c < Mt) {
        init_spare_rows(cb_g1);
        if constexpr (HAS2) {
            init_spare_rows(cb_g2);
        }
    }
    phase(cb_g1, cb_r1, get_semaphore(0), get_semaphore(2), get_semaphore(3), 1, c, rx, ry, rects, n_rects);
#endif
    if constexpr (HAS2) {
        phase(cb_g2, cb_r2, get_semaphore(1), get_semaphore(2), get_semaphore(3), PH2, c, rx, ry, rects, n_rects);
        const auto acc_h = TensorAccessor(ta_h, h_addr, get_tile_size(cb_h));  // h may be bf8
        for (uint32_t r = 0; r < Mt; ++r) {
            cb_wait_front(cb_h, 1);
            noc_async_write_page(r * NC + c, acc_h, get_read_ptr(cb_h));
            noc_async_writes_flushed();
            cb_pop_front(cb_h, 1);
        }
    }
    noc_async_atomic_barrier();
    noc_async_write_barrier();
}
