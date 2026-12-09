// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter markov step as one program (DSV41_DRAFT_MCHAIN), writer (BRISC). Core c streams the bf16 markov-head tiles
// (k, n0 + n) of its column tiles (8 K tiles per column tile; one transaction id per column tile, so the matmul starts
// on the first column tile while the others are still in flight), then scans the biased logits (cb_sum, fp32 tiles from
// the compute kernel) of every user row in column order and hands its (max, index) per row to core 0. Core 0 reduces
// the C partials of every row in core order and writes the argpack pair tile [U, 64] (max in column 0 of tile 0, the
// index as a float in column 0 of tile 1, every other element 0): madd_writer.cpp's scan, ordering and output, with
// this core split (argmax_float32_greater is a strict weak order, so the split does not change the first maximum).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include <ttnn/operations/reduction/argmax/device/kernels/argmax_common.hpp>

namespace {
inline uint32_t u32_to_f32_bits(uint32_t v) {  // exact for v < 2^24 (vocabulary indices)
    if (v == 0) {
        return 0;
    }
    uint32_t e = 31 - __builtin_clz(v);
    return ((127 + e) << 23) | ((v << (23 - e)) & 0x7FFFFFu);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(1);
    constexpr uint32_t cb_part = get_compile_time_arg_val(2);  // C * U slots of 16 B: (value bits, index)
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);   // 8192 B: the two pair tiles
    constexpr uint32_t U = get_compile_time_arg_val(4);
    constexpr uint32_t C = get_compile_time_arg_val(5);
    constexpr uint32_t NTILES =
        get_compile_time_arg_val(6);  // column tiles of the markov head (page stride of a K tile row)
    constexpr uint32_t KT = get_compile_time_arg_val(7);  // K tiles (8)
    constexpr uint32_t TRID =
        get_compile_time_arg_val(8);  // 1: per-column-tile transaction ids, 0: one barrier for all tiles
    constexpr auto w_args = TensorAccessorArgs<9>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    static_assert(U >= 1 && U <= 16);

    const uint32_t n0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    const uint32_t red_x = get_arg_val<uint32_t>(3);
    const uint32_t red_y = get_arg_val<uint32_t>(4);

    Noc noc;
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(0), 2048);
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1), 4096);
    experimental::CB cbw(cb_w), cbsum(cb_sum), cbpart(cb_part), cbout(cb_out);

    // 1. the head tiles of this core's column tiles
    cbw.reserve_back(nt * KT);
    const uint32_t wbase = cbw.get_write_ptr();
    for (uint32_t n = 0; n < nt; ++n) {
        if constexpr (TRID) {
            noc_async_read_set_trid(1 + (n & 7));
        }
        for (uint32_t k = 0; k < KT; ++k) {
            noc_async_read(w_acc.get_noc_addr(k * NTILES + n0 + n), wbase + (n * KT + k) * 2048, 2048);
        }
        if constexpr (TRID) {
            if (n >= 7) {  // at most 8 column tiles in flight per id cycle
                noc_async_read_barrier_with_trid(1 + ((n - 7) & 7));
                cbw.push_back(KT);
            }
        }
    }
    if constexpr (TRID) {
        const uint32_t first = nt > 7 ? nt - 7 : 0;
        for (uint32_t n = first; n < nt; ++n) {
            noc_async_read_barrier_with_trid(1 + (n & 7));
            cbw.push_back(KT);
        }
        noc_async_read_set_trid(0);
    } else {
        noc_async_read_barrier();
        cbw.push_back(nt * KT);
    }

    cbpart.reserve_back(1);
    cbout.reserve_back(1);
    const uint32_t part_base = cbpart.get_write_ptr();
    const uint32_t out_base = cbout.get_write_ptr();
    if (c == 0) {
        noc.async_write_zeros(cbout, 8192, {.offset_bytes = 0});
        noc.write_zeros_l1_barrier();
    }

    // 2. scan: row u of fp32 tile n = face 0 row u (columns 0..15) then face 1 row u (columns 16..31)
    uint32_t max_val[U], max_idx[U];
    for (uint32_t u = 0; u < U; ++u) {
        max_val[u] = NEG_INF_FLOAT32;
        max_idx[u] = 0;
    }
    for (uint32_t n = 0; n < nt; ++n) {
        cbsum.wait_front(1);
        volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbsum.get_read_ptr());
        const uint32_t col0 = (n0 + n) * 32;
        for (uint32_t u = 0; u < U; ++u) {
            for (uint32_t h = 0; h < 2; ++h) {
                volatile tt_l1_ptr uint32_t* row = v + h * 256 + u * 16;
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint32_t x = row[j];
                    if (argmax_float32_greater(x, max_val[u])) {
                        max_val[u] = x;
                        max_idx[u] = col0 + h * 16 + j;
                    }
                }
            }
        }
        cbsum.pop_front(1);
    }

    // 3. partials to core 0, reduction in core order, pair tiles
    volatile tt_l1_ptr uint32_t* mine = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(part_base + c * U * 16);
    for (uint32_t u = 0; u < U; ++u) {
        mine[u * 4] = max_val[u];
        mine[u * 4 + 1] = max_idx[u];
    }
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    const uint32_t sem_addr = get_semaphore(0);
    if (c != 0) {
        noc_async_write(part_base + c * U * 16, get_noc_addr(red_x, red_y, part_base + c * U * 16), U * 16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(red_x, red_y, sem_addr), 1);
        noc_async_atomic_barrier();
        return;
    }
    if constexpr (C > 1) {
        noc_semaphore_wait(sem, C - 1);
        *sem = 0;
    }
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_base);
    for (uint32_t u = 0; u < U; ++u) {
        uint32_t best_val = NEG_INF_FLOAT32;
        uint32_t best_idx = 0;
        for (uint32_t k = 0; k < C; ++k) {
            volatile tt_l1_ptr uint32_t* p =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(part_base + (k * U + u) * 16);
            const uint32_t pv = p[0];
            if (argmax_float32_greater(pv, best_val)) {
                best_val = pv;
                best_idx = p[1];
            }
        }
        o[u * 16] = best_val;                          // tile 0, face 0, row u, column 0
        o[1024 + u * 16] = u32_to_f32_bits(best_idx);  // tile 1
    }
    noc.async_write(cbout, o_acc, 4096, {.offset_bytes = 0}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(cbout, o_acc, 4096, {.offset_bytes = 4096}, {.page_id = 1, .offset_bytes = 0});
    noc.async_write_barrier();
}
