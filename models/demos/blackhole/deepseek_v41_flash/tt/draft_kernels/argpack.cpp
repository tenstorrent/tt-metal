// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter markov step, local sampler half: row-wise argmax of the fp32 row-major logits [1,1,U,V] of this mesh column and
// the (max, index) pair tile [1,1,U,64] fp32 TILE (row u = [max, 0 x 31, float(index), 0 x 31], rows >= U zero), i.e.
// argmax + gather + pad + typecast + pad + concat + tilize of DSV41DeviceHead.sample_pair_rm in one program.
// Core (u, c) scans elements [c * L, c * L + n) of row u with ttnn.argmax's order (argmax_float32_greater: first index of
// the maximum, +0 == -0, NaN outranks numbers); the C partials of a row are reduced in core order by core (u, 0), which
// gives the same index as one sequential scan.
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
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_part = get_compile_time_arg_val(1);  // C slots of 16 B: (value bits, index)
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);   // 2048 B scratch: zeros + the 64 B row pieces
    constexpr uint32_t C = get_compile_time_arg_val(3);
    constexpr uint32_t U = get_compile_time_arg_val(4);
    constexpr uint32_t ROW = get_compile_time_arg_val(5);  // bytes of one logits row (one page)
    constexpr auto in_args = TensorAccessorArgs<6>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t u = get_arg_val<uint32_t>(0);
    const uint32_t c = get_arg_val<uint32_t>(1);
    const uint32_t e0 = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    const uint32_t red_x = get_arg_val<uint32_t>(4);
    const uint32_t red_y = get_arg_val<uint32_t>(5);
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    Noc noc;
    const auto in_acc = TensorAccessor(in_args, in_addr, ROW);
    const auto out_acc = TensorAccessor(out_args, out_addr, 4096);
    experimental::CB cbin(cb_in), cbpart(cb_part), cbout(cb_out);
    cbin.reserve_back(1);
    cbpart.reserve_back(1);
    cbout.reserve_back(1);
    const uint32_t part_base = cbpart.get_write_ptr();
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    const uint32_t sem_addr = get_semaphore(0);

    uint32_t max_val = NEG_INF_FLOAT32;
    uint32_t max_idx = 0;
    if (n > 0) {
        noc.async_read(in_acc, cbin, n * 4, {.page_id = u, .offset_bytes = e0 * 4}, {.offset_bytes = 0});
        noc.async_read_barrier();
        volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbin.get_write_ptr());
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t x = v[i];
            if (argmax_float32_greater(x, max_val)) {
                max_val = x;
                max_idx = e0 + i;
            }
        }
    }
    volatile tt_l1_ptr uint32_t* mine = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(part_base + c * 16);
    mine[0] = max_val;
    mine[1] = max_idx;
    if (c != 0) {
        noc_async_write(part_base + c * 16, get_noc_addr(red_x, red_y, part_base + c * 16), 16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(red_x, red_y, sem_addr), 1);
        noc_async_atomic_barrier();
        return;
    }
    if constexpr (C > 1) {
        noc_semaphore_wait(sem, C - 1);
        *sem = 0;
    }
    uint32_t best_val = NEG_INF_FLOAT32;
    uint32_t best_idx = 0;
    for (uint32_t k = 0; k < C; ++k) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(part_base + k * 16);
        const uint32_t pv = p[0];
        if (argmax_float32_greater(pv, best_val)) {
            best_val = pv;
            best_idx = p[1];
        }
    }

    // scratch: bytes [0, 2048) zeros, [2048, 2112) the max row piece, [2112, 2176) the index row piece
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbout.get_write_ptr());
    for (uint32_t i = 0; i < 544; ++i) {
        o[i] = 0;
    }
    o[512] = best_val;
    o[528] = u32_to_f32_bits(best_idx);
    // fp32 tile: face f = (row >> 4) * 2 + (col >> 4) of 1024 B, 64 B per face row
    const uint32_t row_off = ((u >> 4) << 11) + ((u & 15) << 6);
    for (uint32_t tile = 0; tile < 2; ++tile) {
        noc.async_write(cbout, out_acc, 64, {.offset_bytes = 2048 + tile * 64}, {.page_id = tile, .offset_bytes = row_off});
        noc.async_write(cbout, out_acc, 64, {.offset_bytes = 0}, {.page_id = tile, .offset_bytes = row_off + 1024});
    }
    if (u == 0) {
        // rows U .. 31 of both tiles (U <= 16: the tails of faces 0 / 1, then faces 2 / 3 whole)
        for (uint32_t tile = 0; tile < 2; ++tile) {
            if constexpr (U < 16) {
                noc.async_write(cbout, out_acc, (16 - U) * 64, {.offset_bytes = 0}, {.page_id = tile, .offset_bytes = U * 64});
                noc.async_write(
                    cbout, out_acc, (16 - U) * 64, {.offset_bytes = 0}, {.page_id = tile, .offset_bytes = 1024 + U * 64});
            }
            noc.async_write(cbout, out_acc, 2048, {.offset_bytes = 0}, {.page_id = tile, .offset_bytes = 2048});
        }
    }
    noc.async_write_barrier();
}
