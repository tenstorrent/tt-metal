// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify sampler, local half (DSV41_HEAD_ARGPACK): row-wise argmax of this mesh column's fp32 TILE logits [1,1,T,V] (one tile row,
// T <= 32) and the (max, index) pair tile [1,1,T,64] fp32 TILE (row u = [max, 0 x 31, float(index), 0 x 31], rows >= T zero), i.e.
// to_layout + argmax + gather + typecast + concat + tilize of the stock sampler in one program, read from the tiles (no untilize).
// Core c scans tile columns [j0, j0 + nt) of every row in index order; row u's C partials are reduced in core order by core u. Both
// data-movement RISCs of a core run this kernel (NR = 2): RISC P scans and reduces the rows u with u % NR == P, RISC 0 reads the tiles. The
// order is ttnn.argmax's (argmax_float32_greater: first index of the maximum, +0 == -0, NaN above every number, NaNs equal), as an
// unsigned compare of order keys: the same index as one sequential scan.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

namespace {
constexpr uint32_t NEG_INF_BITS = 0xFF800000u;

// argmax_float32_greater(a, b) == (key(a) > key(b)): numbers keep their order, both zeros map to one key, every NaN to the top key
inline uint32_t key(uint32_t x) {
    const uint32_t m2 = x << 1;
    if (m2 - 1u >= 0xFF000000u) {  // +-0 (m2 == 0) or NaN (m2 > 0xFF000000); +-inf (m2 == 0xFF000000) is a number
        return m2 ? 0xFFFFFFFFu : 0x80000000u;
    }
    return x ^ ((uint32_t)((int32_t)x >> 31) | 0x80000000u);
}

inline uint32_t u32_to_f32_bits(uint32_t v) {  // exact for v < 2^24 (vocabulary indices)
    if (v == 0) {
        return 0;
    }
    uint32_t e = 31 - __builtin_clz(v);
    return ((127 + e) << 23) | ((v << (23 - e)) & 0x7FFFFFu);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);    // NT_MAX fp32 tiles
    constexpr uint32_t cb_part = get_compile_time_arg_val(1);  // C slots of 16 B: (value bits, index); slot c written by core c
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);   // 2048 B zeros + the two 64 B row pieces
    constexpr uint32_t C = get_compile_time_arg_val(3);
    constexpr uint32_t T = get_compile_time_arg_val(4);
    constexpr uint32_t NR = get_compile_time_arg_val(5);  // RISCs per core running this kernel
    constexpr uint32_t P = get_compile_time_arg_val(6);   // this RISC's rows: u % NR == P
    constexpr auto in_args = TensorAccessorArgs<7>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE = 4096;

    const uint32_t c = get_arg_val<uint32_t>(0);
    const uint32_t j0 = get_arg_val<uint32_t>(1);
    const uint32_t nt = get_arg_val<uint32_t>(2);
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    // common args 2 .. 2 + 2 T: NOC x / y of reducer core u

    Noc noc;
    const auto in_acc = TensorAccessor(in_args, in_addr, TILE);
    const auto out_acc = TensorAccessor(out_args, out_addr, TILE);
    experimental::CB cbin(cb_in), cbpart(cb_part), cbout(cb_out);
    cbpart.reserve_back(1);
    cbout.reserve_back(1);
    const uint32_t part_base = cbpart.get_write_ptr();
    const uint32_t sem_addr = get_semaphore(0);

    if constexpr (P == 0) {
        cbin.reserve_back(1);
        for (uint32_t t = 0; t < nt; ++t) {
            noc.async_read(in_acc, cbin, TILE, {.page_id = j0 + t, .offset_bytes = 0}, {.offset_bytes = t * TILE});
        }
        noc.async_read_barrier();
        cbin.push_back(1);
    }
    cbin.wait_front(1);
    // staging for the T partials this core sends: 16 B per row after the 2176 B of output scratch (both RISCs stage disjoint rows)
    const uint32_t stage = cbout.get_write_ptr() + 2304;
    asm volatile("" ::: "memory");  // the scan reads the tiles through a plain pointer: no load may move above the wait
    const uint32_t* v = reinterpret_cast<const uint32_t*>(cbin.get_read_ptr());

    for (uint32_t u = P; u < T; u += NR) {
        // row u of tile t: face (u / 16) * 2 (columns 0..15) then face (u / 16) * 2 + 1 (columns 16..31), 16 words each
        const uint32_t r0 = ((u >> 4) << 9) + ((u & 15) << 4);
        uint32_t bk = key(NEG_INF_BITS), bv = NEG_INF_BITS, bi = 0;
        for (uint32_t t = 0; t < nt; ++t) {
            const uint32_t* row = v + t * 1024 + r0;
            const uint32_t i0 = (j0 + t) << 5;
#pragma GCC unroll 16
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t x = row[i];
                const uint32_t k = key(x);
                if (k > bk) {
                    bk = k;
                    bv = x;
                    bi = i0 + i;
                }
            }
#pragma GCC unroll 16
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t x = row[256 + i];
                const uint32_t k = key(x);
                if (k > bk) {
                    bk = k;
                    bv = x;
                    bi = i0 + 16 + i;
                }
            }
        }
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + u * 16);
        s[0] = bv;
        s[1] = bi;
        if (u == c) {
            volatile tt_l1_ptr uint32_t* mine = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(part_base + c * 16);
            mine[0] = bv;
            mine[1] = bi;
        } else {
            noc_async_write(
                stage + u * 16,
                get_noc_addr(get_common_arg_val<uint32_t>(2 + 2 * u), get_common_arg_val<uint32_t>(3 + 2 * u), part_base + c * 16),
                16);
        }
    }
    noc_async_write_barrier();
    for (uint32_t u = P; u < T; u += NR) {
        if (u != c) {
            noc_semaphore_inc(
                get_noc_addr(get_common_arg_val<uint32_t>(2 + 2 * u), get_common_arg_val<uint32_t>(3 + 2 * u), sem_addr), 1);
        }
    }
    noc_async_atomic_barrier();
    if (c >= T || c % NR != P) {
        return;
    }

    // core u = c reduces row u
    const uint32_t u = c;
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    noc_semaphore_wait(sem, C - 1);
    *sem = 0;
    uint32_t bk = key(NEG_INF_BITS), bv = NEG_INF_BITS, bi = 0;
    for (uint32_t k = 0; k < C; ++k) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(part_base + k * 16);
        const uint32_t pv = p[0];
        const uint32_t pk = key(pv);
        if (pk > bk) {
            bk = pk;
            bv = pv;
            bi = p[1];
        }
    }

    // scratch: bytes [0, 2048) zeros, [2048, 2112) the max row piece, [2112, 2176) the index row piece
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbout.get_write_ptr());
    for (uint32_t i = 0; i < 544; ++i) {
        o[i] = 0;
    }
    o[512] = bv;
    o[528] = u32_to_f32_bits(bi);
    // fp32 tile: face f = (row / 16) * 2 + (col / 16) of 1024 B, 64 B per face row
    const uint32_t row_off = ((u >> 4) << 11) + ((u & 15) << 6);
    for (uint32_t tile = 0; tile < 2; ++tile) {
        noc.async_write(cbout, out_acc, 64, {.offset_bytes = 2048 + tile * 64}, {.page_id = tile, .offset_bytes = row_off});
        noc.async_write(cbout, out_acc, 64, {.offset_bytes = 0}, {.page_id = tile, .offset_bytes = row_off + 1024});
    }
    if (u == 0) {
        // padding rows T .. 31 of both tiles: the tails of faces 0 / 1 and faces 2 / 3 whole (T <= 16), or the tails of faces 2 / 3
        for (uint32_t tile = 0; tile < 2; ++tile) {
            if constexpr (T < 16) {
                noc.async_write(cbout, out_acc, (16 - T) * 64, {.offset_bytes = 0}, {.page_id = tile, .offset_bytes = T * 64});
                noc.async_write(
                    cbout, out_acc, (16 - T) * 64, {.offset_bytes = 0}, {.page_id = tile, .offset_bytes = 1024 + T * 64});
                noc.async_write(cbout, out_acc, 2048, {.offset_bytes = 0}, {.page_id = tile, .offset_bytes = 2048});
            } else if constexpr (T < 32) {
                noc.async_write(
                    cbout, out_acc, (32 - T) * 64, {.offset_bytes = 0}, {.page_id = tile, .offset_bytes = 2048 + (T - 16) * 64});
                noc.async_write(
                    cbout, out_acc, (32 - T) * 64, {.offset_bytes = 0}, {.page_id = tile, .offset_bytes = 3072 + (T - 16) * 64});
            }
        }
    }
    noc.async_write_barrier();
}
