// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Batch-32 LM-head argmax, writer (NCRISC), DFLASH_ARGMAX_FAST (dflash/batched.py _Argmax): as b32_argmax_writer.cpp
// (same results: per row the largest value, ties to the smaller vocabulary index), with the vocabulary over up to the
// whole grid and the reductions shortened:
//   in-tile: each row's best of the 32 columns of the compute's max / column tiles, comparing the column tile index as
//     its FP32 bits (exact non-negative integers: the bits order as the values) and converting the winner only (the
//     per-element soft-float conversion dominated);
//   merge: 8 mergers per row tile (chunks 0 .. 7), merger m rows 4m .. 4m + 3 of every chunk (each chunk sends 8 x 32
//     B), then the leader (chunk 0) the 8 mergers' rows -> the output tile (instead of the leader merging all chunks'
//     32 rows serially).
//
// runtime args: [rt, chunk, leader noc, merger noc x 8] (noc: x << 8 | y); common runtime args: [vals, idx]
// compile-time args: [cb_part, cb_recv, NCH, SEM_M, SEM_L, accessors (vals, idx)]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
inline uint32_t key(uint32_t b) {
    if ((b & 0x7FFFFFFFu) == 0) {
        b = 0;
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// FP32 bits of a non-negative integer below 2^24 -> the integer
inline uint32_t f2u(uint32_t b) {
    if (b == 0) {
        return 0;
    }
    const uint32_t e = (b >> 23) - 127;
    return ((b & 0x7FFFFFu) | 0x800000u) >> (23 - e);
}
}  // namespace

void kernel_main() {
    const uint32_t rt = get_arg_val<uint32_t>(0);
    const uint32_t chunk = get_arg_val<uint32_t>(1);
    const uint32_t leader = get_arg_val<uint32_t>(2);
    const uint32_t vals_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(1);
    constexpr uint32_t NCH = get_compile_time_arg_val(2);
    constexpr uint32_t SEM_M = get_compile_time_arg_val(3);
    constexpr uint32_t SEM_L = get_compile_time_arg_val(4);
    constexpr auto v_args = TensorAccessorArgs<5>();
    constexpr auto i_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr uint32_t ftile = 4096;  // FP32 tile
    constexpr uint32_t NM = 8;        // mergers per row tile
    constexpr uint32_t RPM = 32 / NM;  // rows per merger
    constexpr uint32_t MS = RPM * 8;   // bytes per (chunk, merger): RPM rows x (value bits, index)
    static_assert(NCH >= NM);
    const auto s_v = TensorAccessor(v_args, vals_addr, ftile);
    const auto s_i = TensorAccessor(i_args, idx_addr, ftile);

    cb_reserve_back(cb_recv, 1);
    // [merger slots NCH x MS | leader slots NM x MS | own rows 32 x 8 | 2 output tiles]
    const uint32_t recv = get_write_ptr(cb_recv);
    const uint32_t lrecv = recv + NCH * MS;
    const uint32_t mine = lrecv + NM * MS;
    const uint32_t vt = mine + 256, it = vt + ftile;
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mine);

    cb_wait_front(cb_part, 2);
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* M = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_part));
    const volatile tt_l1_ptr uint32_t* I = M + ftile / 4;
    for (uint32_t r = 0; r < 32; ++r) {
        uint32_t bk = 0, bb = 0, bi = 0xFFFFFFFFu, bj = 0;
        const uint32_t row = (r / 16) * 2 * 256 + (r % 16) * 16;
        for (uint32_t h = 0; h < 2; ++h) {  // (the row's two faces, 16 contiguous elements each)
            const uint32_t o0 = row + h * 256;
            for (uint32_t q = 0; q < 16; ++q) {
                const uint32_t b = M[o0 + q], k = key(b);
                if (k < bk) {
                    continue;
                }
                const uint32_t ib = I[o0 + q], j = h * 16 + q;
                if (k > bk || ib < bi || (ib == bi && j < bj)) {
                    bk = k;
                    bb = b;
                    bi = ib;
                    bj = j;
                }
            }
        }
        out[2 * r] = bb;
        out[2 * r + 1] = f2u(bi) * 32 + bj;
    }
    cb_pop_front(cb_part, 2);
    for (uint32_t m = 0; m < NM; ++m) {
        const uint32_t n = get_arg_val<uint32_t>(3 + m);
        noc_async_write(mine + m * MS, get_noc_addr(n >> 8, n & 0xFF, recv + chunk * MS), MS);
    }
    noc_async_write_barrier();
    for (uint32_t m = 0; m < NM; ++m) {
        const uint32_t n = get_arg_val<uint32_t>(3 + m);
        noc_semaphore_inc(get_noc_addr(n >> 8, n & 0xFF, get_semaphore(SEM_M)), 1);
    }
    noc_async_atomic_barrier();
    if (chunk >= NM) {
        return;
    }
    // merger `chunk`: its RPM rows over the NCH chunks -> the leader
    {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_M));
        noc_semaphore_wait(sem, NCH);
        noc_semaphore_set(sem, 0);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv);
        for (uint32_t r = 0; r < RPM; ++r) {
            uint32_t bk = 0, bb = 0, bi = 0xFFFFFFFFu;
            for (uint32_t c = 0; c < NCH; ++c) {
                const uint32_t b = in[c * (MS / 4) + 2 * r], idx = in[c * (MS / 4) + 2 * r + 1], k = key(b);
                if (k > bk || (k == bk && idx < bi)) {
                    bk = k;
                    bb = b;
                    bi = idx;
                }
            }
            out[2 * r] = bb;  // (own rows no longer needed: reused as the merger's result)
            out[2 * r + 1] = bi;
        }
        const uint32_t lx = leader >> 8, ly = leader & 0xFF;
        noc_async_write(mine, get_noc_addr(lx, ly, lrecv + chunk * MS), MS);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(lx, ly, get_semaphore(SEM_L)), 1);
        noc_async_atomic_barrier();
    }
    if (chunk != 0) {
        return;
    }
    volatile tt_l1_ptr uint32_t* seml = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_L));
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0; z < 2 * ftile; z += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, vt + z, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    noc_semaphore_wait(seml, NM);
    noc_semaphore_set(seml, 0);
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lrecv);
    volatile tt_l1_ptr uint32_t* V = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vt);
#ifdef ARGMAX_PACKED
    volatile tt_l1_ptr float* X = reinterpret_cast<volatile tt_l1_ptr float*>(vt) + 1;  // (column 1 of vals)
#else
    volatile tt_l1_ptr float* X = reinterpret_cast<volatile tt_l1_ptr float*>(it);
#endif
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t o = (r / 16) * 2 * 256 + (r % 16) * 16;  // element (r, 0)
        V[o] = in[2 * r];  // (merger m's rows at lrecv + m * MS: row r = 4m + i at word 2r)
        X[o] = static_cast<float>(in[2 * r + 1]);
    }
    noc_async_write(vt, s_v.get_noc_addr(rt), ftile);
#ifndef ARGMAX_PACKED
    noc_async_write(it, s_i.get_noc_addr(rt), ftile);
#endif
    noc_async_write_barrier();
}
