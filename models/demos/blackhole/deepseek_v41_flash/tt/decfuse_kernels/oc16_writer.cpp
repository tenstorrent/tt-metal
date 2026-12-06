// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_OWNER_CMP (tt/fused_owner_cmp.py). The ttsim bench kernel of case owner_cmp (variants ok and
// ok_x = OC_EXACT), clang-formatted (the case copy is the same text).
//
// Fused owner-layer compressor tail, 16-core form, writer (writer RISC-V): the norm exchange, then the outputs.
//   1. Z' (CB_ZP, same L1 address on every core): rows 16..31 zeroed here (nobody else writes them); rows 0..15 are
//      written by the 16 cores.
//   2. Row 0 of this core's partial tile (CB_PART: 2 x 64 B, face 0 / face 1 row 0 = the 32 rows' partial sums) is
//      written into row j of Z' on all 16 cores (self included): 32 unicast writes (default; on ttsim 16 cores
//      multicasting to one rectangle serialize on path reservation: 9-13k cycles for 2 multicasts + barrier vs ~2k);
//      OC_EXCH_MCAST: 2 loopback multicasts. After the write barrier every OTHER core's
//      SEM_ARRIVE += 1: 15 unicast atomic increments (default: ttsim has no multicast atomics on Blackhole,
//      tile.cpp "multicast atomics" UnimplementedFunctionality); OC_SEM_MCAST: one multicast atomic increment (device).
//   3. Wait for SEM_ARRIVE == 15 (own row landed with the barrier), then hand Z' to compute (push CB_ZP).
//   4. lat_pre tile j (the clone output) and the RoPE'd tile j to DRAM.
//      Z' rows 16..31 (and face 1 when T <= 16, where only partial rows r < 16 are real) are zeroed locally; row 16 =
//      eps * 512, so E2 @ Z' = S/512 + eps in one matmul.
// OC_EXACT (variant ok_x): steps 1-3 are replaced by the norm core round trip: x tile j (CB_X) is written into slot j
// of the norm core's N_X (N_X spans every core, same L1 address) + SEM_X += 1 there; the norm core writes lat tile j
// into this core's CB_LAT and increments SEM_LAT here; CB_LAT is pushed to compute once SEM_LAT == 1.
// Compile-time args: 0 U, 1 n, 2 (reader only), 3 fp32 bits of eps * 512, 4 NC, 5+ TensorAccessorArgs of lat_pre, out
// Runtime args:      0 lat_pre addr, 1 out addr, 2 j, 3-6 multicast rectangle (x0, y0, x1, y1 with x0 <= x1, y0 <= y1;
//                    given end-to-start on NoC 1), 7 + 2k: NoC x, y of core k = 0..NC-1; OC_EXACT: 7 + 2 NC, 8 + 2 NC =
//                    NoC x, y of the norm core

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#ifdef OC_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define OCZ(n) DeviceZoneScopedN(n)
#else
#define OCZ(n)
#endif

namespace {
constexpr uint32_t CB_PART = 5, CB_ZP = 6, CB_PRE = 15, CB_OUT = 16;
constexpr uint32_t SEM_ARRIVE = 0;
constexpr uint32_t T2 = 2048;
}  // namespace

void kernel_main() {
    constexpr uint32_t NC = get_compile_time_arg_val(4);
    constexpr auto pre_args = TensorAccessorArgs<5>();
    constexpr auto out_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    const auto pa = TensorAccessor(pre_args, get_arg_val<uint32_t>(0), T2);
    const auto oa = TensorAccessor(out_args, get_arg_val<uint32_t>(1), T2);
    const uint32_t j = get_arg_val<uint32_t>(2);
#ifdef OC_EXACT
    {
        constexpr uint32_t CB_X = 2, CB_LAT = 8, N_X = 20, SEM_X = 1, SEM_LAT = 2;
        const uint32_t nx = get_arg_val<uint32_t>(7 + 2 * NC), ny = get_arg_val<uint32_t>(8 + 2 * NC);
        cb_wait_front(CB_X, 1);
        noc_async_write(get_read_ptr(CB_X), get_noc_addr(nx, ny, get_write_ptr(N_X) + j * T2), T2);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEM_X)), 1);
        cb_pop_front(CB_X, 1);
        cb_reserve_back(CB_LAT, 1);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LAT)), 1);
        cb_push_back(CB_LAT, 1);
    }
#else
    const uint32_t mx0 = get_arg_val<uint32_t>(3), my0 = get_arg_val<uint32_t>(4);
    const uint32_t mx1 = get_arg_val<uint32_t>(5), my1 = get_arg_val<uint32_t>(6);
    const auto mcast = [&](uint32_t addr) {
        return noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, addr)
                              : get_noc_multicast_addr(mx1, my1, mx0, my0, addr);
    };

    constexpr uint32_t T = get_compile_time_arg_val(0) * get_compile_time_arg_val(1);
    constexpr uint32_t EPS_W = get_compile_time_arg_val(3);  // fp32 bits of eps * 512
    // T <= 16: only face 0 of a partial row carries real rows (r = 0..15); face 1 of Z' is zeroed here instead
    constexpr uint32_t ZERO_FROM = T <= 16 ? 1024 : 2048;
    cb_reserve_back(CB_ZP, 1);
    const uint32_t zp = get_write_ptr(CB_ZP);
    {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = ZERO_FROM; o < 4096; o += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, zp + o, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zp);
        for (uint32_t c = 0; c < 16; ++c) {
            z[512 + c] = EPS_W;  // row 16 (face 2 / face 3 row 0): S/512 + eps out of the same matmul
            z[768 + c] = EPS_W;
        }
    }

    {
        OCZ("W_part");
        cb_wait_front(CB_PART, 1);
    }
    const uint32_t part = get_read_ptr(CB_PART);
    {
        OCZ("W_rows");
#ifdef OC_EXCH_MCAST
        noc_async_write_multicast_loopback_src(part, mcast(zp + j * 64), 64, NC);
        noc_async_write_multicast_loopback_src(part + 1024, mcast(zp + 1024 + j * 64), 64, NC);
#else
        for (uint32_t k = 0; k < NC; ++k) {
            const uint32_t kx = get_arg_val<uint32_t>(7 + 2 * k), ky = get_arg_val<uint32_t>(8 + 2 * k);
            noc_async_write(part, get_noc_addr(kx, ky, zp + j * 64), 64);
            if constexpr (T > 16) {
                noc_async_write(part + 1024, get_noc_addr(kx, ky, zp + 1024 + j * 64), 64);
            }
        }
#endif
        noc_async_write_barrier();
    }
    const uint32_t sem = get_semaphore(SEM_ARRIVE);
    {
        OCZ("W_inc");
#ifdef OC_SEM_MCAST
        noc_semaphore_inc_multicast(mcast(sem), 1, NC - 1);
#else
        for (uint32_t k = 0; k < NC; ++k) {
            if (k != j) {
                noc_semaphore_inc(
                    get_noc_addr(get_arg_val<uint32_t>(7 + 2 * k), get_arg_val<uint32_t>(8 + 2 * k), sem), 1);
            }
        }
#endif
    }
    cb_pop_front(CB_PART, 1);
    {
        OCZ("W_wait");
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), NC - 1);
    }
    cb_push_back(CB_ZP, 1);
#endif  // OC_EXACT

    cb_wait_front(CB_PRE, 1);
    noc_async_write(get_read_ptr(CB_PRE), pa.get_noc_addr(j), T2);
    cb_wait_front(CB_OUT, 1);
    noc_async_write(get_read_ptr(CB_OUT), oa.get_noc_addr(j), T2);
    noc_async_write_barrier();
    cb_pop_front(CB_PRE, 1);
    cb_pop_front(CB_OUT, 1);
    noc_async_atomic_barrier();
}
