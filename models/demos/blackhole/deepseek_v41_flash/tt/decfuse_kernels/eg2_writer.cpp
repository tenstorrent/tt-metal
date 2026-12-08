// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE (tt/fused_engram_gate.py). The ttsim bench kernel of case engram_gate (variant ok),
// clang-formatted (the case copy is the same text).
//
// Fused Engram gate v2 (compact layout), writer.
// Phase 1 end: per compact tile rt, row rt of the 6 partial row-sum tiles (kinds a, b, c x hi, lo; 2 x 64 B each)
//   -> row e % 32 of Z' tile (kind, rt, block e / 32), e = h * NC + c, on the root (cores along the K dimension of the
//   root's sum matmul); after all rows, write barrier and SEM_PART += 1 on the root.
// Root: the gate rows (CB_GROW rows 0..NRT-1, 2 contiguous pieces of NRT x 64 B) multicast (loopback) into CB_GST on
//   all NC cores (one source: no multicast contention), then SEM_GATE = 1 on all cores (one multicast semaphore write).
// Phase 2: out compact tile (rt, d) rows 4t'..4t'+3 -> rows 0..3 of out tile (t, d): 2 x 256 B writes per token (rows
//   4..31 of the [4, D] slabs are padding and are not written).
//
// Compile-time args: 0 T, 1 DPC, 2 NC, 3-5 (compute only), 6+ TensorAccessorArgs of out
// Runtime args:      0 out addr, 1 d0, 2 core index c, 3 root NoC x, 4 root NoC y, 5 is_root,
//                    6-9 multicast rectangle x0, y0, x1, y1 (x0 <= x1, y0 <= y1; given end-to-start on NoC 1)

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#ifdef EG_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define EGZ(n) DeviceZoneScopedN(n)
#else
#define EGZ(n)
#endif

namespace {
constexpr uint32_t CB_ACC = 9, CB_ZP = 10, CB_GROW = 11, CB_GST = 12, CB_OUT = 16;
constexpr uint32_t SEM_PART = 0, SEM_GATE = 1;
constexpr uint32_t DT = 160, T4 = 4096;
FORCE_INLINE uint32_t frow(uint32_t r, uint32_t fc) { return (((r >> 4) * 2 + fc) * 256 + (r & 15) * 16) * 4; }
}  // namespace

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t DPC = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t NRT = (T + 7) / 8;
    constexpr uint32_t NB = (2 * NC + 31) / 32;
    constexpr auto out_args = TensorAccessorArgs<6>();
    const auto oa = TensorAccessor(out_args, get_arg_val<uint32_t>(0), T4);
    const uint32_t d0 = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    const uint32_t rx = get_arg_val<uint32_t>(3), ry = get_arg_val<uint32_t>(4);
    const bool is_root = get_arg_val<uint32_t>(5) != 0;
    const uint32_t mx0 = get_arg_val<uint32_t>(6), my0 = get_arg_val<uint32_t>(7);
    const uint32_t mx1 = get_arg_val<uint32_t>(8), my1 = get_arg_val<uint32_t>(9);
    const auto mcast = [&](uint32_t addr) {
        return noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, addr)
                              : get_noc_multicast_addr(mx1, my1, mx0, my0, addr);
    };

    // ---- phase 1 end: partial rows -> the root's Z'
    {
        EGZ("W_part");
        const uint32_t zp = get_write_ptr(CB_ZP);  // same L1 address on every core (identical CB layout)
        for (uint32_t rt = 0; rt < NRT; ++rt) {
            cb_wait_front(CB_ACC, 6);
            const uint32_t acc = get_read_ptr(CB_ACC);
            for (uint32_t k = 0; k < 3; ++k) {
                for (uint32_t h = 0; h < 2; ++h) {  // h = 0: hi, 1: lo; Z' row index e = h * NC + c
                    const uint32_t e = h * NC + c, src = acc + (k * 2 + h) * T4;
                    const uint32_t dst = zp + ((k * NRT + rt) * NB + e / 32) * T4;
                    noc_async_write(src + frow(rt, 0), get_noc_addr(rx, ry, dst + frow(e % 32, 0)), 64);
                    noc_async_write(src + frow(rt, 1), get_noc_addr(rx, ry, dst + frow(e % 32, 1)), 64);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(CB_ACC, 6);
        }
        noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(SEM_PART)), 1);
    }

    // ---- root: gate rows to every core
    if (is_root) {
        cb_wait_front(CB_GROW, 1);
        EGZ("W_gate");
        const uint32_t g = get_read_ptr(CB_GROW), gst = get_write_ptr(CB_GST);
        noc_async_write_multicast_loopback_src(g, mcast(gst), NRT * 64, NC);
        noc_async_write_multicast_loopback_src(g + 1024, mcast(gst + 1024), NRT * 64, NC);
        noc_async_write_barrier();
        const uint32_t sem = get_semaphore(SEM_GATE);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), 1);
        noc_semaphore_set_multicast_loopback_src(sem, mcast(sem), NC);
        noc_async_write_barrier();
        cb_pop_front(CB_GROW, 1);
    }

    // ---- phase 2: compact rows back to the [T, 1, 4, D] tiles
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        const uint32_t tv = (T - 8 * rt) < 8 ? (T - 8 * rt) : 8;
        for (uint32_t dd = 0; dd < DPC; ++dd) {
            const uint32_t d = d0 + dd;
            cb_wait_front(CB_OUT, 1);
            const uint32_t src = get_read_ptr(CB_OUT);
            for (uint32_t tp = 0; tp < tv; ++tp) {
                const uint64_t dst = oa.get_noc_addr((8 * rt + tp) * DT + d);
                noc_async_write(src + frow(4 * tp, 0), dst, 256);
                noc_async_write(src + frow(4 * tp, 1), dst + 1024, 256);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, 1);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
