// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// DSV41_RFL_AGPUSH (tt/ag_push.py): consumer half of a push-gather that stands in for all_gather_async(dim=3,
// cluster_axis=1). The push (qp_comm.cpp) left every source column's NR pages (tiles or rows of PB bytes, RP pages per
// landing page) at landing page c * NP + p. Each core of this program waits for the 8 monotonic per-source flags
// (target = its launch counter + NP), then writes its share of the output pages exactly as all_gather_async lays them
// out:
//   MODE 0 (TILE): output page o = tile (tr, j) of [TR x 8N] tiles <- source c = j / N, tile tr * N + j % N
//   MODE 1 (ROW_MAJOR): output row o (8 PB bytes) <- source c row o at byte c * PB
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);     // landing pages per source
    constexpr uint32_t RP = get_compile_time_arg_val(2);     // source pages per landing page
    constexpr uint32_t PB = get_compile_time_arg_val(3);     // source page bytes
    constexpr uint32_t MODE = get_compile_time_arg_val(4);   // 0 TILE, 1 ROW_MAJOR
    constexpr uint32_t N = get_compile_time_arg_val(5);      // TILE: tile columns per source
    constexpr uint32_t BATCH = get_compile_time_arg_val(6);  // TILE: output pages in flight per core
    constexpr auto l_args = TensorAccessorArgs<7>();
    constexpr auto o_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
    const uint32_t o0 = get_arg_val<uint32_t>(0), on = get_arg_val<uint32_t>(1);
    const uint32_t fx = get_arg_val<uint32_t>(2), fy = get_arg_val<uint32_t>(3);
    // args 4..11: the 8 flag addresses, 12: launch counter address
    const uint32_t a_l = get_common_arg_val<uint32_t>(0), a_o = get_common_arg_val<uint32_t>(1);
    const auto l_acc = TensorAccessor(l_args, a_l, RP * PB);
    const auto o_acc = TensorAccessor(o_args, a_o, MODE == 0 ? PB : 8 * PB);
    const uint32_t base = get_write_ptr(cb_id);
    constexpr uint32_t BUF = MODE == 0 ? BATCH * PB : 8 * PB;
    const uint32_t scr = base + BUF;
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(12));
    const uint32_t target = *cnt + NP;
    *cnt = target;
    {
        DeviceZoneScopedN("AGW_WAIT");
        bool done;
        do {
            for (uint32_t c = 0; c < 8; ++c) {
                noc_async_read(get_noc_addr(fx, fy, get_arg_val<uint32_t>(4 + c)), scr + 16 * c, 4);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            done = true;
            for (uint32_t c = 0; c < 8; ++c) {
                done &= ((int32_t)(*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + 16 * c) - target) >= 0);
            }
        } while (!done);
    }
    DeviceZoneScopedN("AGW_COPY");
    if constexpr (MODE == 0) {
        for (uint32_t b0 = 0; b0 < on; b0 += BATCH) {
            const uint32_t nb = (on - b0) < BATCH ? (on - b0) : BATCH;
            for (uint32_t q = 0; q < nb; ++q) {
                const uint32_t o = o0 + b0 + q;
                const uint32_t tr = o / (8 * N), j = o % (8 * N);
                const uint32_t c = j / N, i = tr * N + j % N;
                noc_async_read(l_acc.get_noc_addr(c * NP + i / RP, (i % RP) * PB), base + q * PB, PB);
            }
            noc_async_read_barrier();
            for (uint32_t q = 0; q < nb; ++q) {
                noc_async_write(base + q * PB, o_acc.get_noc_addr(o0 + b0 + q), PB);
            }
            noc_async_write_barrier();
        }
    } else {
        for (uint32_t r = o0; r < o0 + on; ++r) {
            for (uint32_t c = 0; c < 8; ++c) {
                noc_async_read(l_acc.get_noc_addr(c * NP + r / RP, (r % RP) * PB), base + c * PB, PB);
            }
            noc_async_read_barrier();
            noc_async_write(base, o_acc.get_noc_addr(r), 8 * PB);
            noc_async_write_barrier();
        }
    }
}
