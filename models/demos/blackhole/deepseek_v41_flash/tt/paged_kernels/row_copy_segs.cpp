// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Raw row copy into SEVERAL destination tensors with one launch (tier restore of the key slots, tt/tier_io.py
// DSV41_TIER_IO_RESTORE=sharded): row i of the staging goes to row ids[ids_c0 + i] of the destination of its segment,
// bytes as they are (0xFFFFFFFF = skip: other mesh rows, padding rows).
//   src   ROW_MAJOR, pages of SRC_B bytes (SRC_B = k x ROW_B: row i = bytes [(i % k) ROW_B, (i % k + 1) ROW_B) of page
//   i / k): the staging tensor, rows [0, N), segment s = rows [seg_start[s], seg_start[s + 1]) ids   uint32 ROW_MAJOR
//   [1, NT] (one page of NT * 4 bytes), read from element ids_c0 on (ids_c0 % 16 == 0: 64-byte aligned) dst_s pages of
//   DST_B bytes (DST_B = k * ROW_B), the same layout (interleaved DRAM) for every segment: one accessor, one address
//   per segment (common runtime args)
// Common runtime args: 0 src, 1 ids, 2 ids_c0, 3 .. 3 + NSEG - 1 the dst addresses, 3 + NSEG .. 3 + 2 NSEG - 1 the
// segment starts. Rows i with i % NCORES == core (runtime arg 0) are handled by core ``core``, G rows in flight (as
// row_copy_raw_v2.cpp).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t NCORES = get_compile_time_arg_val(1);
    constexpr uint32_t cb_id = get_compile_time_arg_val(2);
    constexpr uint32_t ROW_B = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t NT = get_compile_time_arg_val(5);
    constexpr uint32_t DST_B = get_compile_time_arg_val(6);
    constexpr uint32_t NSEG = get_compile_time_arg_val(7);
    constexpr uint32_t SRC_B = get_compile_time_arg_val(8);
    constexpr uint32_t PERIOD =
        get_compile_time_arg_val(9);  // 0: the segments are runs of rows; P > 0: row i is in the segment of row i % P
                                      // (blocks of P rows, each [seg 0 | seg 1 | ..])
    constexpr uint32_t K = DST_B / ROW_B;
    constexpr uint32_t KS = SRC_B / ROW_B;
    constexpr auto src_args = TensorAccessorArgs<10>();
    constexpr auto ids_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr uint32_t IDS_B = ((N * 4 + 63) / 64) * 64;

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t a_src = get_common_arg_val<uint32_t>(0), a_ids = get_common_arg_val<uint32_t>(1),
                   ids_c0 = get_common_arg_val<uint32_t>(2);
    Noc noc;
    const auto src_acc = TensorAccessor(src_args, a_src, SRC_B);
    const auto ids_acc = TensorAccessor(ids_args, a_ids, NT * 4);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    noc.async_read(ids_acc, cb, N * 4, {.page_id = 0, .offset_bytes = ids_c0 * 4}, {.offset_bytes = 0});
    noc.async_read_barrier();
    for (uint32_t i0 = core; i0 < N; i0 += NCORES * G) {
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && ids[i] != 0xFFFFFFFFu) {
                noc.async_read(
                    src_acc,
                    cb,
                    ROW_B,
                    {.page_id = i / KS, .offset_bytes = (i % KS) * ROW_B},
                    {.offset_bytes = IDS_B + g * ROW_B});
            }
        }
        noc.async_read_barrier();
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && ids[i] != 0xFFFFFFFFu) {
                uint32_t s = 0;
                const uint32_t m = (PERIOD == 0) ? i : (i % PERIOD);
                while (s + 1 < NSEG && m >= get_common_arg_val<uint32_t>(3 + NSEG + s + 1)) {
                    ++s;
                }
                const auto dst_acc = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(3 + s), DST_B);
                const uint32_t id = ids[i];
                noc.async_write(
                    cb,
                    dst_acc,
                    ROW_B,
                    {.offset_bytes = IDS_B + g * ROW_B},
                    {.page_id = id / K, .offset_bytes = (id % K) * ROW_B});
            }
        }
        noc.async_write_barrier();
    }
}
