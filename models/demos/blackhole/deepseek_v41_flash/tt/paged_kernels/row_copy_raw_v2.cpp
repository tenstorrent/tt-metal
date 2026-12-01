// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Raw row copy (zero-conversion two-node restore, tt/two_node_zc_writer.py):  dst[ids[i] + base] = src[i]  for i in [0,
// N), bytes as they are.
//   src   [N, ROW_B] ROW_MAJOR (any dtype; page = 1 row = ROW_B bytes): the staging tensor the host filled on CQ1
//   ids   uint32 ROW_MAJOR [1, NT] (one page of NT * 4 bytes): destination row of every source row; 0xFFFFFFFF = skip
//   this row (other mesh rows)
// One call copies the rows [c0, c0 + N) (runtime arg c0): the ids of one call must fit in L1, so the host splits large
// restores into calls.
//   dst   pages of DST_B bytes (DST_B = k * ROW_B): ROW_MAJOR rows (the fp8 pool: 512 B) or TILE pages (2048 B bf16
//   tiles of the carried halo / key-slab
//         tensors); id = dst_page * (DST_B / ROW_B) + quarter: the source row goes to byte offset quarter * ROW_B of
//         that page
// Rows i with i % NCORES == core are handled by core ``core`` (runtime arg 0), G rows in flight.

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
    constexpr uint32_t K = DST_B / ROW_B;
    constexpr auto src_args = TensorAccessorArgs<7>();
    constexpr auto ids_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr uint32_t IDS_B = ((N * 4 + 63) / 64) * 64;

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t a_src = get_common_arg_val<uint32_t>(0), a_ids = get_common_arg_val<uint32_t>(1),
                   a_dst = get_common_arg_val<uint32_t>(2), base_off = get_common_arg_val<uint32_t>(3),
                   c0 = get_common_arg_val<uint32_t>(4);
    Noc noc;
    const auto src_acc = TensorAccessor(src_args, a_src, ROW_B);
    const auto ids_acc = TensorAccessor(ids_args, a_ids, NT * 4);
    const auto dst_acc = TensorAccessor(dst_args, a_dst, DST_B);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    noc.async_read(ids_acc, cb, N * 4, {.page_id = 0, .offset_bytes = c0 * 4}, {.offset_bytes = 0});
    noc.async_read_barrier();
    for (uint32_t i0 = core; i0 < N; i0 += NCORES * G) {
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && ids[i] != 0xFFFFFFFFu) {
                noc.async_read(
                    src_acc, cb, ROW_B, {.page_id = c0 + i, .offset_bytes = 0}, {.offset_bytes = IDS_B + g * ROW_B});
            }
        }
        noc.async_read_barrier();
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && ids[i] != 0xFFFFFFFFu) {
                const uint32_t id = ids[i] + base_off;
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
