// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// fz_sdpa DRAM read microbenchmark (no compute): per core one of
//   MODE 0: the sparse SDPA key gather, 128 rows of 512 B named by the core's slice of its index row;
//   MODE 1: one big page of PB bytes of an interleaved DRAM tensor (page id from the runtime args);
//   MODE 2: NT tile pages of 1088 B (bfp8_b) of an interleaved DRAM tensor, page ids [p0, p0 + NT).
// Built for both data movers: SEL 0 = first half of the work, SEL 1 = second half. REPS repetitions, each closed by a
// barrier.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t TOPK = get_compile_time_arg_val(0);
    constexpr uint32_t REPS = get_compile_time_arg_val(1);
    constexpr uint32_t SEL = get_compile_time_arg_val(2);
    constexpr uint32_t CB_DST = get_compile_time_arg_val(3);
    constexpr uint32_t CB_IDX = get_compile_time_arg_val(4);
    constexpr uint32_t PB = get_compile_time_arg_val(5);
    constexpr uint32_t NT = get_compile_time_arg_val(6);
    constexpr uint32_t ROWB = 512, TB = 1088, KROWS = 128;
    constexpr auto kv_args = TensorAccessorArgs<7, 4>();
    constexpr auto idx_args =
        TensorAccessorArgs<kv_args.next_compile_time_args_offset(), kv_args.next_common_runtime_args_offset()>();
    constexpr auto big_args =
        TensorAccessorArgs<idx_args.next_compile_time_args_offset(), idx_args.next_common_runtime_args_offset()>();
    constexpr auto til_args =
        TensorAccessorArgs<big_args.next_compile_time_args_offset(), big_args.next_common_runtime_args_offset()>();
    const uint32_t mode = get_arg_val<uint32_t>(0);
    const uint32_t row = get_arg_val<uint32_t>(1);
    const uint32_t base = get_arg_val<uint32_t>(2);
    const uint32_t page = get_arg_val<uint32_t>(3);
    Noc noc;
    experimental::CB dst(CB_DST), idxcb(CB_IDX);
    const UnicastEndpoint local_l1;
    dst.reserve_back(1);
    const uint32_t dst_l1 = dst.get_write_ptr();
    if (mode == 0) {
        const auto kv = TensorAccessor(kv_args, get_common_arg_val<uint32_t>(0));
        const auto idx = TensorAccessor(idx_args, get_common_arg_val<uint32_t>(1));
        idxcb.reserve_back(1);
        volatile tt_l1_ptr uint32_t* ip = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idxcb.get_write_ptr());
        noc.async_read(idx, idxcb, TOPK * 4, {.page_id = row}, {.offset_bytes = 0});
        noc.async_read_barrier();
        constexpr uint32_t lo = SEL == 1 ? KROWS / 2 : 0, hi = SEL == 0 ? KROWS / 2 : KROWS;
        for (uint32_t r = 0; r < REPS; ++r) {
            for (uint32_t i = lo; i < hi; ++i) {
                noc.async_read(kv, local_l1, ROWB, {.page_id = ip[base + i]}, {.addr = dst_l1 + i * ROWB});
            }
            noc.async_read_barrier();
        }
    } else if (mode == 1) {
        const auto big = TensorAccessor(big_args, get_common_arg_val<uint32_t>(2), PB);
        constexpr uint32_t H = PB / 2;
        constexpr uint32_t PIECE = 8192;
        for (uint32_t r = 0; r < REPS; ++r) {
            for (uint32_t o = SEL * H; o < (SEL + 1) * H; o += PIECE) {
                const uint32_t n = (SEL + 1) * H - o < PIECE ? (SEL + 1) * H - o : PIECE;
                noc.async_read(big, local_l1, n, {.page_id = page, .offset_bytes = o}, {.addr = dst_l1 + o});
            }
            noc.async_read_barrier();
        }
    } else {
        const auto til = TensorAccessor(til_args, get_common_arg_val<uint32_t>(3), TB);
        constexpr uint32_t lo = SEL == 1 ? NT / 2 : 0, hi = SEL == 0 ? NT / 2 : NT;
        for (uint32_t r = 0; r < REPS; ++r) {
            for (uint32_t i = lo; i < hi; ++i) {
                noc.async_read(til, local_l1, TB, {.page_id = page + i}, {.addr = dst_l1 + i * TB});
            }
            noc.async_read_barrier();
        }
    }
}
