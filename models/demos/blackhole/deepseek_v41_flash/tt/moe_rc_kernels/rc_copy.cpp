// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// DSV41_MOE_RC weight build (tt/moe_rc.py::copy_slots): copies whole expert slots between two prepared moe_compute
// weight tensors of one chip, [outer, 1, E, rows, 128] bfp4 TILE, HEIGHT_SHARDED over the DRAM banks. The block of one
// (outer, slot) is CHUNK consecutive tiles inside one bank shard, so it moves as contiguous pieces. The (source slot,
// destination slot) pairs are per chip: a uint32 page [NP, s0, d0, s1, d1, ...] of a mesh-sharded tensor. Pure data
// movement: the copied tiles are bit-identical to the source.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t E_SRC = get_compile_time_arg_val(1);
    constexpr uint32_t E_DST = get_compile_time_arg_val(2);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(3);  // tiles of one (outer, slot) block
    constexpr uint32_t PAGE = get_compile_time_arg_val(4);   // tile bytes
    constexpr uint32_t PIECE = get_compile_time_arg_val(5);  // tiles per L1 piece
    constexpr uint32_t PR_BYTES = get_compile_time_arg_val(6);
    constexpr auto src_args = TensorAccessorArgs<7>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto pr_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    const uint32_t o0 = get_arg_val<uint32_t>(0);
    const uint32_t o1 = get_arg_val<uint32_t>(1);

    Noc noc;
    const auto srcA = TensorAccessor(src_args, get_common_arg_val<uint32_t>(0), PAGE);
    const auto dstA = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(1), PAGE);
    const auto prA = TensorAccessor(pr_args, get_common_arg_val<uint32_t>(2), PR_BYTES);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    noc.async_read(prA, cb, PR_BYTES, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* pr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    const uint32_t np = pr[0];
    constexpr uint32_t BUF = PR_BYTES;
    for (uint32_t o = o0; o < o1; ++o) {
        for (uint32_t p = 0; p < np; ++p) {
            const uint32_t s = pr[1 + 2 * p], d = pr[2 + 2 * p];
            const uint32_t sp = (o * E_SRC + s) * CHUNK, dp = (o * E_DST + d) * CHUNK;
            for (uint32_t q = 0; q < CHUNK; q += PIECE) {
                const uint32_t n = (CHUNK - q < PIECE) ? CHUNK - q : PIECE;
                noc.async_read(srcA, cb, n * PAGE, {.page_id = sp + q, .offset_bytes = 0}, {.offset_bytes = BUF});
                noc.async_read_barrier();
                noc.async_write(cb, dstA, n * PAGE, {.offset_bytes = BUF}, {.page_id = dp + q, .offset_bytes = 0});
                noc.async_write_barrier();
            }
        }
    }
}
