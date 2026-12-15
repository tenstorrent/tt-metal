// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// draft_merge / pack (D-749 R1): one chip's top-16 (the output of ttnn.topk: values bf16 TILE [1, 1, n, 16], LOCAL ids
// uint16 TILE) -> the row-major payload of the ONE collective of the device merge: [1, 1, n, 32] fp32-typed words,
// word j = the value of candidate j as fp32 BITS (bf16 << 16: exact), word 16 + j = its local id (uint32). The
// stock pack is 5 ops (typecast, add base, typecast, concat, to_layout); the global id is NOT built here: the merge
// kernel knows the chip of every gathered block (chip-major), so no per-chip constant is needed at pack time.
//
// Single-core data-movement program, no compute kernel. A 32 x 32 tile stores its first 16 columns in face 0 (rows
// 0..15) and face 2 (rows 16..31): element (r, c < 16) of a 16-bit tile is at (r >> 4) * 512 + (r & 15) * 16 + c.
// Compile-time args: 0 n, then TensorAccessorArgs of vals, ids, out. Runtime args: 0..2 buffer addresses.
// -DDP_MUTANT=1: the value is not shifted into the fp32 high half (the audit mutant: the merge sees denormals).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef DP_MUTANT
#define DP_MUTANT 0
#endif

namespace {
constexpr uint32_t cb_scratch = 0;
constexpr uint32_t l1_align = 64;
constexpr uint32_t topk = 16, tile_bytes = 2048, out_page = 2 * topk * 4;

FORCE_INLINE uint32_t tile_off(uint32_t r, uint32_t c) { return ((r >> 4) << 9) + ((r & 15) << 4) + c; }
}  // namespace

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr auto v_args = TensorAccessorArgs<1>();
    constexpr auto i_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    static_assert(n >= 1 && n <= 32, "one row tile: n <= 32 rows");

    const auto vals = TensorAccessor(v_args, get_arg_val<uint32_t>(0));
    const auto ids = TensorAccessor(i_args, get_arg_val<uint32_t>(1));
    const auto out = TensorAccessor(o_args, get_arg_val<uint32_t>(2));
    const Noc noc;

    constexpr uint32_t o_v = 0, o_i = o_v + tile_bytes, o_out = o_i + tile_bytes;
    constexpr uint32_t scratch_bytes = o_out + n * out_page;
    CircularBuffer cb(cb_scratch);
    cb.reserve_back(1);
    const uint32_t base = (cb.get_write_ptr() + l1_align - 1) & ~(l1_align - 1);

    noc.async_read(
        vals, CoreLocalMem<uint32_t>(base + o_v), tile_bytes, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(
        ids, CoreLocalMem<uint32_t>(base + o_i), tile_bytes, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();

    const CoreLocalMem<volatile uint16_t> vw(base + o_v), iw(base + o_i);
    const CoreLocalMem<volatile uint32_t> ow(base + o_out);
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t j = 0; j < topk; ++j) {
            const uint32_t o = tile_off(r, j);
#if DP_MUTANT == 1
            ow[r * 2 * topk + j] = (uint32_t)vw[o];
#else
            ow[r * 2 * topk + j] = ((uint32_t)vw[o]) << 16;
#endif
            ow[r * 2 * topk + topk + j] = (uint32_t)iw[o];
        }
    }
    for (uint32_t r = 0; r < n; ++r) {
        noc.async_write(
            CoreLocalMem<uint32_t>(base + o_out + r * out_page),
            out,
            out_page,
            {.offset_bytes = 0},
            {.page_id = r, .offset_bytes = 0});
    }
    noc.async_write_barrier();
}
