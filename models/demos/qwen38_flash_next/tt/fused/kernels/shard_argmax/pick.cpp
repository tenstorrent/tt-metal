// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 of 2 of the shard argmax (tt/shard_argmax.py, TEN-152): the global pick from the all-gathered stage-1 tiles.
// After upstream's models/demos/blackhole/qwen36/tt/kernels/argmax_shard_pick.cpp (atupe/qwen38-glx-mtp 9a1ead4bcd),
// with one output form: the ids row this model's token ids take (Qwen38FlashNextModel._token_ids: uint32 ROW_MAJOR
// [1, R], one page of R * 4 bytes), in place of upstream's LANES / ROWS modes and its pruned-vocab remap.
//
// Input : [1,1,32,32*D] uint32 TILE; tile column d is chip d's stage-1 tile (row r: lane 0 = order value of the row
//         max on vocab shard d, lane 1 = its local column).
// Output: uint32 ROW_MAJOR [1, R]: word r = row r's id.
// Per row: the chip with the strictly greatest order value, scanning d upward, so the lowest chip (whose ids are all
// lower) wins a tie; id = d * SHARD + its local column. Together with stage 1 this is torch.argmax over the whole
// vocab row: the lowest id among the maxima.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t R = get_compile_time_arg_val(0);
constexpr uint32_t D = get_compile_time_arg_val(1);      // chips (vocab shards) of the row
constexpr uint32_t SHARD = get_compile_time_arg_val(2);  // vocab ids per chip
constexpr uint32_t CB_IN = get_compile_time_arg_val(3);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(4);

static_assert(R >= 1 && R <= 32, "one tile row of rows");
static_assert(R % 4 == 0, "the ids page is written whole: R * 4 bytes, a multiple of the 16 B NOC write alignment");

constexpr uint32_t IN_ROW_BYTES = 16 * 4;  // one uint32 face row
constexpr uint32_t IN_FACE_BYTES = 16 * IN_ROW_BYTES;
constexpr uint32_t STAGE_BYTES = 2 * IN_FACE_BYTES;  // per chip: face 0 rows, then face 2 rows
constexpr uint32_t RA = R < 16 ? R : 16;             // rows in face 0
constexpr uint32_t RB = R > 16 ? R - 16 : 0;         // rows in face 2

FORCE_INLINE uint32_t align64(uint32_t a) { return (a + 63u) & ~63u; }

FORCE_INLINE uint32_t row_off(uint32_t r) {
    return r < 16 ? r * IN_ROW_BYTES : IN_FACE_BYTES + (r - 16) * IN_ROW_BYTES;
}

}  // namespace

void kernel_main() {
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    constexpr auto in_args = TensorAccessorArgs<5>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const auto in = TensorAccessor(in_args, in_addr);
    const auto out = TensorAccessor(out_args, out_addr);

    const uint32_t l1 = align64(get_write_ptr(CB_IN));
    for (uint32_t d = 0; d < D; ++d) {
        noc_async_read(in.get_noc_addr(d, 0), l1 + d * STAGE_BYTES, RA * IN_ROW_BYTES);
        if constexpr (RB > 0) {
            noc_async_read(
                in.get_noc_addr(d, 2 * IN_FACE_BYTES), l1 + d * STAGE_BYTES + IN_FACE_BYTES, RB * IN_ROW_BYTES);
        }
    }
    noc_async_read_barrier();
    asm volatile("" ::: "memory");

    const uint32_t ob = align64(get_write_ptr(CB_OUT));
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t off = row_off(r);
        int32_t best = *reinterpret_cast<const volatile tt_l1_ptr int32_t*>(l1 + off);
        uint32_t bd = 0;
        for (uint32_t d = 1; d < D; ++d) {
            const int32_t v = *reinterpret_cast<const volatile tt_l1_ptr int32_t*>(l1 + d * STAGE_BYTES + off);
            if (v > best) {
                best = v;
                bd = d;
            }
        }
        const uint32_t col = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l1 + bd * STAGE_BYTES + off + 4);
        o[r] = bd * SHARD + col;
    }
    noc_async_write(ob, out.get_noc_addr(0), R * 4);
    noc_async_write_barrier();
}
