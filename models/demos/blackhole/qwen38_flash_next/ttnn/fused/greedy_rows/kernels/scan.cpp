// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// greedy_rows scan core: the maximum and its lowest id of rows 0 .. rows - 1 over a run of the local bf16 logits tiles.
// One DRAM request per tile (rows 0 .. rows - 1 of faces 0 and 1 and what lies between them); the pairs go to this
// core's slot of the hub's landing buffer, then one count there.
// Compile-time args: 0 cb, 1 rows, accessor (logits).  Common runtime args: 0 logits, 1 landing buffer, 2-3 hub NoC.
// Runtime args: 0 first tile, 1 tiles, 2 this core's index.

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"
#include "greedy_rows.h"

using namespace greedy_rows;

constexpr uint32_t cb = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
constexpr uint32_t run_bytes = (FACE16 + rows * ROW_HALF + 63) & ~63u;
static_assert(rows >= 1 && rows <= ROWS_MAX);

void kernel_main() {
    constexpr auto logits_args = TensorAccessorArgs<2>();
    const auto logits = TensorAccessor(logits_args, get_common_arg_val<uint32_t>(0));
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1), index = get_arg_val<uint32_t>(2);
    const uint32_t hx = get_common_arg_val<uint32_t>(2), hy = get_common_arg_val<uint32_t>(3);
    const uint32_t pairs = get_write_ptr(cb), base = pairs + PACKED_BYTES;
    const uint32_t post =
        pairs + get_common_arg_val<uint32_t>(1) + index * PACKED_BYTES;  // the hub's buffer is at our address
    for (uint32_t t = 0; t < count; ++t) {
        noc_async_read(logits.get_noc_addr(first + t), base + t * run_bytes, run_bytes);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pairs);
    for (uint32_t r = 0; r < rows; ++r) {
        // `best` >= 0 as a signed 16-bit value from the first non-negative logit on: then "greater" is the signed
        // compare of the halves in place.  Until then the ordered key decides.
        int32_t best = -1;
        uint32_t best_id = 0, best_key = 0, best_bits = 0;
        const auto take = [&](uint32_t half, uint32_t id) {
            const uint32_t bits = (half & 0x7FFF) ? half << 16 : 0;
            const uint32_t key = order_key(bits);
            if (key > best_key) {
                best_key = key;
                best_bits = bits;
                best_id = id;
                best = (bits & 0x80000000u) ? -1 : static_cast<int32_t>(bits >> 16);
            }
        };
        const auto take_word = [&](uint32_t word, uint32_t id) {  // the lower half is the lower id
            take(word & 0xFFFF, id);
            take(word >> 16, id + 1);
        };
        for (uint32_t t = 0; t < count; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t* in =
                    reinterpret_cast<const uint32_t*>(base + t * run_bytes + f * FACE16 + r * ROW_HALF);
                const uint32_t id = (first + t) * 32 + f * 16;
                // four loads, then their eight compares: the loads' latencies overlap
#pragma GCC unroll 2
                for (uint32_t w = 0; w < 8; w += 4) {
                    const uint32_t a = in[w], b = in[w + 1], c = in[w + 2], d = in[w + 3];
                    const int32_t low = best << 16, high = low | 0xFFFF;
                    const auto over = [&](uint32_t word) {
                        return static_cast<int32_t>(word) > high || static_cast<int32_t>(word << 16) > low;
                    };
                    if (__builtin_expect(best < 0 || over(a) || over(b) || over(c) || over(d), 0)) {
                        take_word(a, id + 2 * w);
                        take_word(b, id + 2 * w + 2);
                        take_word(c, id + 2 * w + 4);
                        take_word(d, id + 2 * w + 6);
                    }
                }
            }
        }
        out[2 * r] = best_bits;
        out[2 * r + 1] = best_id;
    }
    settle(pairs + (2 * rows - 1) * 4);
    noc_async_write(pairs, get_noc_addr(hx, hy, post), PACKED_BYTES);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(SEM_POSTS)), 1);
    noc_async_atomic_barrier();
}
