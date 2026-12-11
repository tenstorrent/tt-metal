// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer for conv_kv_compute.cpp: per output frame f and own tile row (a .. a + n - 1), the NG group tiles (from g0)
// of head h to the features `[F, H, S, 128]` bf16 tiled, page ((f H + h) RT + row) 4 + g. Rows at or past S (the
// last tile row's pad) are zeroed in L1 first, so the features' pad rows are zero as the statistics expect.
//
// L1 (compile-time): the tiles stay in this core's own L1, in a per-core buffer at the output address (the same on
// every core): tile ((f n + r) NG + gi), for the statistics kernel to read over the NoC (frame_stats_l1_reader.cpp).
//
// Compile-time args: frames, heads, RT, S, NG, DEBUG, L1, then the tensor accessor args of the output.
// Common runtime args: output address. Runtime args: head, g0, a, n.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_out = 16;
constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t ROW_BYTES = 32;  // 16 bf16
}  // namespace

void kernel_main() {
    constexpr uint32_t frames = get_compile_time_arg_val(0);
    constexpr uint32_t heads = get_compile_time_arg_val(1);
    constexpr uint32_t RT = get_compile_time_arg_val(2);
    constexpr uint32_t S = get_compile_time_arg_val(3);
    constexpr uint32_t NG = get_compile_time_arg_val(4);
    constexpr uint32_t DEBUG = get_compile_time_arg_val(5);  // bit 7: no DRAM writes (timing experiment)
    constexpr bool L1 = get_compile_time_arg_val(6) != 0;
    constexpr auto out_args = TensorAccessorArgs<7>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t g0 = get_arg_val<uint32_t>(1);
    const uint32_t a = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    const auto out = TensorAccessor(out_args, out_addr);

    for (uint32_t f = 0; f < frames; ++f) {
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t row = a + r;
            const uint32_t valid = S > 32 * row ? (S - 32 * row < 32 ? S - 32 * row : 32) : 0;
            {
                DeviceZoneScopedN("WR-WAIT");
                cb_wait_front(cb_out, NG);
            }
            const uint32_t l1 = get_read_ptr(cb_out);
            for (uint32_t gi = 0; gi < NG; ++gi) {
                for (uint32_t t = valid; t < 32; ++t) {
                    const uint32_t face = t < 16 ? 0 : 2;
                    for (uint32_t half = 0; half < 2; ++half) {
                        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                            l1 + gi * TILE_BYTES + (face + half) * FACE_BYTES + (t % 16) * ROW_BYTES);
                        for (uint32_t k = 0; k < ROW_BYTES / 4; ++k) {
                            p[k] = 0;
                        }
                    }
                }
                if constexpr (DEBUG & 128) {
                    continue;
                }
                if constexpr (L1) {
                    noc_async_write(
                        l1 + gi * TILE_BYTES, get_noc_addr(out_addr + ((f * n + r) * NG + gi) * TILE_BYTES), TILE_BYTES);
                } else {
                    noc_async_write(
                        l1 + gi * TILE_BYTES,
                        out.get_noc_addr(((f * heads + head) * RT + row) * 4 + g0 + gi),
                        TILE_BYTES);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, NG);
        }
    }
    noc_async_write_barrier();
}
