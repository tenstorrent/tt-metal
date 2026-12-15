// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;

void kernel_main() {
    const uint32_t q_out_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_out_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_out_addr = get_arg_val<uint32_t>(2);
    const uint32_t qkv_addr = get_arg_val<uint32_t>(3);
    const uint32_t unit_start = get_arg_val<uint32_t>(4);
    const uint32_t unit_count = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_q_out_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k_out_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v_id = get_compile_time_arg_val(2);
    constexpr uint32_t B = get_compile_time_arg_val(3);
    constexpr uint32_t H = get_compile_time_arg_val(4);
    constexpr uint32_t T_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t max_chunk = get_compile_time_arg_val(7);
    constexpr uint32_t out_bfp8 = get_compile_time_arg_val(8);
    constexpr uint32_t v_passthrough = get_compile_time_arg_val(9);
    constexpr uint32_t QKV_TILE_BYTES = get_compile_time_arg_val(10);
    constexpr uint32_t OUT_TILE_BYTES = (out_bfp8 != 0) ? 1088u : 2048u;

    constexpr auto q_args = TensorAccessorArgs<11>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto qkv_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    const auto sq = TensorAccessor(q_args, q_out_addr);
    const auto sk = TensorAccessor(k_args, k_out_addr);
    const auto sv = TensorAccessor(v_args, v_out_addr);
    const auto sqkv = TensorAccessor(qkv_args, qkv_addr);
    const Noc noc;

    CircularBuffer cb_q_out(cb_q_out_id);
    CircularBuffer cb_k_out(cb_k_out_id);
    CircularBuffer cb_v(cb_v_id);

    constexpr uint32_t BH = B * H;
    constexpr uint32_t H_D_tiles = H * D_tiles;
    constexpr uint32_t W_qkv = 3 * H_D_tiles;

    auto out_page_base = [&](uint32_t u) -> uint32_t {
        const uint32_t tr = u / BH;
        const uint32_t rem = u % BH;
        const uint32_t b = rem / H;
        const uint32_t h = rem % H;
        return ((b * H + h) * T_tiles + tr) * D_tiles;
    };

    auto write_stream = [&](CircularBuffer& cb, const auto& acc, uint32_t c0, uint32_t cn) {
        // Pop 1 unit (D_tiles) at a time so 4*D_tiles CB never wraps mid-burst!
        for (uint32_t i = 0; i < cn; ++i) {
            const uint32_t out_base = out_page_base(unit_start + c0 + i);
            cb.wait_front(D_tiles);
            for (uint32_t t = 0; t < D_tiles; ++t) {
                noc.async_write(
                    cb,
                    acc,
                    OUT_TILE_BYTES,
                    {.offset_bytes = t * OUT_TILE_BYTES},
                    {.page_id = out_base + t, .offset_bytes = 0});
            }
            noc.async_writes_flushed();
            cb.pop_front(D_tiles);
        }
    };

    for (uint32_t c0 = 0; c0 < unit_count; c0 += max_chunk) {
        const uint32_t cn = (unit_count - c0 < max_chunk) ? (unit_count - c0) : max_chunk;
        if constexpr (v_passthrough != 0) {
            // Dual-RISC passthrough: NCRISC copies V directly from qkv -> cb_v -> v_out on NoC 1
            // completely in parallel while BRISC reads Q/cos/sin/K on NoC 0 and TRISC computes Q!
            for (uint32_t i = 0; i < cn; i += 2) {
                const uint32_t nu2 = (cn - i >= 2) ? 2 : 1;
                const uint32_t nt = nu2 * D_tiles;
                cb_v.reserve_back(nt);
                for (uint32_t k = 0; k < nu2; ++k) {
                    const uint32_t u = unit_start + c0 + i + k;
                    const uint32_t tr = u / BH;
                    const uint32_t rem = u % BH;
                    const uint32_t b = rem / H;
                    const uint32_t h = rem % H;
                    const uint32_t row_base = (b * T_tiles + tr) * W_qkv + h * D_tiles + 2 * H_D_tiles;
                    const uint32_t off = k * D_tiles * QKV_TILE_BYTES;
                    for (uint32_t d = 0; d < D_tiles; ++d) {
                        noc.async_read(sqkv, cb_v, QKV_TILE_BYTES, {.page_id = row_base + d}, {.offset_bytes = off + d * QKV_TILE_BYTES});
                    }
                }
                noc.async_read_barrier();
                cb_v.push_back(nt);
                cb_v.wait_front(nt);
                for (uint32_t k = 0; k < nu2; ++k) {
                    const uint32_t out_base_v = out_page_base(unit_start + c0 + i + k);
                    const uint32_t off = k * D_tiles * OUT_TILE_BYTES;
                    for (uint32_t d = 0; d < D_tiles; ++d) {
                        noc.async_write(cb_v, sv, OUT_TILE_BYTES, {.offset_bytes = off + d * OUT_TILE_BYTES}, {.page_id = out_base_v + d, .offset_bytes = 0});
                    }
                }
                noc.async_writes_flushed();
                cb_v.pop_front(nt);
            }
            write_stream(cb_q_out, sq, c0, cn);
            write_stream(cb_k_out, sk, c0, cn);
        } else {
            // BF16->BFP8 conversion mode: Compute produces Q -> K -> V (all 1088 B/tile BFP8_B)
            write_stream(cb_q_out, sq, c0, cn);
            write_stream(cb_k_out, sk, c0, cn);
            write_stream(cb_v, sv, c0, cn);
        }
    }
    noc.async_write_barrier();
}
