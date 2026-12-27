// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab MoE reduce, reader. One unit = one output tile row (32 tokens) x W output tiles. The experts program left the
// unweighted bf16 row of (token, k) in page token * top_k + k when this device owns the token's k-th expert. For its 32
// tokens the reader builds
//   cb_scores: the 32 x R score matrix (R = this unit's rows, padded to tiles), S[token, r] = the row's score, else 0
//   cb_rm:     the R rows' W-tile segment, ROW_MAJOR, for the compute kernel to tilize
//   cb_shared: the shared expert's W ungated partial tiles
// so that the weighted reduce is the matmul S x rows; one more inner tile of S, the diagonal of the shared expert's
// sigmoid gate, times the shared tiles adds the gated shared partial.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    const uint32_t rows_addr = get_arg_val<uint32_t>(0);
    const uint32_t indices_addr = get_arg_val<uint32_t>(1);
    const uint32_t scores_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_expert = get_arg_val<uint32_t>(3);  // this device's first global expert
    const uint32_t shared_addr = get_arg_val<uint32_t>(4);
    const uint32_t gate_addr = get_arg_val<uint32_t>(5);
    const uint32_t units = get_arg_val<uint32_t>(6);  // then per unit: tile row, first output tile

    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t cb_rm = get_named_compile_time_arg_val("cb_rm");
    constexpr uint32_t cb_ctl = get_named_compile_time_arg_val("cb_ctl");
    constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
    constexpr uint32_t W = get_named_compile_time_arg_val("width");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t local_experts = get_named_compile_time_arg_val("local_experts");
    constexpr uint32_t cb_shared = get_named_compile_time_arg_val("cb_shared");
    constexpr uint32_t out_tiles = get_named_compile_time_arg_val("out_tiles");
    constexpr uint32_t max_rows = 32 * top_k;
    constexpr uint32_t seg_bytes = W * 64;
    constexpr uint32_t route_pitch = 64;

    constexpr auto rows_args = TensorAccessorArgs<0>();
    constexpr auto indices_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    constexpr auto scores_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
    constexpr auto shared_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto gate_args = TensorAccessorArgs<shared_args.next_compile_time_args_offset()>();
    const auto shared = TensorAccessor(shared_args, shared_addr);
    const auto gate = TensorAccessor(gate_args, gate_addr);
    const auto rows = TensorAccessor(rows_args, rows_addr);
    const auto indices = TensorAccessor(indices_args, indices_addr);
    const auto scores = TensorAccessor(scores_args, scores_addr);

    cb_reserve_back(cb_scratch, 1);
    const uint32_t route = (get_write_ptr(cb_scratch) + 63) & ~63u;
    const uint32_t gate_tile = route + 64 * route_pitch;
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

    uint32_t unit_row[max_rows];
    uint32_t count = 0;
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t tile_row = get_arg_val<uint32_t>(7 + 2 * u);
        const uint32_t first_tile = get_arg_val<uint32_t>(8 + 2 * u);
        const uint32_t first_token = tile_row * 32;
        for (uint32_t t = 0; t < 32; ++t) {
            noc_async_read(indices.get_noc_addr(first_token + t), route + t * route_pitch, top_k * 2);
            noc_async_read(scores.get_noc_addr(first_token + t), route + (32 + t) * route_pitch, top_k * 2);
        }
        noc_async_read(gate.get_noc_addr(tile_row), gate_tile, 2048);
        cb_reserve_back(cb_shared, W);
        for (uint32_t w = 0; w < W; ++w) {
            noc_async_read(
                shared.get_noc_addr(tile_row * out_tiles + first_tile + w), get_write_ptr(cb_shared) + w * 2048, 2048);
        }
        cb_reserve_back(cb_scores, top_k + 1);
        const uint32_t s_base = get_write_ptr(cb_scores);
        for (uint32_t z = 0; z < (top_k + 1) * 2048; z += MEM_ZEROS_SIZE) {
            const uint32_t left = (top_k + 1) * 2048 - z;
            noc_async_read(zeros, s_base + z, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_push_back(cb_shared, W);
        count = 0;
        auto* s = reinterpret_cast<tt_l1_ptr uint16_t*>(s_base);
        for (uint32_t t = 0; t < 32; ++t) {
            auto* ids = reinterpret_cast<tt_l1_ptr uint16_t*>(route + t * route_pitch);
            auto* sc = reinterpret_cast<tt_l1_ptr uint16_t*>(route + (32 + t) * route_pitch);
            const uint32_t token = first_token + t;
            for (uint32_t k = 0; k < top_k; ++k) {
                if (uint32_t(ids[k]) - first_expert >= local_experts || sc[k] == 0) {
                    continue;  // another device's, or a pad row's: no expert wrote its page
                }
                unit_row[count] = token * top_k + k;
                const uint32_t c = count & 31;
                s[(count >> 5) * 1024 + ((t >> 4) * 512) + ((c >> 4) * 256) + ((t & 15) << 4) + (c & 15)] = sc[k];
                ++count;
            }
        }
        auto* g = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gate_tile);
        for (uint32_t t = 0; t < 32; ++t) {  // the diagonal, from column 0
            const uint32_t row = (t >> 4) * 512 + ((t & 15) << 4);
            s[top_k * 1024 + row + (t >> 4) * 256 + (t & 15)] = g[row];
        }
        const uint32_t r_tiles = count == 0 ? 1 : (count + 31) >> 5;
        cb_reserve_back(cb_ctl, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl)) = r_tiles;
        cb_push_back(cb_ctl, 1);
        cb_push_back(cb_scores, top_k + 1);
        cb_reserve_back(cb_rm, top_k * W);
        uint32_t dst = get_write_ptr(cb_rm);
        for (uint32_t r = 0; r < count; ++r) {
            noc_async_read(rows.get_noc_addr(unit_row[r], first_tile * 64), dst, seg_bytes);
            dst += seg_bytes;
        }
        for (uint32_t r = count; r < r_tiles * 32; ++r) {  // zero rows up to the tile
            for (uint32_t z = 0; z < seg_bytes; z += MEM_ZEROS_SIZE) {
                const uint32_t left = seg_bytes - z;
                noc_async_read(zeros, dst + z, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
            }
            dst += seg_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_rm, top_k * W);
    }
    noc_async_read_barrier();
}
