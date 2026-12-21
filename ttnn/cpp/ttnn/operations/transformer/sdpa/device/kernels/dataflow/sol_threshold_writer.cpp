// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sol-Attn threshold computation writer kernel.
//
// Consumes pairs of FP32 tiles (mu_raw, var_raw) from cb_out_stats for each Q tile row of each owned head.
// Column 0 of each tile holds the 32 per-Q-block statistics (rows 0..15 in Face 0 col 0, rows 16..31 in Face 2 col 0).
// Evaluates tau_raw[h, qb] = mu_raw + tau * sqrt(max(var_raw, 0) + eps_raw) in exact IEEE-754 FP32 on RISC-V,
// packs the head's nb_pad float32 values contiguously into cb_writer_out, and writes page `head` to DRAM.
//
// Compile-time args:
//   0 NUM_HEADS, 1 SHARD_BLOCK_TILES, 2 TOTAL_K_BLOCK_TILES, 3 HEAD_DIM_TILES,
//   4 RING_SIZE, 5 LOCAL_SEQ_LEN, 6 BLOCK_SIZE, 7 GRID_X, 8 GRID_Y,
//   9 IS_EXACT, 10 HAS_LOGICAL_N_TENSOR,
//   then TensorAccessorArgs of output thresholds [1, H, 1, nb_pad] ROW_MAJOR FLOAT32.
// Common runtime args:
//   0 thresholds addr, 1 tau (fp32 bits), 2 eps_raw (fp32 bits).

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t cb_out_stats = 16;
constexpr uint32_t cb_writer_out = 17;
constexpr uint32_t FP32_TILE_BYTES = 4096;

inline uint32_t f32_to_u32(float x) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &x, sizeof(u));
    return u;
}

inline float u32_to_f32(uint32_t u) {
    float x = 0.0f;
    __builtin_memcpy(&x, &u, sizeof(x));
    return x;
}

// IEEE-754 FP32 square root without libm (1-ULP accurate for positive normals).
inline float soft_sqrtf(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    const uint32_t u = f32_to_u32(x);
    float y = u32_to_f32((u >> 1) + 0x1fc00000u);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    return y;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t NUM_HEADS = get_compile_time_arg_val(0);
    constexpr uint32_t SHARD_BLOCK_TILES = get_compile_time_arg_val(1);
    constexpr uint32_t GRID_X = get_compile_time_arg_val(7);
    constexpr uint32_t GRID_Y = get_compile_time_arg_val(8);

    constexpr auto out_args = TensorAccessorArgs<11>();

    constexpr uint32_t NUM_CORES = GRID_X * GRID_Y;
    const uint32_t core_index = static_cast<uint32_t>(get_absolute_logical_y()) * GRID_X + get_absolute_logical_x();
    const uint32_t head_start = core_index * NUM_HEADS / NUM_CORES;
    const uint32_t head_count = (core_index + 1) * NUM_HEADS / NUM_CORES - head_start;
    if (head_count == 0) {
        return;
    }

    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0));
    const float tau = u32_to_f32(get_common_arg_val<uint32_t>(1));
    const float eps_raw = u32_to_f32(get_common_arg_val<uint32_t>(2));

    constexpr uint32_t NB_PAD = SHARD_BLOCK_TILES * 32;
    constexpr uint32_t OUT_PAGE_BYTES = NB_PAD * sizeof(float);

    Noc noc;
    CircularBuffer out_stats_cb(cb_out_stats);
    CircularBuffer writer_out_cb(cb_writer_out);

    for (uint32_t head = head_start; head < head_start + head_count; ++head) {
        writer_out_cb.reserve_back(1);
        const uint32_t out_l1_addr = writer_out_cb.get_write_ptr();
        CoreLocalMem<volatile uint32_t> out_words(out_l1_addr);

        for (uint32_t qt = 0; qt < SHARD_BLOCK_TILES; ++qt) {
            out_stats_cb.wait_front(2);
            // Invalidate RISC-V L1 data cache before reading FP32 tiles written by the packer.
            invalidate_l1_cache();

            const uint32_t mu_addr = out_stats_cb.get_read_ptr();
            const uint32_t var_addr = mu_addr + FP32_TILE_BYTES;
            CoreLocalMem<volatile uint32_t> mu_words(mu_addr);
            CoreLocalMem<volatile uint32_t> var_words(var_addr);

            const uint32_t base_q = qt * 32;
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t elem = (r < 16) ? (r * 16) : (512 + (r - 16) * 16);
                const float mu = u32_to_f32(mu_words[elem]);
                const float var = u32_to_f32(var_words[elem]);
                const float pos_var = var > 0.0f ? var : 0.0f;
                const float tau_raw = mu + tau * soft_sqrtf(pos_var + eps_raw);
                out_words[base_q + r] = f32_to_u32(tau_raw);
            }
            out_stats_cb.pop_front(2);
        }

        writer_out_cb.push_back(1);
        writer_out_cb.wait_front(1);
        noc.async_write(writer_out_cb, out_acc, OUT_PAGE_BYTES, {.offset_bytes = 0}, {.page_id = head});
        noc.async_write_barrier();
        writer_out_cb.pop_front(1);
    }
}
