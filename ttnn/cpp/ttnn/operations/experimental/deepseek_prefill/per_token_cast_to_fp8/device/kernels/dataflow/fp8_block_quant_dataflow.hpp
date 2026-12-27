// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dataflow side of the per-block FP8 quantization (compute/fp8_block_quant.hpp), shared by per_token_cast_to_fp8
// and update_padded_kv_cache's quantizing write.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"

namespace fp8_block_quant {

// Publish one fp32 reduce-MAX scaler tile: zero, then 1.0 in row 0 of each face.
template <uint32_t tile_h = 32, uint32_t tile_w = 32, uint32_t face_h = 16, uint32_t face_w = 16>
inline void fill_reduce_max_scaler(Noc& noc, CircularBuffer& scaler) {
    constexpr uint32_t one_f32_bits = 0x3f800000u;  // 1.0f
    constexpr uint32_t face_elems = face_h * face_w;
    constexpr uint32_t num_faces = (tile_h / face_h) * (tile_w / face_w);
    scaler.reserve_back(1);
    noc.async_write_zeros(scaler, num_faces * face_elems * sizeof(float), {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    CoreLocalMem<volatile uint32_t> tile(scaler.get_write_ptr());
    for (uint32_t face = 0; face < num_faces; ++face) {
        for (uint32_t col = 0; col < face_w; ++col) {
            tile[face * face_elems + col] = one_f32_bits;
        }
    }
    scaler.push_back(1);
}

// Extract column 0 of one fp32 tile into out[0..tile_h) (one value per block row); face-aware walk.
template <uint32_t tile_h = 32, uint32_t tile_w = 32, uint32_t face_h = 16, uint32_t face_w = 16>
inline void extract_first_column(volatile tt_l1_ptr uint32_t* tile, uint32_t* out) {
    constexpr uint32_t face_row_stride = (tile_w / face_w) * face_h * face_w;  // fp32 per face row
    for (uint32_t face_row = 0; face_row < tile_h / face_h; ++face_row) {
        for (uint32_t r = 0; r < face_h; ++r) {
            out[face_row * face_h + r] = tile[face_row * face_row_stride + r * face_w];
        }
    }
}

}  // namespace fp8_block_quant
