// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/dprint.h"
#include "api/debug/dprint_pages.h"
#include "api/tile_constants.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/pipes/pipe_common.hpp"
#include "ttnn/operations/kernel_helper_functions/pad_tile.hpp"

#ifndef FORCE_INLINE
#define FORCE_INLINE inline
#endif

constexpr uint32_t onetile = 1U;

// Work is packed over active tile rows, but each head in memory spans the full sequence.
inline constexpr uint32_t full_sequence_tile_row(
    uint32_t active_row, uint32_t active_tiles, uint32_t full_tiles, uint32_t tile_offset) {
    return (active_row / active_tiles) * full_tiles + tile_offset + active_row % active_tiles;
}

inline constexpr uint32_t round_up(uint32_t a, uint32_t b) {
    if ((b & (b - 1U)) == 0U) {
        return (a + (b - 1U)) & -b;
    }
    return ((a + b - 1U) / b) * b;
}

// Resolve a semaphore id to its volatile L1 pointer. Wraps the boilerplate
// reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(...)) used at
// every cross-RISC / cross-core sync site.
inline volatile tt_l1_ptr uint32_t* get_sem_ptr(uint32_t sem_id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
}

// IEEE 754 bit representations for compile-time template parameters
constexpr uint32_t FP32_ONE_BITS = 0x3F800000;      // 1.0f
constexpr uint32_t FP32_NEG_ONE_BITS = 0xBF800000;  // -1.0f
constexpr uint32_t FP32_ZERO_BITS = 0x00000000;     // 0.0f
constexpr uint16_t BF16_ONE_BITS = 0x3F80;          // 1.0 in bfloat16
constexpr uint16_t BF16_ZERO_BITS = 0x0000;         // 0.0 in bfloat16
constexpr uint32_t BF16_ONE_PACKED = 0x3f803f80;    // BF16(1.0) packed twice into u32

// Large-negative bit patterns used by SDPA pre-transformed masks (mask values directly add to
// pre-softmax scores so a "masked" entry must dominate any plausible Q@K^T magnitude).
// We reuse the existing 1e9F magnitude from `custom_inf` (see sdpa_fw_program_factory.cpp) so
// post-softmax behavior is identical to the runtime apply_mask_on_reg path.
constexpr uint32_t FP32_NEG_LARGE_BITS = 0xCE6E6B28;  // bit_cast<u32>(-1e9F)
constexpr uint16_t BF16_NEG_LARGE_BITS = 0xCE6E;      // upper 16 bits of -1e9F (bfloat16)

inline uint32_t get_tilized_idx(uint32_t h, uint32_t w) {
    using namespace tt::constants;
    // Get local coordinates within the tile
    uint32_t local_row = h % TILE_HEIGHT;
    uint32_t local_col = w % TILE_WIDTH;

    // Determine the index offset based on which quadrant we're in
    uint32_t offset = 0;

    // If we're in the right half (columns beyond FACE_WIDTH)
    if (local_col >= FACE_WIDTH) {
        local_col -= FACE_WIDTH;
        offset += FACE_HEIGHT * FACE_WIDTH;  // Right face offset
    }

    // If we're in the bottom half (rows beyond FACE_WIDTH)
    if (local_row >= FACE_WIDTH) {
        local_row -= FACE_WIDTH;
        offset += FACE_HEIGHT * TILE_WIDTH;  // Bottom face offset
    }

    // Final index within the tile
    uint32_t index = offset + local_row * FACE_WIDTH + local_col;
    return index;
}

inline std::pair<uint32_t, uint32_t> get_page_and_offset(uint32_t tiled_row, uint32_t tiled_H) {
    uint32_t page = tiled_row / tiled_H;
    uint32_t offset = (tiled_row % tiled_H) * 32U * sizeof(uint32_t);
    return {page, offset};
}

// ----- Tile generation functions -----

// Generator the mask tile with horizontal masking.
// Each tile face is 16x16, and there are 4 faces per tile.
void generate_mask_tile(
    const uint32_t cb_id, const uint16_t fill_value, const uint16_t mask_fill_value, const uint32_t mask_width) {
    cb_reserve_back(cb_id, onetile);

    uint16_t* tile_ptr = reinterpret_cast<uint16_t*>(get_write_ptr(cb_id));

    for (uint32_t face = 0; face < 4; ++face) {
        uint32_t face_offset = (face & 1U) << 4U;
        for (uint32_t h = 0; h < 16; ++h) {
            for (uint32_t w = 0; w < 16; ++w) {
                *tile_ptr++ = (face_offset + w < mask_width) ? fill_value : mask_fill_value;
            }
        }
    }

    cb_push_back(cb_id, onetile);
}

// Fills a tile (32x32 bfloat16 values) with a packed 32-bit value,
// where each 32-bit word contains two identical bfloat16 values.
// This improves performance by writing 512 uint32_t values instead of 1024 uint16_t values.
// The packed data is written into the circular buffer `cb_id`.
void generate_tile_with_packed_bfloat16_value(const uint32_t cb_id, const uint32_t packed_bf16_value) {
    cb_reserve_back(cb_id, onetile);
    uint32_t* ptr = reinterpret_cast<uint32_t*>(get_write_ptr(cb_id));
    // 512 = 32x16
    for (uint32_t i = 0; i < 512U; ++i) {
        *ptr++ = packed_bf16_value;
    }
    cb_push_back(cb_id, onetile);
}

// Fills a tile with one repeated 32-bit word.
// Useful for Float32 scalar tiles (all elements equal to the same fp32 bit pattern).
void generate_tile_with_uint32_value(const uint32_t cb_id, const uint32_t value_u32) {
    cb_reserve_back(cb_id, onetile);
    uint32_t* ptr = reinterpret_cast<uint32_t*>(get_write_ptr(cb_id));
    const uint32_t num_u32 = get_tile_size(cb_id) / sizeof(uint32_t);
    for (uint32_t i = 0; i < num_u32; ++i) {
        ptr[i] = value_u32;
    }
    cb_push_back(cb_id, onetile);
}

// Generates a tile for broadcasting a scalar bfloat16 value.
// Only the first element of the tile is set to the scalar value (upper 16 bits of packed_scalar).
// This is used for efficient broadcast operations where only the first value is needed.
void generate_bcast_scalar_bfloat16(const uint32_t cb_id, const uint32_t packed_scalar) {
    cb_reserve_back(cb_id, onetile);
    uint32_t* ptr = reinterpret_cast<uint32_t*>(get_write_ptr(cb_id));
    ptr[0] = packed_scalar >> 16;
    cb_push_back(cb_id, onetile);
}

// Zero-fill a tile in L1 using async NOC reads from the hardware zero-memory region.
inline void fill_tile_zeros(uint32_t write_addr, uint32_t tile_bytes) {
    uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);
    uint32_t bytes_left = tile_bytes;
    while (bytes_left > 0) {
        uint32_t read_size = (bytes_left > MEM_ZEROS_SIZE) ? MEM_ZEROS_SIZE : bytes_left;
        noc_async_read(zeros_noc_addr, write_addr, read_size);
        write_addr += read_size;
        bytes_left -= read_size;
    }
}

// Zero-fills already-reserved tile slots in a CB (e.g. tail padding so compute always sees block_size tiles).
inline void fill_reserved_tiles_with_zero(uint32_t cb_id, uint32_t start_slot, uint32_t num_slots, uint32_t tile_size) {
    if (num_slots == 0) {
        return;
    }
    uint32_t l1_base = get_write_ptr(cb_id) + start_slot * tile_size;
    const uint32_t num_u32_per_tile = tile_size / sizeof(uint32_t);
    for (uint32_t s = 0; s < num_slots; ++s) {
        volatile tt_l1_ptr uint32_t* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_base + s * tile_size);
        for (uint32_t i = 0; i < num_u32_per_tile; ++i) {
            ptr[i] = 0;
        }
    }
}

/**
 * Zero-fill an L1 region asynchronously via Noc::async_write_zeros.
 *
 * Caller must call `noc.write_zeros_l1_barrier()` before consuming the CB's
 * contents AND before issuing any NoC write: on Quasar the fill borrows the
 * write command buffer until the barrier restores it, so an intervening write
 * would silently emit zeros. Multiple fills may batch before one barrier.
 */
inline void fill_zeros_async(const Noc& noc, uint32_t cb_id, uint32_t bytes, uint32_t offset_bytes = 0) {
    CircularBuffer cb(cb_id);
    noc.async_write_zeros(cb, bytes, {.offset_bytes = offset_bytes});
}

/**
 * Zero-fill an L1 region of a CB that may start at an address the NoC cannot take.
 * Noc::async_write_zeros needs a destination aligned to NOC_L1_READ_ALIGNMENT_BYTES, so the core stores the bytes
 * up to the next aligned address itself and the NoC zeroes the rest. The stored bytes have reached L1 when it
 * returns, so the caller may push the CB. Call it once no NoC read into the same region is in flight, and pair it
 * with noc.write_zeros_l1_barrier() when it returns true.
 *
 * @return true when a NoC zero-write was issued.
 */
inline bool fill_zeros_from_any_offset(const Noc& noc, uint32_t cb_id, uint32_t bytes, uint32_t offset_bytes) {
    const uint32_t start = get_write_ptr(cb_id) + offset_bytes;
    uint32_t head = (NOC_L1_READ_ALIGNMENT_BYTES - start % NOC_L1_READ_ALIGNMENT_BYTES) % NOC_L1_READ_ALIGNMENT_BYTES;
    if (head > bytes) {
        head = bytes;
    }
    if (head > 0U) {
        dataflow_kernel_lib::fill_l1_range<sizeof(uint8_t)>(start, head, 0U);
        // cb_push_back signals through a register outside L1, which the core's stores to L1 are not ordered with.
        dataflow_kernel_lib::l1_stores_landed(start + head - 1U);
    }
    if (bytes == head) {
        return false;
    }
    fill_zeros_async(noc, cb_id, bytes - head, offset_bytes + head);
    return true;
}

// Fills a tile (32x32 bfloat16 values) with a single bfloat16 value.
// This avoids writing 1024 individual 16-bit values by packing them into 512 32-bit writes.
void generate_tile_with_bfloat16_value(const uint32_t cb_id, const uint16_t bf16_value) {
    // Pack the same bfloat16 value into both halves of a 32-bit word
    uint32_t packed_value = (static_cast<uint32_t>(bf16_value) << 16) | bf16_value;

    generate_tile_with_packed_bfloat16_value(cb_id, packed_value);
}

// Helper template for generating matmul row reduce tile with specific type and one value.
// The tile pattern has 1.0 in column 0 (the first column of the left faces) and 0 elsewhere: the tile is zero-filled
// over the NoC, then only the 32 ones are stored.
template <typename T, T one_value>
inline void fill_matmul_row_reduce_tile(uint32_t cb_id) {
    const uint32_t write_addr = get_write_ptr(cb_id);
    fill_tile_zeros(write_addr, get_tile_size(cb_id));
    noc_async_read_barrier();
    volatile tt_l1_ptr T* tile_ptr = reinterpret_cast<volatile tt_l1_ptr T*>(write_addr);
    for (uint32_t r = 0; r < tt::constants::TILE_HEIGHT; ++r) {
        tile_ptr[get_tilized_idx(r, 0)] = one_value;
    }
}

// Generates a tile intended for performing row reduction through matrix multiplication.
// This approach is used to avoid the precision loss observed when using the reduce_tile operation.
// Automatically determines the data type from the circular buffer's data format.
// Supports: Float32, Float16_b (BF16), Int32, UInt32, UInt16, UInt8 formats.
inline void generate_matmul_row_reduce_tile(uint32_t cb_id) {
    const DataFormat data_format = get_dataformat(cb_id);

    cb_reserve_back(cb_id, onetile);

    switch (data_format) {
        case DataFormat::Float32: fill_matmul_row_reduce_tile<uint32_t, FP32_ONE_BITS>(cb_id); break;
        case DataFormat::Int32:
        case DataFormat::UInt32: fill_matmul_row_reduce_tile<uint32_t, 1>(cb_id); break;
        case DataFormat::UInt16: fill_matmul_row_reduce_tile<uint16_t, 1>(cb_id); break;
        case DataFormat::UInt8: fill_matmul_row_reduce_tile<uint8_t, 1>(cb_id); break;
        default:  // Float16_b and other bf16 variants
            fill_matmul_row_reduce_tile<uint16_t, BF16_ONE_BITS>(cb_id);
            break;
    }

    cb_push_back(cb_id, onetile);
}

// Helper template for generating causal (lower triangular) mask tile.
// mask[row, col] = one_value if col <= row, else zero_value
// This creates a triangular pattern within the 32x32 tile for causal attention.
template <typename T, T one_value, T zero_value>
inline void fill_causal_mask_tile(uint32_t cb_id) {
    using namespace tt::constants;
    T* tile_ptr = reinterpret_cast<T*>(get_write_ptr(cb_id));

    for (uint32_t face = 0; face < 4; ++face) {
        const uint32_t face_row_offset = (face >= 2) ? FACE_HEIGHT : 0;  // faces 2,3 are bottom
        const uint32_t face_col_offset = (face & 1U) ? FACE_WIDTH : 0;   // faces 1,3 are right

        for (uint32_t h = 0; h < FACE_HEIGHT; ++h) {
            const uint32_t row = face_row_offset + h;
            for (uint32_t w = 0; w < FACE_WIDTH; ++w) {
                const uint32_t col = face_col_offset + w;
                *tile_ptr++ = (col <= row) ? one_value : zero_value;
            }
        }
    }
}

// Generates a causal (lower triangular) mask tile with auto-detected data format.
// Reserves CB, fills triangular pattern, pushes to CB.
// Result: mask[row, col] = 1.0 if col <= row, else 0.0
inline void generate_causal_mask_tile(uint32_t cb_id) {
    const DataFormat data_format = get_dataformat(cb_id);

    cb_reserve_back(cb_id, onetile);

    switch (data_format) {
        case DataFormat::Float32: fill_causal_mask_tile<uint32_t, FP32_ONE_BITS, FP32_ZERO_BITS>(cb_id); break;
        default:  // BFloat16
            fill_causal_mask_tile<uint16_t, BF16_ONE_BITS, BF16_ZERO_BITS>(cb_id);
            break;
    }

    cb_push_back(cb_id, onetile);
}

// F10: generate a *pre-transformed* causal mask tile so the compute kernel can stamp it
// directly onto QK^T scores via the packer's L1-accumulate path (no DST→SRC conversion,
// score stays at full FP32 in L1). Result: mask[row, col] = 0.0 (kept) if col <= row, else
// -1e9 (effectively -inf for softmax). Used in the diagonal chunk for CAUSAL/BALANCED.
inline void generate_pretransformed_causal_mask_tile(uint32_t cb_id) {
    const DataFormat data_format = get_dataformat(cb_id);

    cb_reserve_back(cb_id, onetile);

    switch (data_format) {
        case DataFormat::Float32: fill_causal_mask_tile<uint32_t, FP32_ZERO_BITS, FP32_NEG_LARGE_BITS>(cb_id); break;
        default:  // BFloat16
            fill_causal_mask_tile<uint16_t, BF16_ZERO_BITS, BF16_NEG_LARGE_BITS>(cb_id);
            break;
    }

    cb_push_back(cb_id, onetile);
}

// ----- Type conversion helper functions -----
// These functions provide bitwise conversions between float, uint32_t, and bfloat16.
// We use them instead of std::bit_cast because the kernel code is compiled with C++17,
// which does not support std::bit_cast (introduced in C++20).

// Converts a bfloat16 (stored in the lower 16 bits) to a float.
// This is done by shifting the bfloat16 to the upper 16 bits of a 32-bit integer
// and reinterpreting it as a float using memcpy.
inline float bfloat16_to_float(const uint16_t bf16) {
    uint32_t tmp = static_cast<uint32_t>(bf16) << 16;
    float result;
    std::memcpy(&result, &tmp, sizeof(result));
    return result;
}

// Converts a float to bfloat16 by extracting the upper 16 bits
// of the float's 32-bit binary representation.
inline uint16_t float_to_bfloat16(const float value) {
    uint32_t tmp;
    std::memcpy(&tmp, &value, sizeof(tmp));
    return static_cast<uint16_t>(tmp >> 16);
}

// The bfloat16 nearest to the fp32 value with bits `bits` (ties to even), as its 16 bits; a NaN stays a NaN.
inline uint16_t fp32_bits_to_bfloat16_rne(const uint32_t bits) {
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x40U);
    }
    return static_cast<uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

// Converts a uint32_t bit pattern to a float (bitwise reinterpretation)
inline float uint32_to_float(const uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(float));
    return value;
}

// ----- Dataflow tile transfer utilities -----

/**
 * Utility: read a single tile from DRAM to CB.
 *
 * @param cb_idx Circular buffer index to write to
 * @param addr_gen Address generator for DRAM access
 * @param tile_idx Tile index in DRAM
 */
template <typename AddrGen>
inline void read_one_tile(const uint32_t cb_idx, const AddrGen& addr_gen, const uint32_t tile_idx) {
    cb_reserve_back(cb_idx, onetile);
    const uint32_t l1_addr = get_write_ptr(cb_idx);
    noc_async_read_page(tile_idx, addr_gen, l1_addr);
    noc_async_read_barrier();
    cb_push_back(cb_idx, onetile);
}

/**
 * Read one tile, extract a single bfloat16 scalar at (row, col), and return it.
 *
 * The function uses a caller-provided scratch CB slot for the temporary tile readback.
 * It assumes row/col refer to logical 32x32 tile coordinates and uses tilized indexing.
 *
 * @param addr_gen Address generator for DRAM access
 * @param row Logical row in the tile [0, 31]
 * @param col Logical col in the tile [0, 31]
 * @param cb_scratch Scratch CB index used for temporary tile storage
 * @param tile_idx Tile index in DRAM (default: 0)
 * @return Extracted bfloat16 scalar value
 */
template <typename AddrGen>
inline uint16_t read_bfloat16_scalar_from_tile(
    const AddrGen& addr_gen,
    const uint32_t row,
    const uint32_t col,
    const uint32_t cb_scratch,
    const uint32_t tile_idx = 0U) {
    cb_reserve_back(cb_scratch, onetile);
    const uint32_t l1_addr = get_write_ptr(cb_scratch);
    noc_async_read_page(tile_idx, addr_gen, l1_addr);
    noc_async_read_barrier();
    const auto* ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_addr);
    const uint16_t scalar_bf16 = ptr[get_tilized_idx(row, col)];
    cb_push_back(cb_scratch, onetile);
    cb_pop_front(cb_scratch, onetile);
    return scalar_bf16;
}

/**
 * Utility: read contiguous tiles in row-major order from DRAM to CB.
 *
 * @param cb_idx Circular buffer index to write to
 * @param addr_gen Address generator for DRAM access
 * @param start_idx Starting tile index in DRAM
 * @param num_tiles_to_read Number of tiles to actually read (may be less than num_tiles_to_push for tail blocks)
 * @param tile_bytes Size of each tile in bytes
 * @param num_tiles_to_push Number of tiles to reserve/push in CB (buffer capacity)
 * @param UseBarrier Whether to call noc_async_read_barrier() (compile-time)
 */
template <bool UseBarrier = true, typename AddrGen>
inline void read_tiles_by_row(
    const uint32_t cb_idx,
    const AddrGen& addr_gen,
    const uint32_t start_idx,
    const uint32_t num_tiles_to_read,
    const uint32_t tile_bytes,
    const uint32_t num_tiles_to_push) {
    cb_reserve_back(cb_idx, num_tiles_to_push);
    uint32_t l1_addr = get_write_ptr(cb_idx);
    for (uint32_t t = 0; t < num_tiles_to_read; ++t) {
        noc_async_read_page(start_idx + t, addr_gen, l1_addr);
        l1_addr += tile_bytes;
    }
    // Note: If UseBarrier is false, caller must ensure noc_async_read_barrier() is called later as well as
    // cb_push_back()
    if constexpr (UseBarrier) {
        noc_async_read_barrier();
        cb_push_back(cb_idx, num_tiles_to_push);
    }
}

/**
 * Read up to `read_capacity_bytes` of uint32 target indices for one tile-row from a row-major
 * page, clamping the transfer to the page end (the page holds only the logical inner dim, so a
 * fixed-size read would run past it whenever the logical height is not a multiple of
 * TILE_HEIGHT). Slots past the clamp are filled with 0xFFFFFFFF: padded tile rows must never
 * alias a valid class index, and every consumer bounds-checks its targets, so the sentinel is
 * always skipped.
 *
 * Issues its own noc_async_read_barrier; the caller only handles CB reserve/push.
 *
 * @param addr_gen            Address generator for the row-major target buffer
 * @param l1_write_addr       Destination in L1 (capacity >= read_capacity_bytes)
 * @param tiled_row           Global tile-row index (page = tiled_row / tiled_H)
 * @param tiled_H             Tile-rows per page
 * @param page_bytes          Logical page size in bytes (inner dim * sizeof(uint32_t))
 * @param read_capacity_bytes Bytes consumed per tile-row (TILE_HEIGHT * sizeof(uint32_t))
 */
template <typename AddrGen>
inline void read_target_indices_page_clamped(
    const AddrGen& addr_gen,
    const uint32_t l1_write_addr,
    const uint32_t tiled_row,
    const uint32_t tiled_H,
    const uint32_t page_bytes,
    const uint32_t read_capacity_bytes) {
    auto [page, offset] = get_page_and_offset(tiled_row, tiled_H);
    const uint32_t read_bytes = offset < page_bytes ? std::min(read_capacity_bytes, page_bytes - offset) : 0U;
    if (read_bytes > 0U) {
        noc_async_read(addr_gen.get_noc_addr(page, offset), l1_write_addr, read_bytes);
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint32_t* indices = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_write_addr);
    for (uint32_t i = read_bytes / sizeof(uint32_t); i < read_capacity_bytes / sizeof(uint32_t); ++i) {
        indices[i] = 0xFFFFFFFFU;
    }
}

/**
 * F10 helper: read a `rows x cols` block of tiles from a row-major source (DRAM) and lay them
 * out *column-major* in the destination circular buffer. Each source tile at logical position
 * (r, c) — DRAM tile id `start_idx + r * cols + c` — is written to CB position `c * rows + r`.
 *
 * Used for K in `matmul_block`: that LLK walks ct_dim B tiles contiguously per K-step, so the
 * K block must be stored with feat (the contraction dim) on the outer axis and seq (the output
 * width axis) on the inner axis. The standard row-major reader would interleave them the wrong
 * way (seq outer, feat inner) and matmul_block's MOP would read garbage.
 *
 * Mirrors TTNN's `read_chunk_with_padding(..., transpose=true)` in
 * `ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/reader_interleaved.cpp`.
 */
template <bool UseBarrier = true, typename AddrGen>
inline void read_tile_block_transposed(
    const uint32_t cb_idx,
    const AddrGen& addr_gen,
    const uint32_t start_idx,
    const uint32_t rows,
    const uint32_t cols,
    const uint32_t tile_bytes) {
    const uint32_t total = rows * cols;
    cb_reserve_back(cb_idx, total);
    const uint32_t base_l1_addr = get_write_ptr(cb_idx);
    uint32_t src_tile_id = start_idx;
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t l1_addr = base_l1_addr + r * tile_bytes;
        for (uint32_t c = 0; c < cols; ++c) {
            noc_async_read_page(src_tile_id, addr_gen, l1_addr);
            src_tile_id += 1;
            l1_addr += rows * tile_bytes;
        }
    }
    if constexpr (UseBarrier) {
        noc_async_read_barrier();
        cb_push_back(cb_idx, total);
    }
}

/**
 * Zero the width-padded region inside a tile after read_tiles_by_row (last tile of a row when
 * logical width is not a multiple of TILE_WIDTH). DRAM delivers a full tile; padding within the
 * tile must be numeric zero so downstream compute that uses the whole tile does not sum garbage.
 *
 * @tparam mask_w  logical_width % TILE_WIDTH (compile-time 0 means no call sites should invoke, or use
 *                 if constexpr(mask_w > 0) at the caller)
 * @param cb_id     Circular buffer containing the tile
 * @param tile_index_in_reserved_block  Index of the tile in the current cb_reserve_back region [0, num_tiles_to_push)
 */
template <uint32_t mask_w>
inline void pad_last_tile_with_zeroes(uint32_t cb_id, uint32_t tile_index_in_reserved_block) {
    if constexpr (mask_w == 0) {
        return;
    }
    const uint32_t l1_addr = get_write_ptr(cb_id) + tile_index_in_reserved_block * get_tile_size(cb_id);
    const DataFormat df = get_dataformat(cb_id);
    using namespace tt::constants;
    if (df == DataFormat::Float32) {
        fill_pad_tile<uint32_t, mask_w, TILE_HEIGHT>(l1_addr, 0u);
    } else {
        fill_pad_tile<uint16_t, mask_w, TILE_HEIGHT>(l1_addr, static_cast<uint16_t>(0));
    }
}

template <typename Elem>
inline void zero_tile_padding_impl(
    const Noc& noc, const uint32_t cb_id, const uint32_t tile_offset, const uint32_t rows, const uint32_t cols) {
    using namespace tt::constants;
    constexpr uint32_t row_bytes = FACE_WIDTH * sizeof(Elem);
    constexpr uint32_t faces_per_tile_row = TILE_WIDTH / FACE_WIDTH;
    for (uint32_t face = 0; face < TILE_HW / FACE_HW; ++face) {
        const uint32_t face_offset = tile_offset + face * FACE_HW * sizeof(Elem);
        const uint32_t first_row = (face / faces_per_tile_row) * FACE_HEIGHT;
        const uint32_t first_col = (face % faces_per_tile_row) * FACE_WIDTH;
        const uint32_t kept_cols = cols > first_col ? std::min(cols - first_col, FACE_WIDTH) : 0U;
        const uint32_t kept_rows = (kept_cols > 0U && rows > first_row) ? std::min(rows - first_row, FACE_HEIGHT) : 0U;
        if (kept_rows < FACE_HEIGHT) {
            fill_zeros_async(noc, cb_id, (FACE_HEIGHT - kept_rows) * row_bytes, face_offset + kept_rows * row_bytes);
        }
        if (kept_cols < FACE_WIDTH) {
            for (uint32_t r = 0; r < kept_rows; ++r) {
                auto* row =
                    reinterpret_cast<volatile tt_l1_ptr Elem*>(get_write_ptr(cb_id) + face_offset + r * row_bytes);
                for (uint32_t c = kept_cols; c < FACE_WIDTH; ++c) {
                    row[c] = 0;
                }
            }
        }
    }
}

/**
 * Zero the padding of a 32x32 tile in the reserved block of a bf16 or fp32 CB: every element outside its first `rows`
 * rows and `cols` columns. The runtime-size twin of pad_last_tile_with_zeroes, for tensors whose padding is only known
 * at run time. Whole padded face rows are zeroed with NoC fills, so call noc.write_zeros_l1_barrier() before pushing
 * the tile; partial face rows are zeroed with stores.
 *
 * @param tile_index_in_reserved_block  Index of the tile in the current cb_reserve_back region
 */
inline void zero_tile_padding(
    const Noc& noc,
    const uint32_t cb_id,
    const uint32_t tile_index_in_reserved_block,
    const uint32_t rows,
    const uint32_t cols) {
    const uint32_t tile_offset = tile_index_in_reserved_block * get_tile_size(cb_id);
    if (get_dataformat(cb_id) == DataFormat::Float32) {
        zero_tile_padding_impl<uint32_t>(noc, cb_id, tile_offset, rows, cols);
    } else {
        zero_tile_padding_impl<uint16_t>(noc, cb_id, tile_offset, rows, cols);
    }
}

/**
 * Utility: write a block of tiles from CB to DRAM in row-major order.
 *
 * @param cb_idx Circular buffer index to read from
 * @param addr_gen Address generator for DRAM access
 * @param start_idx Starting tile index in DRAM
 * @param num_tiles_to_write Number of tiles to actually write (may be less than num_tiles_to_pop for tail blocks)
 * @param tile_bytes Size of each tile in bytes
 * @param num_tiles_to_pop Number of tiles to wait/pop from CB (buffer capacity)
 * @param UseBarrier Whether to call noc_async_write_barrier() (compile-time)
 */
template <bool UseBarrier = true, typename AddrGen>
inline void write_tiles_by_row(
    const uint32_t cb_idx,
    const AddrGen& addr_gen,
    const uint32_t start_idx,
    const uint32_t num_tiles_to_write,
    const uint32_t tile_bytes,
    const uint32_t num_tiles_to_pop) {
    cb_wait_front(cb_idx, num_tiles_to_pop);
    uint32_t l1_read_addr = get_read_ptr(cb_idx);
    for (uint32_t t = 0; t < num_tiles_to_write; ++t) {
        noc_async_write_page(start_idx + t, addr_gen, l1_read_addr);
        l1_read_addr += tile_bytes;
    }
    // Note: If UseBarrier is false, caller must ensure noc_async_write_barrier() is called later as well as
    // cb_pop_front()
    if constexpr (UseBarrier) {
        noc_async_write_barrier();
        cb_pop_front(cb_idx, num_tiles_to_pop);
    }
}

// ----- Higher-level utility functions -----

// Read a full row of tiles by blocks, commonly used pattern across kernels
template <typename AddrGen>
inline void read_full_row_tiles(
    const uint32_t cb_idx,
    const AddrGen& addr_gen,
    const uint32_t Wt,
    const uint32_t block_size,
    const uint32_t tile_bytes,
    const uint32_t row_start_idx) {
    for (uint32_t j = 0; j < Wt; j += block_size) {
        uint32_t current_block_size = std::min(block_size, Wt - j);
        read_tiles_by_row(cb_idx, addr_gen, row_start_idx + j, current_block_size, tile_bytes, block_size);
    }
}

// Write a full row of tiles by blocks, commonly used pattern across kernels
template <typename AddrGen>
inline void write_full_row_tiles(
    const uint32_t cb_idx,
    const AddrGen& addr_gen,
    const uint32_t Wt,
    const uint32_t block_size,
    const uint32_t tile_bytes,
    const uint32_t row_start_idx) {
    for (uint32_t j = 0; j < Wt; j += block_size) {
        uint32_t current_block_size = std::min(block_size, Wt - j);
        write_tiles_by_row(cb_idx, addr_gen, row_start_idx + j, current_block_size, tile_bytes, block_size);
    }
}

// A core's slice of St tiles in a row of Wt tiles, from its nominal first tile slice * St. When St doesn't divide Wt,
// the last slice moves left to end at Wt, and its first num_overlap tiles belong to the slice before it.
struct RowSliceTiles {
    uint32_t start;
    uint32_t num_overlap;
};
template <uint32_t Wt, uint32_t St>
inline RowSliceTiles row_slice_tiles(const uint32_t nominal_start) {
    static_assert(St <= Wt, "A slice can't be wider than its row.");
    const uint32_t start = nominal_start + St > Wt ? Wt - St : nominal_start;
    return {start, nominal_start - start};
}

// read_tiles_by_row whose first num_zero_tiles slots are zero-filled instead of read.
template <bool UseBarrier = true, typename AddrGen>
inline void read_tiles_by_row_after_zeros(
    const uint32_t cb_idx,
    const AddrGen& addr_gen,
    const uint32_t start_idx,
    const uint32_t num_tiles,
    const uint32_t tile_bytes,
    const uint32_t num_zero_tiles) {
    cb_reserve_back(cb_idx, num_tiles);
    uint32_t l1_addr = get_write_ptr(cb_idx);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        if (t < num_zero_tiles) {
            fill_tile_zeros(l1_addr, tile_bytes);
        } else {
            noc_async_read_page(start_idx + t, addr_gen, l1_addr);
        }
        l1_addr += tile_bytes;
    }
    if constexpr (UseBarrier) {
        noc_async_read_barrier();
        cb_push_back(cb_idx, num_tiles);
    }
}

// write_tiles_by_row that pops all num_tiles but writes none of the first num_skipped.
template <bool UseBarrier = true, typename AddrGen>
inline void write_tiles_by_row_skipping(
    const uint32_t cb_idx,
    const AddrGen& addr_gen,
    const uint32_t start_idx,
    const uint32_t num_tiles,
    const uint32_t tile_bytes,
    const uint32_t num_skipped) {
    cb_wait_front(cb_idx, num_tiles);
    uint32_t l1_read_addr = get_read_ptr(cb_idx) + num_skipped * tile_bytes;
    for (uint32_t t = num_skipped; t < num_tiles; ++t) {
        noc_async_write_page(start_idx + t, addr_gen, l1_read_addr);
        l1_read_addr += tile_bytes;
    }
    if constexpr (UseBarrier) {
        noc_async_write_barrier();
        cb_pop_front(cb_idx, num_tiles);
    }
}

// How many of the block_size tiles at column c of a slice fall in its first num_overlap tiles.
inline uint32_t overlap_in_block(const uint32_t num_overlap, const uint32_t c, const uint32_t block_size) {
    return num_overlap > c ? std::min(num_overlap - c, block_size) : 0U;
}

// Advance (sb, tile_base) to the next (b, sb) block of a Q tensor.
// Packed layout is flat across blocks; head-major gives each (b, h) a contiguous page of Ts*Th
// tiles, so head h at seq tile sb sits at (b*H + h)*Ts*Th + sb*Th. Wrapping sb therefore has to
// skip the other H-1 heads' pages and step past head 0's last seq tile: ((H-1)*Ts + 1)*Th.
template <bool Packed, uint32_t Ts, uint32_t Th, uint32_t n_heads>
FORCE_INLINE void advance_q_block(uint32_t& sb, uint32_t& tile_base) {
    ++sb;
    if constexpr (Packed) {
        tile_base += n_heads * Th;
        if (sb == Ts) {
            sb = 0U;
        }
    } else if (sb < Ts) {
        tile_base += Th;
    } else {
        sb = 0U;
        tile_base += ((n_heads - 1U) * Ts + 1U) * Th;
    }
}

// Head-major tile-row `row` of a [B*H, 1, T, V] tensor -> row of the same tokens in the head-merged
// [B, 1, T, H*V] tensor, counted in rows of Wt tiles: (b*H + h)*Ht + t -> (b*Ht + t)*H + h.
// Ht = H = 1 is the identity.
template <uint32_t Ht, uint32_t num_heads>
FORCE_INLINE uint32_t head_merged_row(const uint32_t row) {
    const uint32_t t = row % Ht;
    const uint32_t h = (row / Ht) % num_heads;
    const uint32_t b = row / (Ht * num_heads);
    return (b * Ht + t) * num_heads + h;
}

/**
 * Read a 2D batch of tiles (num_rows × tiles_per_row) from DRAM into L1.
 * Uses padding: for row >= valid_num_rows or tile >= valid_tiles_per_row, reuses the last valid row/tile.
 * Caller must reserve CB (or have writable L1) and call cb_push_back() after when using a CB.
 *
 * @param UseBarrier If true, call noc_async_read_barrier() at the end. If false, caller must call it later.
 * @param addr_gen Address generator for DRAM (get_noc_addr(tile_idx))
 * @param l1_addr L1 address to write to (contiguous region of num_rows * tiles_per_row * tile_bytes)
 * @param first_row_start Tile index of the first row start
 * @param row_stride Tile stride between rows (e.g. full row length)
 * @param num_rows Number of rows to read (batch height)
 * @param tiles_per_row Number of tiles per row (batch width)
 * @param valid_num_rows Valid rows (rows beyond this are padded from last valid row)
 * @param valid_tiles_per_row Valid tiles per row (columns beyond this are padded from last valid tile)
 * @param tile_bytes Bytes per tile
 */
template <bool UseBarrier = true, typename AddrGen>
inline void read_batched_rows_with_padding(
    const AddrGen& addr_gen,
    uint32_t l1_addr,
    const uint32_t first_row_start,
    const uint32_t row_stride,
    const uint32_t num_rows,
    const uint32_t tiles_per_row,
    const uint32_t valid_num_rows,
    const uint32_t valid_tiles_per_row,
    const uint32_t tile_bytes) {
    for (uint32_t row = 0U; row < num_rows; ++row) {
        const uint32_t actual_row = std::min(row, valid_num_rows - 1U);
        const uint32_t row_tile_start = first_row_start + actual_row * row_stride;
        for (uint32_t t = 0U; t < tiles_per_row; ++t) {
            const uint32_t actual_t = std::min(t, valid_tiles_per_row - 1U);
            const uint64_t noc_addr = addr_gen.get_noc_addr(row_tile_start + actual_t);
            noc_async_read(noc_addr, l1_addr, tile_bytes);
            l1_addr += tile_bytes;
        }
    }
    if constexpr (UseBarrier) {
        noc_async_read_barrier();
    }
}

/**
 * Write a 2D batch of tiles (num_rows × tiles_per_row), packed row-major in L1, to DRAM: the write counterpart of
 * read_batched_rows_with_padding, without the padding. Caller must wait on the CB (or have readable L1) and call
 * cb_pop_front() after when using a CB.
 *
 * @param UseBarrier If true, call noc_async_write_barrier() at the end. If false, caller must call it later.
 * @param addr_gen Address generator for DRAM (get_noc_addr(tile_idx))
 * @param l1_addr L1 address to read from (contiguous region of num_rows * tiles_per_row * tile_bytes)
 * @param first_row_start Tile index of the first row start
 * @param row_stride Tile stride between rows (e.g. full row length)
 * @param num_rows Number of rows to write
 * @param tiles_per_row Number of tiles per row
 * @param tile_bytes Bytes per tile
 */
template <bool UseBarrier = true, typename AddrGen>
inline void write_batched_rows(
    const AddrGen& addr_gen,
    uint32_t l1_addr,
    const uint32_t first_row_start,
    const uint32_t row_stride,
    const uint32_t num_rows,
    const uint32_t tiles_per_row,
    const uint32_t tile_bytes) {
    for (uint32_t row = 0U; row < num_rows; ++row) {
        const uint32_t row_tile_start = first_row_start + row * row_stride;
        for (uint32_t t = 0U; t < tiles_per_row; ++t) {
            noc_async_write(l1_addr, addr_gen.get_noc_addr(row_tile_start + t), tile_bytes);
            l1_addr += tile_bytes;
        }
    }
    if constexpr (UseBarrier) {
        noc_async_write_barrier();
    }
}

// ----- Printing helper functions -----

void print_tile(const uint32_t cb_idx, const uint32_t tile_idx, const bool untilize = false) {
    DPRINT("cb_idx: {} tile_idx: {}\n", cb_idx, tile_idx);
    DPRINT("======\n");
    for (uint16_t r = 0; r < 32; ++r) {
        DPRINT(
            "{} : {}\n",
            (uint)r,
            TileSlice(
                cb_idx,
                tile_idx,
                SliceRange{
                    .h0 = (uint8_t)r,
                    .h1 = (uint8_t)(r + 1),
                    .hs = (uint8_t)1,
                    .w0 = (uint8_t)0,
                    .w1 = (uint8_t)32,
                    .ws = (uint8_t)1},
                true,
                untilize));
    }
    DPRINT("++++++\n");
}

// ----- Multicast synchronization helper functions -----

/**
 * Sender side (with loopback): Signal all receivers INCLUDING self that data is ready.
 * For the loopback case, we also set our own semaphore since we're a receiver too.
 *
 * @param receiver_sem_ptr Local pointer to receiver semaphore
 * @param receiver_sem_addr L1 address of receiver semaphore (same on all receivers)
 * @param noc_start_x Start X coordinate in NOC space
 * @param noc_start_y Start Y coordinate in NOC space
 * @param noc_end_x End X coordinate in NOC space
 * @param noc_end_y End Y coordinate in NOC space
 * @param num_dests_including_self Number of destination cores INCLUDING the sender
 */
inline void mcast_sender_signal_receivers_loopback(
    volatile tt_l1_ptr uint32_t* receiver_sem_ptr,
    const uint32_t receiver_sem_addr,
    const uint32_t noc_start_x,
    const uint32_t noc_start_y,
    const uint32_t noc_end_x,
    const uint32_t noc_end_y,
    const uint32_t num_dests_including_self) {
    noc_semaphore_set(receiver_sem_ptr, 1U);
    const uint64_t receiver_sem_noc_addr =
        get_noc_multicast_addr(noc_start_x, noc_start_y, noc_end_x, noc_end_y, receiver_sem_addr);
    // Use loopback multicast for semaphore as well
    noc_semaphore_set_multicast_loopback_src(receiver_sem_addr, receiver_sem_noc_addr, num_dests_including_self);
    noc_async_atomic_barrier();
}

/**
 * One round of an all-gather of one tile among `num_peers` cores: this core's tile from cb_local goes to slot `slot`
 * of cb_gathered on every peer, itself included, and cb_gathered is pushed with all num_peers tiles once the other
 * peers' tiles have arrived.
 *
 * All peers must create cb_local and cb_gathered with the same tile size, cb_gathered at the same address with
 * 2 * num_peers tiles, and run the same rounds in the same order. A peer can be at most one round ahead, as it needs
 * this core's tile of a round to finish it, so it writes its next round into the other half of cb_gathered as soon
 * as this core has sent its tile. Reserving both halves before sending makes sure that half has been consumed.
 *
 * Semaphore `sem_id` counts the tiles the other peers delivered, so round `round` (counted from 0) is complete at
 * (round + 1) * (num_peers - 1). Call all_gather_tile_finish after the last round.
 *
 * With `in_one_column`, the peers are one column of the NOC in slice order, from peer 0 to peer num_peers - 1, so the
 * tile and the semaphore increments each go out as one multicast instead of one write per peer.
 */
template <uint32_t num_peers>
inline void all_gather_tile(
    const uint32_t cb_local,
    const uint32_t cb_gathered,
    const uint32_t slot,
    const uint32_t (&peer_noc_x)[num_peers],
    const uint32_t (&peer_noc_y)[num_peers],
    const uint32_t sem_id,
    const uint32_t round,
    const bool in_one_column) {
    const uint32_t tile_bytes = get_tile_size(cb_gathered);
    const uint32_t sem_addr = get_semaphore(sem_id);
    cb_wait_front(cb_local, onetile);
    cb_reserve_back(cb_gathered, 2U * num_peers);
    const uint32_t src_addr = get_read_ptr(cb_local);
    const uint32_t dst_addr = get_write_ptr(cb_gathered) + slot * tile_bytes;
    // NOC 1 runs the other way, so its multicast rectangle starts at the far corner.
    const uint32_t first = noc_index == 0U ? 0U : num_peers - 1U;
    const uint32_t last = num_peers - 1U - first;
    if (in_one_column) {
        noc_async_write_multicast_loopback_src(
            src_addr,
            get_noc_multicast_addr(peer_noc_x[first], peer_noc_y[first], peer_noc_x[last], peer_noc_y[last], dst_addr),
            tile_bytes,
            num_peers);
    } else {
        for (uint32_t peer = 0; peer < num_peers; ++peer) {
            noc_async_write(src_addr, get_noc_addr(peer_noc_x[peer], peer_noc_y[peer], dst_addr), tile_bytes);
        }
    }
    // The tile must land before the semaphore increment that announces it.
    noc_async_write_barrier();
    cb_pop_front(cb_local, onetile);
    if (in_one_column) {
        // Without loopback, so this core's own counter is left out.
        noc_semaphore_inc_multicast(
            get_noc_multicast_addr(peer_noc_x[first], peer_noc_y[first], peer_noc_x[last], peer_noc_y[last], sem_addr),
            1U,
            num_peers - 1U);
    } else {
        for (uint32_t peer = 0; peer < num_peers; ++peer) {
            if (peer != slot) {
                noc_semaphore_inc(get_noc_addr(peer_noc_x[peer], peer_noc_y[peer], sem_addr), 1U);
            }
        }
    }
    noc_semaphore_wait_min(get_sem_ptr(sem_id), (round + 1U) * (num_peers - 1U));
    cb_push_back(cb_gathered, num_peers);
}

// After the last round of all_gather_tile every increment to this core has arrived, so its counter can be reset.
inline void all_gather_tile_finish(const uint32_t sem_id) {
    noc_async_atomic_barrier();
    noc_semaphore_set(get_sem_ptr(sem_id), 0U);
}

/**
 * A gather of one 4-byte value per core (e.g. its fp32 partial sum) into one tile of cb_gather on the origin, the core
 * of index 0, for the origin's compute to reduce. cb_gather must sit at the same L1 address on every core. Every other
 * core calls send_partial_to_origin with its index, and the origin calls gather_partials_at_origin. The origin then
 * pushes a tile whose word i holds core i's value and whose words from num_cores on are zero. Semaphore `sem_id`
 * counts the values that arrived.
 */
inline void send_partial_to_origin(
    const uint32_t partial,
    const uint32_t core_index,
    const uint32_t origin_noc_x,
    const uint32_t origin_noc_y,
    const uint32_t cb_gather,
    const uint32_t sem_id) {
    ASSERT(core_index > 0U);  // word 0 is the origin's own
    const uint64_t word_noc_addr =
        get_noc_addr(origin_noc_x, origin_noc_y, get_write_ptr(cb_gather) + core_index * sizeof(uint32_t));
    noc_inline_dw_write(word_noc_addr, partial);
    // The value must land before the increment that announces it, and the increment before the kernel ends.
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(origin_noc_x, origin_noc_y, get_semaphore(sem_id)), 1U);
    noc_async_atomic_barrier();
}

inline void gather_partials_at_origin(
    const uint32_t partial, const uint32_t num_cores, const uint32_t cb_gather, const uint32_t sem_id) {
    cb_reserve_back(cb_gather, onetile);
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_gather));
    words[0] = partial;
    // The other cores write only words 1..num_cores - 1, so the rest is zeroed while they do: stores up to the first
    // word a NoC fill can start at, then the fill.
    constexpr uint32_t words_per_fill_alignment =
        std::max<uint32_t>(1U, NOC_L1_READ_ALIGNMENT_BYTES / sizeof(uint32_t));
    const uint32_t first_filled =
        std::min(round_up(num_cores, words_per_fill_alignment), static_cast<uint32_t>(tt::constants::TILE_HW));
    for (uint32_t i = num_cores; i < first_filled; ++i) {
        words[i] = 0U;
    }
    const Noc noc;
    fill_zeros_async(
        noc, cb_gather, (tt::constants::TILE_HW - first_filled) * sizeof(uint32_t), first_filled * sizeof(uint32_t));
    volatile tt_l1_ptr uint32_t* sem = get_sem_ptr(sem_id);
    noc_semaphore_wait(sem, num_cores - 1U);
    noc_semaphore_set(sem, 0U);
    noc.write_zeros_l1_barrier();
    cb_push_back(cb_gather, onetile);
}

// A row-slice core's place in its row-group: its slice, whether the group is one NOC column it can multicast to, and
// the NOC coordinates of the group's cores in slice order.
template <uint32_t num_slices>
struct RowSlicePeers {
    uint32_t slice = 0U;
    bool in_one_column = false;
    uint32_t noc_x[num_slices] = {};
    uint32_t noc_y[num_slices] = {};
};

// Reads RowSlicePeers from the runtime args at arg_idx, in the order row_slice_exchange_args writes them, and advances
// arg_idx. Without slicing there are no such args, and slice 0 is the whole row.
template <uint32_t num_slices>
inline RowSlicePeers<num_slices> read_row_slice_peers(uint32_t& arg_idx) {
    RowSlicePeers<num_slices> peers;
    if constexpr (num_slices > 1U) {
        peers.slice = get_arg_val<uint32_t>(arg_idx++);
        peers.in_one_column = get_arg_val<uint32_t>(arg_idx++) != 0U;
        for (uint32_t peer = 0; peer < num_slices; ++peer) {
            peers.noc_x[peer] = get_arg_val<uint32_t>(arg_idx++);
            peers.noc_y[peer] = get_arg_val<uint32_t>(arg_idx++);
        }
    }
    return peers;
}
