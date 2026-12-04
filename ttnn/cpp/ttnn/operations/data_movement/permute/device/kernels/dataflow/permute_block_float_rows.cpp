// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "api/tile_constants.h"
#include "experimental/kernel_args.h"

namespace {

// A standard 32x32 block-float tile has four 16x16 faces. Its 64 exponent
// bytes precede the significands, with one exponent per face row.
using tt::constants::FACE_HEIGHT;
using tt::constants::FACE_WIDTH;
using tt::constants::TILE_HEIGHT;
using tt::constants::TILE_WIDTH;
constexpr uint32_t EXPONENT_BYTES = TILE_HEIGHT * TILE_WIDTH / FACE_WIDTH;

struct BlockFloatGroupRef {
    uint32_t tile_id;
    uint32_t exponent_offset;
    uint32_t significand_offset;
};

template <uint32_t RANK, uint32_t GROUP_BYTES>
BlockFloatGroupRef locate_group(const uint32_t (&coords)[RANK], const uint32_t (&tiled_shape)[RANK]) {
    uint32_t tile_id = 0;
    for (uint32_t dim = 0; dim < RANK; ++dim) {
        uint32_t coord = coords[dim];
        if (dim == RANK - 2) {
            coord /= TILE_HEIGHT;
        } else if (dim == RANK - 1) {
            coord /= TILE_WIDTH;
        }
        tile_id = tile_id * tiled_shape[dim] + coord;
    }
    const uint32_t h = coords[RANK - 2] % TILE_HEIGHT;
    const uint32_t w = coords[RANK - 1] % TILE_WIDTH;
    const uint32_t group = ((h / FACE_HEIGHT) * 2 + w / FACE_WIDTH) * FACE_HEIGHT + h % FACE_HEIGHT;
    return {tile_id, group, EXPONENT_BYTES + group * GROUP_BYTES};
}

struct BlockFloatValue {
    uint32_t exponent;
    uint32_t magnitude;  // Normalized to seven bits, including the leading one.
    uint32_t sign;
};

template <uint32_t VALUE_BITS>
BlockFloatValue normalize(uint32_t encoded, uint32_t exponent) {
    const uint32_t sign = encoded >> (VALUE_BITS - 1);
    uint32_t magnitude = (encoded & ((1u << (VALUE_BITS - 1)) - 1)) << (8 - VALUE_BITS);
    if (magnitude == 0) {
        return {0, 0, 0};
    }
    while (magnitude < 64 && exponent > 0) {
        magnitude <<= 1;
        --exponent;
    }
    // Match the BF16 intermediate in the existing permute path: flush denormals
    // to zero and canonicalize NaNs to infinity.
    if (exponent == 0) {
        return {0, 0, 0};
    }
    return {exponent, exponent == 255 ? 64u : magnitude, sign};
}

template <uint32_t VALUE_BITS>
uint32_t encode(const BlockFloatValue& value, uint32_t shared_exponent) {
    if (value.magnitude == 0) {
        return 0;
    }
    const uint32_t shift = shared_exponent - value.exponent;
    // The device packer rounds to BFP8 (ties away from zero), then truncates
    // BFP8 to BFP4. Host from_torch packing uses different rounding rules.
    uint32_t magnitude = shift < 8 ? ((value.magnitude << 1) + (1u << shift)) >> (shift + 1) : 0;
    magnitude = magnitude > 127 ? 127 : magnitude;
    magnitude >>= 8 - VALUE_BITS;
    return magnitude == 0 ? 0 : (value.sign << (VALUE_BITS - 1)) | magnitude;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t RANK = get_arg(args::rank);
    constexpr uint32_t GROUP_BYTES = get_arg(args::group_bytes);
    constexpr uint32_t TILE_BYTES = get_arg(args::tile_bytes);
    constexpr uint32_t VALUE_BITS = GROUP_BYTES * 8 / FACE_WIDTH;
    constexpr uint32_t WIDTH_DIM = get_arg(args::width_dim);
    constexpr uint32_t SOURCE_TILES = get_arg(args::source_tiles);
    constexpr bool WIDTH_FROM_BATCH = WIDTH_DIM < RANK - 2;
    constexpr bool SWAP_HW = WIDTH_DIM == RANK - 2;
    constexpr bool SOURCE_ORDERED = get_arg(args::source_ordered);
    const uint32_t start_work = get_arg(args::start_work);
    const uint32_t end_work = get_arg(args::end_work);

    uint32_t input_shape[RANK], output_shape[RANK], input_tiled_shape[RANK], output_tiled_shape[RANK],
        permutation[RANK];
    for (uint32_t dim = 0; dim < RANK; ++dim) {
        output_shape[dim] = get_vararg(dim);
        input_tiled_shape[dim] = get_vararg(RANK + dim);
        output_tiled_shape[dim] = get_vararg(2 * RANK + dim);
        permutation[dim] = get_vararg(3 * RANK + dim);
        input_shape[permutation[dim]] = output_shape[dim];
    }

    const auto input = TensorAccessor(tensor::input);
    const auto output = TensorAccessor(tensor::output);
    Noc noc;
    // Every NoC transfer finishes before its private scratchpad is reused.
    Scratchpad<volatile uint8_t> source_bytes(scratch::source_tile);
    Scratchpad<volatile uint8_t> output_bytes(scratch::output_tile);
    Scratchpad<volatile uint32_t> source_words(scratch::source_tile);
    Scratchpad<volatile uint32_t> output_words(scratch::output_tile);
    uint32_t cached_source_tiles[SOURCE_TILES];
    for (uint32_t slot = 0; slot < SOURCE_TILES; ++slot) {
        cached_source_tiles[slot] = UINT32_MAX;
    }
    uint32_t previous_rows = 0, previous_columns = 0;

    {
        auto output_lock = output_words.scoped_lock(0, TILE_BYTES / sizeof(uint32_t));
        // Initialize once per worker. Subsequent tiles overwrite every valid
        // group, and only groups that become padding need to be cleared again.
        for (uint32_t word = 0; word < TILE_BYTES / sizeof(uint32_t); ++word) {
            output_words[word] = 0;
        }
    }

    for (uint32_t work_id = start_work; work_id < end_work; ++work_id) {
        uint32_t tile_id = work_id;
        {
            auto output_lock = output_words.scoped_lock(0, TILE_BYTES / sizeof(uint32_t));
            uint32_t output_coords[RANK], input_coords[RANK];
            uint32_t remaining = work_id;
            if constexpr (SOURCE_ORDERED) {
                constexpr uint32_t MOVED_DIM = SWAP_HW ? RANK - 1 : RANK - 2;
                constexpr uint32_t KEPT_DIM = SWAP_HW ? RANK - 2 : RANK - 1;
                // Enumerate input batch coordinates, retained tile coordinate,
                // then moved row/column. Up to 32 consecutive outputs reuse a
                // source tile. Logical extents avoid work for padded positions.
                input_coords[MOVED_DIM] = remaining % input_shape[MOVED_DIM];
                remaining /= input_shape[MOVED_DIM];
                input_coords[KEPT_DIM] = remaining % output_tiled_shape[RANK - 1];
                remaining /= output_tiled_shape[RANK - 1];
                for (uint32_t dim = RANK - 2; dim-- > 0;) {
                    input_coords[dim] = remaining % input_shape[dim];
                    remaining /= input_shape[dim];
                }
                // Output H is the singleton input batch dimension. Output W is
                // already in tile units; all outer coordinates are logical.
                tile_id = 0;
                for (uint32_t dim = 0; dim < RANK; ++dim) {
                    output_coords[dim] = input_coords[permutation[dim]];
                    tile_id = tile_id * output_tiled_shape[dim] + output_coords[dim];
                }
            } else {
                for (uint32_t dim = RANK; dim-- > 0;) {
                    output_coords[dim] = remaining % output_tiled_shape[dim];
                    remaining /= output_tiled_shape[dim];
                }
            }
            const uint32_t first_h = output_coords[RANK - 2] * TILE_HEIGHT;
            const uint32_t first_w = output_coords[RANK - 1] * TILE_WIDTH;
            const uint32_t remaining_rows = first_h < output_shape[RANK - 2] ? output_shape[RANK - 2] - first_h : 0;
            const uint32_t remaining_columns = first_w < output_shape[RANK - 1] ? output_shape[RANK - 1] - first_w : 0;
            const uint32_t valid_rows = remaining_rows < TILE_HEIGHT ? remaining_rows : TILE_HEIGHT;
            const uint32_t valid_columns = remaining_columns < TILE_WIDTH ? remaining_columns : TILE_WIDTH;

            if (valid_rows < previous_rows || valid_columns < previous_columns) {
                for (uint32_t row = 0; row < previous_rows; ++row) {
                    for (uint32_t face_w = 0; face_w * FACE_WIDTH < previous_columns; ++face_w) {
                        if (row >= valid_rows || face_w * FACE_WIDTH >= valid_columns) {
                            const uint32_t group = ((row / FACE_HEIGHT) * 2 + face_w) * FACE_HEIGHT + row % FACE_HEIGHT;
                            output_bytes[group] = 0;
                            for (uint32_t word = 0; word < GROUP_BYTES / sizeof(uint32_t); ++word) {
                                output_words[(EXPONENT_BYTES + group * GROUP_BYTES) / sizeof(uint32_t) + word] = 0;
                            }
                        }
                    }
                }
            }
            previous_rows = valid_rows;
            previous_columns = valid_columns;

            const uint32_t valid_faces = (valid_columns + FACE_WIDTH - 1) / FACE_WIDTH;
            // When W comes from a batch dimension, each lane has its own source
            // tile. Finish one face column before the next, reusing those tiles
            // across output rows instead of reloading all of them for each group.
            for (uint32_t outer = 0; outer < (WIDTH_FROM_BATCH ? valid_faces : valid_rows); ++outer) {
                for (uint32_t inner = 0; inner < (WIDTH_FROM_BATCH ? valid_rows : valid_faces); ++inner) {
                    const uint32_t row = WIDTH_FROM_BATCH ? inner : outer;
                    const uint32_t face_w = WIDTH_FROM_BATCH ? outer : inner;
                    output_coords[RANK - 2] = first_h + row;
                    output_coords[RANK - 1] = first_w + face_w * FACE_WIDTH;
                    const uint32_t remaining_lanes = valid_columns - face_w * FACE_WIDTH;
                    const uint32_t valid_lanes = remaining_lanes < FACE_WIDTH ? remaining_lanes : FACE_WIDTH;
                    // Inverse coordinate mapping: out[d] came from input[permutation[d]].
                    for (uint32_t dim = 0; dim < RANK; ++dim) {
                        input_coords[permutation[dim]] = output_coords[dim];
                    }
                    const auto source_group = locate_group<RANK, GROUP_BYTES>(input_coords, input_tiled_shape);
                    if constexpr (!WIDTH_FROM_BATCH) {
                        if (source_group.tile_id != cached_source_tiles[0]) {
                            noc.async_read(
                                input,
                                source_words,
                                TILE_BYTES,
                                {.page_id = source_group.tile_id},
                                {.offset_bytes = 0});
                            noc.async_read_barrier();
                            cached_source_tiles[0] = source_group.tile_id;
                        }
                    }

                    const uint32_t output_group = ((row / FACE_HEIGHT) * 2 + face_w) * FACE_HEIGHT + row % FACE_HEIGHT;
                    const uint32_t output_word = (EXPONENT_BYTES + output_group * GROUP_BYTES) / sizeof(uint32_t);
                    if constexpr (WIDTH_DIM == RANK - 1) {
                        // W is unchanged: copy complete groups without requantizing.
                        // Mask only the final partial group, preserving its exponent.
                        auto source_lock = source_words.scoped_lock(0, TILE_BYTES / sizeof(uint32_t));
                        output_bytes[output_group] = source_bytes[source_group.exponent_offset];
                        const uint32_t source_word = source_group.significand_offset / sizeof(uint32_t);
                        for (uint32_t word = 0; word < GROUP_BYTES / sizeof(uint32_t); ++word) {
                            const int32_t bits =
                                static_cast<int32_t>(valid_lanes * VALUE_BITS) - static_cast<int32_t>(word * 32);
                            const uint32_t mask = bits >= 32 ? UINT32_MAX : (bits > 0 ? (1u << bits) - 1 : 0);
                            output_words[output_word + word] = source_words[source_word + word] & mask;
                        }
                    } else {
                        BlockFloatValue values[FACE_WIDTH];
                        uint32_t shared_exponent = 0;
                        if constexpr (SWAP_HW) {
                            // A column of one input face becomes an output face
                            // row; its 16 source groups fit in the same tile.
                            auto source_lock = source_words.scoped_lock(0, TILE_BYTES / sizeof(uint32_t));
                            const uint32_t column = input_coords[RANK - 1] % FACE_WIDTH;
                            for (uint32_t lane = 0; lane < valid_lanes; ++lane) {
                                const uint32_t byte_offset =
                                    source_group.significand_offset + lane * GROUP_BYTES + column * VALUE_BITS / 8;
                                const uint32_t encoded =
                                    (source_bytes[byte_offset] >> (column * VALUE_BITS % 8)) & ((1u << VALUE_BITS) - 1);
                                values[lane] =
                                    normalize<VALUE_BITS>(encoded, source_bytes[source_group.exponent_offset + lane]);
                            }
                        } else {
                            // N/C (or another outer dimension) becomes W. Cache
                            // one tile per lane; the inverse mapping selects a
                            // scalar from each tile, with its original exponent.
                            const uint32_t first_input_lane = input_coords[WIDTH_DIM];
                            const uint32_t column = input_coords[RANK - 1] % FACE_WIDTH;
                            for (uint32_t lane = 0; lane < valid_lanes; ++lane) {
                                input_coords[WIDTH_DIM] = first_input_lane + lane;
                                const auto group = locate_group<RANK, GROUP_BYTES>(input_coords, input_tiled_shape);
                                const uint32_t cache_offset = lane * TILE_BYTES;
                                if (group.tile_id != cached_source_tiles[lane]) {
                                    noc.async_read(
                                        input,
                                        source_words,
                                        TILE_BYTES,
                                        {.page_id = group.tile_id},
                                        {.offset_bytes = cache_offset});
                                    noc.async_read_barrier();
                                    cached_source_tiles[lane] = group.tile_id;
                                }
                                auto source_lock = source_words.scoped_lock(
                                    cache_offset / sizeof(uint32_t), TILE_BYTES / sizeof(uint32_t));
                                const uint32_t byte_offset =
                                    cache_offset + group.significand_offset + column * VALUE_BITS / 8;
                                const uint32_t encoded =
                                    (source_bytes[byte_offset] >> (column * VALUE_BITS % 8)) & ((1u << VALUE_BITS) - 1);
                                values[lane] =
                                    normalize<VALUE_BITS>(encoded, source_bytes[cache_offset + group.exponent_offset]);
                            }
                        }
                        for (uint32_t lane = 0; lane < valid_lanes; ++lane) {
                            if (values[lane].exponent > shared_exponent) {
                                shared_exponent = values[lane].exponent;
                            }
                        }
                        output_bytes[output_group] = shared_exponent;
                        uint32_t packed[GROUP_BYTES / sizeof(uint32_t)] = {};
                        // Padding lanes are already zero; they need no source read,
                        // exponent calculation, or encoding.
                        if (shared_exponent != 0) {
                            for (uint32_t lane = 0; lane < valid_lanes; ++lane) {
                                packed[lane * VALUE_BITS / 32] |= encode<VALUE_BITS>(values[lane], shared_exponent)
                                                                  << (lane * VALUE_BITS % 32);
                            }
                        }
                        for (uint32_t word = 0; word < GROUP_BYTES / sizeof(uint32_t); ++word) {
                            output_words[output_word + word] = packed[word];
                        }
                    }
                }
            }
        }
        noc.async_write(output_words, output, TILE_BYTES, {.offset_bytes = 0}, {.page_id = tile_id});
        noc.async_write_barrier();
    }
}
