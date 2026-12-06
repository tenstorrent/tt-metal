// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/tools/profiler/tracy_debug_zones.hpp"
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <cstddef>
#include <functional>
#include <numeric>
#include <ostream>

#include <tt_stl/assert.hpp>
#include "tt-metalium/data_formats/tile_constants.hpp"
#include <tt_stl/span.hpp>

std::ostream& operator<<(std::ostream& os, TensorLayoutType layout) {
    switch (layout) {
        case TensorLayoutType::LIN_ROW_MAJOR: os << "LIN_ROW_MAJOR"; break;
        case TensorLayoutType::TILED_SWIZZLED: os << "TILED_SWIZZLED"; break;
        case TensorLayoutType::TILED_NFACES: os << "TILED_NFACES"; break;
    }
    return os;
}

TensAddr::TensAddr(const std::vector<std::uint32_t>& shape) : sh(shape) {}

std::uint32_t TensAddr::numel() const {
    return std::accumulate(sh.begin(), sh.end(), std::uint32_t{1}, std::multiplies<>{});
}

int TensAddr::offs(int n, int c, int h, int w) {
    TT_FATAL(
        sh.size() >= 4 && std::uint32_t(n) < sh[0] && std::uint32_t(c) < sh[1] && std::uint32_t(h) < sh[2] &&
            std::uint32_t(w) < sh[3],
        "Index ({}, {}, {}, {}) is outside the rank-{} shape",
        n,
        c,
        h,
        w,
        sh.size());
    return w + (sh[3] * h) + (sh[2] * sh[3] * c) + (sh[1] * sh[2] * sh[3] * n);
}

std::uint32_t round_up_to_mul16(std::uint32_t val) { return ((val & 15) == 0) ? val : (val | 15) + 1; }

std::uint32_t round_up_to_mul32(std::uint32_t val) { return ((val & 31) == 0) ? val : (val | 31) + 1; }

std::uint32_t round_up_to_tile(int val, int tile_val) { return (val + tile_val - 1) & ~(tile_val - 1); }

// Converts a linear non-zero-padded row-major tensor to 32-swizzled tilized row-major tensor
template <typename T>
std::vector<T> to_tile_major_layout_swizzled(
    ttsl::Span<const T> in_row_major, const PhysicalSize& shape, std::optional<PhysicalSize> tile_shape) {
    TTZoneScopedD(DATA_FORMAT);
    std::vector<T> tilized_result;
    if (in_row_major.size() == 0) {
        return tilized_result;
    }

    size_t tile_H = tile_shape.has_value() ? tile_shape.value()[0] : tt::constants::TILE_HEIGHT;
    size_t tile_W = tile_shape.has_value() ? tile_shape.value()[1] : tt::constants::TILE_WIDTH;

    size_t H = shape[0];
    size_t W = shape[1];
    size_t B = in_row_major.size() / (H * W);

    TT_FATAL(!in_row_major.empty() and H > 0 and W > 0, "None of the input size, H, nor W can be 0");
    TT_FATAL((in_row_major.size() % (H * W)) == 0, "Input size must be divisible by H and W");
    TT_FATAL((H % tile_H == 0) and (W % tile_W == 0), "H and W must be divisible by {} and {}", tile_H, tile_W);

    tilized_result.resize(in_row_major.size());
    for (size_t b = 0; b < B; b++) {
        for (size_t hs = 0; hs < H; hs += tile_H) {
            for (size_t ws = 0; ws < W; ws += tile_W) {
                for (size_t ht = 0; ht < tile_H; ht++) {
                    size_t src_idx = (b * H * W) + ((hs + ht) * W) + ws;
                    size_t dst_idx = (b * H * W) + (hs * W) + (ws * tile_H) + (ht * tile_W);
                    std::memcpy(&tilized_result[dst_idx], &in_row_major[src_idx], tile_W * sizeof(T));
                }
            }
        }
    }

    return tilized_result;
}

// Converts a 32-swizzled tilized row-major tensor to a linear 32-zero-padded row-major tensor
template <typename T>
std::vector<T> convert_layout_tile_swizzled_to_row_major(
    ttsl::Span<const T> in_tile_swizzled, const PhysicalSize& shape, std::optional<PhysicalSize> tile_shape) {
    TTZoneScopedD(DATA_FORMAT);
    std::vector<T> result;
    if (in_tile_swizzled.size() == 0) {
        return result;
    }

    size_t tile_H = tile_shape.has_value() ? tile_shape.value()[0] : tt::constants::TILE_HEIGHT;
    size_t tile_W = tile_shape.has_value() ? tile_shape.value()[1] : tt::constants::TILE_WIDTH;

    // Untilize into row major
    size_t H = shape[0];
    size_t W = shape[1];
    size_t B = in_tile_swizzled.size() / (H * W);

    TT_FATAL(!in_tile_swizzled.empty() and H > 0 and W > 0, "None of the input size, H, nor W can be 0");
    TT_FATAL((in_tile_swizzled.size() % (H * W)) == 0, "Input size must be divisible by H and W");
    TT_FATAL((H % tile_H == 0) and (W % tile_W == 0), "H and W must be divisible by {} and {}", tile_H, tile_W);

    result.resize(in_tile_swizzled.size());
    for (size_t b = 0; b < B; b++) {
        for (size_t hs = 0; hs < H; hs += tile_H) {
            for (size_t ws = 0; ws < W; ws += tile_W) {
                for (size_t ht = 0; ht < tile_H; ht++) {
                    // Note: the only difference with tilize_row_major - switched src and dst indices
                    size_t src_idx = (b * H * W) + (hs * W) + (ws * tile_H) + (ht * tile_W);
                    size_t dst_idx = (b * H * W) + ((hs + ht) * W) + ws;
                    std::memcpy(&result[dst_idx], &in_tile_swizzled[src_idx], tile_W * sizeof(T));
                }
            }
        }
    }
    return result;
}

template <class T>
std::vector<T> convert_layout_tile_swizzled_to_tile_nfaces(
    ttsl::Span<const T> in_tile_swizzled,
    std::optional<PhysicalSize> tile_shape,
    std::optional<PhysicalSize> face_shape,
    const bool transpose_face,
    bool transpose_face_order) {
    TTZoneScopedD(DATA_FORMAT);
    std::vector<T> result;
    if (in_tile_swizzled.size() == 0) {
        return result;
    }

    size_t tile_H = tile_shape.has_value() ? tile_shape.value()[0] : tt::constants::TILE_HEIGHT;
    size_t tile_W = tile_shape.has_value() ? tile_shape.value()[1] : tt::constants::TILE_WIDTH;
    size_t face_H = face_shape.has_value() ? face_shape.value()[0] : tt::constants::FACE_HEIGHT;
    size_t face_W = face_shape.has_value() ? face_shape.value()[1] : tt::constants::FACE_WIDTH;
    size_t tile_HW = tile_H * tile_W;
    size_t face_HW = face_H * face_W;
    size_t row_faces = tile_H / face_H;
    size_t col_faces = tile_W / face_W;

    // We don't transpose face order if we have only one face in the row or column
    transpose_face_order = transpose_face_order && row_faces > 1 && col_faces > 1;

    TT_FATAL(in_tile_swizzled.size() % tile_HW == 0, "Input size must be divisible by tile size");
    result.resize(in_tile_swizzled.size());
    size_t num_tiles = in_tile_swizzled.size() / tile_HW;
    size_t num_faces_col = tile_W / face_W;
    size_t num_faces_row = tile_H / face_H;

    for (size_t tile_idx = 0; tile_idx < num_tiles; tile_idx++) {
        size_t tile_offset = tile_idx * tile_HW;
        for (size_t face_y = 0; face_y < num_faces_row; face_y++) {
            for (size_t face_x = 0; face_x < num_faces_col; face_x++) {
                size_t face_y_dst = transpose_face_order ? face_x : face_y;
                size_t face_x_dst = transpose_face_order ? face_y : face_x;

                if (transpose_face) {
                    // Store the face transposed. Logical (row, col) lands at col * face_H + row, which is
                    // col * face_W + row when the face is square.
                    for (size_t row = 0; row < face_H; row++) {
                        for (size_t col = 0; col < face_W; col++) {
                            size_t src_index =
                                tile_offset + (face_y * (face_H * tile_W)) + (face_x * face_W) + (row * tile_W) + col;
                            size_t dst_index = tile_offset + (face_y_dst * (face_H * tile_W)) + (face_x_dst * face_HW) +
                                               (col * face_H) + row;
                            result[dst_index] = in_tile_swizzled[src_index];
                        }
                    }
                } else {
                    for (size_t row = 0; row < face_H; row++) {
                        size_t src_index =
                            tile_offset + (face_y * (face_H * tile_W)) + (face_x * face_W) + (row * tile_W);
                        size_t dst_index =
                            tile_offset + (face_y_dst * (face_H * tile_W)) + (face_x_dst * face_HW) + (row * face_W);
                        std::memcpy(&result[dst_index], &in_tile_swizzled[src_index], face_W * sizeof(T));
                    }
                }
            }
        }
    }

    return result;
}

template <class T>
std::vector<T> convert_layout_tile_nfaces_to_tile_swizzled(
    ttsl::Span<const T> in_tile_nfaces,
    std::optional<PhysicalSize> tile_shape,
    std::optional<PhysicalSize> face_shape,
    const bool transpose_face,
    bool transpose_face_order) {
    TTZoneScopedD(DATA_FORMAT);
    std::vector<T> result(in_tile_nfaces.size());
    if (in_tile_nfaces.size() == 0) {
        return result;
    }
    size_t tile_H = tile_shape.has_value() ? tile_shape.value()[0] : tt::constants::TILE_HEIGHT;
    size_t tile_W = tile_shape.has_value() ? tile_shape.value()[1] : tt::constants::TILE_WIDTH;
    size_t face_H = face_shape.has_value() ? face_shape.value()[0] : tt::constants::FACE_HEIGHT;
    size_t face_W = face_shape.has_value() ? face_shape.value()[1] : tt::constants::FACE_WIDTH;
    size_t tile_HW = tile_H * tile_W;
    size_t face_HW = face_H * face_W;

    size_t row_faces = tile_H / face_H;
    size_t col_faces = tile_W / face_W;
    size_t num_faces_col = tile_W / face_W;
    size_t num_faces_row = tile_H / face_H;

    // We don't transpose face order if we have only one face in the row or column
    transpose_face_order = transpose_face_order && row_faces > 1 && col_faces > 1;

    TT_FATAL(in_tile_nfaces.size() % tile_HW == 0, "Input size must be divisible by tile size");
    size_t num_tiles = in_tile_nfaces.size() / tile_HW;
    for (size_t tile_idx = 0; tile_idx < num_tiles; tile_idx++) {
        size_t tile_start = tile_idx * tile_HW;

        if (transpose_face) {
            for (size_t face_y = 0; face_y < num_faces_row; face_y++) {
                for (size_t face_x = 0; face_x < num_faces_col; face_x++) {
                    size_t face_y_src = transpose_face_order ? face_x : face_y;
                    size_t face_x_src = transpose_face_order ? face_y : face_x;
                    // Inverse of the swizzled->nfaces transpose: read logical (row, col) from
                    // transposed storage at col * face_H + row and write it back in tile row-major.
                    for (size_t row = 0; row < face_H; row++) {
                        for (size_t col = 0; col < face_W; col++) {
                            size_t src_idx = tile_start + (face_y_src * (face_H * tile_W)) + (face_x_src * face_HW) +
                                             (col * face_H) + row;
                            size_t dst_idx =
                                tile_start + (face_y * (face_H * tile_W)) + (face_x * face_W) + (row * tile_W) + col;
                            result[dst_idx] = in_tile_nfaces[src_idx];
                        }
                    }
                }
            }
        } else {
            size_t src_face_start = 0;
            for (size_t face_y = 0; face_y < num_faces_row; face_y++) {
                for (size_t face_x = 0; face_x < num_faces_col; face_x++) {
                    if (!transpose_face_order) {
                        src_face_start = tile_start + face_y * (face_H * tile_W) + face_x * face_HW;
                    } else {
                        src_face_start = tile_start + face_x * (face_H * tile_W) + face_y * face_HW;
                    }
                    size_t dst_face_start = tile_start + (face_y * (face_H * tile_W)) + (face_x * face_W);
                    for (size_t row = 0; row < face_H; row++) {
                        size_t src_idx = src_face_start + (row * face_W);
                        size_t dst_idx = dst_face_start + (row * tile_W);
                        std::memcpy(&result[dst_idx], &in_tile_nfaces[src_idx], face_W * sizeof(T));
                    }
                }
            }
        }
    }

    return result;
}

template <typename T>
std::vector<T> to_tile_major_layout_nfaces(
    ttsl::Span<const T> in_row_major,
    const PhysicalSize& shape,
    std::optional<PhysicalSize> tile_shape,
    std::optional<PhysicalSize> face_shape,
    const bool transpose_face,
    const bool transpose_face_order) {
    TTZoneScopedD(DATA_FORMAT);

    size_t H = shape[0];
    size_t W = shape[1];
    size_t batch_size = H * W;
    size_t B = in_row_major.size() / batch_size;  // Number of batches

    std::vector<T> tilized_input;
    tilized_input.reserve(in_row_major.size());

    size_t tile_H = tile_shape.has_value() ? tile_shape.value()[0] : tt::constants::TILE_HEIGHT;
    size_t tile_W = tile_shape.has_value() ? tile_shape.value()[1] : tt::constants::TILE_WIDTH;
    size_t face_H = face_shape.has_value() ? face_shape.value()[0] : tt::constants::FACE_HEIGHT;
    size_t face_W = face_shape.has_value() ? face_shape.value()[1] : tt::constants::FACE_WIDTH;

    size_t row_tiles = H / tile_H;
    size_t col_tiles = W / tile_W;
    size_t row_of_tiles_num_elements = tile_H * W;

    TT_FATAL(!in_row_major.empty() and H > 0 and W > 0, "None of the input size, H, nor W can be 0");
    TT_FATAL((in_row_major.size() % (H * W)) == 0, "Input size must be divisible by H and W");
    TT_FATAL((H % tile_H == 0) and (W % tile_W == 0), "H and W must be divisible by {} and {}", tile_H, tile_W);

    auto write_face = [&](size_t face_idx, size_t face_height, size_t face_width, size_t stride) {
        size_t offset = tilized_input.size();
        tilized_input.resize(offset + (face_height * face_width));
        T* dst = tilized_input.data() + offset;
        const T* src = in_row_major.data() + face_idx;
        if (!transpose_face) {
            for (size_t row = 0; row < face_height; row++) {
                std::memcpy(dst, src, face_width * sizeof(T));
                dst += face_width;
                src += stride;
            }
        } else {
            for (size_t row = 0; row < face_height; row++) {
                for (size_t col = 0; col < face_width; col++) {
                    dst[(col * face_height) + row] = src[(row * stride) + col];
                }
            }
        }
    };

    size_t batch_start = 0;
    for (size_t b = 0; b < B; b++) {
        size_t tile_start = batch_start;
        for (size_t row_tile = 0; row_tile < row_tiles; row_tile++) {
            size_t row_tile_start = tile_start;
            for (size_t col_tile = 0; col_tile < col_tiles; col_tile++) {
                if (!transpose_face_order) {
                    for (size_t face_h_index = 0; face_h_index < tile_H / face_H; face_h_index++) {
                        for (size_t face_w_index = 0; face_w_index < tile_W / face_W; face_w_index++) {
                            size_t src_idx = row_tile_start + (face_w_index * face_W) + (face_h_index * face_H * W);
                            write_face(src_idx, face_H, face_W, W);
                        }
                    }
                } else {
                    for (size_t face_w_index = 0; face_w_index < tile_W / face_W; face_w_index++) {
                        for (size_t face_h_index = 0; face_h_index < tile_H / face_H; face_h_index++) {
                            size_t src_idx = row_tile_start + (face_w_index * face_W) + (face_h_index * face_H * W);
                            write_face(src_idx, face_H, face_W, W);
                        }
                    }
                }
                row_tile_start += tile_W;
            }
            tile_start += row_of_tiles_num_elements;
        }
        batch_start += batch_size;
    }

    return tilized_input;
}

template <typename T>
std::vector<T> convert_layout_tile_nfaces_to_row_major(
    ttsl::Span<const T> in_nfaces,
    const PhysicalSize& shape,
    std::optional<PhysicalSize> tile_shape,
    std::optional<PhysicalSize> face_shape,
    const bool transpose_face,
    bool transpose_face_order) {
    TTZoneScopedD(DATA_FORMAT);

    size_t H = shape[0];
    size_t W = shape[1];
    size_t batch_size = H * W;
    size_t B = in_nfaces.size() / batch_size;

    std::vector<T> output(in_nfaces.size());

    size_t tile_H = tile_shape.has_value() ? tile_shape.value()[0] : tt::constants::TILE_HEIGHT;
    size_t tile_W = tile_shape.has_value() ? tile_shape.value()[1] : tt::constants::TILE_WIDTH;
    size_t face_H = face_shape.has_value() ? face_shape.value()[0] : tt::constants::FACE_HEIGHT;
    size_t face_W = face_shape.has_value() ? face_shape.value()[1] : tt::constants::FACE_WIDTH;

    size_t row_faces = tile_H / face_H;
    size_t col_faces = tile_W / face_W;
    size_t tile_rows = H / tile_H;
    size_t tile_cols = W / tile_W;

    // We don't transpose face order if we have only one face in the row or column
    transpose_face_order = transpose_face_order && row_faces > 1 && col_faces > 1;

    TT_FATAL(!in_nfaces.empty() and H > 0 and W > 0, "None of the input size, H, nor W can be 0");
    TT_FATAL((in_nfaces.size() % (H * W)) == 0, "Input size must be divisible by H and W");
    TT_FATAL((H % tile_H == 0) and (W % tile_W == 0), "H and W must be divisible by {} and {}", tile_H, tile_W);

    // Both branches write the same face rectangle. Check its extent once, not on every face.
    if (tile_rows > 0 && tile_cols > 0 && row_faces > 0 && col_faces > 0) {
        const size_t batches = in_nfaces.size() / batch_size;
        const size_t last_batch = (batches - 1) * batch_size;
        const size_t last_in_tile = last_batch + ((tile_rows - 1) * tile_H * W) + ((tile_cols - 1) * tile_H * tile_W);
        const size_t src_end = last_in_tile + ((row_faces - 1) * face_H * tile_W) + (col_faces * face_H * face_W);
        const size_t last_out_tile = last_batch + ((tile_rows - 1) * tile_H * W) + ((tile_cols - 1) * tile_W);
        const size_t dst_end =
            last_out_tile + ((row_faces - 1) * face_H * W) + ((col_faces - 1) * face_W) + ((face_H - 1) * W) + face_W;
        TT_FATAL(src_end <= in_nfaces.size(), "src_idx: {} in_data.size(): {}", src_end, in_nfaces.size());
        TT_FATAL(dst_end <= output.size(), "dst_idx: {} out_data.size(): {}", dst_end, output.size());
    }

    auto write_face =
        [&](std::vector<T>& out_data, ttsl::Span<const T> in_data, size_t in_face_start, size_t out_face_start) {
            if (!transpose_face) {
                for (size_t row = 0; row < face_H; row++) {
                    size_t src_idx = in_face_start + (row * face_W);
                    size_t dst_idx = out_face_start + (row * tile_W * tile_cols);
                    std::memcpy(&out_data[dst_idx], &in_data[src_idx], face_W * sizeof(T));
                }
            } else {
                // Stored face is transposed: logical (row, col) lives at col * face_H + row.
                for (size_t row = 0; row < face_H; row++) {
                    for (size_t col = 0; col < face_W; col++) {
                        size_t src_idx = in_face_start + (col * face_H) + row;
                        size_t dst_idx = out_face_start + (row * tile_W * tile_cols) + col;
                        out_data[dst_idx] = in_data[src_idx];
                    }
                }
            }
        };

    size_t batch_start = 0;
    for (size_t b = 0; b < B; b++) {
        for (size_t tile_row = 0; tile_row < tile_rows; tile_row++) {
            for (size_t tile_col = 0; tile_col < tile_cols; tile_col++) {
                size_t in_tile_start = batch_start + (tile_row * tile_H * W) + (tile_col * tile_H * tile_W);
                size_t out_tile_start = batch_start + (tile_row * tile_H * W) + (tile_col * tile_W);

                for (size_t face_h_idx = 0; face_h_idx < row_faces; face_h_idx++) {
                    for (size_t face_w_idx = 0; face_w_idx < col_faces; face_w_idx++) {
                        size_t in_face_start =
                            in_tile_start + (face_h_idx * face_H * tile_W) + (face_w_idx * face_H * face_W);

                        auto face_h_idx_dst = transpose_face_order ? face_w_idx : face_h_idx;
                        auto face_w_idx_dst = transpose_face_order ? face_h_idx : face_w_idx;
                        size_t out_face_start =
                            out_tile_start + (face_h_idx_dst * face_H * W) + (face_w_idx_dst * face_W);
                        write_face(output, in_nfaces, in_face_start, out_face_start);
                    }
                }
            }
        }
        batch_start += batch_size;
    }

    return output;
}

template <typename T>
std::vector<T> convert_layout(
    ttsl::Span<const T> inp,
    const PhysicalSize& shape,
    TensorLayoutType inL,
    TensorLayoutType outL,
    std::optional<PhysicalSize> tile_shape,
    std::optional<PhysicalSize> face_shape,
    const bool transpose_within_face,
    const bool transpose_of_faces) {
    TTZoneScopedD(DATA_FORMAT);
    if (inp.size() == 0) {
        return std::vector<T>();
    }

    switch (inL) {
        case TensorLayoutType::TILED_SWIZZLED:
            if (outL == TensorLayoutType::TILED_NFACES) {
                return convert_layout_tile_swizzled_to_tile_nfaces<T>(
                    inp, tile_shape, face_shape, transpose_within_face, transpose_of_faces);
            } else if (outL == TensorLayoutType::LIN_ROW_MAJOR) {
                return convert_layout_tile_swizzled_to_row_major<T>(inp, shape, tile_shape);
            } else {
                TT_ASSERT(false && "Unsupported conversion.");
            }
            break;
        case TensorLayoutType::LIN_ROW_MAJOR:
            if (outL == TensorLayoutType::TILED_SWIZZLED) {
                return to_tile_major_layout_swizzled<T>(inp, shape, tile_shape);
            } else if (outL == TensorLayoutType::TILED_NFACES) {
                return to_tile_major_layout_nfaces(
                    inp, shape, tile_shape, face_shape, transpose_within_face, transpose_of_faces);
            } else {
                TT_ASSERT(false && "Unsupported conversion.");
            }
            break;
        case TensorLayoutType::TILED_NFACES:
            if (outL == TensorLayoutType::TILED_SWIZZLED) {
                return convert_layout_tile_nfaces_to_tile_swizzled<T>(
                    inp, tile_shape, face_shape, transpose_within_face, transpose_of_faces);
            } else if (outL == TensorLayoutType::LIN_ROW_MAJOR) {
                return convert_layout_tile_nfaces_to_row_major(
                    inp, shape, tile_shape, face_shape, transpose_within_face, transpose_of_faces);
            } else {
                TT_ASSERT(false && "Unsupported conversion");
            }
            break;
        default: TT_ASSERT(false && "Unsupported conversion");
    }
    return std::vector<T>();
}

template <typename T>
std::vector<T> convert_layout(
    ttsl::Span<const T> inp,
    ttsl::Span<const uint32_t> shape,
    TensorLayoutType inL,
    TensorLayoutType outL,
    std::optional<PhysicalSize> tile_shape,
    std::optional<PhysicalSize> face_shape,
    const bool transpose_within_face,
    const bool transpose_of_faces) {
    TTZoneScopedD(DATA_FORMAT);
    TT_FATAL(shape.size() >= 2, "Shape size {} must be at least rank 2!", shape.size());
    uint32_t H = shape[shape.size() - 2];
    uint32_t W = shape[shape.size() - 1];
    for (size_t i = 0; i < shape.size() - 2; i++) {
        H *= shape[i];
    }
    return convert_layout(
        inp, PhysicalSize{H, W}, inL, outL, tile_shape, face_shape, transpose_within_face, transpose_of_faces);
}

template <typename T>
std::vector<T> tilize_swizzled(const std::vector<T>& input, uint32_t m, uint32_t n) {
    TT_FATAL(!input.empty() and m > 0 and n > 0, "None of the input size, m, nor n can be 0");
    TT_FATAL((input.size() % (m * n)) == 0, "Input size must be divisible by m  and n");

    return convert_layout<T>(
        input, PhysicalSize{m, n}, TensorLayoutType::LIN_ROW_MAJOR, TensorLayoutType::TILED_SWIZZLED);
}

template <typename T>
std::vector<T> untilize_swizzled(const std::vector<T>& input, uint32_t m, uint32_t n) {
    TT_FATAL(!input.empty() and m > 0 and n > 0, "None of the input size, m, nor n can be 0");
    TT_FATAL((input.size() % (m * n)) == 0, "Input size must be divisible by m  and n");

    return convert_layout<T>(
        input, PhysicalSize{m, n}, TensorLayoutType::TILED_SWIZZLED, TensorLayoutType::LIN_ROW_MAJOR);
}

template <typename T>
std::vector<T> tilize_nfaces(const std::vector<T>& input, uint32_t m, uint32_t n) {
    TT_FATAL(!input.empty() and m > 0 and n > 0, "None of the input size, m, nor n can be 0");
    TT_FATAL((input.size() % (m * n)) == 0, "Input size must be divisible by m  and n");

    return convert_layout<T>(
        input, PhysicalSize{m, n}, TensorLayoutType::LIN_ROW_MAJOR, TensorLayoutType::TILED_NFACES);
}

template <typename T>
std::vector<T> untilize_nfaces(const std::vector<T>& input, uint32_t m, uint32_t n) {
    TT_FATAL(!input.empty() and m > 0 and n > 0, "None of the input size, m, nor n can be 0");
    TT_FATAL((input.size() % (m * n)) == 0, "Input size must be divisible by m  and n");

    return convert_layout<T>(
        input, PhysicalSize{m, n}, TensorLayoutType::TILED_NFACES, TensorLayoutType::LIN_ROW_MAJOR);
}

// Explicit instantiations
// clang-format off
template std::vector<float> convert_layout_tile_swizzled_to_tile_nfaces<float>(ttsl::Span<const float>, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<uint16_t> convert_layout_tile_swizzled_to_tile_nfaces<uint16_t>(ttsl::Span<const uint16_t>, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<uint32_t> convert_layout_tile_swizzled_to_tile_nfaces<uint32_t>(ttsl::Span<const uint32_t>, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<bfloat16> convert_layout_tile_swizzled_to_tile_nfaces<bfloat16>(ttsl::Span<const bfloat16>, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);

template std::vector<float> convert_layout_tile_nfaces_to_tile_swizzled<float>(ttsl::Span<const float>, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<uint16_t> convert_layout_tile_nfaces_to_tile_swizzled<uint16_t>(ttsl::Span<const uint16_t>, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<uint32_t> convert_layout_tile_nfaces_to_tile_swizzled<uint32_t>(ttsl::Span<const uint32_t>, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<bfloat16> convert_layout_tile_nfaces_to_tile_swizzled<bfloat16>(ttsl::Span<const bfloat16>, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);

template std::vector<float> convert_layout<float>(ttsl::Span<const float>, const PhysicalSize&, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<int> convert_layout<int>(ttsl::Span<const int>, const PhysicalSize&, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<int8_t> convert_layout<int8_t>(ttsl::Span<const int8_t>, const PhysicalSize&, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<uint8_t> convert_layout<uint8_t>(ttsl::Span<const uint8_t>, const PhysicalSize&, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<uint16_t> convert_layout<uint16_t>(ttsl::Span<const uint16_t>, const PhysicalSize&, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<uint32_t> convert_layout<uint32_t>(ttsl::Span<const uint32_t>, const PhysicalSize&, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<bfloat16> convert_layout<bfloat16>(ttsl::Span<const bfloat16>, const PhysicalSize&, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);

template std::vector<float> convert_layout<float>(ttsl::Span<const float>, ttsl::Span<const uint32_t>, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<int> convert_layout<int>(ttsl::Span<const int>, ttsl::Span<const uint32_t>, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<int8_t> convert_layout<int8_t>(ttsl::Span<const int8_t>, ttsl::Span<const uint32_t>, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<uint8_t> convert_layout<uint8_t>(ttsl::Span<const uint8_t>, ttsl::Span<const uint32_t>, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<uint16_t> convert_layout<uint16_t>(ttsl::Span<const uint16_t>, ttsl::Span<const uint32_t>, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<uint32_t> convert_layout<uint32_t>(ttsl::Span<const uint32_t>, ttsl::Span<const uint32_t>, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);
template std::vector<bfloat16> convert_layout<bfloat16>(ttsl::Span<const bfloat16>, ttsl::Span<const uint32_t>, TensorLayoutType, TensorLayoutType, std::optional<PhysicalSize>, std::optional<PhysicalSize>, const bool, const bool);

template std::vector<uint16_t> tilize_swizzled<uint16_t>(const std::vector<uint16_t>& input, uint32_t m, uint32_t n);
template std::vector<uint32_t> tilize_swizzled<uint32_t>(const std::vector<uint32_t>& input, uint32_t m, uint32_t n);
template std::vector<bfloat16> tilize_swizzled<bfloat16>(const std::vector<bfloat16>& input, uint32_t m, uint32_t n);
template std::vector<float> tilize_swizzled<float>(const std::vector<float>& input, uint32_t m, uint32_t n);

template std::vector<uint16_t> untilize_swizzled<uint16_t>(const std::vector<uint16_t>& input, uint32_t m, uint32_t n);
template std::vector<uint32_t> untilize_swizzled<uint32_t>(const std::vector<uint32_t>& input, uint32_t m, uint32_t n);
template std::vector<bfloat16> untilize_swizzled<bfloat16>(const std::vector<bfloat16>& input, uint32_t m, uint32_t n);
template std::vector<float> untilize_swizzled<float>(const std::vector<float>& input, uint32_t m, uint32_t n);

template std::vector<uint16_t> tilize_nfaces<uint16_t>(const std::vector<uint16_t>& input, uint32_t m, uint32_t n);
template std::vector<uint32_t> tilize_nfaces<uint32_t>(const std::vector<uint32_t>& input, uint32_t m, uint32_t n);
template std::vector<bfloat16> tilize_nfaces<bfloat16>(const std::vector<bfloat16>& input, uint32_t m, uint32_t n);
template std::vector<float> tilize_nfaces<float>(const std::vector<float>& input, uint32_t m, uint32_t n);

template std::vector<uint16_t> untilize_nfaces<uint16_t>(const std::vector<uint16_t>& input, uint32_t m, uint32_t n);
template std::vector<uint32_t> untilize_nfaces<uint32_t>(const std::vector<uint32_t>& input, uint32_t m, uint32_t n);
template std::vector<bfloat16> untilize_nfaces<bfloat16>(const std::vector<bfloat16>& input, uint32_t m, uint32_t n);
template std::vector<float> untilize_nfaces<float>(const std::vector<float>& input, uint32_t m, uint32_t n);

// clang-format on
