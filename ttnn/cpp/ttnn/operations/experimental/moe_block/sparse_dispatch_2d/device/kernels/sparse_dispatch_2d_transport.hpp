// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The worker and port kernels must agree on the tile strides and the shorter wire length
// of a partially filled tile. Every token must be covered by an encoder wave.
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_layout.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_names.hpp"

namespace sparse_dispatch {

namespace lay = sparse_dispatch_2d_layout;

constexpr uint32_t R = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMeshRows);
constexpr uint32_t C = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMeshColumns);
constexpr uint32_t S = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRowsPerChip);
namespace relay = lay::relay;
namespace codec = lay::codec;
constexpr uint32_t waves = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWaves);
constexpr auto packet = codec::packet_plan(
    get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRowBytes),
    get_named_compile_time_arg_val(sparse_dispatch_2d_names::kPayloadBytes));
constexpr uint32_t pieces = packet.pieces;
constexpr uint32_t piece_size = packet.half_tiles * codec::kHalfTileBytes;
constexpr uint32_t wire = codec::wire_bytes(packet.half_tiles);
constexpr uint32_t packed_bytes = pieces * wire;
static_assert(pieces * piece_size == get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRowBytes));
constexpr uint32_t piece_tiles = codec::tiles(packet.half_tiles);
constexpr uint32_t landing_stride = piece_tiles * codec::kBfpTile;
constexpr uint32_t worker_pages = waves * R * C;
constexpr uint32_t incoming_tiles = worker_pages * pieces * piece_tiles;
static_assert(pieces && waves * relay::kWorkers >= S);
}  // namespace sparse_dispatch
