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
constexpr bool bf16 = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kDispatchBf16) != 0;
constexpr auto packet = codec::packet_plan(
    get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRowBytes),
    get_named_compile_time_arg_val(sparse_dispatch_2d_names::kPayloadBytes),
    bf16);
constexpr uint32_t pass_rows = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kPassRows);
constexpr uint32_t passes = (S + pass_rows - 1) / pass_rows;
constexpr uint32_t total_waves = (S + relay::kWorkers - 1) / relay::kWorkers;
constexpr auto geometry = codec::plan(R * C, pass_rows, packet, bf16);
constexpr uint32_t waves = geometry.waves;
constexpr uint32_t pieces = geometry.pieces;
constexpr uint32_t piece_size = packet.half_tiles * codec::kHalfTileBytes;
constexpr uint32_t wire = bf16 ? geometry.piece_stride() : codec::wire_bytes(packet.half_tiles);
constexpr uint32_t packed_bytes = pieces * wire;
static_assert(pieces * piece_size == get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRowBytes));
constexpr uint32_t piece_tiles = geometry.piece_tiles;
constexpr uint32_t landing_stride = geometry.piece_stride();
constexpr uint32_t worker_pages = geometry.pages();
constexpr uint32_t incoming_tiles = worker_pages * pieces * geometry.piece_pages();
static_assert(pieces && waves);
}  // namespace sparse_dispatch
