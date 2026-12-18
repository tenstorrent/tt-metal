// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime SPANS in place (the host's conv2d_codegen_spans.cpp): what its two kernels share.
//
// THE CALL. A window of kernel_h x kernel_w (kernel_w even) at unit stride, without padding, over a row-major input
// of 16 channels: a STICK (a position's channels) is 16 values, one face row of a tile, and the sticks of the input lie
// back to back in its L1 shards. Window row a of the 32 positions of a tile-row that lies in one output row is
// 32 + kernel_w - 1 consecutive sticks of one input row; tile row q of K tile (a, j) is the 32 values from stick
// q + 2 j of them on. So an unpacker tilizes that K tile straight from the input at the stick's pitch, and the K tiles
// are the window's dense ones: weight rows (a * kernel_w + b) * 16 + c.
//
// THE CLUSTERS. A core computes the tile-rows of its own output shard. IN PLACE the output's shards lie on the cores
// of the input's, shard for shard, and the core reads its input rows from its own shard, where they lie. The few
// rows its windows read that are not its own there (its SEAM rows: the HEAD ones ahead of its own rows, the TAIL
// ones behind) are read once from the shards that hold them into the core's store; nothing else of the input moves.
// A row is a core's own where its shard holds it whole with the sticks behind it that a load may read past its row
// (the host's kSpansSlackSticks, conv2d_codegen_plan.hpp). STAGED (`staged`) the input's shards lie elsewhere: every
// row the core's windows read is a head row, and the core reads none in place.
//
// THE STORE. Every core of the program has the same region of L1 (the host's scratch tensor: one address on every
// core):
//
//   tile 0                        the signal page: a word only this core's data-movement hart stores
//                                 (seam_ready_at)
//   tile bias_tile(d)             the bias tile of channel tile d
//   tile weight_tile(d, k)        the weight tile of K tile k and channel tile d (a DRAM bank's run of the prepared
//                                 weight: its pages alternate over the two banks, so bank d holds channel tile d)
//   ...                           up to a whole number of packets of the weights' multicast (payload_tiles)
//   tile mark_tile                the mark page: its first word is the weights' mark
//   seam_at                       the seam rows: the head rows from here on, the tail rows from tail_at on, a row an
//                                 input row's sticks after the other, and as many sticks of room behind the last
//
// THE WEIGHTS. One core, the injector, reads the bias tiles and the weight tiles out of the DRAM into its own store,
// stores the mark, and sends tiles and mark page to every other core as ONE multicast transaction. Its packets land
// in the order of their addresses, and the mark's packet is the last and holds nothing else: a core that reads the
// mark of this call has every tile. The mark carries the call's nonce (a runtime argument every launch renews; a
// mark keeps its low 24 bits), so that what an earlier call left in a store is not taken for this call's.
//
// THE POSITIONS. A stick of the input has a POSITION for a core: its index in the core's shard plus under_sticks, so
// that the head rows, which lie ahead of the shard, have positions of zero or more (staged: its place among the
// core's rows, from the first one on). The unpacker's first descriptor for the window has its base under_sticks
// below the shard, and the second one has its base where the staged rows a NEO reads (its head rows or its tail
// rows) lie at their positions too: a window load names a position and one of the two descriptors, whatever row it
// reads.

#pragma once

#include <cstdint>

#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_l1.hpp"

namespace spans_in_place {

constexpr uint32_t k_tiles = get_arg(args::k_tiles);  // the window's dense K tiles
constexpr uint32_t n_tiles = get_arg(args::n_tiles);  // the output's channel tiles
constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
constexpr uint32_t payload_tiles = get_arg(args::payload_tiles);
constexpr uint32_t in_w = get_arg(args::in_w);                // sticks of an input row
constexpr uint32_t head_rows = get_arg(args::head_rows);      // the most head rows a core stages
constexpr uint32_t under_sticks = get_arg(args::under_sticks);
constexpr bool staged = get_arg(args::staged) != 0;  // every row a core reads is staged
constexpr uint32_t num_banks = 2;
constexpr uint32_t stick_bytes = 32;  // 16 bfloat16 values
constexpr uint32_t packet_tiles = 4;  // a packet of a NoC write: 8192 B
static_assert(n_tiles == num_banks, "a channel tile a DRAM bank: the weight's pages alternate over the banks");
static_assert(tile_bytes == 2048 && tile_bytes % stick_bytes == 0, "bfloat16 tiles of 64 sticks");
static_assert(
    payload_tiles % packet_tiles == 0 && payload_tiles >= n_tiles * (k_tiles + 1),
    "the bias and weight tiles in whole packets: the mark's packet holds the mark alone");
static_assert(under_sticks == (staged ? 0 : head_rows * in_w), "the head rows' positions start at zero");

// Tiles from the store's start.
constexpr uint32_t signal_tile = 0;
constexpr uint32_t payload_tile = 1;
constexpr uint32_t bias_tile(uint32_t d) { return payload_tile + d; }
constexpr uint32_t weight_tile(uint32_t d, uint32_t k = 0) { return payload_tile + n_tiles + d * k_tiles + k; }
constexpr uint32_t mark_tile = payload_tile + payload_tiles;
constexpr uint32_t seam_tile = mark_tile + 1;

// Bytes from the store's start.
constexpr uint32_t seam_ready_at = signal_tile * tile_bytes;
constexpr uint32_t payload_at = payload_tile * tile_bytes;
constexpr uint32_t mark_at = mark_tile * tile_bytes;
constexpr uint32_t mark_bytes = 64;
constexpr uint32_t payload_bytes = payload_tiles * tile_bytes + mark_bytes;  // the multicast: the tiles, then the mark
constexpr uint32_t seam_at = seam_tile * tile_bytes;
constexpr uint32_t tail_at = seam_at + head_rows * in_w * stick_bytes;

// The words of a call `nonce`: the weights' mark and the seam rows' word.
constexpr uint32_t mark_word(uint32_t nonce) { return 0x57000000u | (nonce & 0xFFFFFFu); }
constexpr uint32_t seam_word(uint32_t nonce) { return 0x53000000u | (nonce & 0xFFFFFFu); }

// The address in this core's L1 of the shard that a LocalTensorAccessor names.
using conv2d_l1::l1_address;

}  // namespace spans_in_place
