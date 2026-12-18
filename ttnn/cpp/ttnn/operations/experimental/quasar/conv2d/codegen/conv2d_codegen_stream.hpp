// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The COLUMN STREAMS of the codegen conv2d: the weights of a call whose output channel tiles are dealt
// to the grid's columns, delivered every call from DRAM. A unit of its own, for any plan that deals its channel
// tiles so (the ColumnsPlan, conv2d_codegen_columns.hpp).
//
// What it needs of a call: its K tiles; a bank's channel tiles (the prepared weight is one-tile pages interleaved
// over the DRAM's two banks, bank = parity of the channel tile, a bank's tiles of a K tile a run of pages); for each
// COLUMN its injector core, the rectangle of the cores it sends to, and its first channel tile of each bank (a column
// takes groups * run_tiles consecutive tiles of each bank); a store tensor at one address of every core's L1 whose
// first ColumnStreams::store_tiles() tiles are the stream's (the plan's own regions lie behind them); the launch's
// nonce (lanes_next_nonce).
//
// What it gives: a column's channel tiles in GROUPS, a group the tiles that one sweep of an engine along K sums:
// run_tiles of each bank, group u the column's tiles u * run_tiles and up of each bank. The stream sends group after
// group, a group's bias tiles and then its tiles of each K tile, a slot each: weight tile W[k, n] of tile i of group
// u (bank 0's run, then bank 1's) at tile lanes::tile_at(0, lanes::part_slot(u, k), i) of the store of every core of
// the column's rectangle and of its injector (conv2d_lanes.hpp), the bias tiles in lanes::bias_slot(u). A slot is
// one packet: a mark and part_tiles() tiles, packet_cap bytes at most (more channel tiles a column are more groups,
// not larger packets).
// The signal: a slot is whole in a core's store when the NEXT slot's mark, a word of the launch's nonce and the slot's
// index, is in that store (the end mark behind the last slot): in the injector's own store too, whose engines may
// follow the stream as any other core's do. A column's slots arrive in order, a K tile's as fast as the two banks give
// them to all the columns' readers together; every slot stays in the store for the launch.
//
// How: the kernels are LANES' reader and sender (device/kernels_codegen/conv2d_lanes_read.cpp, conv2d_lanes_send.cpp)
// built for a column (LANES_BANK_ROW_TILES): one stream of both banks' tiles. An injector's reader hart keeps
// read_window slots' reads in flight, a read of each bank a slot, and marks a slot when both are acknowledged; its
// sender hart sends a marked slot as one packet to the column's rectangle: one multicast on the runtime's multicast
// channel (ColumnsDelivery::Multicast), at most send_window packets unacknowledged.
// ::Relay: the rectangle's cores are a line that starts beside the injector, and a packet goes down it core by core,
// a unicast write on the runtime's unicast write channel each time: the injector's sender sends to the first core
// alone, and every core of the line but the last has a sender hart of its own (the relay: the same kernel, which
// sends a slot on once the NEXT slot's mark proves it whole in its own store). So a NIU sends each packet once and a
// link carries it once, whatever the line's length, and the stream takes no multicast reservation.

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

using tt::tt_metal::CoreCoord;

// What a call fixes of its column streams.
struct ColumnStreams {
    i64 k_tiles = 0;         // the K tiles of the call
    i64 bank_row_tiles = 0;  // a bank's channel tiles: the call's output channel tiles, halved
    i64 run_tiles = 0;       // a group's channel tiles of each bank
    i64 groups = 1;          // a column's groups: the sweeps of an engine along K
    i64 tile_bytes = 0;
    i64 read_window = kColumnsReadWindow;
    i64 send_window = kColumnsSendWindow;
    ColumnsDelivery delivery = kColumnsDelivery;
    i64 packet_cap = kColumnsPacketCap;  // the most bytes of a slot's packet
    // The K tiles of a tap where the stream brings a group's K tiles tap by tap in the order of the taps' bands (a
    // 3x3 window at stride 2: device/kernels_codegen/conv2d_lanes.hpp, LANES_TAP_TILES); 0: in the weight's order.
    i64 tap_tiles = 0;

    i64 part_tiles() const { return kLanes * run_tiles; }
    i64 slots() const { return groups * (k_tiles + 1) + 1; }
    i64 packet_bytes() const { return kColumnsMarkBytes + part_tiles() * tile_bytes; }
    i64 store_tiles() const { return 1 + slots() * (part_tiles() + 1); }
    // The compile-time arguments and the defines every kernel that reads the store's layout is built with
    // (conv2d_lanes.hpp): the injectors' and those of the plan's own that follow the marks.
    std::vector<std::pair<std::string, i64>> store_args() const;
    tt::tt_metal::KernelSpec::CompilerOptions::Defines defines() const;
};

// A column of a call's streams.
struct Column {
    CoreCoord injector;     // the core whose harts read and send the column's stream
    CoreCoord first, last;  // the rectangle of the cores it sends to
    i64 bank_tile = 0;      // the column's first channel tile of each bank (its groups' tiles follow one another)
};

// The ids of the stream's kernels in a program.
inline constexpr const char* kColumnStreamRead = "read";
inline constexpr const char* kColumnStreamSend = "send";
inline constexpr const char* kColumnStreamRelay = "relay";

// The injectors' two kernels, each on every column's injector, with their arguments for the launch `nonce`. The
// program binds its tensors "weight", "bias" and "store" to them by those names. With ColumnsDelivery::Relay also
// the relay, the sender of the cores `relay_cores` (every core of a column's line but its last).
struct ColumnStreamKernels {
    tt::tt_metal::KernelSpec read, send;
    tt::tt_metal::ProgramRunArgs::KernelRunArgs read_run, send_run;
    std::optional<tt::tt_metal::KernelSpec> relay;
    tt::tt_metal::ProgramRunArgs::KernelRunArgs relay_run;
    std::vector<CoreCoord> relay_cores;
};
// Whether a program of these streams has the relay kernel.
inline bool column_streams_relay(const ColumnStreams& streams) { return streams.delivery == ColumnsDelivery::Relay; }
ColumnStreamKernels column_stream_kernels(
    const ColumnStreams& streams,
    const std::vector<Column>& columns,
    tt::tt_metal::distributed::MeshDevice& device,
    std::uint32_t nonce);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
