// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Regime LANES of the codegen conv2d: where a LanesPlan's output and its store go, and the lanes' map on
// the device. The plan rule is lanes_choice (conv2d_codegen_plan.cpp), the program Conv2dCodegenLanesProgramFactory
// (conv2d_codegen_program_factory.hpp), the kernels device/kernels_codegen/conv2d_lanes*.
//
// The call is one matrix product whose input lies in L1 in tile layout, height-sharded in whole tile-rows; the output
// takes the input's shards. Each core that holds a shard (a holder) computes its tile-rows where they lie. Nothing
// but the weights moves: their parts travel as streams into the same place of every core's store. Two streams are
// two lanes (the DRAM's two banks: the channel tiles of each parity), each read out of its bank by one injector core
// and multicast part by part; one stream holds both banks' parts, read and multicast by one core.
//
// With the spread (Plan::lanes_spread, Plan::lanes_work) a holder's last tile-row moves too: another core computes
// it, or half of it. That core's mover hart reads the row's input tiles into its own store and writes the row's
// output tiles to their place in the holder's output shard. The rows are spread so for every group of a lane's
// channel tiles (Plan::lanes_spread_groups).

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

using tt::tt_metal::CoreCoord;

// The output of a LanesPlan: height-sharded in L1 on the input's shards' cores, a shard the input's tile-rows.
tt::tt_metal::MemoryConfig lanes_output_memory_config(const Plan& plan);

// The store of a LanesPlan: a tensor that only reserves Plan::lanes_store_tiles() tiles at one address of the L1 of
// every core of the grid, which the route allocates for the call.
tt::tt_metal::TensorSpec lanes_store_spec(const Plan& plan, const CoreCoord& grid, tt::tt_metal::DataType dtype);

// What every program built on the lanes' kernels shares (a LanesPlan's, at stride 1 and at stride 2, and a
// ColumnsPlan's column streams):
// - a launch's nonce, which the marks and counts its kernels write into the stores carry, so that what an earlier
//   launch left there is not taken for this one's. One count for all such programs: a store may lie where another
//   plan's store lay;
// - a rectangle of cores as a sender hart takes it: its NoC corners, its destinations (the sender itself, where it
//   lies inside, is not one) and its multicast channel.
std::uint32_t lanes_next_nonce();
std::uint32_t lanes_rect(
    tt::tt_metal::distributed::MeshDevice& device,
    const CoreCoord& first,
    const CoreCoord& last,
    const CoreCoord& sender,
    i64 channel);

// TT_FATALs unless `tensor` (a prepared weight or bias, named `what`) lies in the DRAM as the kernels that read a
// bank's tiles of it in runs take it (conv2d_lanes_read.cpp, conv2d_spans_feed.cpp): in tile layout, interleaved,
// a page a tile of `tile_bytes` (the plan's, which the kernels step by) with no padding behind it. Page b is then
// bank b's first, and a bank's next pages of the tensor follow it a tile apart. (How many banks there are is each
// factory's own check.)
void lanes_check_bank_runs(const ttnn::Tensor& tensor, const char* what, i64 tile_bytes);

// The lanes' map.
//
// Two streams (one sender). Lane b is DRAM bank b. The upper lane is the one whose bank answers above the grid, the
// lower lane the other one. The lanes alternate by grid row (own_lane): the first engine pair of a core takes its
// row's lane, the second pair the other one. Both readers sit in the middle of the grid's last row, side by side, on
// cores that hold no shard. The lower lane's reader is the one sender: the lower bank's answers reach it without
// crossing the grid, and it sends both lanes to every core. The upper lane's reader, the feeder, sends its lane to it
// alone.
//
// One stream. Its injector (both entries of `injector`) is a core without a shard where there is one: of those the
// core from which the grid's farthest corner is nearest, the first such in row-major order. Where every core holds
// a shard it is the last holder, which computes as well.
struct LanesMap {
    std::vector<CoreCoord> holders;       // the cores of the shards, in shard order
    bool single = false;                  // one stream
    std::int64_t upper_lane = 0;          // the bank that answers above the grid
    std::array<CoreCoord, 2> injector{};  // by lane: the core whose reader reads the lane's bank
    std::optional<CoreCoord> sender;      // one sender: the core that sends both lanes
    // The lane a core of grid row y gets first: its NEOs 0 and 1 take it, NEOs 2 and 3 the other one.
    std::int64_t own_lane(std::int64_t y) const { return y % 2 == 0 ? 1 - upper_lane : upper_lane; }
};
LanesMap lanes_map(const Plan& plan, tt::tt_metal::distributed::MeshDevice& device);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
