// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The record halves of the Metal rungs. They use tt-metalium and the Metal test helpers only, and are compiled
// without the TTNN precompiled header.
//
// Every recording has three cases. Unless a rung says otherwise its tensors are DRAM interleaved bfloat16 tiles, and
// its slots are "input" and "output", both patchable.

#include <cstdint>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "seam.hpp"

namespace command_list_ladder {

// M1: one program of a reader, an abs compute kernel and a writer, on one node, over DRAM interleaved bfloat16 tiles.
// Slots "input" and "output", both patchable. Three cases.
Recording record_M1(tt::tt_metal::distributed::MeshDevice& device);

// M2: the abs program on eight nodes, each with its own share of the tiles as per-node runtime arguments.
Recording record_M2(tt::tt_metal::distributed::MeshDevice& device);

// M3: two programs, the second reading what the first wrote to an intermediate tensor. The intermediate is freed
// before this returns and is manifest.scratch[0]. Each program reverses the tile order, so it cannot run in place.
Recording record_M3(tt::tt_metal::distributed::MeshDevice& device);

// M4: output = input + weights. The weights are written once, here, and are never patched: slot "weights" of
// manifest.external. With list_weights false the manifest leaves them out, which a replay after ScrubRestore must
// not survive.
Recording record_M4(tt::tt_metal::distributed::MeshDevice& device, bool list_weights = true);

// M5: one abs Program added to the builder twice, bound to different tensors each time. Slots "input0" and "output0"
// are the first add's, "input1" and "output1" the second's, each patchable on its own.
Recording record_M5(tt::tt_metal::distributed::MeshDevice& device);

// M6: the abs program on four nodes over L1 height-sharded tensors, read and written through TensorAccessors.
// record_M6_borrowed: the same with the program's DFBs borrowing the tensors' shards. Such a tensor cannot be a
// command-list parameter, so with `patchable` this throws.
Recording record_M6(tt::tt_metal::distributed::MeshDevice& device);
Recording record_M6_borrowed(tt::tt_metal::distributed::MeshDevice& device, bool patchable = false);

// M7: num_programs different programs in one list, chained as in M3 through num_programs - 1 freed intermediates,
// which are manifest.scratch.
Recording record_M7(tt::tt_metal::distributed::MeshDevice& device, uint32_t num_programs);

// M8: M3's chain, for replays that patch "input" to a tensor allocated after recording.
Recording record_M8(tt::tt_metal::distributed::MeshDevice& device);

// M9: the abs program on one node over kM9NumTiles tiles. Beside "input" and "output" the list has two runtime
// parameters: "num_tiles", how many tiles the node works on, and "start_tile", the first of them. Each names one
// argument in more than one kernel.
inline constexpr uint32_t kM9NumTiles = 8;
Recording record_M9(tt::tt_metal::distributed::MeshDevice& device);

// M10: the abs program on one node, for replays that are queued without waiting.
Recording record_M10(tt::tt_metal::distributed::MeshDevice& device);

}  // namespace command_list_ladder
