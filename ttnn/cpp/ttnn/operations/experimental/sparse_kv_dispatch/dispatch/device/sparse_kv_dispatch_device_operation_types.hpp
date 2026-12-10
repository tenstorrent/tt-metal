// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include "kernels/worker_origin.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

// sparse_kv_dispatch: the KV rows every chip's top-k needs, sent over sparse_dispatch_2d-style trees into each chip's
// compact buffer, at the pages sparse_kv_plan's compact indices address.
struct SparseKvDispatchParams {
    // Hashed.
    uint32_t stripe_chunk = 0;
    uint32_t max_rows = 0;
    uint32_t num_links = 2;
    CoreRangeSet core_grid;
    tt::tt_fabric::FabricConfig fabric_config = tt::tt_fabric::FabricConfig::DISABLED;

    // Not hashed: runtime args. Persistent words on the core grid, zero between calls (each call returns them to
    // zero). Optional only because GlobalSemaphore is not default constructible and the params are reflected.
    std::optional<GlobalSemaphore> fence_semaphore;
    std::optional<GlobalSemaphore> arrived_semaphore;
    std::optional<GlobalSemaphore> barrier_semaphore;
    std::optional<GlobalSemaphore> inbox_semaphore;

    uint32_t batch_index = 0;
    uint32_t batch_slot_num_layers = 1;
    uint32_t batch_slot_layer_idx = 0;

    // Which of each requester's needed rows this call sends (SparseKvDispatchPart: 0 ALL, 1 PREFIX = rows of blocks
    // before the plan's split block, 2 REST = the others). Hashed.
    uint32_t part = 0;

    // The inbox already holds this plan's slices (an earlier call on the same plan build exchanged them): skip the
    // slice exchange. Hashed.
    bool skip_exchange = false;

    // The mesh axis the cache's blocks stripe along first (0 or 1): owner o of block b (= b % N)
    // is the chip at o / chips_on_other_axis on this axis and o % chips_on_other_axis on the other. Hashed.
    uint32_t sp_axis = 0;

    // Plan once, dispatch many: 0 off, 1 record the routing of this chip's own rows into `replay_buffer` (every part's
    // rows; this call still sends its own part), 2 replay a recording of the same plan build (no slice reads or
    // routing; needs skip_exchange). Hashed.
    uint32_t replay = 0;
    // The plan build's generation (replay != 0; not hashed, a common runtime arg): the record holds it and a replay
    // of another generation routes instead (the caller's skip_exchange / replay flags belong to one plan build).
    uint32_t replay_generation = 0;
    // One program for the mesh (every chip the same cores) instead of a program per chip, each with its own
    // placement next to its Ethernet cores: one enqueue on a large mesh (less host time a call), slower
    // ports on chips whose Ethernet cores are elsewhere. Falls back to a program per chip when the chips' cores do not
    // fit one placement. Hashed.
    bool single_program = false;
    // Do nothing for chunks starting before this row (0: always run), read on device from chunk_start_tensor. Hashed.
    uint32_t active_from = 0;
    // Land each row at its own cache row of the output (the layout a full-prefix gather writes) instead of its compact
    // page: readers keep the natural indices, and there is no rank table. Hashed.
    bool natural_landing = false;
};

// Reserve space for the largest set of recorder streams the factory can place.
inline uint64_t sparse_kv_dispatch_replay_entries(uint32_t max_rows, uint32_t stripe_chunk, uint32_t num_devices) {
    const uint64_t owner_blocks = ((max_rows / stripe_chunk) + num_devices - 1) / num_devices;
    const uint64_t rows = owner_blocks * stripe_chunk;
    uint64_t worst = 0;
    for (uint64_t r = 1; r < kRecorderSlots; ++r) {
        const uint64_t e = r * recorder_capacity(rows, r);
        worst = e > worst ? e : worst;
    }
    return kReplayEntriesPerPage + worst;
}

struct SparseKvDispatchInputs {
    Tensor input_tensor;   // KVPE cache, sharded over rows (dim 2) across the whole mesh
    Tensor output_tensor;  // the compact buffer (sparse_kv_dispatch_create_output_buffer)
    Tensor table;          // this chip's plan table (sparse_kv_plan's first output)
    // sparse_kv_plan's rank table: a row lands at its owner's run base + its rank within the owner's run (none with
    // natural_landing)
    std::optional<Tensor> rank_table;
    Tensor inbox;  // one slot per chip
    std::optional<Tensor> batch_index_tensor;
    // The routing record (replay != 0): a tensor of sparse_kv_dispatch_replay_spec, one per plan build.
    std::optional<Tensor> replay_buffer;
    // The chunk start row (active_from): a 1-element uint32 DRAM tensor, read on device.
    std::optional<Tensor> chunk_start_tensor;
};

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
