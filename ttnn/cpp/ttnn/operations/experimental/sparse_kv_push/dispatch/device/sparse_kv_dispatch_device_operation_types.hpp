// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::sparse_kv_push {

// sparse_kv_dispatch: the KV rows every chip's top-k needs, sent over sparse_dispatch_2d-style trees into each chip's
// output buffer (KV_DISPATCH_2D_PLAN.md): at the rows' owner-major pages of a full-size buffer, or with a rank table at
// their compact pages.
struct SparseKvDispatchParams {
    // Hashed.
    uint32_t stripe_chunk = 0;
    uint32_t max_rows = 0;
    uint32_t num_links = 2;
    uint32_t rows_per_packet = 0;  // 0: the default (12, or fewer if the fabric payload or L1 hold fewer)
    CoreRangeSet core_grid;
    tt::tt_fabric::FabricConfig fabric_config = tt::tt_fabric::FabricConfig::DISABLED;

    // Not hashed: runtime args. Persistent words on the core grid, zero between calls (each call returns them to
    // zero). Optional only because GlobalSemaphore is not default constructible and the params are reflected.
    std::optional<GlobalSemaphore> fence_semaphore;
    std::optional<GlobalSemaphore> arrived_semaphore;
    std::optional<GlobalSemaphore> credit_semaphore;
    std::optional<GlobalSemaphore> inbox_semaphore;

    uint32_t batch_index = 0;
    uint32_t batch_slot_num_layers = 1;
    uint32_t batch_slot_layer_idx = 0;

    // Which of each requester's needed rows this call sends (sparse_push::PushPart: 0 ALL, 1 PREFIX = rows of blocks
    // before the plan's split block, 2 REST = the others). Hashed.
    uint32_t part = 0;

    // The inbox already holds this plan's slices (an earlier call on the same plan build exchanged them): skip the
    // slice exchange. Hashed.
    bool skip_exchange = false;

    // The mesh axis the cache's blocks stripe along first (0 or 1), as sparse_kv_push: owner o of block b (= b % N)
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
    // placement next to its Ethernet cores: one enqueue on a large mesh (8x4: ~80 us less host time a call), slower
    // ports on chips whose Ethernet cores are elsewhere. Falls back to a program per chip when the chips' cores do not
    // fit one placement. Hashed.
    bool single_program = false;
};

// The routing record's size (replay): a 4 KB header page, then per recorder (a worker core's DM RISC; 2 a core) a
// stream of up to kvd3::rec_cap(owner_rows, recorders) entries of 16 B each (kvd3_origin.hpp). Sized for any recorder
// count below 63.
inline uint64_t sparse_kv_dispatch_replay_entries(uint32_t max_rows, uint32_t stripe_chunk, uint32_t num_devices) {
    const uint64_t owner_blocks = ((max_rows / stripe_chunk) + num_devices - 1) / num_devices;
    const uint64_t rows = owner_blocks * stripe_chunk;
    uint64_t worst = 0;
    for (uint64_t r = 1; r < 63; ++r) {
        const uint64_t e = r * ((2 * ((5 * rows + r - 1) / r) + 3 * 5 * 64 + 64 + 3) / 4 * 4);  // (kvd3::rec_cap)
        worst = e > worst ? e : worst;
    }
    return 256 + worst;
}

struct SparseKvDispatchInputs {
    Tensor input_tensor;   // KVPE cache, sharded over rows (dim 2) across the whole mesh
    Tensor output_tensor;  // the full-size gather buffer [1, 1, max_rows, width] (owner-major pages), or compact
    Tensor table;          // this chip's owner-major plan table (sparse_push_plan owner_major)
    Tensor inbox;          // one slot per requester, as the push's inbox
    std::optional<Tensor> batch_index_tensor;
    // Compact landing: sparse_push_plan's rank table (rank_table=True) for this plan. Rows then land in a compact
    // buffer (the push's layout: the plan's compact indices address it) at compact_page(run_base[owner], rank).
    std::optional<Tensor> rank_table;
    // The routing record (replay != 0): a tensor of sparse_kv_dispatch_replay_spec, one per plan build.
    std::optional<Tensor> replay_buffer;
};

}  // namespace ttnn::operations::experimental::sparse_kv_push
