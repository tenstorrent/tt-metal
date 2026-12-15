// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <tt-metalium/experimental/distributed_tensor/topology/tensor_topology.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/distributed_tensor_configs.hpp>
#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "kernels/sparse_kv_plan_constants.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

// Bytes of one requester's slot in an owner's inbox, the header (kPlanTableBitmapOff words) and the
// bitmap of the owner's blocks, in whole 64 B.
uint32_t inbox_slot_bytes(uint32_t max_rows, uint32_t stripe_chunk, uint32_t num_devices);

// sparse_kv_plan's rank table (the dispatch's landing): page 0 the owners' compact-buffer run bases, then one page a
// block: each bitmap word's rank within its owner's run, then the words. Row g lands at page
// run_base[owner] + rank[word] + popcount(bits below g). A page: max(2 x words a block, kPlanTableMaxDevices) uint32,
// in whole 64 B (the DRAM page alignment, so the page is exactly the buffer's).
inline uint32_t rank_table_page_words(uint32_t stripe_chunk) {
    return (std::max(2 * stripe_chunk / kPlanTableRowsPerWord, kPlanTableMaxDevices) + 15) / 16 * 16;
}

// A direction a chip sends in: the fabric's eth_chan_directions value for it, the neighbour that way, and the fabric
// link indices that forward to it (get_forwarding_link_indices); the dispatch's link l uses links[l].
struct FabricDirection {
    uint32_t port;  // Kernel direction order: +X, -X, +Y, -Y.
    uint32_t eth_direction;
    tt::tt_metal::distributed::MeshCoordinate neighbor;
    std::vector<uint32_t> links;
};

// The mesh's axes as the dispatch sees them: rows x columns, and whether each axis is a ring.
struct KvDispatchMesh {
    uint32_t rows = 0, cols = 0;
    bool wrap_x = false, wrap_y = false;
    uint32_t gmax() const { return (cols - 1) + (rows - 1) - 1; }
};

// Every chip's fabric directions, chips in row-major order, and why the dispatch cannot route on them with num_links
// links (empty when it can). A chip sends in the directions it has fabric neighbours in, in E, W, N, S order: both ways
// along an axis the fabric closes into a ring, only the existing ones along a line (none at the far end), none along an
// axis of one chip. The dispatch can route when the fabric is supported, every direction forwards on num_links links, a
// chip's directions differ (else the topology was misread, e.g. a line taken for a ring), and the fabric's first hop
// from every chip to every other is one of them (the directions agree with the fabric's own routing).
//
// Computed once per (mesh device, mesh view, fabric config, num_links) and cached for the process, so the support
// check, the op's validation and every chip's program read the same routes. Mesh device ids are never reused, so a
// closed mesh's entry is never served to another; the view is in the key since reshape() keeps the id but moves the
// chips.
struct FabricRoutes {
    KvDispatchMesh mesh;
    std::vector<std::vector<FabricDirection>> chips;  // empty when problem is set
    std::string problem;

    bool ok() const { return problem.empty(); }
};
const FabricRoutes& fabric_routes(tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t num_links);

// Sizes of a plan for a cache of max_rows rows in blocks of stripe_chunk.
struct PlanTableLayout {
    uint32_t bitmap_words = 0;  // the chip's whole bitmap: one bit per cache row
    uint32_t num_blocks = 0;
    uint32_t image_words = 0;  // the plan op's L1 image: a header's room, then the whole bitmap

    static PlanTableLayout make(uint32_t max_rows, uint32_t stripe_chunk) {
        PlanTableLayout l;
        l.bitmap_words = max_rows / kPlanTableRowsPerWord;
        l.num_blocks = max_rows / stripe_chunk;
        l.image_words = kPlanTableBitmapOff + l.bitmap_words;
        return l;
    }
};

// Shared by the plan and the dispatch, which must be built with the same stripe_chunk and max_rows: a positive
// multiple of 32, max_rows a positive multiple of it. validate_stripe_chunk raises otherwise.
bool stripe_chunk_ok(uint32_t stripe_chunk, uint32_t max_rows);

// The plan's rank ranges: a whole number of owner rounds (block b belongs to b % num_devices), so each range holds the
// same number of blocks of every owner; at least 4 rounds, and a multiple of 16 blocks so every range's word ranks and
// bitmap words are whole 16 B L1 transfers.
uint32_t plan_range_blocks(uint32_t num_devices);

// Whether the plan's word ranks (an owner's needed rows before a word, within its range) fit their 16 bits.
bool plan_word_ranks_fit(uint32_t num_devices, uint32_t stripe_chunk, uint32_t max_rows);
void validate_stripe_chunk(uint32_t stripe_chunk, uint32_t max_rows);

// The plan splits the indices over its cores in multiples of this, so each core's slice starts 64 B aligned.
constexpr uint32_t kPlanIdxAlign = 16;

// The plan spans the whole worker grid.
uint32_t plan_cores(tt::tt_metal::distributed::MeshDevice* mesh_device);

// The plan needs a core per chip, and reduces the bitmap in kChunkRows-row chunks, at most kMaxChunksPerCore of them on
// each core.
bool plan_fits(tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t max_rows);

// The label of a tensor whose rows (dim 2) differ per chip, chips in row-major order: the compact buffers.
tt::tt_metal::TensorTopology rows_over_every_chip(const tt::tt_metal::distributed::MeshShape& mesh_shape);

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
