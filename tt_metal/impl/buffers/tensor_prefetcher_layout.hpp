// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Layout helpers the Tensor prefetcher manager and its sender backends share: the carve of a sender core's DRISC L1
// kernel region, a weight's layout mode, and the alignment and NoC coord packing of request pages.

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "impl/buffers/tensor_prefetcher_request.hpp"

namespace tt::tt_metal {

class Buffer;
class DriscL1Arena;
class Hal;
class MeshTensor;

namespace distributed {

// Virtual coords `xy` packed the way the DRISC kernel decodes a NoC endpoint from a request page or
// runtime arg: x in the low 16 bits, y in the high 16 (TensorPrefetcherEntry::selector_noc_xy).
inline uint32_t pack_virtual_xy(const CoreCoord& xy) {
    return static_cast<uint32_t>(xy.x) | (static_cast<uint32_t>(xy.y) << 16);
}

// Per-core carve of the DRISC L1 kernel working region (above the arena's sender-state zone), the same on every sender
// core: the backend's request buffers, which include the signal slots, then the stage ring. Each pipe's NOC XY table,
// credit counters and write cursors live in its sender config page in that zone, owned by the pipe rather than the
// prefetcher kernel.
struct KernelRegionCarve {
    uint32_t signal_slots_l1_addr = 0;
    // One L1 alignment per slot rather than packed -- see signal_slot_stride_.
    uint32_t signal_slot_stride = 0;
    uint32_t stage_ring_base = 0;
    uint32_t stage_ring_size = 0;
    // Empty when the carve fits the region; otherwise why it does not.
    std::string failure_reason;
};

// `carve_request_buffers` places the signal slots and the `request_buffers` at the front of the region, from
// `kernel_region_base`, and sets where the stage ring starts. The stage ring takes the rest, capped at
// `stage_ring_cap_bytes` and aligned down to `stage_ring_alignment_bytes` (unset is 6 x the L1 alignment).
KernelRegionCarve carve_kernel_region(
    const Hal& hal,
    const DriscL1Arena& arena,
    const char* request_buffers,
    std::optional<uint32_t> stage_ring_cap_bytes,
    std::optional<uint32_t> stage_ring_alignment_bytes,
    const std::function<void(KernelRegionCarve&, uint32_t)>& carve_request_buffers);

// Detection keys on how the weight was allocated, NOT the shard count: receiver-contiguous
// weights are created with an NdShardSpec (num_shards == ring_size), K-row-major weights use a
// legacy (WIDTH_SHARDED) shard spec. Counting shards is ambiguous when total_receivers ==
// num_banks (one receiver per bank, num_shards == num_banks == total_receivers): the count tie
// would route a recv-contig tensor down the K-row path, where compute_tensor_layout_krow_major
// calls shard_spec() and TT_FATALs because the buffer only has an NdShardSpec.
//
// That tie -- one shard per bank, feeding that bank's single receiver -- is read as
// receiver-contiguous whichever spec the weight carries. There the two layouts read identically
// (n_per_recv == n_per_bank, one slab at offset 0), so the bytes cannot settle it, and
// receiver-contiguous is the loop with dynamic multi-block batching. What it gives up is K-row-major's
// tolerance of a K the block count does not divide: K-row-major *ceils* K into block_count blocks
// (the short last block over-reads inside the bank, which is that receiver's own data), where
// receiver-contiguous requires exact division, because in general the over-read would cross into the
// next receiver's slab. (K-row-major's third fit rung, chunking a too-wide K-row across receivers, is
// not among the differences: its M is capped at num_receivers, so at one receiver per bank neither
// layout can chunk N.)
TensorPrefetcherLayoutMode detect_layout_mode(const MeshTensor& t, const Buffer& buf, uint32_t total_receivers);

}  // namespace distributed
}  // namespace tt::tt_metal
