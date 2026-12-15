// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "ttnn/operations/experimental/tensor_prefetcher/tensor_prefetcher.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::test {

// Byte-for-byte validator companion to start_tensor_prefetcher (bound as
// `ttnn.experimental.test_tensor_prefetcher_pipe_validator`). Attaches the pipes and reads them through
// the device-side experimental::PrefetcherPipe; for each delivered entry it reads the receiver's expected
// tile range from `source_tensor` (via TensorAccessor) and compares it against the received bytes.
// `streaming` expects the streaming prefetcher's ring-rotated delivery: the block at FIFO position p for a
// receiver is physical block (lead_block + p) mod num_blocks of its slab. `rotation` is the per-receiver
// streaming rotation, indexed by global ring position; empty == identity (lead_block = ring_pos). Both must
// match what was queued. `bank_to_receivers` is the plan the pipes were created from
// (create_prefetcher_pipes_for_tensor_prefetcher); it fixes which slab each receiver expects, so
// `prefetcher_pipes` may be in any order. For a grouped weight (its dim -3 counts the groups), `groups`
// lists the groups the prefetcher delivers, in delivery order, as a group selector picks them (ascending
// for a mask, list order for an index list, which may repeat a group; at most 256 entries); empty means
// every group, ascending. `compare_word_stride` above 1 compares only every compare_word_stride'th word of
// each block, from its first; 1 compares them all.
//
// This is not a ttnn device operation: it builds and enqueues its program directly. Every run wants a
// fresh program anyway -- the validator is checked once per call against freshly delivered data -- so
// there is nothing for program caching to hit, and the direct path keeps the test op's wiring visible
// next to what it validates.
void test_tensor_prefetcher_pipe_validator(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const ttnn::Tensor& source_tensor,
    uint32_t num_layers,
    uint32_t print_stride,
    const std::vector<std::shared_ptr<tt::tt_metal::experimental::PrefetcherPipe>>& prefetcher_pipes,
    const std::vector<std::pair<uint32_t, tt::tt_metal::CoreRangeSet>>& bank_to_receivers,
    bool streaming = false,
    const std::vector<uint32_t>& rotation = {},
    const std::vector<uint32_t>& groups = {},
    uint32_t compare_word_stride = 1);

// The workload test_tensor_prefetcher_pipe_validator enqueues, for a caller that enqueues it some other way,
// such as recording it into a CommandList.
tt::tt_metal::distributed::MeshWorkload make_tensor_prefetcher_pipe_validator_workload(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const ttnn::Tensor& source_tensor,
    uint32_t num_layers,
    uint32_t print_stride,
    const std::vector<std::shared_ptr<tt::tt_metal::experimental::PrefetcherPipe>>& prefetcher_pipes,
    const std::vector<std::pair<uint32_t, tt::tt_metal::CoreRangeSet>>& bank_to_receivers,
    bool streaming = false,
    const std::vector<uint32_t>& rotation = {},
    const std::vector<uint32_t>& groups = {},
    uint32_t compare_word_stride = 1);

}  // namespace ttnn::operations::experimental::test
