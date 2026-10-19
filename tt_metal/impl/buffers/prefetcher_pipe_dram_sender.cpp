// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/prefetcher_pipe.hpp>

#include <tt_stl/assert.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "impl/buffers/dram_sender_topology.hpp"
#include "impl/dataflow_buffer/prefetcher_pipe.hpp"
#include "impl/dataflow_buffer/prefetcher_pipe_dram_sender_internal.hpp"

namespace tt::tt_metal::experimental {

uint64_t next_tensor_prefetcher_factory_id() {
    static std::atomic<uint64_t> next_id{1};
    return next_id.fetch_add(1, std::memory_order_relaxed);
}

std::vector<PrefetcherPipe> CreatePrefetcherPipesForTensorPrefetcher(
    PrefetcherPipeSpace& space,
    const std::vector<std::pair<uint32_t, CoreRangeSet>>& bank_to_receivers,
    bool support_multi_receiver_shards) {
    TT_FATAL(!bank_to_receivers.empty(), "CreatePrefetcherPipesForTensorPrefetcher requires at least one DRAM bank");
    const auto* mesh_device = space.get_device();
    TT_FATAL(mesh_device != nullptr, "CreatePrefetcherPipesForTensorPrefetcher requires a live space");
    if (space.l1_source() == PrefetcherPipeL1Source::DramReceiverZone) {
        TT_THROW(
            "This space's receivers are DRAM cores: pass each bank's receiver CCEs as ordered DRAM-logical coords to "
            "the CreatePrefetcherPipesForTensorPrefetcher overload that takes bank_to_dram_receivers");
    }

    // Multi-receiver shards (the legacy interleaved layout) force one sender per bank; the
    // receiver-contiguous layout that disallows them is what lets a bank use two senders.
    const auto mapping = build_dram_sender_mapping(
        mesh_device,
        bank_to_receivers,
        support_multi_receiver_shards ? DramSenderSplit::OnePerBank : DramSenderSplit::TwoPerBank);
    // Capacity, receiver domain and claim state all live in the space, so its batch validator is
    // the one place they are checked; set_dram_sender_cores below rechecks that each selected core
    // really is a provisioned sender for its bank.
    space.impl().validate_dram_carves(mapping);

    // Each sender's bank-local slab base, taken from the mapping while the whole bank's receiver
    // split is still in one place. Handing it to the pipe is what frees the queue path from
    // re-deriving it from list position.
    const auto bases = recv_index_bases_per_sender(mapping);

    std::vector<CoreCoord> senders;
    senders.reserve(mapping.size());
    for (const auto& [sender, _receivers] : mapping) {
        senders.push_back(sender);
    }
    // Selection and every capacity/domain check complete before either DRISC reservations or
    // worker claims mutate the space.
    set_dram_sender_cores(space, senders);

    // One pipe per sender, in mapping order: build_dram_sender_mapping emits a bank's senders
    // adjacently, in role order, and keeps the banks in input order. The returned list keeps that
    // order as a convention consumers can rely on for pairing pipes with banks; it no longer
    // carries slab numbering, which each pipe now holds itself.
    std::vector<PrefetcherPipe> pipes;
    pipes.reserve(mapping.size());
    const uint64_t factory_id = next_tensor_prefetcher_factory_id();
    for (size_t s = 0; s < mapping.size(); ++s) {
        const auto& [sender_logical, receivers] = mapping[s];
        pipes.push_back(space.impl().create_dram_sender_pipe(
            sender_logical, receivers, bases[s], factory_id, static_cast<uint32_t>(mapping.size())));
    }
    space.impl().order_dram_sender_pages();
    return pipes;
}

std::vector<TensorPrefetcherReceiverShard> GetTensorPrefetcherReceiverShards(
    const std::vector<std::reference_wrapper<const PrefetcherPipe>>& pipes) {
    std::vector<TensorPrefetcherReceiverShard> shards;
    for (size_t p = 0; p < pipes.size(); ++p) {
        const PrefetcherPipe& pipe = pipes[p];
        TT_FATAL(
            pipe.sender_core_type() == SenderCoreType::Dram,
            "GetTensorPrefetcherReceiverShards requires pipes from CreatePrefetcherPipesForTensorPrefetcher, but pipe "
            "{} (sender {}) has a worker sender",
            p,
            pipe.sender_core().str());
        const auto bank = static_cast<uint32_t>(pipe.sender_core().x);
        uint32_t bank_local_shard = pipe.impl().recv_index_base();
        for (const CoreCoord& receiver : pipe.impl().dram_sender_receiver_table()) {
            shards.push_back({.receiver = receiver, .bank = bank, .bank_local_shard = bank_local_shard++});
        }
    }
    return shards;
}

DeviceAddr sender_state_drisc_l1_base(const PrefetcherPipe& pipe) { return pipe.impl().sender_state_drisc_l1_base(); }

std::shared_ptr<DriscL1Allocation> sender_state_drisc_l1_allocation(const PrefetcherPipe& pipe) {
    return pipe.impl().sender_state_drisc_l1_allocation();
}

}  // namespace tt::tt_metal::experimental
