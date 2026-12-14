// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/buffers/dram_receiver_pipe_set.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "hostdev/cce_prefetcher_pipe_layout.hpp"
#include "impl/buffers/cce_tl1_access.hpp"
#include "impl/buffers/dram_sender_topology.hpp"
#include "impl/buffers/drisc_l1_arena.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "llrt/hal.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal {

namespace {

// A DRAM receiver must be its own core: one CCE runs one Program at a time, so a receiver that is also
// a sender, or two entries naming one core, would lose a launch. Two logical coords can name one core,
// so compare package indices on every device.
void reject_conflicting_dram_receivers(
    const distributed::MeshDevice& mesh_device,
    const std::vector<CoreCoord>& senders,
    const std::vector<std::vector<CoreCoord>>& receivers_per_sender) {
    const Cluster& cluster = mesh_device.impl().metal_env().get_cluster();
    for (const IDevice* device : mesh_device.impl().get_devices()) {
        const metal_SocDescriptor& soc_desc = cluster.get_soc_desc(device->id());
        std::unordered_map<uint32_t, CoreCoord> sender_by_index;
        for (const CoreCoord& sender_logical : senders) {
            const uint32_t core_index = package_dram_core_index(soc_desc, sender_logical);
            const auto [sender_it, inserted] = sender_by_index.try_emplace(core_index, sender_logical);
            TT_FATAL(
                inserted || sender_it->second == sender_logical,
                "DRAM senders {} and {} are logical aliases of core {} on device {}",
                sender_it->second.str(),
                sender_logical.str(),
                core_index,
                device->id());
        }
        std::unordered_map<uint32_t, CoreCoord> receiver_by_index;
        for (const std::vector<CoreCoord>& receivers : receivers_per_sender) {
            for (const CoreCoord& receiver_logical : receivers) {
                const uint32_t core_index = package_dram_core_index(soc_desc, receiver_logical);
                const std::unordered_map<uint32_t, CoreCoord>::const_iterator sender_it =
                    sender_by_index.find(core_index);
                TT_FATAL(
                    sender_it == sender_by_index.end(),
                    "DRAM receiver {} is core {} on device {}, which is also this pipe set's sender {}",
                    receiver_logical.str(),
                    core_index,
                    device->id(),
                    sender_it->second.str());
                const auto [receiver_it, inserted] = receiver_by_index.try_emplace(core_index, receiver_logical);
                TT_FATAL(
                    inserted || receiver_it->second != receiver_logical,
                    "DRAM receiver {} is listed more than once",
                    receiver_logical.str());
                TT_FATAL(
                    inserted,
                    "DRAM receivers {} and {} are logical aliases of core {} on device {}",
                    receiver_it->second.str(),
                    receiver_logical.str(),
                    core_index,
                    device->id());
            }
        }
    }
}

}  // namespace

DramReceiverPipeSet::DramReceiverPipeSet(
    distributed::MeshDevice& mesh_device,
    const std::vector<std::pair<uint32_t, std::vector<CoreCoord>>>& bank_to_dram_receivers,
    uint32_t ring_size) :
    mesh_device_(&mesh_device), ring_size_(ring_size) {
    TT_FATAL(!bank_to_dram_receivers.empty(), "DramReceiverPipeSet requires at least one DRAM bank");
    TT_FATAL(ring_size_ > 0, "DramReceiverPipeSet: ring_size must be > 0");
    const uint32_t l1_alignment = mesh_device.impl().metal_env().get_hal().get_alignment(HalMemType::L1);
    TT_FATAL(
        ring_size_ % l1_alignment == 0,
        "DramReceiverPipeSet: ring_size {} must be a multiple of L1_ALIGNMENT {}",
        ring_size_,
        l1_alignment);
    TT_FATAL(
        ring_size_ % kCceReceiverCreditUnitBytes == 0,
        "DramReceiverPipeSet: ring_size {} B must be a multiple of the {} B credit unit",
        ring_size_,
        kCceReceiverCreditUnitBytes);
    DriscL1Arena& arena = mesh_device.impl().drisc_l1_arena();
    TT_FATAL(
        mesh_device.impl().dram_sender_placement() == DramSenderPlacement::DramCore && arena.receiver_zone_size() > 0,
        "DramReceiverPipeSet needs DRAM cores with a DRISC L1 receiver zone (Quasar CCEs)");
    TT_FATAL(
        static_cast<uint64_t>(kCceReceiverConfigPageBytes) + ring_size_ <= arena.receiver_zone_size(),
        "DramReceiverPipeSet: ring_size {} B and its {} B config page exceed the {} B DRISC L1 receiver zone",
        ring_size_,
        kCceReceiverConfigPageBytes,
        arena.receiver_zone_size());

    const std::vector<Device*> devices = mesh_device.impl().get_devices();
    TT_FATAL(!devices.empty(), "Cannot build a DramReceiverPipeSet for a mesh with no local devices");
    std::unordered_set<uint32_t> seen_banks;
    for (const auto& [bank_id, receivers] : bank_to_dram_receivers) {
        TT_FATAL(!receivers.empty(), "DRAM bank {} has no receivers", bank_id);
        TT_FATAL(seen_banks.insert(bank_id).second, "DRAM bank {} appears more than once", bank_id);
        sender_cores_.push_back(mesh_device.impl().dram_sender_logical_cores(devices.front(), bank_id).front());
        receivers_per_sender_.push_back(receivers);
        max_receivers_per_sender_ = std::max(max_receivers_per_sender_, static_cast<uint32_t>(receivers.size()));
    }
    reject_conflicting_dram_receivers(mesh_device, sender_cores_, receivers_per_sender_);
    std::vector<std::pair<CoreCoord, CoreRangeSet>> sender_mapping;
    sender_mapping.reserve(sender_cores_.size());
    for (const CoreCoord& sender : sender_cores_) {
        sender_mapping.emplace_back(sender, CoreRangeSet{});
    }
    validate_dram_senders_across_mesh(&mesh_device, sender_mapping);

    receiver_zone_allocation_ =
        arena.allocate_receiver(kCceReceiverConfigPageBytes + ring_size_, kCceReceiverLineBytes);
    const DeviceAddr receiver_zone_base = receiver_zone_allocation_->addr();
    TT_FATAL(
        receiver_zone_base + kCceReceiverConfigPageBytes <= std::numeric_limits<uint32_t>::max(),
        "DramReceiverPipeSet ring address {} exceeds device-address width",
        receiver_zone_base + kCceReceiverConfigPageBytes);
    config_address_ = static_cast<uint32_t>(receiver_zone_base);
    buffer_address_ = static_cast<uint32_t>(receiver_zone_base + kCceReceiverConfigPageBytes);

    counters_region_size_ =
        tt::align(cce_receiver_sender_counters_bytes(max_receivers_per_sender_), kCceReceiverLineBytes);
    sender_state_allocation_ = arena.allocate(
        counters_region_size_ + cce_sender_state_block_size(max_receivers_per_sender_), kCceReceiverLineBytes);

    write_pages();
}

DeviceAddr DramReceiverPipeSet::pages_sent_drisc_l1_base() const { return sender_state_allocation_->addr(); }

DeviceAddr DramReceiverPipeSet::sender_state_drisc_l1_base() const {
    return sender_state_allocation_->addr() + counters_region_size_;
}

void DramReceiverPipeSet::write_pages() const {
    const Cluster& cluster = mesh_device_->impl().metal_env().get_cluster();
    const uint32_t pages_sent_base = static_cast<uint32_t>(pages_sent_drisc_l1_base());
    const uint32_t state_base = static_cast<uint32_t>(sender_state_drisc_l1_base());
    const std::vector<uint8_t> counters_zero_bytes(cce_receiver_sender_counters_bytes(max_receivers_per_sender_), 0);

    for (size_t sender_index = 0; sender_index < sender_cores_.size(); ++sender_index) {
        const CoreCoord& sender = sender_cores_[sender_index];
        const std::vector<CoreCoord>& receivers = receivers_per_sender_[sender_index];
        const uint32_t num_receivers = static_cast<uint32_t>(receivers.size());

        // Receiver config page: line 0 is host-written once, the credit line and the receiver's own
        // state line start zeroed apart from fifo_rd_ptr.
        std::vector<uint32_t> page_words(kCceReceiverConfigPageBytes / sizeof(uint32_t), 0);
        page_words[kCceReceiverFifoStartAddrOffset / sizeof(uint32_t)] = buffer_address_;
        page_words[kCceReceiverFifoSizeOffset / sizeof(uint32_t)] = ring_size_;
        page_words[kCceReceiverFifoRdPtrOffset / sizeof(uint32_t)] = buffer_address_;
        const uint32_t pages_acked_base = pages_sent_base + cce_receiver_sender_pages_acked_offset(num_receivers);

        // Sender state block. The receiver table follows the fixed struct. The table is sized for the
        // set's largest receiver count and holds package DRAM-core indices, which is how one CCE addresses
        // another's L1.
        std::vector<uint8_t> block_bytes(cce_sender_state_block_size(max_receivers_per_sender_), 0);
        CceSenderStateBlock* block = reinterpret_cast<CceSenderStateBlock*>(block_bytes.data());
        block->fifo_start_addr = buffer_address_;
        block->fifo_wr_ptr = buffer_address_;
        block->receiver_cce_index_table_ptr = state_base + sizeof(CceSenderStateBlock);
        block->aligned_pages_sent_ptr = pages_sent_base;
        // Every receiver's credit line is at the same offset, so one address names all of them.
        block->remote_pages_sent_ptr = config_address_ + kCceReceiverCreditLineOffset;
        block->num_receivers = num_receivers;
        block->fifo_size_per_receiver = ring_size_;
        uint32_t* receiver_index_words = reinterpret_cast<uint32_t*>(block_bytes.data() + sizeof(CceSenderStateBlock));

        for (IDevice* target_device : mesh_device_->impl().get_devices()) {
            const metal_SocDescriptor& soc_desc = cluster.get_soc_desc(target_device->id());
            page_words[kCceReceiverSenderIndexOffset / sizeof(uint32_t)] = package_dram_core_index(soc_desc, sender);
            for (uint32_t receiver_slot = 0; receiver_slot < num_receivers; ++receiver_slot) {
                page_words[kCceReceiverRemotePagesAckedAddrOffset / sizeof(uint32_t)] =
                    pages_acked_base + (receiver_slot * kCceReceiverCreditStrideBytes);
                write_dram_core_l1(
                    *mesh_device_,
                    target_device,
                    receivers[receiver_slot],
                    config_address_,
                    std::as_bytes(std::span(page_words)));
                receiver_index_words[2 * receiver_slot + 0] =
                    package_dram_core_index(soc_desc, receivers[receiver_slot]);
                receiver_index_words[2 * receiver_slot + 1] = 0;
            }
            write_dram_core_l1(
                *mesh_device_, target_device, sender, pages_sent_base, std::as_bytes(std::span(counters_zero_bytes)));
            write_dram_core_l1(*mesh_device_, target_device, sender, state_base, std::as_bytes(std::span(block_bytes)));
        }
    }
}

}  // namespace tt::tt_metal
