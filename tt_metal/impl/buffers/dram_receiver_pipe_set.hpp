// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Prefetcher pipes whose receivers are DRAM cores (Quasar CCEs) rather than worker cores. The layout is in
// hostdev/cce_prefetcher_pipe_layout.hpp.

#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>

namespace tt::tt_metal {

class DriscL1Allocation;

namespace distributed {
class MeshDevice;
}  // namespace distributed

// One sender per DRAM bank, the bank's DRAM-view CCE, and that sender's receivers, named as DRAM-logical
// coords in the order of the sender's receiver table and slab indices. Every receiver is a different CCE
// from every other receiver and from every sender, counting two logical coords that name one CCE as the
// same. Each receiver holds its config page and then its ring in one range of the DRISC L1 receiver zone,
// and each sender its credit counters and then its state block in one range of the sender-state zone,
// each range at one offset on every DRAM core. The constructor writes all of them from the host.
//
// A set cannot be bound to a Program through ProgramRunArgs; receiver kernels take config_address() as an
// argument.
class DramReceiverPipeSet {
public:
    DramReceiverPipeSet(
        distributed::MeshDevice& mesh_device,
        const std::vector<std::pair<uint32_t, std::vector<CoreCoord>>>& bank_to_dram_receivers,
        uint32_t ring_size);

    DramReceiverPipeSet(const DramReceiverPipeSet&) = delete;
    DramReceiverPipeSet& operator=(const DramReceiverPipeSet&) = delete;
    DramReceiverPipeSet(DramReceiverPipeSet&&) noexcept = default;
    DramReceiverPipeSet& operator=(DramReceiverPipeSet&&) noexcept = default;
    ~DramReceiverPipeSet() = default;

    const distributed::MeshDevice* device() const { return mesh_device_; }
    // In bank order.
    const std::vector<CoreCoord>& sender_cores() const { return sender_cores_; }
    // Each sender's receiver table, in sender_cores() order.
    const std::vector<std::vector<CoreCoord>>& receivers_per_sender() const { return receivers_per_sender_; }
    uint32_t ring_size() const { return ring_size_; }
    uint32_t config_address() const { return config_address_; }
    uint32_t buffer_address() const { return buffer_address_; }
    // Base of every sender's per-receiver pages_sent counters, which start its sender-state range.
    DeviceAddr pages_sent_drisc_l1_base() const;
    // Base of every sender's state block, which follows its counters.
    DeviceAddr sender_state_drisc_l1_base() const;
    const std::shared_ptr<DriscL1Allocation>& receiver_zone_allocation() const { return receiver_zone_allocation_; }
    const std::shared_ptr<DriscL1Allocation>& sender_state_drisc_l1_allocation() const {
        return sender_state_allocation_;
    }

private:
    void write_pages() const;

    distributed::MeshDevice* mesh_device_ = nullptr;
    std::vector<CoreCoord> sender_cores_;
    std::vector<std::vector<CoreCoord>> receivers_per_sender_;
    uint32_t ring_size_ = 0;
    uint32_t max_receivers_per_sender_ = 0;
    uint32_t counters_region_size_ = 0;
    std::shared_ptr<DriscL1Allocation> receiver_zone_allocation_;
    std::shared_ptr<DriscL1Allocation> sender_state_allocation_;
    uint32_t config_address_ = 0;
    uint32_t buffer_address_ = 0;
};

}  // namespace tt::tt_metal
