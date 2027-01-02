// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/distributed/pcie_core_writer.hpp"

#include <pthread.h>

#include <atomic>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#include <tt-logger/tt-logger.hpp>
#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/io_window/io_window.hpp>
#include <tt-umd/tt_device/tt_device.hpp>
#include <tt-umd/tt_device/tt_device_factory.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/io_window_config.hpp>
#include <tt_stl/assert.hpp>

namespace tt::tt_metal::distributed {

std::mutex PCIeCoreWriter::cluster_mutex_;
std::shared_ptr<tt::umd::Cluster> PCIeCoreWriter::shared_cluster_;

namespace {

// The KMD keeps one vote per open handle, and a fork() child shares this process's handles. After a fork, neither
// process knows whether the other still writes, so neither drops a vote.
std::atomic<bool> handles_shared_by_fork = false;

// Never freed, so a writer destroyed during static destruction can still release its vote.
std::mutex& vote_mutex() {
    static auto* mutex = new std::mutex();
    return *mutex;
}

// Held across fork(), so the child doesn't inherit it locked by a thread it doesn't have.
void lock_votes_for_fork() { vote_mutex().lock(); }
void unlock_votes_after_fork() {
    handles_shared_by_fork = true;
    vote_mutex().unlock();
}

struct ChipPowerVote {
    int chip_id;
    bool voted = false;  // set once the HIGH vote is in
};

// Holds the chip at full power until the last writer to it is gone. The KMD keeps one vote per open handle, and this
// cluster opens each chip once, so the writers to a chip share one vote. The map and its lock are never freed, so a
// writer destroyed during static destruction can still release its vote.
std::shared_ptr<ChipPowerVote> hold_chip_power(const std::shared_ptr<tt::umd::Cluster>& cluster, int chip_id) {
    static auto* votes = new std::unordered_map<int, std::weak_ptr<ChipPowerVote>>();
    // Allocated before taking the lock: if the allocation throws, shared_ptr runs the deleter at once.
    std::shared_ptr<ChipPowerVote> vote(new ChipPowerVote{chip_id}, [cluster](ChipPowerVote* released) {
        const int released_chip = released->chip_id;
        const bool voted = released->voted;
        delete released;
        if (!voted) {
            return;
        }
        std::lock_guard lock(vote_mutex());
        const auto slot = votes->find(released_chip);
        if (slot != votes->end()) {
            if (!slot->second.expired()) {
                return;  // a new writer claimed the chip again first
            }
            votes->erase(slot);  // frees the vote's control block, and with it this deleter's cluster reference
        }
        if (handles_shared_by_fork) {
            return;
        }
        try {
            cluster->get_tt_device(released_chip)->set_power_state(tt::umd::PowerState::LOW);
        } catch (const std::exception& e) {
            log_warning(
                tt::LogMetal, "PCIeCoreWriter: releasing chip {}'s power vote failed: {}", released_chip, e.what());
        }
    });
    std::lock_guard lock(vote_mutex());
    std::weak_ptr<ChipPowerVote>& slot = (*votes)[chip_id];
    if (auto existing = slot.lock()) {
        return existing;
    }
    cluster->get_tt_device(chip_id)->set_power_state(tt::umd::PowerState::HIGH);
    vote->voted = true;
    slot = vote;
    return vote;
}

}  // namespace
// The descriptor carries the *physical* PCIe device number (/dev/tenstorrent/N), which is
// stable across processes regardless of TT_VISIBLE_DEVICES. UMD's Cluster, however, addresses
// chips by *logical* id (the index into this process's device enumeration). Translate the
// physical device number into this process's local logical chip id.
static uint32_t physical_to_local_logical_id(uint32_t physical_device_num) {
    const auto enumerated = tt::umd::enumerate_tt_devices();
    for (size_t i = 0; i < enumerated.size(); ++i) {
        if (enumerated[i] == static_cast<int>(physical_device_num)) {
            return static_cast<uint32_t>(i);
        }
    }
    TT_THROW(
        "H2D socket connector cannot find physical PCIe device /dev/tenstorrent/{} in this process. "
        "Ensure the device is visible to the connector (check TT_VISIBLE_DEVICES).",
        physical_device_num);
}

std::unique_ptr<tt::umd::IoWindow> create_posted_window(
    tt::umd::Cluster& cluster, int chip_id, const tt::umd::CoreCoord& core, uint64_t addr, uint64_t size) {
    std::unique_ptr<tt::umd::IoWindow> window;
    try {
        window = cluster.create_io_window(
            chip_id,
            core,
            addr,
            /*host=*/{},
            tt::umd::IoOrdering::Posted,
            /*core_end=*/std::nullopt,
            tt::umd::WindowFlags::UnicastWrite);
    } catch (const std::runtime_error& e) {
        log_warning(
            tt::LogMetal,
            "H2DSocket: no TLB window for core ({}, {}) on chip {}; its writes go through the driver, which is "
            "slower: {}",
            core.x,
            core.y,
            chip_id,
            e.what());
        return nullptr;
    }
    if (size > window->get_size()) {
        return nullptr;
    }
    return window;
}

std::shared_ptr<tt::umd::Cluster> PCIeCoreWriter::get_or_create_cluster() {
    std::lock_guard lock(cluster_mutex_);
    if (!shared_cluster_) {
        static std::once_flag atfork_registered;
        std::call_once(atfork_registered, [] {
            pthread_atfork(lock_votes_for_fork, unlock_votes_after_fork, unlock_votes_after_fork);
        });
        // No target_devices: it's a no-op for SILICON, so the ctor discovers all visible PCIe chips.
        // low_power skips discovery's power claim, but building each chip still claims it, so drop those claims:
        // each writer claims only its own chip (hold_chip_power). tenstorrent/tt-umd#4449 makes this loop unneeded.
        tt::umd::ClusterOptions options;
        options.topology_discovery_options.low_power = true;
        auto cluster = std::make_shared<tt::umd::Cluster>(options);
        for (const auto chip_id : cluster->get_target_mmio_device_ids()) {
            try {
                cluster->get_tt_device(chip_id)->set_power_state(tt::umd::PowerState::LOW);
            } catch (const std::exception& e) {
                log_warning(
                    tt::LogMetal, "PCIeCoreWriter: releasing chip {}'s power vote failed: {}", chip_id, e.what());
            }
        }
        shared_cluster_ = std::move(cluster);
    }
    return shared_cluster_;
}

PCIeCoreWriter::PCIeCoreWriter(uint32_t device_id, uint32_t virtual_core_x, uint32_t virtual_core_y) :
    // Init eagerly so topology-discovery cost is paid here rather than lazily during the first send.
    cluster_(get_or_create_cluster()),
    device_id_(physical_to_local_logical_id(device_id)),
    virtual_core_x_(virtual_core_x),
    virtual_core_y_(virtual_core_y),
    power_vote_(hold_chip_power(cluster_, static_cast<int>(device_id_))) {}

PCIeCoreWriter::~PCIeCoreWriter() = default;
PCIeCoreWriter::PCIeCoreWriter(PCIeCoreWriter&&) noexcept = default;
PCIeCoreWriter& PCIeCoreWriter::operator=(PCIeCoreWriter&&) noexcept = default;

std::function<void(void*, uint32_t, uint64_t)> PCIeCoreWriter::get_pcie_writer() const {
    auto* cluster = cluster_.get();
    auto chip_id = static_cast<int>(device_id_);
    auto vx = virtual_core_x_;
    auto vy = virtual_core_y_;
    tt::umd::CoreCoord core(vx, vy, CoreType::TENSIX, CoordSystem::TRANSLATED);
    return [cluster, chip_id, core](void* data, uint32_t num_bytes, uint64_t device_addr) {
        cluster->write_to_device(data, num_bytes, chip_id, core, device_addr);
    };
}

std::function<void(void*, uint32_t, uint64_t)> PCIeCoreWriter::get_posted_pcie_writer(uint64_t window_end) {
    const auto chip_id = static_cast<int>(device_id_);
    // The owner's receiver window (CoreWriter), anchored at the start of the core's L1.
    if (window_ == nullptr && cluster_->get_soc_descriptor(chip_id).get_arch() == tt::ARCH::BLACKHOLE) {
        tt::umd::CoreCoord core(virtual_core_x_, virtual_core_y_, CoreType::TENSIX, CoordSystem::TRANSLATED);
        window_ = create_posted_window(*cluster_, chip_id, core, /*addr=*/0, window_end);
    }
    if (window_ == nullptr) {
        return get_pcie_writer();
    }
    auto* window = window_.get();
    return [window](void* data, uint32_t num_bytes, uint64_t device_addr) {
        window->write_block(device_addr, data, num_bytes);
    };
}

}  // namespace tt::tt_metal::distributed
