// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/distributed/pcie_core_writer.hpp"

#include <exception>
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

// Live PCIeCoreWriters per chip, and the lock for them. Never freed, so a writer destroyed during static destruction
// can still drop its chip's vote.
std::mutex& power_vote_mutex() {
    static auto* mutex = new std::mutex();
    return *mutex;
}
std::unordered_map<int, uint32_t>& writers_per_chip() {
    static auto* counts = new std::unordered_map<int, uint32_t>();
    return *counts;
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
        // No target_devices: it's a no-op for SILICON, so the ctor discovers all visible PCIe chips.
        tt::umd::ClusterOptions options;
        // The KMD keeps a chip powered while any open handle claims it, so a claim on every chip for the life of
        // this process would hold them all on after the owner has released them. Each writer claims its own chip
        // instead (acquire_power_vote()). low_power skips discovery's claim; building the cluster's chips still
        // claims each one, so drop those claims before any writer exists.
        options.topology_discovery_options.low_power = true;
        auto cluster = std::make_shared<tt::umd::Cluster>(options);
        for (const auto chip_id : cluster->get_target_mmio_device_ids()) {
            try {
                cluster->get_tt_device(chip_id)->set_power_state(tt::umd::PowerState::LOW);
            } catch (const std::exception& e) {
                // The connector still works; this chip just stays powered while this process lives.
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
    virtual_core_y_(virtual_core_y) {
    acquire_power_vote();
}

PCIeCoreWriter::~PCIeCoreWriter() {
    window_.reset();
    release_power_vote();
}
PCIeCoreWriter::PCIeCoreWriter(PCIeCoreWriter&&) noexcept = default;

PCIeCoreWriter& PCIeCoreWriter::operator=(PCIeCoreWriter&& other) noexcept {
    if (this != &other) {
        window_.reset();
        release_power_vote();
        window_ = std::move(other.window_);
        cluster_ = std::move(other.cluster_);
        device_id_ = other.device_id_;
        virtual_core_x_ = other.virtual_core_x_;
        virtual_core_y_ = other.virtual_core_y_;
    }
    return *this;
}

// The writer's chip stays at full power while any writer to it is alive. A claim belongs to this process's handle to
// the chip, so it is one per chip whatever the number of writers. The owner process claims the chip too while its
// device is open, so the vote matters when the owner has closed or released its chips first.
void PCIeCoreWriter::acquire_power_vote() {
    const auto chip_id = static_cast<int>(device_id_);
    std::lock_guard lock(power_vote_mutex());
    uint32_t& writers = writers_per_chip()[chip_id];
    if (writers == 0) {
        cluster_->get_tt_device(chip_id)->set_power_state(tt::umd::PowerState::HIGH);
    }
    writers++;  // only once the vote is in, so a constructor that throws here leaves the count as it was
}

void PCIeCoreWriter::release_power_vote() noexcept {
    if (cluster_ == nullptr) {
        return;  // moved from
    }
    const auto chip_id = static_cast<int>(device_id_);
    std::lock_guard lock(power_vote_mutex());
    uint32_t& writers = writers_per_chip()[chip_id];
    if (writers == 0) {
        log_warning(tt::LogMetal, "PCIeCoreWriter: chip {} has no power vote to release", chip_id);
        return;
    }
    if (--writers != 0) {
        return;
    }
    try {
        cluster_->get_tt_device(chip_id)->set_power_state(tt::umd::PowerState::LOW);
    } catch (const std::exception& e) {
        log_warning(tt::LogMetal, "PCIeCoreWriter: releasing chip {}'s power vote failed: {}", chip_id, e.what());
    }
}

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
