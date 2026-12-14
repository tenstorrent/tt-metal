// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/buffers/tensor_prefetcher_transport.hpp"

#include <chrono>
#include <cstdint>
#include <vector>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/math.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/buffers/h2d_socket_internal.hpp"
#include "impl/buffers/tensor_prefetcher_manager.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal::distributed {

H2DSocketTransport::H2DSocketTransport(
    MeshDevice& mesh_device,
    const std::vector<IDevice*>& devices,
    const std::vector<CoreCoord>& sender_logical_cores,
    uint32_t socket_config_l1_addr,
    uint32_t socket_data_l1_addr) {
    const Hal& hal = mesh_device.impl().metal_env().get_hal();
    const uint32_t pcie_alignment = hal.get_alignment(HalMemType::HOST);
    page_bytes_ = tt::align(kRequestPageBytes, pcie_alignment);
    const uint32_t fifo_size = tt::align(page_bytes_ * kSocketFifoPages, pcie_alignment);

    sockets_.reserve(devices.size() * sender_logical_cores.size());

    std::shared_ptr<MeshDevice> mesh_device_shared = mesh_device.shared_from_this();
    const uint64_t dram_l1_noc_offset = hal.get_l1_noc_offset(HalProgrammableCoreType::DRAM);

    for (IDevice* device : devices) {
        const MeshCoordinate device_coord = mesh_device.get_view().find_device(device->id());
        for (const CoreCoord& sender_logical : sender_logical_cores) {
            // Uniform L1 layout per DRAM core: only one socket lives on each core (the one for that core's
            // own sender), at the offsets the manager carved.
            std::unique_ptr<H2DSocket> socket = experimental::detail::create_h2d_socket_for_dram_recv(
                mesh_device_shared,
                MeshCoreCoord(device_coord, sender_logical),
                fifo_size,
                socket_config_l1_addr,
                socket_data_l1_addr,
                dram_l1_noc_offset);
            socket->set_page_size(page_bytes_);
            sockets_.push_back(std::move(socket));
        }
    }
}

H2DSocketTransport::~H2DSocketTransport() = default;

std::optional<std::chrono::steady_clock::duration> H2DSocketTransport::gave_up_after() const { return std::nullopt; }

void H2DSocketTransport::log_sender_statuses() const {}

std::optional<std::string> H2DSocketTransport::failure_summary(uint32_t /*dropped_request_pages*/) const {
    return std::nullopt;
}

uint32_t H2DSocketTransport::page_bytes() const { return page_bytes_; }

uint32_t H2DSocketTransport::config_buffer_address(uint32_t endpoint) const {
    return sockets_.at(endpoint)->get_config_buffer_address();
}

uint32_t H2DSocketTransport::num_endpoints() const { return static_cast<uint32_t>(sockets_.size()); }

H2DSocket& H2DSocketTransport::socket(uint32_t endpoint) const { return *sockets_[endpoint]; }

}  // namespace tt::tt_metal::distributed
