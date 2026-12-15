// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <stop_token>
#include <thread>
#include <vector>

#include <internal/fabric/inter_domain.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/span.hpp>
#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"

namespace tt::tt_fabric::inter_domain_test {

using internal::InterDomainPort;

// Resolve a live local port in the fixture's current mesh.
inline tt_cxy_pair router_core(const InterDomainPort& port) {
    auto& context = tt_metal::MetalContext::instance();
    const auto chip = context.get_control_plane().get_physical_chip_id_from_fabric_node_id(port.node);
    return tt_cxy_pair(chip, context.get_cluster().get_virtual_eth_core_from_channel(chip, port.eth_chan));
}

// Write one test-controlled word at a byte offset in the control block and flush to L1.
inline void write_control(const InterDomainPort& port, size_t offset, uint32_t value) {
    auto& context = tt_metal::MetalContext::instance();
    const auto addr = context.get_control_plane()
                          .get_fabric_context()
                          .get_builder_context()
                          .get_fabric_router_config()
                          .inter_domain_ctrl_address;
    const auto core = router_core(port);
    auto& cluster = context.get_cluster();
    cluster.write_core(&value, sizeof(value), core, addr + offset);
    cluster.l1_barrier(core.chip, {tt_metal::CoreCoord(core.x, core.y)});
}

// Mock non-exit chips' markers for the first pending wave after delay. A skipped port needs no wave.
// The cleanup call reports a missing marker if the polling window expires.
inline void supply_markers(
    const InterDomainPort& port,
    std::chrono::milliseconds within,
    std::chrono::milliseconds delay,
    std::stop_token done = {}) {
    std::this_thread::sleep_for(delay);
    const auto deadline = std::chrono::steady_clock::now() + within;
    while (!done.stop_requested() && std::chrono::steady_clock::now() < deadline) {
        const auto c = get_inter_domain_control(port);
        if (c.marker_target != 0 && c.marker_count < c.marker_target) {
            write_control(port, offsetof(InterDomainRouterControl, marker_count), c.marker_target);
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// Run peer cleanup on a complete domain mesh, optionally mocking markers on its live ports.
// Join marker writers before returning the affected ports or propagating a failure. Serialize calls on this mesh.
inline std::vector<InterDomainPort> cleanup(
    const tt_metal::distributed::MeshDevice& mesh,
    ttsl::Span<const InterDomainPort> ports,
    uint32_t failed_peer,
    bool mock_markers = true,
    std::chrono::milliseconds timeout = std::chrono::seconds(30),
    std::chrono::milliseconds marker_delay = std::chrono::milliseconds(0)) {
    std::stop_source done;
    std::vector<std::future<void>> writers;
    if (mock_markers && mesh.num_devices() > 1) {
        for (const auto& port : ports) {
            writers.push_back(
                std::async(std::launch::async, supply_markers, port, timeout, marker_delay, done.get_token()));
        }
    }
    std::vector<InterDomainPort> affected;
    std::exception_ptr error;
    try {
        affected = internal::force_disconnect_inter_domain_peer(mesh, failed_peer, timeout);
    } catch (...) {
        error = std::current_exception();
    }
    done.request_stop();
    for (auto& writer : writers) {
        writer.get();
    }
    if (error) {
        std::rethrow_exception(error);
    }
    return affected;
}

}  // namespace tt::tt_fabric::inter_domain_test
