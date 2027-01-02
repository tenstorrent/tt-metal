// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_fabric_test_host_rdma.hpp"

#include <chrono>
#include <string>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>

#include "impl/context/metal_context.hpp"
#include "kernels/tt_fabric_test_pattern.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"

namespace tt::tt_fabric::fabric_tests {

namespace {

// How long the host waits without any request completing or being checked before it gives up on the test.
constexpr std::chrono::seconds kNoProgressTimeout{30};

uint32_t read_word(const tt::Cluster& cluster, ChipId chip, const tt_metal::CoreCoord& core, uint32_t addr) {
    uint32_t value = 0;
    cluster.read_core(&value, sizeof(value), tt_cxy_pair(chip, core), addr);
    return value;
}

void write_word(
    const tt::Cluster& cluster, ChipId chip, const tt_metal::CoreCoord& core, uint32_t addr, uint32_t value) {
    cluster.write_core(&value, sizeof(value), tt_cxy_pair(chip, core), addr);
}

// A ring holds whole requests: the offset returns to 0 when the next request would not fit, as the receiver's does.
void advance(uint32_t& offset, uint32_t request_bytes, uint32_t ring_bytes) {
    offset += request_bytes;
    if (offset + request_bytes > ring_bytes) {
        offset = 0;
    }
}

}  // namespace

std::optional<std::string> host_rdma_unsupported_reason(
    tt::tt_fabric::Topology topology, tt::tt_fabric::FabricTensixConfig fabric_tensix_config, bool needs_service) {
    const auto& context = tt_metal::MetalContext::instance();
    if (context.hal().get_arch() != tt::ARCH::BLACKHOLE) {
        return "the host_rdma channel is built on Blackhole only";
    }
    if (topology != tt::tt_fabric::Topology::Mesh && topology != tt::tt_fabric::Topology::Torus) {
        return "the host_rdma channel is built on 2D fabrics only";
    }
    if (fabric_tensix_config != tt::tt_fabric::FabricTensixConfig::DISABLED) {
        return "the host_rdma channel is not built with a fabric Tensix extension";
    }
    if (needs_service && !context.hal().has_programmable_core_type(tt_metal::HalProgrammableCoreType::DRAM)) {
        return "the host_rdma service runs on a DRAM programmable core, and they are off";
    }
    // The host drives a flow by reading and writing both of its ends, and every host sees every flow.
    if (needs_service && *tt_metal::distributed::multihost::DistributedContext::get_current_world()->size() > 1) {
        return "host_rdma traffic is driven from one host, and this run has several";
    }
    return std::nullopt;
}

HostRdmaDriver::HostRdmaDriver() = default;
HostRdmaDriver::~HostRdmaDriver() = default;

void HostRdmaDriver::start_services(tt_metal::distributed::MeshDevice& mesh_device) {
    if (flows_.empty()) {
        return;
    }
    if (services_.empty()) {
        for (auto& [chip, service] : host_rdma::HostRdmaService::create(mesh_device.shared_from_this())) {
            log_info(tt::LogTest, "host_rdma: started {}", service->describe());
            services_.emplace(chip, Service{.service = std::move(service)});
        }
    }
    std::map<ChipId, uint32_t> flows_into;
    for (HostRdmaFlow& flow : flows_) {
        TT_FATAL(
            services_.contains(flow.src_chip) && services_.contains(flow.dst_chip),
            "host_rdma flow {} -> {} has a chip this process does not hold",
            flow.src_chip,
            flow.dst_chip);
        uint32_t& next = flows_into[flow.dst_chip];
        TT_FATAL(
            next < host_rdma::FLOWS_PER_DOMAIN,
            "More than {} host_rdma flows go into chip {}",
            host_rdma::FLOWS_PER_DOMAIN,
            flow.dst_chip);
        flow.completion_flow = next++;
    }
}

void HostRdmaDriver::stop_services() { services_.clear(); }

void HostRdmaDriver::reset() {
    stop_services();
    flows_.clear();
}

void HostRdmaDriver::drive() {
    if (flows_.empty()) {
        return;
    }
    const tt::Cluster& cluster = tt_metal::MetalContext::instance().get_cluster();

    auto requests_left = [&] {
        for (const HostRdmaFlow& flow : flows_) {
            if (flow.completed < flow.num_requests) {
                return true;
            }
        }
        return false;
    };

    auto last_progress = std::chrono::steady_clock::now();
    while (requests_left()) {
        bool progressed = false;

        // Issue what the stimulus kernels have ready and the receivers have room for, one batch per source chip. A
        // slot of a receiver's ring has room once the receiver has checked the request that was in it, or once that
        // request has completed when the receiver does not check.
        for (auto& [chip, entry] : services_) {
            std::vector<host_rdma::WriteRequest> batch;
            for (HostRdmaFlow& flow : flows_) {
                if (flow.src_chip != chip || flow.issued == flow.num_requests) {
                    continue;
                }
                if (flow.receiver_checks) {
                    const uint32_t validated =
                        read_word(cluster, flow.dst_chip, flow.receiver_core, flow.validated_addr);
                    if (validated != flow.validated) {
                        flow.validated = validated;
                        progressed = true;
                    }
                }
                const uint32_t slots_freed = flow.receiver_checks ? flow.validated : flow.completed;
                const uint32_t receiver_slots = flow.receiver_ring_bytes / flow.request_bytes;
                const uint32_t ready = read_word(cluster, flow.src_chip, flow.stimulus_core, flow.wrptr_addr);
                while (flow.issued < ready && flow.issued - slots_freed < receiver_slots) {
                    batch.push_back(host_rdma::WriteRequest{
                        .src = {flow.stimulus_core, flow.stimulus_ring_base + flow.stimulus_offset},
                        .dst = flow.dst_node,
                        .dst_at = {flow.receiver_core, flow.receiver_ring_base + flow.receiver_offset},
                        .size = flow.request_bytes,
                        .flow = flow.completion_flow,
                        // In order: the rings free their slots by how many requests have completed.
                        .link = flow.completion_flow});
                    advance(flow.stimulus_offset, flow.request_bytes, flow.stimulus_ring_bytes);
                    advance(flow.receiver_offset, flow.request_bytes, flow.receiver_ring_bytes);
                    flow.issued++;
                }
            }
            if (!batch.empty()) {
                entry.service->write_batch(batch);
                progressed = true;
            }
        }

        // A request has completed once it shows in its flow's counter at the destination. Its slot in the stimulus
        // ring is then free.
        for (HostRdmaFlow& flow : flows_) {
            if (flow.completed == flow.num_requests) {
                continue;
            }
            const uint32_t completed =
                services_.at(flow.dst_chip).service->completions(/*source=*/0, flow.completion_flow);
            if (completed != flow.completed) {
                flow.completed = completed;
                write_word(
                    cluster, flow.dst_chip, flow.receiver_core, flow.counter_addr, completed * flow.counter_increment);
                write_word(cluster, flow.src_chip, flow.stimulus_core, flow.rdptr_addr, completed);
                progressed = true;
            }
        }

        const auto now = std::chrono::steady_clock::now();
        if (progressed) {
            last_progress = now;
        } else if (now - last_progress > kNoProgressTimeout) {
            std::string state;
            for (const HostRdmaFlow& flow : flows_) {
                // Lets the stimulus kernels exit.
                write_word(cluster, flow.src_chip, flow.stimulus_core, flow.rdptr_addr, STIMULUS_ABORT);
                state += fmt::format(
                    "\n  chip {} -> {}: {} issued, {} completed, {} checked by the receiver, of {}",
                    flow.src_chip,
                    flow.dst_node,
                    flow.issued,
                    flow.completed,
                    flow.validated,
                    flow.num_requests);
            }
            for (const auto& [chip, entry] : services_) {
                state += fmt::format("\n  {}", entry.service->describe());
            }
            stop_services();
            TT_THROW(
                "host_rdma: no request completed or was checked for {} s:{}",
                std::chrono::duration_cast<std::chrono::seconds>(kNoProgressTimeout).count(),
                state);
        }
    }

    for (auto& [chip, entry] : services_) {
        entry.service->drain();
    }
    stop_services();
}

}  // namespace tt::tt_fabric::fabric_tests
