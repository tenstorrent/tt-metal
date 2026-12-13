// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_fabric_test_host_rdma.hpp"
#include "tt_fabric_test_inter_domain.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>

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

// The first DRAM core metal takes on `chip` whose NIU is in stream mode on the NoC the fabric routers credit the
// service on.
tt_metal::CoreCoord service_core(ChipId chip) {
    auto& context = tt_metal::MetalContext::instance();
    const auto& soc_desc = context.get_cluster().get_soc_desc(chip);
    const auto& router_config =
        context.get_control_plane().get_fabric_context().get_builder_context().get_fabric_router_config();
    const uint32_t credit_noc = router_config.requires_forced_assignment_to_noc1() ? 1 : 0;
    for (const tt_metal::CoreCoord& logical : soc_desc.get_metal_dram_cores(tt::CoordSystem::LOGICAL)) {
        const uint8_t noc2axi_nius =
            soc_desc.get_dram_endpoint_noc_mask(soc_desc.get_physical_dram_core_from_logical(logical));
        if (((noc2axi_nius >> credit_noc) & 1u) == 0) {
            return logical;
        }
    }
    TT_THROW("Chip {} has no DRAM core for the host_rdma service on NOC{}", chip, credit_noc);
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
    // The host drives a flow by reading and writing both of its ends, and every host sees every flow. exp 24: under the
    // inter-domain session each rank drives only the ends on its own mesh (TestContext::keeps_host_rdma_flow).
    if (needs_service && !InterDomainSession::enabled() &&
        *tt_metal::distributed::multihost::DistributedContext::get_current_world()->size() > 1) {
        return "host_rdma traffic is driven from one host, and this run has several";
    }
    return std::nullopt;
}

HostRdmaDriver::HostRdmaDriver() = default;
HostRdmaDriver::~HostRdmaDriver() = default;

void HostRdmaDriver::start_services(tt_metal::distributed::MeshDevice& mesh_device) {
    for (const HostRdmaFlow& flow : flows_) {
        if (flow.role == XdRole::In || services_.contains(flow.src_chip)) {
            continue;
        }
        Service entry;
        entry.submesh = mesh_device.create_submesh(tt_metal::distributed::MeshShape(1, 1), flow.src_coord);
        entry.service = host_rdma::HostRdmaService::create(
            entry.submesh, service_core(flow.src_chip), host_rdma::ServiceCore::Dram);
        log_info(tt::LogTest, "host_rdma: started {}", entry.service->describe());
        services_.emplace(flow.src_chip, std::move(entry));
    }

    // exp 09: hand each Tensix-posted flow's channel to its poster core and write the poster's args, before launch.
    const tt::Cluster& cluster = tt_metal::MetalContext::instance().get_cluster();
    for (const HostRdmaFlow& flow : flows_) {
        if (flow.role == XdRole::In || !flow.schedule.has_value() || flow.schedule->poster != RdmaPoster::Tensix) {
            continue;
        }
        const host_rdma::DevicePostingChannel posting =
            services_.at(flow.src_chip).service->hand_channel_to_device(example_request(flow));
        const HostRdmaSchedule& s = flow.schedule.value();
        std::vector<uint32_t> args = {
            s.laps,
            s.lap_period,
            s.burst,
            s.burst_period,
            s.gate_block,
            static_cast<uint32_t>(flow.beacon_core.x),
            static_cast<uint32_t>(flow.beacon_core.y),
            flow.beacon_addr,
            static_cast<uint32_t>(posting.service_virtual_core.x),
            static_cast<uint32_t>(posting.service_virtual_core.y),
            posting.channel_l1_addr,
            s.phases,
            s.lap_period / s.phases};
        static_assert(sizeof(posting.request) == POSTER_REQUEST_WORDS * sizeof(uint32_t));
        std::vector<uint32_t> request(POSTER_REQUEST_WORDS);
        std::memcpy(request.data(), &posting.request, sizeof(posting.request));
        args.insert(args.end(), request.begin(), request.end());
        // exp 14: an Out flow's poster holds until release_posters(), once both domains have launched.
        args.push_back(flow.role == XdRole::Out ? 0u : 1u);
        TT_FATAL(args.size() == POSTER_ARG_WORDS, "Poster args: {} words, expected {}", args.size(), POSTER_ARG_WORDS);
        cluster.write_core(
            args.data(),
            args.size() * sizeof(uint32_t),
            tt_cxy_pair(flow.src_chip, flow.stimulus_core),
            flow.poster_args_addr);
        log_info(
            tt::LogTest,
            "host_rdma: chip {} -> {} handed to the Tensix poster on core {} (service core {}, channel 0x{:x}, beacon "
            "{})",
            flow.src_chip,
            flow.dst_node,
            flow.stimulus_core.str(),
            posting.service_virtual_core.str(),
            posting.channel_l1_addr,
            flow.beacon_addr != 0 ? flow.beacon_core.str() : std::string("none: own clock"));
    }
}

// One request of a scheduled flow (benchmark mode): every request copies the same source slot to the same receiver
// slot and adds the counter increment there. The payload is not checked; the traffic is the point.
host_rdma::WriteRequest HostRdmaDriver::example_request(const HostRdmaFlow& flow) {
    return host_rdma::WriteRequest{
        .src = {flow.stimulus_core, flow.stimulus_ring_base},
        .dst = flow.dst_node,
        .dst_at = {flow.receiver_core, flow.receiver_ring_base},
        .size = flow.request_bytes,
        .completion =
            host_rdma::Completion{
                .virtual_core = flow.receiver_core, .addr = flow.counter_addr, .increment = flow.counter_increment},
        .exit = flow.exit};
}

// exp 09: scheduled flows. The host posts its own flows on their schedule, following the beacon; Tensix posters post
// theirs. Returns once every request of every flow has completed.
bool HostRdmaDriver::drive_scheduled() {
    const tt::Cluster& cluster = tt_metal::MetalContext::instance().get_cluster();
    // exp 14: Out flows are posted here (host poster) or by their Tensix poster, and land in the peer domain; In flows
    // only have their receiver here. Completion across domains is the peer barrier, as in drive().
    const bool cross_domain =
        std::any_of(flows_.begin(), flows_.end(), [](const HostRdmaFlow& f) { return f.role != XdRole::Local; });
    TT_FATAL(!cross_domain || peer_barrier_, "host_rdma: flows across domains need the peer barrier");
    struct HostPosts {
        std::vector<uint32_t> lap_due;
        std::vector<uint32_t> lap_seen;
        std::vector<uint64_t> host_ns;
        uint32_t next_lap = 0;
    };
    std::vector<HostPosts> posts(flows_.size());
    const auto t0 = std::chrono::steady_clock::now();
    const auto since_ns = [&] {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    };
    // Laps started on a flow's grid: the beacon's laps-started count, or laps of the host clock at the chip's AICLK
    // (read once here: each read is an ARC message), counting the lap in progress. Lap k is posted once more than k
    // laps have started, so with a beacon nothing is posted before the model's first lap.
    std::map<ChipId, double> aiclk_mhz;
    for (const HostRdmaFlow& flow : flows_) {
        if (flow.role != XdRole::In && flow.schedule->poster == RdmaPoster::Host && flow.beacon_addr == 0 &&
            !aiclk_mhz.contains(flow.src_chip)) {
            aiclk_mhz[flow.src_chip] = cluster.get_device_aiclk(flow.src_chip);
            TT_FATAL(aiclk_mhz[flow.src_chip] > 0, "host_rdma: chip {} reports no AICLK", flow.src_chip);
        }
    }
    const auto lap_now = [&](const HostRdmaFlow& flow) {
        if (flow.beacon_addr != 0) {
            return read_word(cluster, flow.src_chip, flow.beacon_core, flow.beacon_addr);
        }
        const double cycles = static_cast<double>(since_ns()) * aiclk_mhz.at(flow.src_chip) / 1000.0;
        return static_cast<uint32_t>(cycles / flow.schedule->lap_period) + 1;
    };

    auto last_progress = std::chrono::steady_clock::now();
    uint32_t last_laps_sum = 0;
    for (bool posting = true; posting;) {
        posting = false;
        bool progressed = false;
        uint32_t laps_sum = 0;
        for (size_t i = 0; i < flows_.size(); i++) {
            const HostRdmaFlow& flow = flows_[i];
            if (flow.role == XdRole::In || flow.schedule->poster != RdmaPoster::Host ||
                posts[i].next_lap >= flow.schedule->laps) {
                continue;
            }
            posting = true;
            const uint32_t lap = lap_now(flow);
            laps_sum += lap;
            while (posts[i].next_lap < lap && posts[i].next_lap < flow.schedule->laps) {
                const uint32_t due = posts[i].next_lap++;
                if (!flow.schedule->posts_in(due)) {
                    continue;
                }
                const std::vector<host_rdma::WriteRequest> batch(flow.schedule->burst, example_request(flow));
                services_.at(flow.src_chip).service->write_batch(batch);
                posts[i].lap_due.push_back(due);
                posts[i].lap_seen.push_back(lap);
                posts[i].host_ns.push_back(since_ns());
                progressed = true;
            }
        }
        const auto now = std::chrono::steady_clock::now();
        if (progressed || laps_sum != last_laps_sum) {
            last_progress = now;
            last_laps_sum = laps_sum;
        } else if (now - last_progress > kNoProgressTimeout) {
            stop_services();
            TT_THROW("host_rdma: the beacon did not advance for {} s", kNoProgressTimeout.count());
        }
        if (posting && !progressed) {
            // Laps are tens of microseconds: poll the beacon every ~10 us, not back to back over PCIe.
            const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(10);
            while (std::chrono::steady_clock::now() < until) {
            }
        }
    }

    // Every request lands: the receiver's counter reaches the flow's total. The stimulus kernel of a host-posted flow
    // waits on its rdptr, so the completions are published there too.
    last_progress = std::chrono::steady_clock::now();
    for (bool waiting = true; waiting;) {
        waiting = false;
        for (HostRdmaFlow& flow : flows_) {
            if (flow.role == XdRole::Out) {
                continue;  // its receiver is in the peer domain: the peer barrier below
            }
            const uint32_t completed =
                read_word(cluster, flow.dst_chip, flow.receiver_core, flow.counter_addr) / flow.counter_increment;
            if (completed != flow.completed) {
                flow.completed = completed;
                last_progress = std::chrono::steady_clock::now();
                if (flow.role == XdRole::Local && flow.schedule->poster == RdmaPoster::Host) {
                    write_word(cluster, flow.src_chip, flow.stimulus_core, flow.rdptr_addr, completed);
                }
            }
            waiting |= flow.completed < flow.num_requests;
        }
        if (waiting) {
            // Completion is checked at a coarse interval: back-to-back PCIe reads of the receiver's L1 would add NoC
            // traffic on the destination chip in "active" runs only (pre-phase-B review, Q10).
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (waiting && std::chrono::steady_clock::now() - last_progress > kNoProgressTimeout) {
            std::string state;
            for (const HostRdmaFlow& flow : flows_) {
                state += fmt::format(
                    "\n  chip {} -> {}: {} of {} completed",
                    flow.src_chip,
                    flow.dst_node,
                    flow.completed,
                    flow.num_requests);
            }
            for (const auto& [chip, entry] : services_) {
                state += fmt::format("\n  {}", entry.service->describe());
            }
            stop_services();
            TT_THROW("host_rdma: scheduled flows stalled for {} s:{}", kNoProgressTimeout.count(), state);
        }
    }

    if (cross_domain) {
        log_info(tt::LogTest, "host_rdma: scheduled flows posted here and incoming flows landed; peer barrier");
        peer_barrier_();
        for (HostRdmaFlow& flow : flows_) {
            if (flow.role == XdRole::Out) {
                flow.completed = flow.num_requests;
                if (flow.schedule->poster == RdmaPoster::Host) {
                    write_word(cluster, flow.src_chip, flow.stimulus_core, flow.rdptr_addr, flow.num_requests);
                }
            }
        }
    }
    for (size_t i = 0; i < flows_.size(); i++) {
        const HostRdmaFlow& flow = flows_[i];
        if (flow.role == XdRole::In || flow.schedule->poster != RdmaPoster::Host) {
            continue;
        }
        const auto join = [](const auto& v) {
            std::string out;
            for (const auto& x : v) {
                out += (out.empty() ? "" : ",") + std::to_string(x);
            }
            return out;
        };
        log_info(
            tt::LogTest,
            "PLOGH flow={} src_chip={} dst={} bursts={} burst={} lap_due={} laps_started={} host_ns={}",
            flow.flow_uid,
            flow.src_chip,
            flow.dst_node,
            posts[i].lap_due.size(),
            flow.schedule->burst,
            join(posts[i].lap_due),
            join(posts[i].lap_seen),
            join(posts[i].host_ns));
    }
    for (auto& [chip, entry] : services_) {
        entry.service->drain();
    }
    stop_services();
    return cross_domain;
}

void HostRdmaDriver::release_posters() {
    const tt::Cluster& cluster = tt_metal::MetalContext::instance().get_cluster();
    for (const HostRdmaFlow& flow : flows_) {
        if (flow.role == XdRole::Out && flow.schedule.has_value() && flow.schedule->poster == RdmaPoster::Tensix) {
            write_word(
                cluster,
                flow.src_chip,
                flow.stimulus_core,
                flow.poster_args_addr + POSTER_START_GATE_INDEX * sizeof(uint32_t),
                1);
        }
    }
}

uint32_t HostRdmaDriver::create_in_program_service(
    tt_metal::distributed::MeshDevice& mesh_device,
    ChipId src_chip,
    const tt_metal::distributed::MeshCoordinate& src_coord,
    tt_metal::CoreCoord logical_core) {
    if (const auto it = services_.find(src_chip); it != services_.end()) {
        return it->second.service->layout_address();
    }
    Service entry;
    entry.submesh = mesh_device.create_submesh(tt_metal::distributed::MeshShape(1, 1), src_coord);
    entry.service =
        host_rdma::HostRdmaService::create(entry.submesh, logical_core, host_rdma::ServiceCore::TensixInCallerProgram);
    log_info(tt::LogTest, "host_rdma: set up {} (kernel in the test's program)", entry.service->describe());
    const uint32_t layout = entry.service->layout_address();
    services_.emplace(src_chip, std::move(entry));
    return layout;
}

void HostRdmaDriver::stop_services() {
    for (auto& [chip, entry] : services_) {
        // The service goes before the submesh it runs on.
        entry.service.reset();
        entry.submesh.reset();
    }
    services_.clear();
}

void HostRdmaDriver::reset() {
    stop_services();
    flows_.clear();
}

bool HostRdmaDriver::drive() {
    if (flows_.empty()) {
        return false;
    }
    const auto scheduled = [](const HostRdmaFlow& f) { return f.schedule.has_value(); };
    if (std::any_of(flows_.begin(), flows_.end(), scheduled)) {
        TT_FATAL(
            std::all_of(flows_.begin(), flows_.end(), scheduled),
            "host_rdma: a test's flows are either all scheduled (benchmark) or all paced on the receiver's checks");
        return drive_scheduled();
    }
    const bool cross_domain =
        std::any_of(flows_.begin(), flows_.end(), [](const HostRdmaFlow& f) { return f.role != XdRole::Local; });
    TT_FATAL(!cross_domain || peer_barrier_, "host_rdma: flows across domains need the peer barrier");
    for (const HostRdmaFlow& flow : flows_) {
        if (flow.role == XdRole::Out) {
            // No feedback from the peer's receiver: neither ring may wrap.
            const uint64_t total = static_cast<uint64_t>(flow.num_requests) * flow.request_bytes;
            TT_FATAL(
                total <= flow.receiver_ring_bytes && total <= flow.stimulus_ring_bytes,
                "host_rdma: flow {} into {}: {} requests of {} B do not fit the receiver ring ({} B) and the stimulus "
                "ring ({} B); a flow across domains gets no feedback, so neither may wrap",
                flow.flow_uid,
                flow.dst_node,
                flow.num_requests,
                flow.request_bytes,
                flow.receiver_ring_bytes,
                flow.stimulus_ring_bytes);
        }
    }
    const tt::Cluster& cluster = tt_metal::MetalContext::instance().get_cluster();

    auto requests_left = [&] {
        for (const HostRdmaFlow& flow : flows_) {
            if (flow.role == XdRole::Out ? flow.issued < flow.num_requests : flow.completed < flow.num_requests) {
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
                if (flow.role == XdRole::In || flow.src_chip != chip || flow.issued == flow.num_requests) {
                    continue;
                }
                if (flow.role == XdRole::Local && flow.receiver_checks) {
                    const uint32_t validated =
                        read_word(cluster, flow.dst_chip, flow.receiver_core, flow.validated_addr);
                    if (validated != flow.validated) {
                        flow.validated = validated;
                        progressed = true;
                    }
                }
                const uint32_t slots_freed = flow.receiver_checks ? flow.validated : flow.completed;
                // Out: the rings hold the whole flow (checked above), so the receiver never runs out of slots.
                const uint32_t receiver_slots =
                    flow.role == XdRole::Out ? flow.num_requests : flow.receiver_ring_bytes / flow.request_bytes;
                const uint32_t ready = read_word(cluster, flow.src_chip, flow.stimulus_core, flow.wrptr_addr);
                while (flow.issued < ready && flow.issued - slots_freed < receiver_slots) {
                    batch.push_back(host_rdma::WriteRequest{
                        .src = {flow.stimulus_core, flow.stimulus_ring_base + flow.stimulus_offset},
                        .dst = flow.dst_node,
                        .dst_at = {flow.receiver_core, flow.receiver_ring_base + flow.receiver_offset},
                        .size = flow.request_bytes,
                        .completion =
                            host_rdma::Completion{
                                .virtual_core = flow.receiver_core,
                                .addr = flow.counter_addr,
                                .increment = flow.counter_increment},
                        .exit = flow.exit});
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

        // A request has completed once its increment shows in the receiver's counter. Its slot in the stimulus ring is
        // then free.
        for (HostRdmaFlow& flow : flows_) {
            if (flow.role == XdRole::Out || flow.completed == flow.num_requests) {
                continue;  // Out: its receiver is in the peer domain
            }
            const uint32_t completed =
                read_word(cluster, flow.dst_chip, flow.receiver_core, flow.counter_addr) / flow.counter_increment;
            if (completed != flow.completed) {
                flow.completed = completed;
                if (flow.role == XdRole::Local) {
                    write_word(cluster, flow.src_chip, flow.stimulus_core, flow.rdptr_addr, completed);
                }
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

    if (cross_domain) {
        // Every Out request is posted and every In flow has landed here; once the peer domain says the same, every Out
        // flow has landed there. Then release the stimulus kernels of the Out flows.
        log_info(tt::LogTest, "host_rdma: this domain's flows are posted and its incoming flows landed; peer barrier");
        peer_barrier_();
        for (HostRdmaFlow& flow : flows_) {
            if (flow.role == XdRole::Out) {
                flow.completed = flow.num_requests;
                write_word(cluster, flow.src_chip, flow.stimulus_core, flow.rdptr_addr, flow.num_requests);
            }
        }
    }
    for (auto& [chip, entry] : services_) {
        entry.service->drain();
    }
    stop_services();
    return cross_domain;
}

}  // namespace tt::tt_fabric::fabric_tests
