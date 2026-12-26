// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The clean close under load (S1 to S4 of the fabric rerun experiment). Each rank opens its host's mesh
// under the job's mesh graph descriptor, launches senders that nobody stops, checks that packets are
// flowing, and closes the mesh with the senders still running. The test asserts nothing about the device
// after the close; the campaign's census does. Test code only: nothing under tt_metal/ changes.
//
// Knobs (tt-run forwards TT_* to every rank):
//   TT_FABRIC_CLOSE_STRESS_CASE     flood_all (default: every chip floods a neighbour in its own mesh, S1),
//                                   flood_remote (the exit chips flood the other mesh, S2),
//                                   flood_remote_oneway (S2 from host rank 0 only),
//                                   connect_no_close (senders exit with the connection open, S4a),
//                                   close_after_term (senders close only after the router terminated, S4b)
//   TT_FABRIC_CLOSE_STRESS_LAUNCH   untracked (default: the slow-dispatch launch the mesh's close does not
//                                   wait for, so the fabric is torn down under the senders) or tracked (a
//                                   mesh workload; the close then waits for the cores, forever unless
//                                   TT_METAL_OPERATION_TIMEOUT_SECONDS bounds it: S8 meets S1)
//   TT_FABRIC_CLOSE_STRESS_SENDERS  at most this many senders per chip, one per link (default 8)
//   TT_FABRIC_CLOSE_STRESS_SECONDS  how long the flood runs before the close (default 5)

#include <gtest/gtest.h>

#include <chrono>
#include <map>
#include <cstdlib>
#include <string>
#include <thread>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include "impl/program/slow_dispatch.hpp"
#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/mesh_device_view.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <distributed/mesh_device_view_impl.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "fabric/fabric_builder_context.hpp"
#include "fabric/fabric_context.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"

namespace tt::tt_fabric::fabric_router_tests {

namespace {

std::string knob(const char* name, const char* fallback) {
    const char* v = std::getenv(name);
    return v && *v ? v : fallback;
}

struct Sender {
    tt::tt_metal::distributed::MeshCoordinate coord;
    tt::tt_metal::IDevice* device;
    tt::tt_metal::CoreCoord core;
    FabricNodeId src;
    FabricNodeId dst;
    uint32_t link;  // a router's worker channel takes one connection, so each sender has its own link
};

}  // namespace

TEST(FabricCloseStress, CloseUnderLoad) {
    using namespace tt::tt_metal;
    const std::string stress_case = knob("TT_FABRIC_CLOSE_STRESS_CASE", "flood_all");
    const bool tracked = knob("TT_FABRIC_CLOSE_STRESS_LAUNCH", "untracked") == "tracked";
    const uint32_t senders_per_chip = std::stoul(knob("TT_FABRIC_CLOSE_STRESS_SENDERS", "8"));
    const double flood_seconds = std::stod(knob("TT_FABRIC_CLOSE_STRESS_SECONDS", "5"));
    const uint32_t mode = stress_case == "connect_no_close" ? 1 : stress_case == "close_after_term" ? 2 : 0;
    const bool remote = stress_case.rfind("flood_remote", 0) == 0;
    RecordProperty("case", stress_case);
    auto& ctx = MetalContext::instance();
    if (!tracked && ctx.rtoptions().get_fast_dispatch()) {
        GTEST_SKIP() << "the untracked launch forces slow dispatch, which fast-dispatch firmware refuses: set "
                        "TT_METAL_SLOW_DISPATCH_MODE=1, or TT_FABRIC_CLOSE_STRESS_LAUNCH=tracked";
    }
    const auto my_rank = *distributed::multihost::DistributedContext::get_world_context()->rank();

    SetFabricConfig(FabricConfig::FABRIC_2D);
    auto mesh = distributed::MeshDevice::create(distributed::MeshDeviceConfig(distributed::SystemMesh::instance().shape()));
    const auto& plane = ctx.get_control_plane();
    const auto& hal = ctx.hal();
    const auto my_mesh = mesh->get_fabric_node_id(distributed::MeshCoordinate(0, 0)).mesh_id;
    std::optional<MeshId> other_mesh;
    for (MeshId m : plane.get_mesh_graph().get_mesh_ids()) {
        if (m != my_mesh) {
            other_mesh = m;
        }
    }
    log_info(LogTest, "[stress] rank {} mesh {} case {} launch {}", my_rank, *my_mesh, stress_case, tracked ? "tracked" : "untracked");

    // Every chip's destinations and the links toward them: each sender takes one router (a router's worker
    // channel holds one connection), so a chip floods one sender per link, over every direction with a
    // neighbour in its own mesh, or over the links toward its twin in the other mesh.
    std::vector<Sender> senders;
    const bool i_flood = !(stress_case == "flood_remote_oneway" && my_rank != 0);
    for (const auto& coord : distributed::MeshCoordinateRange(mesh->shape())) {
        const auto src = mesh->get_fabric_node_id(coord);
        std::vector<std::pair<FabricNodeId, uint32_t>> targets;  // (destination, link index)
        if (remote && other_mesh) {
            const FabricNodeId twin(*other_mesh, src.chip_id);
            for (uint32_t link : get_forwarding_link_indices(*mesh, src, twin)) {
                targets.emplace_back(twin, link);
            }
        } else if (!remote) {
            for (auto dir : {RoutingDirection::E, RoutingDirection::W, RoutingDirection::N, RoutingDirection::S}) {
                const auto neighbours = plane.get_intra_chip_neighbors(src, dir);
                if (neighbours.empty()) {
                    continue;
                }
                const FabricNodeId dst(src.mesh_id, neighbours.front());
                for (uint32_t link : get_forwarding_link_indices(*mesh, src, dst)) {
                    targets.emplace_back(dst, link);
                }
            }
        }
        if (!i_flood) {
            continue;
        }
        IDevice* device = mesh->get_view().impl().get_device(coord);
        for (uint32_t i = 0; i < targets.size() && i < senders_per_chip; ++i) {
            senders.push_back({coord, device, CoreCoord(i % 4, 1 + i / 4), src, targets[i].first, targets[i].second});
        }
    }
    if (remote) {
        ASSERT_TRUE(other_mesh.has_value()) << "flood_remote needs a second mesh in the mesh graph descriptor";
        ASSERT_TRUE(!i_flood || !senders.empty()) << "no chip of mesh " << *my_mesh << " has a route to mesh " << **other_mesh;
    }
    RecordProperty("senders", std::to_string(senders.size()));

    // L1 layout on every sender core, from the unreserved base: the payload, then the flag, counter and scratch.
    const uint32_t base = hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    const uint32_t align = hal.get_alignment(HalMemType::L1);
    const uint32_t payload_bytes = 1024;
    const uint32_t source_addr = (base + align - 1) / align * align;
    const uint32_t stop_addr = source_addr + 4096;
    const uint32_t counter_addr = stop_addr + align;
    const uint32_t scratch_addr = counter_addr + align;
    const auto target = mesh->worker_core_from_logical_core(CoreCoord(0, 0));  // the writes land here, on the destination chip
    const auto& builder = plane.get_fabric_context().get_builder_context();
    const uint32_t router_status_addr = builder.get_fabric_router_sync_address_and_status().first;
    const std::vector<uint32_t> compile_args = {
        source_addr, payload_bytes, stop_addr, counter_addr, target.x, target.y, source_addr, mode, router_status_addr,
        static_cast<uint32_t>(EDMStatus::TERMINATED), 64, scratch_addr};

    // One program per chip holding that chip's senders: a mesh workload takes one program per coordinate.
    std::map<distributed::MeshCoordinate, std::vector<const Sender*>> by_chip;
    for (const auto& s : senders) {
        by_chip[s.coord].push_back(&s);
    }
    auto make_program = [&](const std::vector<const Sender*>& chip_senders) {
        Program program = CreateProgram();
        for (const Sender* s : chip_senders) {
            auto kernel = CreateKernel(
                program,
                "tests/tt_metal/tt_fabric/fabric_rerun_experiment/kernels/close_stress_sender.cpp",
                s->core,
                DataMovementConfig{
                    .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = compile_args});
            std::vector<uint32_t> args = {s->dst.chip_id, *s->dst.mesh_id};
            append_fabric_connection_rt_args(*mesh, s->src, s->dst, s->link, program, s->core, args, CoreType::WORKER);
            SetRuntimeArgs(program, kernel, s->core, args);
        }
        return program;
    };

    // Launch. Untracked: the slow-dispatch launch, which the mesh's command queue does not know about, so its
    // close goes straight to the fabric teardown with the senders running. Tracked: one mesh workload, which
    // the close waits for (bounded only by TT_METAL_OPERATION_TIMEOUT_SECONDS).
    std::vector<Program> programs;
    distributed::MeshWorkload workload;
    for (auto& [coord, chip_senders] : by_chip) {
        if (tracked) {
            workload.add_program(distributed::MeshCoordinateRange(coord), make_program(chip_senders));
        } else {
            programs.push_back(make_program(chip_senders));
            slow_dispatch::LaunchProgramAsync(*chip_senders.front()->device, programs.back(), /*force_slow_dispatch=*/true);
        }
    }
    if (tracked && !senders.empty()) {
        distributed::EnqueueMeshWorkload(mesh->mesh_command_queue(), workload, /*blocking=*/false);
    }

    // Traffic is flowing: every sender's packet counter moves between two reads.
    auto read_counter = [&](const Sender& s) {
        uint32_t value = 0;
        ctx.get_cluster().read_core(
            &value, sizeof(value), tt_cxy_pair(s.device->id(), mesh->virtual_core_from_logical_core(s.core, CoreType::WORKER)), counter_addr);
        return value;
    };
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    std::vector<uint32_t> first;
    for (const auto& s : senders) {
        first.push_back(read_counter(s));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    uint64_t total = 0;
    const bool mock = ctx.get_cluster().is_mock_or_emulated();  // nothing runs there: the launch path is what it checks
    for (size_t i = 0; i < senders.size(); ++i) {
        const uint32_t now = read_counter(senders[i]);
        total += now;
        if (mock) {
            continue;
        }
        const char* stage = now == 0xC0000001 ? " (never built its connection)" : now == 0xC0000002 ? " (blocked in open())" : now == 0xC0000003 ? " (opened, never sent)" : now == 0 ? " (never ran)" : "";
        if (now >= 0xC0000000) {
            total -= now;
        }
        if (mode == 1) {
            EXPECT_GE(now, 64u) << "sender " << i << " on chip " << senders[i].device->id() << " did not send its packets" << stage;
        } else {
            EXPECT_GT(now, first[i]) << "sender " << i << " on chip " << senders[i].device->id() << " is not sending" << stage;
        }
    }
    log_info(LogTest, "[stress] rank {} {} senders, {} packets so far", my_rank, senders.size(), total);
    RecordProperty("packets_before_close", std::to_string(total));

    std::this_thread::sleep_for(std::chrono::duration<double>(flood_seconds));
    const auto t0 = std::chrono::steady_clock::now();
    log_info(LogTest, "[stress] rank {} close_start", my_rank);
    mesh->close();
    const double close_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    log_info(LogTest, "[stress] rank {} close_done close_s={:.3f}", my_rank, close_s);
    RecordProperty("close_s", std::to_string(close_s));
    mesh.reset();
    SetFabricConfig(FabricConfig::DISABLED);
}

}  // namespace tt::tt_fabric::fabric_router_tests
