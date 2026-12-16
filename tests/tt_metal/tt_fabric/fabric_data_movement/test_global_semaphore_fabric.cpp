// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// GlobalSemaphore up() and write_and_up() over fabric between two neighbouring chips, on a 1D and a 2D fabric.
// The receiver's kernel down()s the total that the sender's kernel sends. Both are Metal 2.0 kernels: the receiver
// binds the semaphore, and the sender builds its fabric connection from a FabricConnectionsSpec binding.

#include <gtest/gtest.h>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/fabric.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include "tt_metal/impl/device/mock_device.hpp"
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "fabric_fixture.hpp"
#include "utils.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/program/program_impl.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_fabric::fabric_router_tests {
namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;

// up()s the GlobalSemaphore at sem_addr on core (dst_noc_x, dst_noc_y) of the neighbouring chip `increments` times,
// over the fabric connection bound as fabric::to_receiver. With GLOBAL_SEM_WRITE_AND_UP, each increment is a
// write_and_up() that first copies payload_bytes from src_addr here to dst_addr on the target core.
constexpr const char* kSenderKernelSource = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    const uint32_t dst_noc_x = get_arg(args::dst_noc_x);
    const uint32_t dst_noc_y = get_arg(args::dst_noc_y);
    const uint32_t increments = get_arg(args::increments);
#if defined(FABRIC_2D)
    const GlobalSemaphore::ToChip chip{
        .dst_dev_id = static_cast<uint8_t>(get_arg(args::dst_dev_id)),
        .dst_mesh_id = static_cast<uint16_t>(get_arg(args::dst_mesh_id))};
#else
    const GlobalSemaphore::ToChip chip{.num_hops = 1};
#endif

    auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::to_receiver);
    sender.open();
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(PacketHeaderPool::allocate_header());

    GlobalSemaphore sem(get_arg(args::sem_addr));
    Noc noc;
#if defined(GLOBAL_SEM_WRITE_AND_UP)
    const uint32_t src_addr = get_arg(args::src_addr);
    const uint32_t dst_addr = get_arg(args::dst_addr);
    const uint32_t payload_bytes = get_arg(args::payload_bytes);
    volatile tt_l1_ptr uint32_t* payload = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_addr);
    for (uint32_t i = 0; i < payload_bytes / sizeof(uint32_t); i++) {
        payload[i] = 0xA5000000u + i;
    }
    UnicastEndpoint ep;
    for (uint32_t i = 0; i < increments; i++) {
        sem.write_and_up(
            sender,
            hdr,
            chip,
            noc,
            ep,
            {.addr = src_addr},
            ep,
            {.noc_x = dst_noc_x, .noc_y = dst_noc_y, .addr = dst_addr},
            payload_bytes,
            dst_noc_x,
            dst_noc_y,
            1);
    }
#else
    for (uint32_t i = 0; i < increments; i++) {
        sem.up(sender, hdr, chip, noc, dst_noc_x, dst_noc_y, 1);
    }
#endif

    sender.close();
}
)";
// down()s `expected` increments from the semaphore bound as global_sem::remote, then writes {expected, remaining
// value} to report_addr.
constexpr const char* kMetal2ReceiverKernelSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t report_addr = get_arg(args::report_addr);
    const uint32_t expected = get_arg(args::expected);
    GlobalSemaphore sem(global_sem::remote);
    sem.down(expected);
    volatile tt_l1_ptr uint32_t* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(report_addr);
    report[0] = expected;
    report[1] = sem.value();
}
)";
constexpr uint32_t kIncrements = 32;
constexpr uint32_t kPayloadBytes = 256;

enum class SendOp { UP, WRITE_AND_UP };

uint32_t ReadWord(tt::tt_metal::distributed::MeshDevice& mesh_device, const CoreCoord& core, uint32_t address) {
    tt::tt_metal::Device* device = mesh_device.impl().get_devices().at(0);
    const auto words = tt::tt_metal::MetalContext::instance().get_cluster().read_core(
        device->id(), device->worker_core_from_logical_core(core), address, sizeof(uint32_t));
    return words.at(0);
}

// A RISCV_0 data-movement kernel.
tt::tt_metal::KernelSpec MakeDataMovementKernel(const std::string& name, const char* source) {
    using namespace tt::tt_metal;
    return KernelSpec{
        .unique_id = KernelSpecName{name},
        .source = KernelSpec::SourceCode{source},
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::NOC_0,
                    },
            },
    };
}

// A RISCV_0 data-movement kernel with the semaphore bound as global_sem::remote.
tt::tt_metal::KernelSpec MakeMetal2Kernel(const std::string& name, const char* source) {
    using namespace tt::tt_metal;
    KernelSpec kernel = MakeDataMovementKernel(name, source);
    kernel.global_semaphore_bindings.push_back(GlobalSemaphoreBinding{
        .global_semaphore_parameter_name = GlobalSemaphoreParamName{"remote"}, .accessor_name = "remote"});
    return kernel;
}

tt::tt_metal::ProgramSpec MakeMetal2Spec(
    const std::string& name, tt::tt_metal::KernelSpec kernel, const CoreCoord& core) {
    using namespace tt::tt_metal;
    ProgramSpec spec;
    spec.name = name;
    spec.global_semaphore_parameters = {GlobalSemaphoreParameter{.unique_id = GlobalSemaphoreParamName{"remote"}}};
    spec.work_units.push_back(WorkUnitSpec{.name = "work_unit", .kernels = {kernel.unique_id}, .target_nodes = core});
    spec.kernels.push_back(std::move(kernel));
    return spec;
}

tt::tt_metal::Program MakeMetal2Receiver(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const CoreCoord& core,
    const tt::tt_metal::GlobalSemaphore& sem,
    uint32_t report_addr,
    uint32_t expected) {
    using namespace tt::tt_metal;
    KernelSpec receiver = MakeMetal2Kernel("receiver", kMetal2ReceiverKernelSource);
    receiver.runtime_arg_schema.runtime_arg_names = {"report_addr", "expected"};
    ProgramSpec spec = MakeMetal2Spec("global_semaphore_fabric_receiver", std::move(receiver), core);

    ProgramRunArgs args;
    args.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
        .kernel = KernelSpecName{"receiver"},
        .runtime_arg_values =
            MakeRuntimeArgsForSingleNode(core, {{"report_addr", report_addr}, {"expected", expected}}),
    });
    args.global_semaphore_args = {{GlobalSemaphoreParamName{"remote"}, std::cref(sem)}};

    Program program(mesh_device, spec);
    program.set_program_run_args(args);
    return program;
}

// The sender: a Metal 2.0 kernel on `core` that up()s (or write_and_up()s) the semaphore at `sem_address` on `core` of
// the chip `dst_node`, the neighbour of the sender's chip in `direction`.
tt::tt_metal::Program MakeMetal2Sender(
    tt::tt_metal::distributed::MeshDevice& src_device,
    tt::tt_metal::distributed::MeshDevice& dst_device,
    const CoreCoord& core,
    bool is_2d,
    RoutingDirection direction,
    const FabricNodeId& dst_node,
    uint32_t sem_address,
    SendOp op,
    uint32_t payload_addr) {
    using namespace tt::tt_metal;
    using tt::tt_metal::experimental::Fabric1DTargets;
    using tt::tt_metal::experimental::Fabric2DTargets;
    using tt::tt_metal::experimental::FabricConnectionBinding;
    using tt::tt_metal::experimental::FabricConnectionsSpec;
    using tt::tt_metal::experimental::FabricConnectionsSpecName;

    KernelSpec sender = MakeDataMovementKernel("sender", kSenderKernelSource);
    if (op == SendOp::WRITE_AND_UP) {
        sender.compiler_options.defines.insert({"GLOBAL_SEM_WRITE_AND_UP", "1"});
    }
    sender.advanced_options.fabric_connection_bindings = {FabricConnectionBinding{
        .fabric_connections_spec_name = FabricConnectionsSpecName{"to_receiver"}, .accessor_name = "to_receiver"}};
    sender.runtime_arg_schema.common_runtime_arg_names = {
        "sem_addr",
        "dst_noc_x",
        "dst_noc_y",
        "increments",
        "src_addr",
        "dst_addr",
        "payload_bytes",
        "dst_dev_id",
        "dst_mesh_id"};

    ProgramSpec spec;
    spec.name = "global_semaphore_fabric_sender";
    spec.work_units.push_back(WorkUnitSpec{.name = "work_unit", .kernels = {sender.unique_id}, .target_nodes = core});
    spec.kernels.push_back(std::move(sender));
    FabricConnectionsSpec connection{
        .unique_id = FabricConnectionsSpecName{"to_receiver"},
        .targets = is_2d ? FabricConnectionsSpec::FabricTargets{Fabric2DTargets{dst_node}}
                         : FabricConnectionsSpec::FabricTargets{Fabric1DTargets{direction}},
        .links = {{core, 0}}};
    spec.advanced_options.fabric_connections = {std::move(connection)};

    const CoreCoord dst_virtual = dst_device.worker_core_from_logical_core(core);
    ProgramRunArgs args;
    args.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
        .kernel = KernelSpecName{"sender"},
        .common_runtime_arg_values =
            {{"sem_addr", sem_address},
             {"dst_noc_x", static_cast<uint32_t>(dst_virtual.x)},
             {"dst_noc_y", static_cast<uint32_t>(dst_virtual.y)},
             {"increments", kIncrements},
             {"src_addr", payload_addr},
             {"dst_addr", payload_addr},
             {"payload_bytes", kPayloadBytes},
             {"dst_dev_id", dst_node.chip_id},
             {"dst_mesh_id", *dst_node.mesh_id}},
    });

    Program program(src_device, spec);
    program.set_program_run_args(args);
    return program;
}

void RunGlobalSemaphoreOverFabric(BaseFabricFixture* fixture, bool is_2d, SendOp op) {
    FabricNodeId src_node(MeshId{0}, 0);
    FabricNodeId dst_node(MeshId{0}, 0);
    ChipId src_chip = 0;
    ChipId dst_chip = 0;
    RoutingDirection found_direction = RoutingDirection::E;
    bool found = false;
    for (const auto direction : {RoutingDirection::E, RoutingDirection::W, RoutingDirection::N, RoutingDirection::S}) {
        if (find_device_with_neighbor_in_direction(fixture, src_node, dst_node, src_chip, dst_chip, direction)) {
            found_direction = direction;
            found = true;
            break;
        }
    }
    if (!found) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }

    const auto& src_device = fixture->get_device(src_chip);
    const auto& dst_device = fixture->get_device(dst_chip);

    const CoreCoord core{0, 0};
    tt::tt_metal::GlobalSemaphore sem(*dst_device, CoreRangeSet(CoreRange(core, core)), 0);
    const uint32_t sem_address = static_cast<uint32_t>(sem.address());
    const uint32_t report_addr =
        dst_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1) + 32 * 1024;
    const uint32_t payload_addr = report_addr + 1024;

    if (op == SendOp::WRITE_AND_UP) {
        tt::tt_metal::Device* dst = dst_device->impl().get_devices().at(0);
        tt::tt_metal::MetalContext::instance().get_cluster().write_core(
            dst->id(),
            dst->worker_core_from_logical_core(core),
            std::vector<uint32_t>(kPayloadBytes / sizeof(uint32_t), 0),
            payload_addr);
    }

    auto receiver_program = MakeMetal2Receiver(*dst_device, core, sem, report_addr, kIncrements);
    auto sender_program = MakeMetal2Sender(
        *src_device, *dst_device, core, is_2d, found_direction, dst_node, sem_address, op, payload_addr);

    fixture->RunProgramNonblocking(dst_device, std::move(receiver_program));
    fixture->RunProgramNonblocking(src_device, std::move(sender_program));
    fixture->WaitForSingleProgramDone(src_device);
    fixture->WaitForSingleProgramDone(dst_device);

    EXPECT_EQ(ReadWord(*dst_device, core, report_addr), kIncrements) << "receiver did not see every increment";
    EXPECT_EQ(ReadWord(*dst_device, core, report_addr + sizeof(uint32_t)), 0u) << "receiver did not drain it";
    EXPECT_EQ(ReadWord(*dst_device, core, sem_address), 0u);
    if (op == SendOp::WRITE_AND_UP) {
        for (uint32_t i = 0; i < kPayloadBytes / sizeof(uint32_t); i++) {
            EXPECT_EQ(ReadWord(*dst_device, core, payload_addr + (i * sizeof(uint32_t))), 0xA5000000u + i)
                << "payload word " << i;
        }
    }
}

TEST_F(Fabric1DFixture, GlobalSemaphoreUpOverFabric) {
    RunGlobalSemaphoreOverFabric(this, /*is_2d=*/false, SendOp::UP);
}

TEST_F(Fabric2DFixture, GlobalSemaphoreUpOverFabric) {
    RunGlobalSemaphoreOverFabric(this, /*is_2d=*/true, SendOp::UP);
}

TEST_F(Fabric1DFixture, GlobalSemaphoreWriteAndUpOverFabric) {
    RunGlobalSemaphoreOverFabric(this, /*is_2d=*/false, SendOp::WRITE_AND_UP);
}

TEST_F(Fabric2DFixture, GlobalSemaphoreWriteAndUpOverFabric) {
    RunGlobalSemaphoreOverFabric(this, /*is_2d=*/true, SendOp::WRITE_AND_UP);
}

// Compiles every fabric method, including the multicast and set-state ones that the tests above do not send.
constexpr const char* kFabricJITKernelSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/global_semaphore.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

#if !defined(GLOBAL_SEMAPHORE_FABRIC)
#error "GlobalSemaphore fabric calls are missing with fabric enabled"
#endif

void kernel_main() {
    size_t arg_idx = 0;
    auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(PacketHeaderPool::allocate_header());
    GlobalSemaphore sem(global_sem::remote);
    Noc noc;
#if defined(FABRIC_2D)
    const GlobalSemaphore::ToChip one{.dst_dev_id = 1, .dst_mesh_id = 0};
    const GlobalSemaphore::ToChips many{.dst_dev_id = 1, .dst_mesh_id = 0, .e = 1, .w = 0, .n = 0, .s = 0};
#else
    const GlobalSemaphore::ToChip one{.num_hops = 1};
    const GlobalSemaphore::ToChips many{.start_distance = 1, .range = 1};
#endif
    UnicastEndpoint ep;
    const noc_traits_t<UnicastEndpoint>::src_args_type src_args{.noc_x = 1, .noc_y = 1, .addr = 0x10000};
    const noc_traits_t<UnicastEndpoint>::dst_args_type dst_args{.noc_x = 1, .noc_y = 1, .addr = 0x20000};

    sem.up(sender, hdr, one, noc, 1, 1);
    sem.up(sender, hdr, many, noc, 1, 1, 2);
    sem.write_and_up(sender, hdr, one, noc, ep, src_args, ep, dst_args, 64, 1, 1);
    sem.write_and_up(sender, hdr, many, noc, ep, src_args, ep, dst_args, 64, 1, 1);
    sem.up_set_state(hdr, one, noc, 1, 1);
    sem.up_with_state(sender, hdr);
    sem.up_with_state(sender, hdr, noc, 2, 2);
    sem.up_set_state(hdr, many, noc, 1, 1);
    sem.up_with_state<GlobalSemaphore::ToChips>(sender, hdr);
    sem.up_with_state<GlobalSemaphore::ToChips>(sender, hdr, noc, 2, 2);
}
)";

// Fabric needs every chip open, so both mock chips are opened and the program is built on the first.
class GlobalSemaphoreFabricJITTest : public ::testing::TestWithParam<FabricConfig> {
protected:
    void SetUp() override {
        env_ = std::make_unique<tt::tt_metal::MetalEnv>(tt::tt_metal::MetalEnvDescriptor{
            .mock_cluster_desc_path =
                tt::tt_metal::experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 2)});
        env_->configure_fabric({.fabric_config = GetParam()});
        devices_ = tt::tt_metal::distributed::MeshDevice::open_unit_meshes(*env_, std::array{0, 1});
    }
    void TearDown() override {
        devices_.clear();
        env_.reset();
    }

    std::unique_ptr<tt::tt_metal::MetalEnv> env_;  // outlives the meshes
    std::map<ChipId, std::shared_ptr<tt::tt_metal::distributed::MeshDevice>> devices_;
};

TEST_P(GlobalSemaphoreFabricJITTest, CPU_GlobalSemaphoreFabricJITSmoke) {
    tt::tt_metal::KernelSpec kernel = MakeMetal2Kernel("dm_kernel", kFabricJITKernelSource);
    if (GetParam() == FabricConfig::FABRIC_2D) {
        kernel.compiler_options.defines.insert({"FABRIC_2D", "1"});
    }
    auto& mesh_device = devices_.at(0);
    tt::tt_metal::Program program(
        *mesh_device, MakeMetal2Spec("global_semaphore_fabric_smoke", std::move(kernel), CoreCoord{0, 0}));
    EXPECT_NO_THROW(program.impl().compile(&mesh_device->impl()));
}

INSTANTIATE_TEST_SUITE_P(
    MockWormhole,
    GlobalSemaphoreFabricJITTest,
    ::testing::Values(FabricConfig::FABRIC_1D, FabricConfig::FABRIC_2D),
    [](const ::testing::TestParamInfo<FabricConfig>& info) {
        return info.param == FabricConfig::FABRIC_1D ? std::string("Fabric1D") : std::string("Fabric2D");
    });

}  // namespace
}  // namespace tt::tt_fabric::fabric_router_tests
