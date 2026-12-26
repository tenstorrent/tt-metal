// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <capnp/rpc-twoparty.h>
#include <capnp/serialize.h>
#include <gtest/gtest.h>
#include <kj/async-io.h>
#include <kj/std/iostream.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/inspector.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/debug/inspector/rpc_server_controller.hpp"
#include "impl/program/program_impl.hpp"

namespace tt::tt_metal {
namespace {

int find_free_port() {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) {
        return 0;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = 0;
    socklen_t len = sizeof(addr);
    int port = 0;
    if (bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0 &&
        getsockname(sock, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
        port = ntohs(addr.sin_port);
    }
    close(sock);
    return port;
}

// Sets environment variables for the object's lifetime. Each MetalEnv reads them when it is constructed.
class ScopedEnvVars {
public:
    explicit ScopedEnvVars(std::vector<std::pair<std::string, std::string>> vars) {
        for (auto& [name, value] : vars) {
            const char* previous = getenv(name.c_str());
            saved_.emplace_back(name, previous ? std::optional<std::string>(previous) : std::nullopt);
            setenv(name.c_str(), value.c_str(), /*overwrite=*/1);
        }
    }
    ~ScopedEnvVars() {
        for (const auto& [name, previous] : saved_) {
            if (previous.has_value()) {
                setenv(name.c_str(), previous->c_str(), /*overwrite=*/1);
            } else {
                unsetenv(name.c_str());
            }
        }
    }
    ScopedEnvVars(const ScopedEnvVars&) = delete;
    ScopedEnvVars& operator=(const ScopedEnvVars&) = delete;

private:
    std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};

// What an inspector session reports over RPC.
struct SessionContents {
    std::unordered_set<int64_t> mesh_ids;
    std::unordered_set<uint64_t> program_ids;
};

// Calls `visit_program` for every program that the session reports.
SessionContents query_session(
    const std::string& address,
    const std::function<void(const inspector::rpc::ProgramData::Reader&)>& visit_program = [](const auto&) {}) {
    auto io = kj::setupAsyncIo();
    auto& wait_scope = io.waitScope;
    auto conn = io.provider->getNetwork().parseAddress(address).wait(wait_scope)->connect().wait(wait_scope);
    capnp::TwoPartyClient client(*conn);
    auto inspector = client.bootstrap().castAs<inspector::rpc::Inspector>();

    SessionContents contents;
    auto mesh_devices = inspector.getMeshDevicesRequest().send().wait(wait_scope);
    for (auto mesh_device : mesh_devices.getMeshDevices()) {
        contents.mesh_ids.insert(mesh_device.getMeshId());
    }
    uint64_t first_program_id = 0;
    do {
        auto request = inspector.getProgramsRequest();
        request.setFirstProgramId(first_program_id);
        auto page = request.send().wait(wait_scope);
        for (auto program : page.getPrograms()) {
            contents.program_ids.insert(program.getProgramId());
            visit_program(program);
        }
        first_program_id = page.getNextProgramId();
    } while (first_program_id != 0);
    return contents;
}

ProgramSpec make_no_op_program_spec() {
    const KernelSpecName kernel_id{"dm_kernel"};
    KernelSpec dm_kernel{
        .unique_id = kernel_id,
        .source = KernelSpec::SourceCode{"void kernel_main() {}"},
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
    return ProgramSpec{
        .name = "inspector_session_noop",
        .kernels = {std::move(dm_kernel)},
        .work_units = {WorkUnitSpec{
            .name = "work_unit_0",
            .kernels = {kernel_id},
            .target_nodes = NodeCoord{0, 0},
        }},
    };
}

// Builds a no-op workload bound to `mesh_device`'s context and runs it.
distributed::MeshWorkload run_no_op_workload(distributed::MeshDevice& mesh_device) {
    distributed::MeshWorkload workload(mesh_device, make_no_op_program_spec());
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/true);
    return workload;
}

std::vector<uint64_t> program_ids_of(distributed::MeshWorkload& workload) {
    std::vector<uint64_t> ids;
    for (auto& [_, program] : workload.get_programs()) {
        ids.push_back(program.impl().get_id());
    }
    return ids;
}

}  // namespace

// A mock context has no inspector session, and objects it creates must not show up in the hardware session.
TEST(InspectorSessionTest, HardwareSessionDoesNotRecordMockObjects) {
    const int port = find_free_port();
    ASSERT_NE(port, 0);
    const std::string address = "localhost:" + std::to_string(port);
    ScopedEnvVars env_vars({
        {"TT_METAL_INSPECTOR", "1"},
        {"TT_METAL_INSPECTOR_RPC", "1"},
        {"TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS", address},
        {"TT_METAL_INSPECTOR_INITIALIZATION_IS_IMPORTANT", "1"},
    });

    MetalEnv silicon_env;
    auto silicon = distributed::MeshDevice::open_mesh_device(
        silicon_env, distributed::MeshDeviceConfig(silicon_env.get_system_mesh().shape()));
    ASSERT_TRUE(experimental::inspector::IsEnabled(*silicon));

    // Same arch as the silicon: the process-wide build env tables are sized by the first context's HAL.
    MetalEnv mock_env(
        {.mock_cluster_desc_path =
             experimental::get_mock_cluster_desc_name(silicon_env.get_device_properties().arch(), /*num_chips=*/1)});
    auto mock = distributed::MeshDevice::open_mesh_device(
        mock_env, distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
    EXPECT_FALSE(experimental::inspector::IsEnabled(*mock));

    // Programs are dropped from the session when destroyed, so keep the workloads alive until the query.
    auto silicon_workload = run_no_op_workload(*silicon);
    auto mock_workload = run_no_op_workload(*mock);

    const SessionContents contents = query_session(address);

    EXPECT_TRUE(contents.mesh_ids.contains(silicon->id()));
    EXPECT_FALSE(contents.mesh_ids.contains(mock->id()));
    for (uint64_t program_id : program_ids_of(silicon_workload)) {
        EXPECT_TRUE(contents.program_ids.contains(program_id)) << "silicon program " << program_id;
    }
    for (uint64_t program_id : program_ids_of(mock_workload)) {
        EXPECT_FALSE(contents.program_ids.contains(program_id)) << "mock program " << program_id;
    }
}

// Kernels can have thousands of args, so RPC only says how many runtime args there are on which cores. The compile-time
// args are in a file in the kernel's directory.
TEST(InspectorSessionTest, ReportsKernelArgs) {
    const int port = find_free_port();
    ASSERT_NE(port, 0);
    const std::string address = "localhost:" + std::to_string(port);
    ScopedEnvVars env_vars({
        {"TT_METAL_INSPECTOR", "1"},
        {"TT_METAL_INSPECTOR_RPC", "1"},
        {"TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS", address},
        {"TT_METAL_INSPECTOR_INITIALIZATION_IS_IMPORTANT", "1"},
    });
    MetalEnv env;
    auto mesh = distributed::MeshDevice::open_unit_mesh(env, /*device_id=*/0);

    std::unordered_map<std::string, uint32_t> compile_time_args;
    size_t name_bytes = 0;
    // New values make a new kernel, whose file no earlier or parallel run has written.
    const uint32_t first_value = std::random_device{}();
    for (uint32_t i = 0; i < 1000; ++i) {
        const auto [arg, _] = compile_time_args.emplace("some_compile_time_arg_" + std::to_string(i), first_value + i);
        name_bytes += arg->first.size();
    }
    Program program = CreateProgram(*mesh);
    const KernelHandle kernel = CreateKernelFromString(
        program,
        "void kernel_main() {}",
        CoreRange({0, 0}, {4, 3}),
        DataMovementConfig{.named_compile_args = compile_time_args});
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> runtime_arg_counts;
    for (uint32_t x = 0; x < 4; ++x) {  // the kernel has no args in column 4
        for (uint32_t y = 0; y < 4; ++y) {
            runtime_arg_counts[{x, y}] = x == 0 ? 1 : 3;
        }
    }
    runtime_arg_counts[{2, 1}] = 5;  // so that the cores with 3 don't form a rectangle
    for (const auto& [core, count] : runtime_arg_counts) {
        SetRuntimeArgs(program, kernel, CoreCoord(core.first, core.second), std::vector<uint32_t>(count));
    }
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh->mesh_command_queue(0), workload, /*blocking=*/true);

    const uint64_t program_id = program_ids_of(workload).at(0);
    std::filesystem::path args_path;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> reported_counts;
    query_session(address, [&](const inspector::rpc::ProgramData::Reader& reported) {
        if (reported.getProgramId() != program_id) {
            return;
        }
        EXPECT_LT(reported.totalSize().wordCount * sizeof(capnp::word), name_bytes) << "RPC sends the args";
        ASSERT_EQ(reported.getKernels().size(), 1);
        const auto reported_kernel = reported.getKernels()[0];
        args_path =
            std::filesystem::path(reported_kernel.getPath().cStr()) / inspector::rpc::KERNEL_ARGS_FILE_NAME->cStr();
        for (auto group : reported_kernel.getRuntimeArgCounts()) {
            for (auto range : group.getCoreRanges()) {
                for (uint32_t x = range.getStart().getX(); x <= range.getEnd().getX(); ++x) {
                    for (uint32_t y = range.getStart().getY(); y <= range.getEnd().getY(); ++y) {
                        reported_counts[{x, y}] += group.getCount();
                    }
                }
            }
        }
    });
    EXPECT_EQ(reported_counts, runtime_arg_counts);

    std::unordered_map<std::string, uint32_t> args_in_file;
    {
        std::ifstream file(args_path, std::ios::binary);
        ASSERT_TRUE(file) << args_path;
        kj::std::StdInputStream stream(file);
        capnp::InputStreamMessageReader message(stream);
        for (auto arg : message.getRoot<inspector::rpc::KernelArgs>().getCompileTimeArgs()) {
            args_in_file.emplace(arg.getName().cStr(), arg.getValue());
        }
    }
    EXPECT_EQ(args_in_file, compile_time_args);
    // No other run uses this kernel, so don't leave it in the cache.
    std::filesystem::remove_all(args_path.parent_path());
}

// Closing a MeshDevice that owns its MetalContext destroys the context while the MeshDevice object remains alive;
// IsEnabled() must not dereference the expired context.
TEST(InspectorSessionTest, IsEnabledReturnsFalseAfterOwnedContextClosed) {
    const int port = find_free_port();
    ASSERT_NE(port, 0);
    ScopedEnvVars env_vars({
        {"TT_METAL_INSPECTOR", "1"},
        {"TT_METAL_INSPECTOR_RPC", "1"},
        {"TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS", "localhost:" + std::to_string(port)},
        {"TT_METAL_INSPECTOR_INITIALIZATION_IS_IMPORTANT", "1"},
    });

    MetalEnv env;
    auto mesh = distributed::MeshDevice::open_unit_mesh(env, /*device_id=*/0);
    EXPECT_TRUE(experimental::inspector::IsEnabled(*mesh));

    mesh->close();
    EXPECT_FALSE(experimental::inspector::IsEnabled(*mesh));
}

}  // namespace tt::tt_metal
