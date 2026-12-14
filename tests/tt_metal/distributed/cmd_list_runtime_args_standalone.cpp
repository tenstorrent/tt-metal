// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Records a kernel that writes its common runtime argument "value" to the L1 address in its runtime argument "address",
// exposes both arguments as command-list parameters, and checks that update_args retargets the replay. Exits non-zero
// if a check fails.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/experimental/command_list.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/data_movement_hardware_config.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

namespace {

using namespace tt::tt_metal;
using namespace tt::tt_metal::distributed;
using namespace tt::tt_metal::experimental;

constexpr NodeCoord kNode{0, 0};
constexpr uint32_t kAddressA = 100 * 1024;
constexpr uint32_t kAddressB = kAddressA + 64;
constexpr uint32_t kValueA = 0xCAFE0001;
constexpr uint32_t kValueB = 0xCAFE0002;
constexpr char kKernelName[] = "writer";

int g_failures = 0;

void expect_eq(uint32_t actual, uint32_t expected, const char* what) {
    if (actual == expected) {
        std::printf("PASS: %s\n", what);
        return;
    }
    ++g_failures;
    std::printf("FAIL: %s: actual 0x%08x, expected 0x%08x\n", what, actual, expected);
}

void write_l1(IDevice* device, uint32_t address, uint32_t value) {
    std::vector<uint32_t> data{value};
    tt::tt_metal::detail::WriteToDeviceL1(device, kNode, address, data);
}

uint32_t read_l1(IDevice* device, uint32_t address) {
    std::vector<uint32_t> result;
    tt::tt_metal::detail::ReadFromDeviceL1(device, kNode, address, sizeof(uint32_t), result);
    if (result.size() != 1) {
        ++g_failures;
        std::printf("FAIL: read of 0x%x returned %zu words, expected 1\n", address, result.size());
    }
    return result.at(0);
}

}  // namespace

int main() {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        std::fprintf(stderr, "ERROR: TT_METAL_SLOW_DISPATCH_MODE is set; this test needs Fast Dispatch Mode.\n");
        return EXIT_FAILURE;
    }

    const std::shared_ptr<MeshDevice> mesh_device =
        MeshDevice::create(MeshDeviceConfig(MeshShape{1, 1}), DEFAULT_L1_SMALL_SIZE, /*trace_region_size=*/64 << 20);
    IDevice* const device = mesh_device->get_devices().at(0);

    const KernelSpec kernel{
        .unique_id = KernelSpecName{kKernelName},
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/command_list_l1_write.cpp",
        .runtime_arg_schema = {.runtime_arg_names = {"address"}, .common_runtime_arg_names = {"value"}},
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}}};

    const CmdListRuntimeArgName address_param{"destination"};
    const CmdListCommonRuntimeArgName value_param{"payload"};

    auto& cq = mesh_device->mesh_command_queue(0);

    [&]() {
        MeshWorkload workload(
            *mesh_device,
            ProgramSpec{
                .name = "patch_scalars",
                .kernels = {kernel},
                .work_units = {WorkUnitSpec{
                    .name = "main", .kernels = {KernelSpecName{kKernelName}}, .target_nodes = kNode}},
            });
        auto& program = workload.get_programs().begin()->second;

        ProgramRunArgs args;
        args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
            .kernel = KernelSpecName{kKernelName},
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(kNode, {{"address", kAddressA}}),
            .common_runtime_arg_values = {{"value", kValueA}},
        }};
        program.set_program_run_args(args);

        const std::vector<CmdListRuntimeArgInfo> address_args{
            {.program = std::cref(program),
             .kernel_name = KernelSpecName{kKernelName},
             .arg_name = "address",
             .nodes = {kNode}}};

        const std::vector<CmdListCommonRuntimeArgInfo> value_args{
            {.program = std::cref(program), .kernel_name = KernelSpecName{kKernelName}, .arg_name = "value"}};

        CommandListBuilder builder(*mesh_device);
        builder.add(
            cq,
            workload,
            CmdListParameters{
                .runtime_parameters = {{address_param, address_args}},
                .common_runtime_parameters = {{value_param, value_args}},
            });
        auto built = builder.build(cq);
        // EXPERIMENTAL: written for the CommandList(MeshDevice&) constructor below, which loads it.
        built.dump_json();
    }();

    // EXPERIMENTAL: the built command list, its command buffer and the workload's kernel-binary buffer went out of
    // scope at the end of the lambda. Recreate them all from the JSON file.
    CommandList command_list(*mesh_device);
    command_list.set_command_buffer();
    command_list.set_retained_binary_buffers();

    write_l1(device, kAddressA, 0);
    write_l1(device, kAddressB, 0);
    EnqueueCommandList(cq, command_list, /*blocking=*/true);
    expect_eq(read_l1(device, kAddressA), kValueA, "first replay writes kValueA to kAddressA");
    expect_eq(read_l1(device, kAddressB), 0u, "first replay leaves kAddressB untouched");

    CmdListArgPatch arg_patch{
        .runtime_args = {{address_param, kAddressB}}, .common_runtime_args = {{value_param, kValueB}}};

    command_list.update_args(arg_patch);

    write_l1(device, kAddressA, 0);
    write_l1(device, kAddressB, 0);
    EnqueueCommandList(cq, command_list, /*blocking=*/true);
    expect_eq(read_l1(device, kAddressA), 0u, "patched replay leaves kAddressA untouched");
    expect_eq(read_l1(device, kAddressB), kValueB, "patched replay writes kValueB to kAddressB");

    std::printf("%s\n", g_failures == 0 ? "PASSED" : "FAILED");
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
