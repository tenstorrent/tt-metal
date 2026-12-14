// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// EXPERIMENTAL: the recording half of cmd_list_runtime_args_standalone. Builds a command list for a kernel that writes
// its common runtime argument "value" to the L1 address in its runtime argument "address", exposes both arguments as
// command-list parameters, and writes the command list, its command buffer and the kernel binary to the JSON file
// named by TT_METAL_CMD_LIST_JSON (default cmd_list.json in the root directory). It does not run anything.
// cmd_list_runtime_args_replay loads the file in a separate process and runs it. This only works for this kernel and
// these parameters.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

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
constexpr uint32_t kValueA = 0xCAFE0001;
constexpr char kKernelName[] = "writer";

}  // namespace

int main() {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        std::fprintf(stderr, "ERROR: TT_METAL_SLOW_DISPATCH_MODE is set; this test needs Fast Dispatch Mode.\n");
        return EXIT_FAILURE;
    }

    // Must match cmd_list_runtime_args_replay, so the replay's buffers land at the same addresses.
    const std::shared_ptr<MeshDevice> mesh_device =
        MeshDevice::create(MeshDeviceConfig(MeshShape{1, 1}), DEFAULT_L1_SMALL_SIZE, /*trace_region_size=*/64 << 20);

    const KernelSpec kernel{
        .unique_id = KernelSpecName{kKernelName},
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/command_list_l1_write.cpp",
        .runtime_arg_schema = {.runtime_arg_names = {"address"}, .common_runtime_arg_names = {"value"}},
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}}};

    // Must match the names cmd_list_runtime_args_replay patches.
    const CmdListRuntimeArgName address_param{"destination"};
    const CmdListCommonRuntimeArgName value_param{"payload"};

    auto& cq = mesh_device->mesh_command_queue(0);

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
    // EXPERIMENTAL: the kernel binary and the command buffer were written to the JSON file during add() and build().
    // This adds the rest of the command list's state.
    built.dump_json();

    std::printf("WROTE\n");
    return EXIT_SUCCESS;
}
