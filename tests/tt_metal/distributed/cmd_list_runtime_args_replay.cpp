// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// EXPERIMENTAL: record/replay replayer
// Based on distributed_unit_tests --gtest_filter=CommandListTest.UpdatesRuntimeAndCommonRuntimeArgumentsTransactionally

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/experimental/command_list.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

namespace {

using namespace tt::tt_metal;
using namespace tt::tt_metal::distributed;
using namespace tt::tt_metal::experimental;

constexpr CoreCoord kNode{0, 0};

// These values match what the JSON was created with. We need to know what they are so that we can check that the kernel
// executed correctly.
constexpr uint32_t kAddressA = 100 * 1024;
constexpr uint32_t kValueA = 0xCAFE0001;

// These are new values that will be patched in.
constexpr uint32_t kAddressB = kAddressA + 64;
constexpr uint32_t kValueB = 0xCAFE0002;

// Some checkers that Claude derived from gtest.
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

    // Create a mesh device in the same way as in the writer.
    const std::shared_ptr<MeshDevice> mesh_device =
        MeshDevice::create(MeshDeviceConfig(MeshShape{1, 1}), DEFAULT_L1_SMALL_SIZE, /*trace_region_size=*/64 << 20);
    IDevice* const device = mesh_device->get_devices().at(0);

    // The names of the parameters that will be patched.
    const CmdListRuntimeArgName address_param{"destination"};
    const CmdListCommonRuntimeArgName value_param{"payload"};

    auto& cq = mesh_device->mesh_command_queue(0);

    // Create a command list using a hacked constructor. The constructor also reads cmd_list.json and populates the
    // command list's state.
    CommandList command_list(*mesh_device);
    // This de-serializes the command list's internal command buffer state and also writes the recorded command buffer
    // to the device.
    command_list.set_command_buffer();
    // This de-serializes the host-side kernel binary buffer and copies kernel binaries to the device.
    command_list.set_retained_binary_buffers();

    // First, check that the kernel can be executed correctly with the arguments that were recorded into the command
    // list.
    write_l1(device, kAddressA, 0);
    write_l1(device, kAddressB, 0);
    EnqueueCommandList(cq, command_list, /*blocking=*/true);
    expect_eq(read_l1(device, kAddressA), kValueA, "first replay writes kValueA to kAddressA");
    expect_eq(read_l1(device, kAddressB), 0u, "first replay leaves kAddressB untouched");

    // Patch the recorded arguments.
    CmdListArgPatch arg_patch{
        .runtime_args = {{address_param, kAddressB}}, .common_runtime_args = {{value_param, kValueB}}};

    command_list.update_args(arg_patch);

    // Second, check that the kernel executes correctly with the updated arguments.
    write_l1(device, kAddressA, 0);
    write_l1(device, kAddressB, 0);
    EnqueueCommandList(cq, command_list, /*blocking=*/true);
    expect_eq(read_l1(device, kAddressA), 0u, "patched replay leaves kAddressA untouched");
    expect_eq(read_l1(device, kAddressB), kValueB, "patched replay writes kValueB to kAddressB");

    std::printf("%s\n", g_failures == 0 ? "PASSED" : "FAILED");
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
