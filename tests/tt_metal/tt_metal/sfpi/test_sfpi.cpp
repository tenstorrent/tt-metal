// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Driver to execute sfpi execution tests.

#include "command_queue_fixture.hpp"

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <gtest/gtest.h>
#include <tt-metalium/execution/distributed.hpp>
#include "impl/context/metal_context.hpp"

namespace {

// We recursively scan this directory for kernels named '*.cpp'.
constexpr auto KernelDir = "tests/tt_metal/tt_metal/test_kernels/sfpi";

using namespace tt::tt_metal;

bool runTest(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const CoreCoord& coord,
    const std::string& path,
    unsigned baseLen) {
    const auto device_id = mesh_device->get_device_ids()[0];
    uint32_t args_addr = mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);

    std::vector<uint32_t> compile_args{args_addr};

    auto program(tt::tt_metal::CreateProgram(*mesh_device));
    distributed::MeshWorkload workload;
    CreateKernel(
        program,
        path,
        coord,
        tt::tt_metal::ComputeConfig{
            .compile_args = compile_args,
        });
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, false);

    distributed::Finish(mesh_device->mesh_command_queue(0));

    tt::tt_metal::MetalContext::instance().get_cluster().l1_barrier(device_id);
    auto noc_xy = mesh_device->worker_core_from_logical_core(coord);
    unsigned expected = 0;
    // If path ends in -[digits], extract the expected value
    // If we need more sofphisticate tuning, we should add tags to the
    // body of the file itself.
    auto pos = path.find_last_of('.');
    // NOLINTNEXTLINE(bugprone-inc-dec-in-conditions)
    while (--pos && path[pos] >= '0' && path[pos] <= '9') {
        continue;  // NOLINT(readability-redundant-control-flow)
    }
    if (path[pos] == '-') {
        while (path[++pos] != '.') {
            expected = expected * 10 + (path[pos] - '0');
        }
        expected |= 0x4000;
    }
    std::vector<uint32_t> args =
        tt::tt_metal::MetalContext::instance().get_cluster().read_core(device_id, noc_xy, args_addr, sizeof(uint32_t));
    unsigned result = args[0];
    bool pass = result == expected;
    if (pass) {
        std::printf("%s: PASSED\n", path.c_str() + baseLen);
    } else if (expected || (result & 0xc000) != 0x4000) {
        std::printf("%s: FAILED result %#x expected %#x\n", path.c_str() + baseLen, result, expected);
    } else {
        unsigned line = result & 0x3fff;
        std::printf("%s: FAILED line %u (expected %#x)\n", path.c_str() + baseLen, line, expected);
    }
    return pass;
}

bool runTests(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const tt::tt_metal::CoreCoord coord,
    std::string& path,
    unsigned baseLen) {
    bool pass = true;
    std::vector<std::string> files;
    std::vector<std::string> dirs;

    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        if (entry.is_directory()) {
            dirs.push_back(entry.path().filename());
        } else if (entry.path().filename().extension() == ".cpp") {
            files.push_back(entry.path().filename());
        }
    }
    std::sort(files.begin(), files.end());
    std::sort(dirs.begin(), dirs.end());

    path.push_back('/');
    for (const auto& file : files) {
        path.append(file);
        pass &= runTest(mesh_device, coord, path, baseLen);
        path.erase(path.size() - file.size());
    }

    for (const auto& dir : dirs) {
        path.append(dir);
        pass &= runTests(mesh_device, coord, path, baseLen);
        path.erase(path.size() - dir.size());
    }
    path.pop_back();

    return pass;
}

bool runTestsuite(const std::shared_ptr<distributed::MeshDevice>& mesh_device, const tt::tt_metal::CoreCoord coord) {
    std::string path = tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir();
    path += KernelDir;
    return runTests(mesh_device, coord, path, path.find_last_of('/') + 1);
}

TEST_F(UnitMeshCQFixture, TensixSFPI) {
    // Disabled on Blackhole: non-deterministic failure in sfpi/01-int-representation.cpp line 16.
    // TODO: re-enable once root cause is identified. Tracked in #39902.
    if (this->arch_ == tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Skipped on Blackhole pending fix for non-deterministic SFPI failure (#39902)";
    }
    // Disabled on Wormhole: 00-self-16.cpp FAIL_IF self-test returns 0 instead of 0x4010.
    // TODO: re-enable once root cause of FAIL_IF reporting failure on WH is identified.
    if (this->arch_ == tt::ARCH::WORMHOLE_B0) {
        GTEST_SKIP() << "Skipped on Wormhole pending fix for FAIL_IF self-test failure in 00-self-16.cpp";
    }
    CoreCoord core{0, 0};
    for (const auto& mesh_device : devices_) {
        EXPECT_TRUE(runTestsuite(mesh_device, core));
    }
}
}
