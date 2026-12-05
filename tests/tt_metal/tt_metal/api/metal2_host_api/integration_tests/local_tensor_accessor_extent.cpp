// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LocalTensorAccessor extent getters on hardware: size_in_bytes() and num_pages() of the node-local region.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/allocator.hpp>

#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/program_spec_hw_fixture.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::BindTensorParameterToKernel;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalTensorParameter;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::MakeNdShardedTensorParameter;
using test_helpers::MakeShardedTensorParameter;
using test_helpers::ProgramSpecHWTest;

constexpr uint32_t kReportAddr = 100 * 1024;
constexpr uint32_t kBfloat16TileBytes = 32 * 32 * 2;
const NodeCoord kNode0{0, 0};
const NodeCoord kNode1{1, 0};
const std::vector<NodeCoord> kNodes{kNode0, kNode1};

// Writes LocalTensorAccessor::size_in_bytes() of binding "t" to the report address.
constexpr const char* kReportSizeInBytesSource = R"(
#include <cstdint>
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = LocalTensorAccessor<uint32_t>(tensor::t).size_in_bytes();
}
)";

// Writes LocalTensorAccessor::num_pages() of binding "t" to the report address.
constexpr const char* kReportNumPagesSource = R"(
#include <cstdint>
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = LocalTensorAccessor<uint32_t>(tensor::t).num_pages();
}
)";

// Test helper (not a public API): a Gen1 DM kernel that binds TensorParameter "t" as accessor "t", and takes
// the address it writes its report to as runtime arg "report_addr".
KernelSpec MakeReportingDMKernel(const char* source) {
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{source};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"report_addr"}};
    BindTensorParameterToKernel(kernel, "t", "t");
    return kernel;
}

// Test helper (not a public API): a ProgramSpec that runs `kernel` on kNode0 and kNode1, with TensorParameter `t`.
ProgramSpec MakeTwoNodeProgramSpec(const KernelSpec& kernel, const TensorParameter& t) {
    return ProgramSpec{
        .name = "lta_extent",
        .kernels = {kernel},
        .tensor_parameters = {t},
        .work_units = {MakeMinimalWorkUnit("work_unit", NodeRange{kNode0, kNode1}, {"dm"})},
    };
}

// Test helper (not a public API): a MeshWorkload that runs one Program built from `spec` on every device.
distributed::MeshWorkload MakeWorkloadOnAllDevices(distributed::MeshDevice& mesh_device, const ProgramSpec& spec) {
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device.shape()), Program(mesh_device, spec));
    return workload;
}

// Test helper (not a public API): the one Program of a workload from MakeWorkloadOnAllDevices.
Program& OnlyProgram(distributed::MeshWorkload& workload) { return workload.get_programs().begin()->second; }

// Test helper (not a public API): run args that give the "dm" kernel its report address on kNodes, and bind
// `tensor` to TensorParameter "t".
ProgramRunArgs MakeReportRunArgs(const MeshTensor& tensor) {
    ProgramRunArgs::KernelRunArgs::RuntimeArgValues runtime_arg_values;
    for (const NodeCoord& node : kNodes) {
        AddRuntimeArgsForNode(runtime_arg_values, node, {{"report_addr", kReportAddr}});
    }
    return ProgramRunArgs{
        .kernel_run_args = {{.kernel = KernelSpecName{"dm"}, .runtime_arg_values = std::move(runtime_arg_values)}},
        .tensor_args = {{TensorParamName{"t"}, TensorArgument{tensor}}},
    };
}

// Test helper (not a public API): clears the report word on kNodes, runs `workload`, and returns the word each
// node reported, in kNodes order.
std::vector<uint32_t> RunAndReadReports(distributed::MeshDevice& mesh_device, distributed::MeshWorkload& workload) {
    std::vector<uint32_t> poison{0xDEADBEEFu};
    for (const NodeCoord& node : kNodes) {
        slow_dispatch::WriteToL1(mesh_device, node, kReportAddr, poison);
    }
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(), workload, /*blocking=*/true);
    std::vector<uint32_t> reports;
    for (const NodeCoord& node : kNodes) {
        std::vector<uint32_t> report;
        slow_dispatch::ReadFromL1(mesh_device, node, kReportAddr, sizeof(uint32_t), report);
        reports.push_back(report.at(0));
    }
    return reports;
}

// Test helper (not a public API): an L1 interleaved bfloat16 TensorParameter of `num_tiles` tiles in one tile row.
TensorParameter MakeL1InterleavedTileTensorParameter(std::string name, uint32_t num_tiles) {
    TensorParameter parameter = MakeMinimalTensorParameter(std::move(name), BufferType::L1);
    parameter.spec = TensorSpec(
        Shape{32, 32 * num_tiles},
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), parameter.spec.memory_config()));
    return parameter;
}

TEST_F(ProgramSpecHWTest, LocalTensorAccessorSizeInBytesIsInterleavedSpacePerBank) {
    // size_in_bytes() of an L1 interleaved tensor is the space the tensor holds in each bank.
    auto mesh_device = devices_.at(0);
    const uint32_t num_banks = mesh_device->allocator()->get_num_banks(BufferType::L1);
    // One more tile than two per bank: some banks hold 3 tiles, so every bank reserves 3.
    const TensorParameter t = MakeL1InterleavedTileTensorParameter("t", 2 * num_banks + 1);
    distributed::MeshWorkload workload = MakeWorkloadOnAllDevices(
        *mesh_device, MakeTwoNodeProgramSpec(MakeReportingDMKernel(kReportSizeInBytesSource), t));
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    OnlyProgram(workload).set_program_run_args(MakeReportRunArgs(tensor));

    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::Each(3 * kBfloat16TileBytes));
}

TEST_F(ProgramSpecHWTest, LocalTensorAccessorSizeInBytesIsAllShardsOnANode) {
    // size_in_bytes() of an ND sharded tensor covers every shard on the node, not one shard.
    auto mesh_device = devices_.at(0);
    // 4 one-tile shards on 2 nodes, adjacent shards on the same node: each node holds 2 shards.
    const TensorParameter t = MakeNdShardedTensorParameter(
        "t", Shape{4 * 32, 32}, Shape{32, 32}, /*num_cores=*/2, Layout::TILE, ShardDistributionStrategy::CONTIGUOUS_1D);
    distributed::MeshWorkload workload = MakeWorkloadOnAllDevices(
        *mesh_device, MakeTwoNodeProgramSpec(MakeReportingDMKernel(kReportSizeInBytesSource), t));
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    OnlyProgram(workload).set_program_run_args(MakeReportRunArgs(tensor));

    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::Each(2 * kBfloat16TileBytes));
}

TEST_F(ProgramSpecHWTest, LocalTensorAccessorNumPagesIncludesPaddingOfAPartialShard) {
    // num_pages() of a sharded tensor is the full shard on every node, also where the last shard is partial.
    auto mesh_device = devices_.at(0);
    // 3 tiles high, 2 tiles per shard: node (1, 0) holds 1 real page and 1 page of padding.
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    distributed::MeshWorkload workload =
        MakeWorkloadOnAllDevices(*mesh_device, MakeTwoNodeProgramSpec(MakeReportingDMKernel(kReportNumPagesSource), t));
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    OnlyProgram(workload).set_program_run_args(MakeReportRunArgs(tensor));

    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::Each(2u));
}

TEST_F(ProgramSpecHWTest, LocalTensorAccessorNumPagesIsInterleavedPagesPerBank) {
    // num_pages() of an L1 interleaved tensor is the pages every bank reserves, also on a bank with one page fewer.
    auto mesh_device = devices_.at(0);
    const uint32_t num_banks = mesh_device->allocator()->get_num_banks(BufferType::L1);
    // One more tile than two per bank: some banks hold 3 tiles, so every bank reserves 3.
    const TensorParameter t = MakeL1InterleavedTileTensorParameter("t", 2 * num_banks + 1);
    distributed::MeshWorkload workload =
        MakeWorkloadOnAllDevices(*mesh_device, MakeTwoNodeProgramSpec(MakeReportingDMKernel(kReportNumPagesSource), t));
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    OnlyProgram(workload).set_program_run_args(MakeReportRunArgs(tensor));

    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::Each(3u));
}

}  // namespace
}  // namespace tt::tt_metal::experimental
