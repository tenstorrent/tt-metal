// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// In LLK debug mode, a kernel reads on the device the bank index of its node for an L1 tensor binding.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdint>
#include <memory>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/execution/distributed.hpp>

#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/program_spec_hw_fixture.hpp"

namespace tt::tt_metal::experimental {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using test_helpers::BindTensorParameterToKernel;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::MakeShardedTensorParameter;
using test_helpers::ProgramSpecHWTest;

constexpr uint32_t kReportAddr = 100 * 1024;
const NodeCoord kNode0{0, 0};
const NodeCoord kNode1{1, 0};

// Writes the bank index of binding "t" on this node to the report address.
constexpr const char* kReportBankIndexSource = R"(
#include <cstdint>
#include "api/tensor/tensor_binding_token.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = tensor_accessor::detail::read_page_check_word(tensor::t);
}
)";

// Test helper (not a public API): a MeshWorkload that runs `kernel` on kNode0 and kNode1 of every device, with
// TensorParameter `t`.
distributed::MeshWorkload MakeTwoNodeWorkload(
    distributed::MeshDevice& mesh_device, const KernelSpec& kernel, const TensorParameter& t) {
    ProgramSpec spec{
        .name = "llk_debug_bank_index",
        .kernels = {kernel},
        .tensor_parameters = {t},
        .work_units = {MakeMinimalWorkUnit("work_unit", NodeRange{kNode0, kNode1}, {"dm"})},
    };
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device.shape()), Program(mesh_device, spec));
    return workload;
}

// Test helper (not a public API): binds `tensor` to TensorParameter "t" and gives the "dm" kernel its report
// address on kNode0 and kNode1.
void SetReportRunArgs(distributed::MeshWorkload& workload, const MeshTensor& tensor) {
    ProgramRunArgs::KernelRunArgs::RuntimeArgValues runtime_arg_values;
    for (const NodeCoord& node : {kNode0, kNode1}) {
        AddRuntimeArgsForNode(runtime_arg_values, node, {{"report_addr", kReportAddr}});
    }
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{
        .kernel_run_args = {{.kernel = KernelSpecName{"dm"}, .runtime_arg_values = std::move(runtime_arg_values)}},
        .tensor_args = {{TensorParamName{"t"}, TensorArgument{tensor}}},
    });
}

// Test helper (not a public API): clears the report word on kNode0 and kNode1, runs `workload`, and returns the
// word each node reported, in that order.
std::vector<uint32_t> RunAndReadReports(distributed::MeshDevice& mesh_device, distributed::MeshWorkload& workload) {
    std::vector<uint32_t> poison{0xDEADBEEFu};
    for (const NodeCoord& node : {kNode0, kNode1}) {
        slow_dispatch::WriteToL1(mesh_device, node, kReportAddr, poison);
    }
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(), workload, /*blocking=*/true);
    std::vector<uint32_t> reports;
    for (const NodeCoord& node : {kNode0, kNode1}) {
        std::vector<uint32_t> report;
        slow_dispatch::ReadFromL1(mesh_device, node, kReportAddr, sizeof(uint32_t), report);
        reports.push_back(report.at(0));
    }
    return reports;
}

TEST_F(ProgramSpecHWTest, LlkDebugModeKernelReadsTheShardBankOfItsNode) {
    // In LLK debug mode, a kernel reads its node's position in the shard grid of an L1 sharded tensor.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{2 * 32, 32}, {32, 32}, /*num_cores=*/2);
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{kReportBankIndexSource};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"report_addr"}};
    kernel.advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    BindTensorParameterToKernel(kernel, "t", "t");
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(*mesh_device, kernel, t);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    SetReportRunArgs(workload, tensor);

    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(0u, 1u));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
