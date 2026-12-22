// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// In LLK debug mode, each L1 tensor binding of a kernel gets one runtime arg word per node for the device page check:
// the node's bank index for a sharded tensor, and the number of the node's local pages that hold data for an
// interleaved tensor (mock Wormhole).

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using test_helpers::BindTensorParameterToKernel;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalTensorParameter;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::MakeShardedTensorParameter;
using test_helpers::ProgramRunArgsTestGen1;

const NodeCoord kNode0{0, 0};
const NodeCoord kNode1{1, 0};

// Test helper (not a public API): a ProgramSpec with one DM kernel "dm" on kNode0 and kNode1, in LLK debug mode
// `mode`, that binds each of `parameters` under the parameter's own name.
ProgramSpec MakeTwoNodeSpecBinding(LLKDebugMode mode, const std::vector<TensorParameter>& parameters) {
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.advanced_options.llk_debug_mode = mode;
    for (const TensorParameter& parameter : parameters) {
        BindTensorParameterToKernel(kernel, parameter.unique_id.get(), parameter.unique_id.get());
    }
    return ProgramSpec{
        .name = "llk_debug_bank_index",
        .kernels = {kernel},
        .tensor_parameters = parameters,
        .work_units = {MakeMinimalWorkUnit("work_unit", NodeRange{kNode0, kNode1}, {"dm"})},
    };
}

// Test helper (not a public API): an L1 interleaved bfloat16 TensorParameter of `num_tiles` tiles in one tile row.
TensorParameter MakeL1InterleavedTileTensorParameter(std::string name, uint32_t num_tiles) {
    TensorParameter parameter = MakeMinimalTensorParameter(std::move(name), BufferType::L1);
    parameter.spec = TensorSpec(
        Shape{32, 32 * num_tiles},
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), parameter.spec.memory_config()));
    return parameter;
}

// Test helper (not a public API): the allocator's L1 bank of `node`.
uint32_t L1BankOf(const Allocator& allocator, const NodeCoord& node) {
    return allocator.get_bank_ids_from_logical_core(BufferType::L1, node).at(0);
}

// Test helper (not a public API): binds `tensor` to TensorParameter "t" of `program` and sets the run args.
void SetRunArgsBindingT(Program& program, const MeshTensor& tensor) {
    program.set_program_run_args(ProgramRunArgs{.tensor_args = {{TensorParamName{"t"}, TensorArgument{tensor}}}});
}

// Test helper (not a public API): the page check word of the kernel's first tensor binding on each of kNode0
// and kNode1, in that order.
std::vector<uint32_t> ReadPageCheckWords(Program& program) {
    std::shared_ptr<Kernel> kernel = program.impl().get_kernel_by_spec_name("dm");
    const TensorBindingHandle& handle = kernel->tensor_binding_handles().at(0);
    std::vector<uint32_t> words;
    for (const NodeCoord& node : {kNode0, kNode1}) {
        words.push_back(
            kernel->runtime_args_data(node).data()[handle.page_check_rta_offset.value() / sizeof(uint32_t)]);
    }
    return words;
}

TEST_F(ProgramRunArgsTestGen1, CPU_LlkDebugModeReservesOnePageCheckWordPerL1Binding) {
    // In LLK debug mode, an L1 binding takes one runtime arg word per node, and a DRAM binding takes none.
    const TensorParameter l1 = MakeShardedTensorParameter("t", Shape{2 * 32, 32}, {32, 32}, /*num_cores=*/2);
    const TensorParameter dram = MakeMinimalTensorParameter("d", BufferType::DRAM);
    Program program(*mesh_device_, MakeTwoNodeSpecBinding(LLKDebugMode::ENABLE, {l1, dram}));

    EXPECT_EQ(program.impl().get_kernel_by_spec_name("dm")->get_rta_layout().binding_section_words, 1u);
}

TEST_F(ProgramRunArgsTestGen1, CPU_NoPageCheckWordOutOfLlkDebugMode) {
    // Out of LLK debug mode, an L1 binding takes no runtime arg words.
    const TensorParameter l1 = MakeShardedTensorParameter("t", Shape{2 * 32, 32}, {32, 32}, /*num_cores=*/2);
    Program program(*mesh_device_, MakeTwoNodeSpecBinding(LLKDebugMode::DISABLE, {l1}));

    EXPECT_EQ(program.impl().get_kernel_by_spec_name("dm")->get_rta_layout().binding_section_words, 0u);
}

TEST_F(ProgramRunArgsTestGen1, CPU_PageCheckWordIsTheShardBankOfEachNode) {
    // For a sharded tensor, a node's bank index is the node's position in the shard grid.
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{2 * 32, 32}, {32, 32}, /*num_cores=*/2);
    Program program(*mesh_device_, MakeTwoNodeSpecBinding(LLKDebugMode::ENABLE, {t}));
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device_, t.spec);
    SetRunArgsBindingT(program, tensor);

    EXPECT_THAT(ReadPageCheckWords(program), ::testing::ElementsAre(0u, 1u));
}

TEST_F(ProgramRunArgsTestGen1, CPU_PageCheckWordIsTheValidPageCountOfEachNodeForAnInterleavedTensor) {
    // For an L1 interleaved tensor, a node's word is the number of its local pages that hold data.
    const Allocator& allocator = *mesh_device_->allocator();
    // One more tile than banks: bank 0 holds 2 tiles, and every other bank holds 1.
    const TensorParameter t = MakeL1InterleavedTileTensorParameter("t", allocator.get_num_banks(BufferType::L1) + 1);
    Program program(*mesh_device_, MakeTwoNodeSpecBinding(LLKDebugMode::ENABLE, {t}));
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device_, t.spec);
    SetRunArgsBindingT(program, tensor);

    EXPECT_THAT(
        ReadPageCheckWords(program),
        ::testing::ElementsAre(L1BankOf(allocator, kNode0) == 0 ? 2u : 1u, L1BankOf(allocator, kNode1) == 0 ? 2u : 1u));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
