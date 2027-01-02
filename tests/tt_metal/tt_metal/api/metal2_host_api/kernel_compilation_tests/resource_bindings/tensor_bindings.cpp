// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT-compile smoke tests for tensor bindings and tensor binding sequences (mock Wormhole).

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <exception>
#include <string>
#include <type_traits>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::BindTensorParameterToKernel;
using test_helpers::MakeMinimalGen1ComputeKernel;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalGen1ValidProgramSpec;
using test_helpers::MakeMinimalTensorParameter;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::MakeShardedTensorParameter;
using test_helpers::ProgramSpecTestGen1;

// ============================================================================
// TensorParameter JIT Smoke Tests (Gen1 / WH)
// ============================================================================
// Codegen-path smoke test for the Metal 2.0 TensorAccessor binding feature. Ends in
// program.impl().compile, so the auto-generated kernel_bindings_generated.h (with its `tensor::` namespace)
// must be syntactically valid and compose correctly with the rest of the kernel build. Doesn't
// validate runtime behavior — catches regressions in codegen string-formatting, token type alias
// generation, and include-path resolution.
//
// DM-only by design: tensor_accessor.h pulls in NoC-using headers (dataflow_api_addrgen.h,
// pages_address_iterator.h with ASSERT) that don't compile on TRISC. There are no compute-kernel
// uses of TensorAccessor in the wild; the device-side library was built for DM kernels.
// Compute-kernel TensorAccessor bindings are unsupported in this PR; making them work would
// require restructuring tensor_accessor.h to isolate the constexpr-only parts.

TEST_F(ProgramSpecTestGen1, CPU_TensorAccessorBindingJITSmokeDMKernel) {
    // DM kernel constructs a TensorAccessor from a binding token + invokes a NoC-using method.
    // Exercises: tensor:: namespace token, type alias <name>_t, the token ctor and its deduction
    // guide, get_common_arg_val for the implicit base address.
    NodeCoord node{0, 0};

    ProgramSpec spec;
    spec.name = "ta_smoke_dm";

    auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
    dm_kernel.source = KernelSpec::SourceCode{R"(
void kernel_main() {
    TensorAccessor accessor(tensor::input_tensor);
    auto noc_addr = accessor.get_noc_addr(0);
    (void)noc_addr;
}

static_assert(tensor::get_token_if_present<"input_tensor">() == &tensor::input_tensor);
static_assert(tensor::get_token_if_present<"not_a_tensor">() == nullptr);
)"};

    spec.kernels = {dm_kernel};
    spec.tensor_parameters = {MakeMinimalTensorParameter("input_tensor")};
    BindTensorParameterToKernel(spec.kernels[0], "input_tensor", "input_tensor");
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", node, {"dm_kernel"})};

    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_ShardPagesOfAShardedTensorBindingJITSmoke) {
    // A DM kernel iterates over the pages of one shard of a sharded tensor binding.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.kernels[0].source = KernelSpec::SourceCode{R"(
void kernel_main() {
    TensorAccessor accessor(tensor::t);
    for (const auto& page : accessor.shard_pages(1)) {
        volatile uint32_t page_id = page.page_id();
        (void)page_id;
    }
}
)"};
    spec.tensor_parameters = {MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2)};
    BindTensorParameterToKernel(spec.kernels[0], "t", "t");
    Program program(*mesh_device_, spec);

    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_TensorBindingSequenceSeveralMembersJITSmoke) {
    NodeCoord node{0, 0};

    ProgramSpec spec;
    spec.name = "tensor_binding_sequence_several";

    auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
    dm_kernel.source = KernelSpec::SourceCode{R"(
#include <type_traits>
void kernel_main() {
    // Test-only: do not use std::tuple_element_t / remove_cv_t in real kernels unless necessary.
    using inputs_t = std::remove_cv_t<decltype(tensor::inputs)>;
    static_assert(std::tuple_size_v<inputs_t> == 3);
    static_assert(std::is_same_v<std::tuple_element_t<0, inputs_t>, tensor::in0_t>);
    static_assert(std::is_same_v<std::tuple_element_t<1, inputs_t>, tensor::in1_t>);
    static_assert(std::is_same_v<std::tuple_element_t<2, inputs_t>, tensor::in2_t>);
}
)"};
    dm_kernel.advanced_options.tensor_binding_sequences = {
        KernelAdvancedOptions::TensorBindingSequence{.sequence_name = "inputs", .members = {"in0", "in1", "in2"}},
    };

    spec.kernels = {dm_kernel};
    spec.tensor_parameters = {
        MakeMinimalTensorParameter("t0"),
        MakeMinimalTensorParameter("t1"),
        MakeMinimalTensorParameter("t2"),
    };
    BindTensorParameterToKernel(spec.kernels[0], "t0", "in0");
    BindTensorParameterToKernel(spec.kernels[0], "t1", "in1");
    BindTensorParameterToKernel(spec.kernels[0], "t2", "in2");
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", node, {"dm_kernel"})};

    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_TensorBindingSequenceEmptyMembersJITSmoke) {
    NodeCoord node{0, 0};

    ProgramSpec spec;
    spec.name = "tensor_binding_sequence_empty";

    auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
    dm_kernel.source = KernelSpec::SourceCode{R"(
#include <type_traits>
void kernel_main() {
    // Test-only: do not use std::tuple_element_t / remove_cv_t in real kernels unless necessary.
    static_assert(std::tuple_size_v<decltype(tensor::empty)> == 0);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(tensor::empty)>, std::tuple<>>);
}
)"};
    dm_kernel.advanced_options.tensor_binding_sequences = {
        KernelAdvancedOptions::TensorBindingSequence{.sequence_name = "empty", .members = {}},
    };

    spec.kernels = {dm_kernel};
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", node, {"dm_kernel"})};

    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_TensorBindingSequenceSingletonMembersJITSmoke) {
    NodeCoord node{0, 0};

    ProgramSpec spec;
    spec.name = "tensor_binding_sequence_singleton";

    auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
    dm_kernel.source = KernelSpec::SourceCode{R"(
#include <type_traits>
void kernel_main() {
    // Test-only: do not use std::tuple_element_t / remove_cv_t in real kernels unless necessary.
    using solo_t = std::remove_cv_t<decltype(tensor::solo)>;
    static_assert(std::tuple_size_v<solo_t> == 1);
    static_assert(std::is_same_v<std::tuple_element_t<0, solo_t>, tensor::in0_t>);
}
)"};
    dm_kernel.advanced_options.tensor_binding_sequences = {
        KernelAdvancedOptions::TensorBindingSequence{.sequence_name = "solo", .members = {"in0"}},
    };

    spec.kernels = {dm_kernel};
    spec.tensor_parameters = {MakeMinimalTensorParameter("t0")};
    BindTensorParameterToKernel(spec.kernels[0], "t0", "in0");
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", node, {"dm_kernel"})};

    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_TensorBindingSequenceSameBindingInTwoSequencesJITSmoke) {
    NodeCoord node{0, 0};

    ProgramSpec spec;
    spec.name = "tensor_binding_sequence_shared_member";

    auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
    dm_kernel.source = KernelSpec::SourceCode{R"(
#include <type_traits>
void kernel_main() {
    // Test-only: do not use std::tuple_element_t / remove_cv_t in real kernels unless necessary.
    using g0_t = std::remove_cv_t<decltype(tensor::g0)>;
    using g1_t = std::remove_cv_t<decltype(tensor::g1)>;
    static_assert(std::tuple_size_v<g0_t> == 1);
    static_assert(std::tuple_size_v<g1_t> == 1);
    static_assert(std::is_same_v<std::tuple_element_t<0, g0_t>, tensor::in0_t>);
    static_assert(std::is_same_v<std::tuple_element_t<0, g1_t>, tensor::in0_t>);
}
)"};
    dm_kernel.advanced_options.tensor_binding_sequences = {
        KernelAdvancedOptions::TensorBindingSequence{.sequence_name = "g0", .members = {"in0"}},
        KernelAdvancedOptions::TensorBindingSequence{.sequence_name = "g1", .members = {"in0"}},
    };

    spec.kernels = {dm_kernel};
    spec.tensor_parameters = {MakeMinimalTensorParameter("t0")};
    BindTensorParameterToKernel(spec.kernels[0], "t0", "in0");
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", node, {"dm_kernel"})};

    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_TensorBindingSequenceOnComputeKernelJITSmoke) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());

    spec.tensor_parameters = {MakeMinimalTensorParameter("t0"), MakeMinimalTensorParameter("t1")};
    BindTensorParameterToKernel(spec.kernels[1], "t0", "in0");
    BindTensorParameterToKernel(spec.kernels[1], "t1", "in1");
    spec.kernels[1].advanced_options.tensor_binding_sequences = {
        KernelAdvancedOptions::TensorBindingSequence{.sequence_name = "inputs", .members = {"in0", "in1"}},
    };
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include <type_traits>
void kernel_main() {
    // Test-only: do not use std::tuple_element_t / remove_cv_t in real kernels unless necessary.
    using inputs_t = std::remove_cv_t<decltype(tensor::inputs)>;
    static_assert(std::tuple_size_v<inputs_t> == 2);
    static_assert(std::is_same_v<std::tuple_element_t<0, inputs_t>, tensor::in0_t>);
    static_assert(std::is_same_v<std::tuple_element_t<1, inputs_t>, tensor::in1_t>);
}
)"};

    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_TensorBindingSequenceNameEqualsDfbAccessorJITSmoke) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();

    spec.tensor_parameters = {MakeMinimalTensorParameter("t0")};
    BindTensorParameterToKernel(spec.kernels[0], "t0", "in0");
    // Minimal program already binds dfb accessor "input_dfb" on kernels[0].
    spec.kernels[0].advanced_options.tensor_binding_sequences = {
        KernelAdvancedOptions::TensorBindingSequence{.sequence_name = "input_dfb", .members = {"in0"}},
    };
    spec.kernels[0].source = KernelSpec::SourceCode{R"(
#include <type_traits>
void kernel_main() {
    // Test-only: do not use std::tuple_element_t / remove_cv_t in real kernels unless necessary.
    using input_dfb_t = std::remove_cv_t<decltype(tensor::input_dfb)>;
    static_assert(std::tuple_size_v<input_dfb_t> == 1);
    static_assert(std::is_same_v<std::tuple_element_t<0, input_dfb_t>, tensor::in0_t>);
    (void)dfb::input_dfb;
}
)"};

    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

namespace CMAKE_UNIQUE_NAMESPACE {
// Locks and accesses elements of a LocalTensorAccessor built from binding "local".
constexpr const char* kLocalTensorAccessorBoundsCheckedAccessSource = R"(
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> local(tensor::local);
    auto lock = local.scoped_lock(0, 2);
    local[0] = local[1];
}
)";

TEST_F(ProgramSpecTestGen1, CPU_LocalTensorAccessorBoundsCheckedAccessJITSmokeDMKernel) {
    // A DM kernel in LLK debug mode compiles checked access to an L1 binding's local region through
    // LocalTensorAccessor.
    auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
    dm_kernel.advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    dm_kernel.source = KernelSpec::SourceCode{kLocalTensorAccessorBoundsCheckedAccessSource};
    BindTensorParameterToKernel(dm_kernel, "t", "local");
    const ProgramSpec spec{
        .name = "lta_access_dm",
        .kernels = {dm_kernel},
        .tensor_parameters = {MakeMinimalTensorParameter("t", BufferType::L1)},
        .work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"dm_kernel"})},
    };

    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_LocalTensorAccessorBoundsCheckedAccessJITSmokeComputeKernel) {
    // A compute kernel in LLK debug mode compiles checked access to an L1 binding's local region through
    // LocalTensorAccessor.
    auto compute_kernel = MakeMinimalGen1ComputeKernel("compute_kernel");
    compute_kernel.advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    compute_kernel.source = KernelSpec::SourceCode{kLocalTensorAccessorBoundsCheckedAccessSource};
    BindTensorParameterToKernel(compute_kernel, "t", "local");
    const ProgramSpec spec{
        .name = "lta_access_compute",
        .kernels = {compute_kernel},
        .tensor_parameters = {MakeMinimalTensorParameter("t", BufferType::L1)},
        .work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"compute_kernel"})},
    };

    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_LocalTensorAccessorHasNoSizeGetters) {
    // LocalTensorAccessor has no size(), size_in_bytes() or num_pages(): a kernel that calls one fails to compile.
    for (const std::string getter : {"size", "size_in_bytes", "num_pages"}) {
        SCOPED_TRACE(getter);
        auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
        dm_kernel.source = KernelSpec::SourceCode{
            R"(
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> local(tensor::local);
    volatile uint32_t extent = local.)" +
            getter + R"(();
    (void)extent;
}
)"};
        BindTensorParameterToKernel(dm_kernel, "t", "local");
        const ProgramSpec spec{
            .name = "lta_no_size_getters",
            .kernels = {dm_kernel},
            .tensor_parameters = {MakeMinimalTensorParameter("t", BufferType::L1)},
            .work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"dm_kernel"})},
        };

        EXPECT_THAT(
            [&] { Program(*mesh_device_, spec); },
            ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr("has no member named")));
    }
}

TEST_F(ProgramSpecTestGen1, CPU_LocalTensorAccessorAndScratchpadBoundsCheckPolicyJITSmokeDMKernel) {
    // A DM kernel in LLK debug mode makes LocalTensorAccessors (one by one, from a binding sequence, and from a token
    // that is not present) and a Scratchpad with each BoundsCheckPolicy, moves data through them on the NoC with each
    // kind of transfer, and checks ranges of elements and bytes of both with check_memory_access. NoC transfers check
    // the bytes they move at both kinds of endpoint.
    auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
    dm_kernel.advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    dm_kernel.source = KernelSpec::SourceCode{R"(
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
static_assert(noc_checks_transfer_bytes_v<LocalTensorAccessor<uint32_t>>);
static_assert(noc_checks_transfer_bytes_v<Scratchpad<uint32_t>>);
void kernel_main() {
    const auto checked_inputs = make_local_tensor_accessors<uint32_t>(tensor::inputs);
    const auto unchecked_inputs = make_local_tensor_accessors<uint32_t>(tensor::inputs, BoundsCheckPolicy::Off);
    LocalTensorAccessor<uint32_t> out(tensor::out, BoundsCheckPolicy::Off);
    Scratchpad<uint32_t> checked_pad(scratch::pad, BoundsCheckPolicy::Default);
    Scratchpad<uint32_t> unchecked_pad(scratch::pad, BoundsCheckPolicy::Off);
    if (const auto* token = tensor::get_token_if_present<"missing">()) {
        LocalTensorAccessor<uint32_t> missing(*token, BoundsCheckPolicy::Off);
        (void)missing;
    }
    Noc noc;
    noc.async_read(checked_inputs[0], out, 16, {.offset_bytes = 0}, {.offset_bytes = 16});
    noc.async_read(unchecked_inputs[1], checked_pad, 16, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(unchecked_pad, out, 16, {.offset_bytes = 16}, {.offset_bytes = 0});
    noc.set_async_read_state<NocOptions::DEFAULT, 16>(checked_inputs[1], 16, {.offset_bytes = 0});
    noc.async_read_with_state<NocOptions::DEFAULT, 16>(
        checked_inputs[1], out, 16, {.offset_bytes = 0}, {.offset_bytes = 32});
    noc.async_read_barrier();
    noc.async_write(out, checked_inputs[0], 16, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.set_async_write_state<NocOptions::DEFAULT, 16>(checked_inputs[1], 16, {.offset_bytes = 0});
    noc.async_write_with_state<NocOptions::DEFAULT, 16>(
        unchecked_inputs[0], checked_inputs[1], 16, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_write_barrier();
    noc.set_async_read_state<NocOptions::DEFAULT, 16>(checked_pad, 16, {.offset_bytes = 0});
    noc.async_read_with_state<NocOptions::DEFAULT, 16>(checked_pad, out, 16, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    noc.set_async_write_state<NocOptions::DEFAULT, 16>(checked_pad, 16, {.offset_bytes = 16});
    noc.async_write_with_state<NocOptions::DEFAULT, 16>(out, checked_pad, 16, {.offset_bytes = 0}, {.offset_bytes = 16});
    noc.async_write_barrier();
    noc.async_write_zeros(checked_inputs[0], 16, {.offset_bytes = 0});
    noc.async_write_zeros(checked_pad, 16, {.offset_bytes = 0});
    noc.async_write_zeros(unchecked_pad, 16, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    auto lock = out.scoped_lock(0, 2);
    out[0] = unchecked_inputs[0][1] + checked_pad[0] + unchecked_pad[1];
    volatile bool valid = check_memory_access(checked_pad, ByteOffset{0}, 16) != AccessValidity::Invalid &&
                          check_memory_access(checked_pad, ElementOffset{1}, 0) != AccessValidity::Invalid &&
                          check_memory_access(unchecked_pad, ElementOffset{1}, 4) != AccessValidity::Invalid &&
                          check_memory_access(checked_inputs[0], ByteOffset{0}, 16) != AccessValidity::Invalid &&
                          check_memory_access(out, ElementOffset{0}, 4) != AccessValidity::Invalid;
    (void)valid;
}
)"};
    dm_kernel.advanced_options.tensor_binding_sequences = {
        KernelAdvancedOptions::TensorBindingSequence{.sequence_name = "inputs", .members = {"in0", "in1"}},
    };
    BindTensorParameterToKernel(dm_kernel, "t0", "in0");
    BindTensorParameterToKernel(dm_kernel, "t1", "in1");
    BindTensorParameterToKernel(dm_kernel, "t_out", "out");
    dm_kernel.scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});
    const ProgramSpec spec{
        .name = "lta_scratchpad_bounds_check_dm",
        .kernels = {dm_kernel},
        .scratchpads = {ScratchpadSpec{.unique_id = ScratchpadSpecName{"pad"}, .size_per_node = 1024}},
        .tensor_parameters =
            {
                MakeMinimalTensorParameter("t0", BufferType::L1),
                MakeMinimalTensorParameter("t1", BufferType::L1),
                MakeMinimalTensorParameter("t_out", BufferType::L1),
            },
        .work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"dm_kernel"})},
    };

    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
