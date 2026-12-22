// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT-compile tests for the LLK operand metadata (data format, tile and face geometry) that DFB,
// scratchpad and tensor bindings carry to device code (mock Quasar and mock Blackhole).

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <array>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build_env_manager.hpp"
#include "llrt/hal.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::BindTensorParameterToKernel;
using test_helpers::MakeMinimalGen1ValidProgramSpec;
using test_helpers::MakeMinimalValidProgramSpec;
using test_helpers::MakeShardedTensorParameter;
using test_helpers::ProgramSpecTestBlackhole;
using test_helpers::ProgramSpecTestGen1;
using test_helpers::ProgramSpecTestQuasar;

// MeshWorkload construction runs the full compile, including binary finalization. The checks
// confirm the build really happened: every kernel has its binaries, and finalization placed them
// in the kernel config buffer. Kernels link against the firmware ELFs, so this also shows the
// firmware was built.
TEST_F(ProgramSpecTestQuasar, CPU_DFBCustomTileCompiles) {
    ProgramSpec spec = MakeMinimalValidProgramSpec();
    spec.dataflow_buffers[0].tile_format_metadata = Tile{{8, 32}};

    distributed::MeshWorkload workload(*mesh_device_, spec);
    const Program& program = workload.get_programs().begin()->second;
    MetalContext& metal_context = mesh_device_->impl().metal_context();
    const uint64_t build_key =
        metal_context.build_env_manager().get_device_build_env(mesh_device_->build_id()).build_key();

    for (const std::string kernel_name : {"dm_kernel", "compute_kernel"}) {
        SCOPED_TRACE(kernel_name);
        const std::shared_ptr<Kernel> kernel = program.impl().get_kernel_by_spec_name(kernel_name);
        for (const ll_api::memory* binary : kernel->binaries(build_key)) {
            EXPECT_GT(binary->get_packed_size(), 0u);
        }
    }

    const uint32_t tensix_index = metal_context.hal().get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
    EXPECT_GT(program.impl().get_program_config(tensix_index).kernel_text_size, 0u);
}

// LLKOperandFrom pulls experimental/2_0/llk_operand.h (Blackhole-only). Fold checks that name the
// alias must JIT under a Blackhole mock; WH Gen1 cannot include that header.
// Fold checks for LLKOperandFrom (SPEC Part II). Reuses ProgramSpecTestBlackhole from mock_device_fixtures.hpp.
using LLKOperandInterop = ProgramSpecTestBlackhole;

TEST_F(ProgramSpecTestGen1, CPU_ScratchpadWithoutMetadataFailsToGetDataFormat) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 1024,
    }};
    spec.kernels[0].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});
    spec.kernels[0].source = KernelSpec::SourceCode{R"(
#include "api/scratchpad_binding_token.h"
void kernel_main() {
    constexpr auto format = get_dataformat(scratch::pad);
    (void)format;
}
)"};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr("data_format_metadata_not_set")));
}

// A compute-bound DFB must have host format metadata; construct an id-only token to exercise the getter's guard.
TEST_F(ProgramSpecTestGen1, CPU_DFBWithoutMetadataFailsToGetDataFormat) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.kernels[0].source = KernelSpec::SourceCode{R"(
#include "api/dataflow/dfb_binding_token.h"
void kernel_main() {
    constexpr DFBBindingToken<> token{0};
    constexpr auto format = get_dataformat(token);
    (void)format;
}
)"};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr("data_format_metadata_not_set")));
}

TEST_F(LLKOperandInterop, ScratchpadWithoutMetadataFailsToFormOperand) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
void kernel_main() {
    using PadOp = LLKOperandFrom<scratch::pad>;
    (void)sizeof(PadOp);
}
)"};
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 1024,
    }};
    spec.kernels[1].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});

    EXPECT_ANY_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, ScratchpadFormatAloneSucceeds) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    using PadOp = LLKOperandFrom<scratch::pad>;
    static_assert(PadOp::descriptor.format == DataFormat::Float16_b);
    static_assert(PadOp::descriptor.shape.face_r_dim == 16);
    static_assert(PadOp::descriptor.shape.face_c_dim == 16);
    static_assert(PadOp::descriptor.shape.num_faces_r_dim == 2);
    static_assert(PadOp::descriptor.shape.num_faces_c_dim == 2);
    static_assert(get_dataformat(scratch::pad) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(scratch::pad) == 16);
    static_assert(get_face_c_dim(scratch::pad) == 16);
    static_assert(get_num_faces_r_dim(scratch::pad) == 2);
    static_assert(get_num_faces_c_dim(scratch::pad) == 2);
    (void)pad.operand<PadOp>();
}
)"};
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 1024,
        .data_format_metadata = tt::DataFormat::Float16_b,
    }};
    spec.kernels[1].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, ScratchpadFormatAndTileSucceeds) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    using PadOp = LLKOperandFrom<scratch::pad>;
    static_assert(PadOp::descriptor.format == DataFormat::Float16_b);
    static_assert(PadOp::descriptor.shape.face_r_dim == 16);
    static_assert(PadOp::descriptor.shape.face_c_dim == 16);
    static_assert(PadOp::descriptor.shape.num_faces_r_dim == 1);
    static_assert(PadOp::descriptor.shape.num_faces_c_dim == 2);
    static_assert(get_dataformat(scratch::pad) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(scratch::pad) == 16);
    static_assert(get_face_c_dim(scratch::pad) == 16);
    static_assert(get_num_faces_r_dim(scratch::pad) == 1);
    static_assert(get_num_faces_c_dim(scratch::pad) == 2);
    (void)pad.operand<PadOp>();
}
)"};
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 1024,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .tile_format_metadata = Tile{{16, 32}},
    }};
    spec.kernels[1].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, ScratchpadCustomFaceTileSucceeds) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    using PadOp = LLKOperandFrom<scratch::pad>;
    static_assert(PadOp::descriptor.format == DataFormat::Float16_b);
    static_assert(PadOp::descriptor.shape.face_r_dim == 1);
    static_assert(PadOp::descriptor.shape.face_c_dim == 16);
    static_assert(PadOp::descriptor.shape.num_faces_r_dim == 2);
    static_assert(PadOp::descriptor.shape.num_faces_c_dim == 2);
    static_assert(get_dataformat(scratch::pad) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(scratch::pad) == 1);
    static_assert(get_face_c_dim(scratch::pad) == 16);
    static_assert(get_num_faces_r_dim(scratch::pad) == 2);
    static_assert(get_num_faces_c_dim(scratch::pad) == 2);
    (void)pad.operand<PadOp>();
}
)"};
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 1024,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .tile_format_metadata = Tile({2, 32}, {1, 16}),
    }};
    spec.kernels[1].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, DFBDefaultTileCompiles) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
void kernel_main() {
    DataflowBuffer in(dfb::input_dfb);
    using InOp = LLKOperandFrom<dfb::input_dfb>;
    static_assert(InOp::descriptor.format == DataFormat::Float16_b);
    static_assert(InOp::descriptor.shape.face_r_dim == 16);
    static_assert(InOp::descriptor.shape.face_c_dim == 16);
    static_assert(InOp::descriptor.shape.num_faces_r_dim == 2);
    static_assert(InOp::descriptor.shape.num_faces_c_dim == 2);
    static_assert(get_dataformat(dfb::input_dfb) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(dfb::input_dfb) == 16);
    static_assert(get_face_c_dim(dfb::input_dfb) == 16);
    static_assert(get_num_faces_r_dim(dfb::input_dfb) == 2);
    static_assert(get_num_faces_c_dim(dfb::input_dfb) == 2);
    (void)in.front<InOp>();
    (void)in.back<InOp>();
}
)"};

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, DFBFaceGeometryCompiles) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.dataflow_buffers[0].tile_format_metadata = Tile({2, 32}, {1, 16});
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
void kernel_main() {
    DataflowBuffer in(dfb::input_dfb);
    using InOp = LLKOperandFrom<dfb::input_dfb>;
    static_assert(InOp::descriptor.format == DataFormat::Float16_b);
    static_assert(InOp::descriptor.shape.face_r_dim == 1);
    static_assert(InOp::descriptor.shape.face_c_dim == 16);
    static_assert(InOp::descriptor.shape.num_faces_r_dim == 2);
    static_assert(InOp::descriptor.shape.num_faces_c_dim == 2);
    static_assert(get_dataformat(dfb::input_dfb) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(dfb::input_dfb) == 1);
    static_assert(get_face_c_dim(dfb::input_dfb) == 16);
    static_assert(get_num_faces_r_dim(dfb::input_dfb) == 2);
    static_assert(get_num_faces_c_dim(dfb::input_dfb) == 2);
    (void)in.front<InOp>();
    (void)in.back<InOp>();
}
)"};

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

// An L1-sharded tensor whose page tile is exactly `tile_shape`, so LLKOperandFrom sees a
// non-default face grid.
TensorParameter MakeL1ShardedTiledTensor(std::string name, std::array<uint32_t, 2> tile_shape) {
    return MakeShardedTensorParameter(
        std::move(name),
        tt::tt_metal::Shape{1, 1, tile_shape[0], tile_shape[1]},
        tile_shape,
        /*num_cores=*/1,
        tt::tt_metal::Layout::TILE,
        Tile{tile_shape});
}

// Generated tensor tokens always have a format. Preserve rejection of manually constructed invalid tokens as well.
TEST_F(ProgramSpecTestGen1, CPU_TensorWithoutMetadataFailsToGetDataFormat) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.tensor_parameters = {MakeL1ShardedTiledTensor("a", {32, 32})};
    BindTensorParameterToKernel(spec.kernels[0], "a", "a");
    spec.kernels[0].source = KernelSpec::SourceCode{R"(
#include "api/tensor/tensor_binding_token.h"
void kernel_main() {
    constexpr decltype(tensor::a) token{
        binding_details::LLKMetadata{}, ::tensor_accessor::kNoPageCheckRtaOffset};
    constexpr auto format = get_dataformat(token);
    (void)format;
}
)"};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr("data_format_metadata_not_set")));
}

// The existing dataflow include path must define the token overloads without the Blackhole-only LLK header.
TEST_F(ProgramSpecTestGen1, TokenMetadataGettersThroughDataflowInclude) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.dataflow_buffers[0].tile_format_metadata = Tile{{8, 32}};
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 1024,
        .data_format_metadata = tt::DataFormat::Float32,
        .tile_format_metadata = Tile{{32, 16}},
    }};
    spec.kernels[0].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});
    spec.tensor_parameters = {MakeL1ShardedTiledTensor("a", {16, 32}), MakeL1ShardedTiledTensor("b", {32, 16})};
    BindTensorParameterToKernel(spec.kernels[0], "a", "a");
    BindTensorParameterToKernel(spec.kernels[0], "b", "b");
    spec.kernels[0].source = KernelSpec::SourceCode{R"(
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    static_assert(get_dataformat(dfb::input_dfb) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(dfb::input_dfb) == 8);
    static_assert(get_face_c_dim(dfb::input_dfb) == 16);
    static_assert(get_num_faces_r_dim(dfb::input_dfb) == 1);
    static_assert(get_num_faces_c_dim(dfb::input_dfb) == 2);
    static_assert(get_dataformat(scratch::pad) == DataFormat::Float32);
    static_assert(get_face_r_dim(scratch::pad) == 16);
    static_assert(get_face_c_dim(scratch::pad) == 16);
    static_assert(get_num_faces_r_dim(scratch::pad) == 2);
    static_assert(get_num_faces_c_dim(scratch::pad) == 1);
    static_assert(get_dataformat(tensor::a) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(tensor::a) == 16);
    static_assert(get_face_c_dim(tensor::a) == 16);
    static_assert(get_num_faces_r_dim(tensor::a) == 1);
    static_assert(get_num_faces_c_dim(tensor::a) == 2);
    static_assert(get_dataformat(tensor::b) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(tensor::b) == 16);
    static_assert(get_face_c_dim(tensor::b) == 16);
    static_assert(get_num_faces_r_dim(tensor::b) == 2);
    static_assert(get_num_faces_c_dim(tensor::b) == 1);
}
)"};
    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, L1TensorDefaultCompiles) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.tensor_parameters = {MakeShardedTensorParameter("a", tt::tt_metal::Shape{1, 1, 32, 32}, {32, 32}, 2)};
    BindTensorParameterToKernel(spec.kernels[1], "a", "a");
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a);
    using AOp = LLKOperandFrom<tensor::a>;
    static_assert(AOp::descriptor.format == DataFormat::Float16_b);
    static_assert(AOp::descriptor.shape.face_r_dim == 16);
    static_assert(AOp::descriptor.shape.face_c_dim == 16);
    static_assert(AOp::descriptor.shape.num_faces_r_dim == 2);
    static_assert(AOp::descriptor.shape.num_faces_c_dim == 2);
    static_assert(get_dataformat(tensor::a) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(tensor::a) == 16);
    static_assert(get_face_c_dim(tensor::a) == 16);
    static_assert(get_num_faces_r_dim(tensor::a) == 2);
    static_assert(get_num_faces_c_dim(tensor::a) == 2);
    (void)a.operand<AOp>();
}
)"};

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, L1Tensor16x32Compiles) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.tensor_parameters = {MakeL1ShardedTiledTensor("a", {16, 32})};
    BindTensorParameterToKernel(spec.kernels[1], "a", "a");
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a);
    using AOp = LLKOperandFrom<tensor::a>;
    static_assert(AOp::descriptor.format == DataFormat::Float16_b);
    static_assert(AOp::descriptor.shape.face_r_dim == 16);
    static_assert(AOp::descriptor.shape.face_c_dim == 16);
    static_assert(AOp::descriptor.shape.num_faces_r_dim == 1);
    static_assert(AOp::descriptor.shape.num_faces_c_dim == 2);
    static_assert(get_dataformat(tensor::a) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(tensor::a) == 16);
    static_assert(get_face_c_dim(tensor::a) == 16);
    static_assert(get_num_faces_r_dim(tensor::a) == 1);
    static_assert(get_num_faces_c_dim(tensor::a) == 2);
    (void)a.operand<AOp>();
}
)"};

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, L1Tensor32x16Compiles) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.tensor_parameters = {MakeL1ShardedTiledTensor("a", {32, 16})};
    BindTensorParameterToKernel(spec.kernels[1], "a", "a");
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a);
    using AOp = LLKOperandFrom<tensor::a>;
    static_assert(AOp::descriptor.format == DataFormat::Float16_b);
    static_assert(AOp::descriptor.shape.face_r_dim == 16);
    static_assert(AOp::descriptor.shape.face_c_dim == 16);
    static_assert(AOp::descriptor.shape.num_faces_r_dim == 2);
    static_assert(AOp::descriptor.shape.num_faces_c_dim == 1);
    static_assert(get_dataformat(tensor::a) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(tensor::a) == 16);
    static_assert(get_face_c_dim(tensor::a) == 16);
    static_assert(get_num_faces_r_dim(tensor::a) == 2);
    static_assert(get_num_faces_c_dim(tensor::a) == 1);
    (void)a.operand<AOp>();
}
)"};

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

// Tile getters remain usable without data-format metadata. A DFB bound to a compute kernel must
// have a format, so exercise its metadata-free constructor directly; the scratchpad is host-generated.
TEST_F(LLKOperandInterop, TileGettersWithoutMetadataUseDefaults) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 1024,
    }};
    spec.kernels[1].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
void kernel_main() {
    constexpr DFBBindingToken bare_dfb{0};
    static_assert(get_face_r_dim(bare_dfb) == 16);
    static_assert(get_face_c_dim(bare_dfb) == 16);
    static_assert(get_num_faces_r_dim(bare_dfb) == 2);
    static_assert(get_num_faces_c_dim(bare_dfb) == 2);
    static_assert(get_face_r_dim(scratch::pad) == 16);
    static_assert(get_face_c_dim(scratch::pad) == 16);
    static_assert(get_num_faces_r_dim(scratch::pad) == 2);
    static_assert(get_num_faces_c_dim(scratch::pad) == 2);
}
)"};

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, MetadataGettersDistinguishBindings) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.dataflow_buffers[0].data_format_metadata = tt::DataFormat::Float32;
    spec.dataflow_buffers[0].tile_format_metadata = Tile{{32, 16}};
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 1024,
        .data_format_metadata = tt::DataFormat::Bfp8_b,
        .tile_format_metadata = Tile{{8, 32}},
    }};
    spec.kernels[1].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});
    auto float_tensor = MakeL1ShardedTiledTensor("b", {32, 16});
    float_tensor.spec = TensorSpec(
        float_tensor.spec.logical_shape(),
        TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE, Tile{{32, 16}}), float_tensor.spec.memory_config()));
    spec.tensor_parameters = {MakeL1ShardedTiledTensor("a", {16, 32}), std::move(float_tensor)};
    BindTensorParameterToKernel(spec.kernels[1], "a", "a");
    BindTensorParameterToKernel(spec.kernels[1], "b", "b");
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
void kernel_main() {
    static_assert(get_dataformat(dfb::input_dfb) == DataFormat::Float32);
    static_assert(get_face_r_dim(dfb::input_dfb) == 16);
    static_assert(get_face_c_dim(dfb::input_dfb) == 16);
    static_assert(get_num_faces_r_dim(dfb::input_dfb) == 2);
    static_assert(get_num_faces_c_dim(dfb::input_dfb) == 1);
    static_assert(get_dataformat(scratch::pad) == DataFormat::Bfp8_b);
    static_assert(get_face_r_dim(scratch::pad) == 8);
    static_assert(get_face_c_dim(scratch::pad) == 16);
    static_assert(get_num_faces_r_dim(scratch::pad) == 1);
    static_assert(get_num_faces_c_dim(scratch::pad) == 2);
    static_assert(get_dataformat(tensor::a) == DataFormat::Float16_b);
    static_assert(get_face_r_dim(tensor::a) == 16);
    static_assert(get_face_c_dim(tensor::a) == 16);
    static_assert(get_num_faces_r_dim(tensor::a) == 1);
    static_assert(get_num_faces_c_dim(tensor::a) == 2);
    static_assert(get_dataformat(tensor::b) == DataFormat::Float32);
    static_assert(get_face_r_dim(tensor::b) == 16);
    static_assert(get_face_c_dim(tensor::b) == 16);
    static_assert(get_num_faces_r_dim(tensor::b) == 2);
    static_assert(get_num_faces_c_dim(tensor::b) == 1);
}
)"};

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, ScratchpadOperandCompilesInLlkDebugMode) {
    // A compute kernel in LLK debug mode compiles an LLK op on a Scratchpad operand, with the bounds check.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.kernels[1].advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/compute/common.h"
#include "api/compute/experimental/2_0/eltwise_binary.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/pack.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    using Op = LLKOperandFrom<scratch::pad>;
    compute_kernel_hw_startup(Op{0}, Op{0}, Op{0});
    ckernel::experimental::add_init(Op{0}, /*acc_to_dest=*/false);
    tile_regs_acquire();
    ckernel::experimental::add_tiles(pad.operand<Op>(), pad.operand<Op>(), 0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    ckernel::experimental::pack_tile(pad.operand<Op>(), 0, 0);
    tile_regs_release();
}
)"};
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 2 * 2048,
        .data_format_metadata = tt::DataFormat::Float16_b,
    }};
    spec.kernels[1].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, L1TensorOperandAtATileOffsetCompiles) {
    // A compute kernel in LLK debug mode makes an LLK operand that starts a number of tiles into a
    // LocalTensorAccessor's region.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.kernels[1].advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    spec.tensor_parameters = {MakeShardedTensorParameter("a", tt::tt_metal::Shape{1, 1, 64, 32}, {64, 32}, 1)};
    BindTensorParameterToKernel(spec.kernels[1], "a", "a");
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a);
    using AOp = LLKOperandFrom<tensor::a>;
    (void)a.operand<AOp>(TileOffset{1});
}
)"};

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, OperandAtABracedOffsetFailsToCompile) {
    // operand() takes a TileOffset spelled out at the call site: a bare braced offset does not compile.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.tensor_parameters = {MakeShardedTensorParameter("a", tt::tt_metal::Shape{1, 1, 64, 32}, {64, 32}, 1)};
    BindTensorParameterToKernel(spec.kernels[1], "a", "a");
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a);
    using AOp = LLKOperandFrom<tensor::a>;
    (void)a.operand<AOp>({1});
}
)"};

    EXPECT_ANY_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, OperandAtAnEmptyBracedOffsetFailsToCompile) {
    // operand() takes a TileOffset spelled out at the call site: an empty braced offset does not compile.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.tensor_parameters = {MakeShardedTensorParameter("a", tt::tt_metal::Shape{1, 1, 64, 32}, {64, 32}, 1)};
    BindTensorParameterToKernel(spec.kernels[1], "a", "a");
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a);
    using AOp = LLKOperandFrom<tensor::a>;
    (void)a.operand<AOp>({});
}
)"};

    EXPECT_ANY_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, ScratchpadOperandAtATileOffsetCompiles) {
    // A compute kernel in LLK debug mode makes an LLK operand that starts a number of tiles into a Scratchpad.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    ASSERT_TRUE(spec.kernels[1].is_compute_kernel());
    spec.kernels[1].advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    spec.kernels[1].source = KernelSpec::SourceCode{R"(
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    using PadOp = LLKOperandFrom<scratch::pad>;
    (void)pad.operand<PadOp>(TileOffset{1});
}
)"};
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 2 * 2048,
        .data_format_metadata = tt::DataFormat::Float16_b,
    }};
    spec.kernels[1].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

namespace CMAKE_UNIQUE_NAMESPACE {
// Test helper (not a public API): the source of a compute kernel that makes LLK operands, accesses elements and locks
// elements through a LocalTensorAccessor on binding "a" and a Scratchpad on binding "pad", both made with the bounds
// check `bounds_check_policy` (for example "BoundsCheckPolicy::Off").
std::string MakeBoundsCheckPolicySourcesKernelSource(const std::string& bounds_check_policy) {
    return R"(
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a, )" +
           bounds_check_policy + R"();
    Scratchpad<uint32_t> pad(scratch::pad, )" +
           bounds_check_policy + R"();
    using AOp = LLKOperandFrom<tensor::a>;
    using PadOp = LLKOperandFrom<scratch::pad>;
    (void)a.operand<AOp>(TileOffset{1});
    (void)pad.operand<PadOp>(TileOffset{1});
    auto a_lock = a.scoped_lock(0, 2);
    auto pad_lock = pad.scoped_lock(0, 2);
    a[0] = pad[1];
    pad[0] = a[1];
}
)";
}

// Test helper (not a public API): a ProgramSpec whose compute kernel, in LLK debug mode `llk_debug_mode`, runs
// `source` with a sharded TensorParameter "a" bound as "a" and a Float16_b scratchpad of 2 tiles bound as "pad".
ProgramSpec MakeBoundsCheckPolicySourcesProgramSpec(const std::string& source, LLKDebugMode llk_debug_mode) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.kernels[1].advanced_options.llk_debug_mode = llk_debug_mode;
    spec.tensor_parameters = {MakeShardedTensorParameter("a", tt::tt_metal::Shape{1, 1, 64, 32}, {64, 32}, 1)};
    BindTensorParameterToKernel(spec.kernels[1], "a", "a");
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"pad"},
        .size_per_node = 2 * 2048,
        .data_format_metadata = tt::DataFormat::Float16_b,
    }};
    spec.kernels[1].scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});
    spec.kernels[1].source = KernelSpec::SourceCode{source};
    return spec;
}

TEST_F(LLKOperandInterop, SourcesWithEachBoundsCheckPolicyCompile) {
    // A compute kernel in LLK debug mode makes a LocalTensorAccessor and a Scratchpad with each BoundsCheckPolicy, and
    // uses their LLK operands and elements.
    for (const std::string bounds_check_policy : {"BoundsCheckPolicy::Default", "BoundsCheckPolicy::Off"}) {
        SCOPED_TRACE(bounds_check_policy);
        const ProgramSpec spec = MakeBoundsCheckPolicySourcesProgramSpec(
            MakeBoundsCheckPolicySourcesKernelSource(bounds_check_policy), LLKDebugMode::ENABLE);
        ASSERT_TRUE(spec.kernels[1].is_compute_kernel());

        EXPECT_NO_THROW(Program(*mesh_device_, spec));
    }
}

TEST_F(LLKOperandInterop, SourcesWithEachBoundsCheckPolicyCompileOutsideLlkDebugMode) {
    // A compute kernel with llk_debug_mode DISABLE still compiles a LocalTensorAccessor and a Scratchpad made with each
    // BoundsCheckPolicy.
    for (const std::string bounds_check_policy : {"BoundsCheckPolicy::Default", "BoundsCheckPolicy::Off"}) {
        SCOPED_TRACE(bounds_check_policy);
        const ProgramSpec spec = MakeBoundsCheckPolicySourcesProgramSpec(
            MakeBoundsCheckPolicySourcesKernelSource(bounds_check_policy), LLKDebugMode::DISABLE);
        ASSERT_TRUE(spec.kernels[1].is_compute_kernel());

        EXPECT_NO_THROW(Program(*mesh_device_, spec));
    }
}

TEST_F(LLKOperandInterop, OperandWithABoundsCheckPolicyFailsToCompile) {
    // An LLK operand takes the bounds check of its source: operand() does not take a BoundsCheckPolicy.
    for (const std::string operand_call :
         {"a.operand<AOp>(TileOffset{0}, BoundsCheckPolicy::Off)",
          "pad.operand<PadOp>(TileOffset{0}, BoundsCheckPolicy::Off)"}) {
        SCOPED_TRACE(operand_call);
        const ProgramSpec spec = MakeBoundsCheckPolicySourcesProgramSpec(
            R"(
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a);
    Scratchpad<uint32_t> pad(scratch::pad);
    using AOp = LLKOperandFrom<tensor::a>;
    using PadOp = LLKOperandFrom<scratch::pad>;
    (void)a;
    (void)pad;
    (void))" + operand_call +
                R"(;
}
)",
            LLKDebugMode::DISABLE);

        EXPECT_THAT(
            [&] { Program(*mesh_device_, spec); },
            ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr("no matching function")));
    }
}

TEST_F(LLKOperandInterop, SourceWithANonBoundsCheckPolicyArgumentFailsToCompile) {
    // The second constructor argument of a LocalTensorAccessor or a Scratchpad must be a BoundsCheckPolicy.
    for (const std::string declaration :
         {"LocalTensorAccessor<uint32_t> a(tensor::a, true)", "Scratchpad<uint32_t> pad(scratch::pad, 1)"}) {
        SCOPED_TRACE(declaration);
        const ProgramSpec spec = MakeBoundsCheckPolicySourcesProgramSpec(
            R"(
#include "api/scratchpad.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    )" + declaration +
                R"(;
}
)",
            LLKDebugMode::DISABLE);

        EXPECT_THAT(
            [&] { Program(*mesh_device_, spec); },
            ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr("no matching function")));
    }
}

// Test helper (not a public API): the source of a compute kernel that evaluates `expression` with a LocalTensorAccessor
// "a" on binding "a", a Scratchpad "pad" on binding "pad", and their LLK operands "a_op" and "pad_op".
std::string MakeCheckMemoryAccessKernelSource(const std::string& expression) {
    return R"(
#include <type_traits>
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a);
    Scratchpad<uint32_t> pad(scratch::pad);
    using AOp = LLKOperandFrom<tensor::a>;
    using PadOp = LLKOperandFrom<scratch::pad>;
    const AOp a_op = a.operand<AOp>();
    const PadOp pad_op = pad.operand<PadOp>();
    (void)a;
    (void)pad;
    (void)a_op;
    (void)pad_op;
    (void)()" +
           expression + R"();
}
)";
}

TEST_F(LLKOperandInterop, CheckMemoryAccessWithATypedOffsetCompiles) {
    // check_memory_access takes an ElementOffset or a ByteOffset on a LocalTensorAccessor or a Scratchpad, and a
    // TileOffset on an LLK operand, with an optional extent that may be 0. It is declared in and out of LLK debug mode.
    for (const LLKDebugMode llk_debug_mode : {LLKDebugMode::ENABLE, LLKDebugMode::DISABLE}) {
        for (const std::string expression : {
                 "check_memory_access(a, ElementOffset{0})",
                 "check_memory_access(a, ElementOffset{1}, 4)",
                 "check_memory_access(a, ElementOffset{1}, 0)",
                 "check_memory_access(a, ByteOffset{4}, 16)",
                 "check_memory_access(a, ByteOffset{4}, 0)",
                 "check_memory_access(pad, ElementOffset{0})",
                 "check_memory_access(pad, ElementOffset{1}, 4)",
                 "check_memory_access(pad, ElementOffset{1}, 0)",
                 "check_memory_access(pad, ByteOffset{4}, 16)",
                 "check_memory_access(pad, ByteOffset{4}, 0)",
                 "check_memory_access(a_op, TileOffset{0})",
                 "check_memory_access(a_op, TileOffset{0}, 2)",
                 "check_memory_access(pad_op, TileOffset{1})",
                 "check_memory_access(pad_op, TileOffset{0}, 0)",
                 "check_memory_access(AOp{a_op.l1_address}, TileOffset{0}, 2)",
             }) {
            SCOPED_TRACE(expression);
            const ProgramSpec spec =
                MakeBoundsCheckPolicySourcesProgramSpec(MakeCheckMemoryAccessKernelSource(expression), llk_debug_mode);
            ASSERT_TRUE(spec.kernels[1].is_compute_kernel());

            EXPECT_NO_THROW(Program(*mesh_device_, spec));
        }
    }
}

TEST_F(LLKOperandInterop, CheckMemoryAccessReturnsAnAccessValidity) {
    // check_memory_access returns an AccessValidity on each source and on an LLK operand.
    const ProgramSpec spec = MakeBoundsCheckPolicySourcesProgramSpec(
        MakeCheckMemoryAccessKernelSource(
            "[&] {"
            "    static_assert(std::is_same_v<decltype(check_memory_access(a, ElementOffset{0})), AccessValidity>);"
            "    static_assert(std::is_same_v<decltype(check_memory_access(pad, ByteOffset{0})), AccessValidity>);"
            "    static_assert(std::is_same_v<decltype(check_memory_access(a_op, TileOffset{0})), AccessValidity>);"
            "    return check_memory_access(pad_op, TileOffset{0}) != AccessValidity::Invalid;"
            "}()"),
        LLKDebugMode::ENABLE);

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(LLKOperandInterop, CheckMemoryAccessWithoutATypedOffsetFailsToCompile) {
    // check_memory_access takes an offset spelled out at the call site, in a unit its first argument knows: a bare
    // integer, a braced offset, a TileOffset on a LocalTensorAccessor or a Scratchpad (they do not know a tile's size)
    // and an ElementOffset or a ByteOffset on an LLK operand do not compile.
    for (const std::string expression : {
             "check_memory_access(a, 0u)",
             "check_memory_access(pad, 0u)",
             "check_memory_access(a_op, 0u)",
             "check_memory_access(a, {1})",
             "check_memory_access(pad, {1})",
             "check_memory_access(a_op, {1})",
             "check_memory_access(a, {})",
             "check_memory_access(a_op, {})",
             "check_memory_access(a, TileOffset{0})",
             "check_memory_access(pad, TileOffset{0})",
             "check_memory_access(a_op, ElementOffset{0})",
             "check_memory_access(a_op, ByteOffset{0})",
         }) {
        SCOPED_TRACE(expression);
        const ProgramSpec spec = MakeBoundsCheckPolicySourcesProgramSpec(
            MakeCheckMemoryAccessKernelSource(expression), LLKDebugMode::ENABLE);

        // The call is found but rejected: a name that is not declared at all would also fail to compile.
        EXPECT_THAT(
            [&] { Program(*mesh_device_, spec); },
            ::testing::ThrowsMessage<std::exception>(::testing::AllOf(
                ::testing::HasSubstr("check_memory_access"),
                ::testing::Not(::testing::HasSubstr("was not declared")))));
    }
}

TEST_F(LLKOperandInterop, LlkOpsThatTakeAnOperandsBaseAddressCompile) {
    // The LLK ops that hand an operand's base address to the LLK, and check the tiles they read or write themselves,
    // compile on LocalTensorAccessor and Scratchpad operands, in and out of LLK debug mode.
    const std::string source = R"(
#include "api/compute/common.h"
#include "api/compute/experimental/2_0/bcast.h"
#include "api/compute/experimental/2_0/compressed_custom_mm.h"
#include "api/compute/experimental/2_0/custom_mm.h"
#include "api/compute/experimental/2_0/custom_mm_reuse_dest_srcb.h"
#include "api/compute/experimental/2_0/generic_moe_gate.h"
#include "api/compute/experimental/2_0/hadamard.h"
#include "api/compute/experimental/2_0/matmul.h"
#include "api/compute/experimental/2_0/pack_untilize.h"
#include "api/compute/experimental/2_0/tilize.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "api/tensor/local_tensor_accessor.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a);
    Scratchpad<uint32_t> pad(scratch::pad);
    using AOp = LLKOperandFrom<tensor::a>;
    using PadOp = LLKOperandFrom<scratch::pad>;
    const AOp a_op = a.operand<AOp>();
    const PadOp pad_op = pad.operand<PadOp>();
    ckernel::experimental::matmul_tiles(a_op, pad_op, 0, 1, 0);
    ckernel::experimental::matmul_block(a_op, pad_op, 0, 0, 0, /*ct_dim=*/1, /*rt_dim=*/1, /*kt_dim=*/1);
    ckernel::custom_mm_block(a_op, pad_op, 0, 0, 0, /*kt_dim=*/2);
    ckernel::custom_mm_block(0u, pad_op, 0, 0, 0, /*kt_dim=*/2);
    ckernel::custom_mm_reuse_dest_srcb_block<8>(pad_op, 0, 0, 0, /*kt_dim=*/1, /*nt_dim=*/1, /*in1_k_stride=*/1);
    ckernel::compressed_custom_mm_block(a_op, pad_op, 0, 0, /*kt_dim=*/2);
    ckernel::compressed_custom_mm_block(0u, pad_op, 0, 0, /*kt_dim=*/2);
    ckernel::experimental::pack_untilize_block<1>(a_op, pad_op);
    ckernel::experimental::pack_untilize_dest_block<1>(pad_op);
    ckernel::experimental::tilize_block(a_op, 1, pad_op);
    ckernel::experimental::unary_bcast_tile<BroadcastType::ROW>(a_op, 0);
    // Hadamard takes one 16x16 face, which no source here makes, so its operand comes from a raw L1 address.
    const ckernel::experimental::LLKOperand<DataFormat::Float16_b, TensorShape{16, 16, 1, 1}> h16{a_op.l1_address};
    ckernel::hadamard_h128_init(0, h16, 16);
    ckernel::hadamard_h128_init_short(0, h16, 16);
    ckernel::generic_moe_gate(0, a_op, 0, 0);
}
)";
    for (const LLKDebugMode llk_debug_mode : {LLKDebugMode::ENABLE, LLKDebugMode::DISABLE}) {
        SCOPED_TRACE(llk_debug_mode == LLKDebugMode::ENABLE ? "LLK debug mode" : "no LLK debug mode");
        const ProgramSpec spec = MakeBoundsCheckPolicySourcesProgramSpec(source, llk_debug_mode);
        ASSERT_TRUE(spec.kernels[1].is_compute_kernel());

        EXPECT_NO_THROW(Program(*mesh_device_, spec));
    }
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
