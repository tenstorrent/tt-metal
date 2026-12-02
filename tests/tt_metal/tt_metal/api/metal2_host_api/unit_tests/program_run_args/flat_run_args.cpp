// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Typed arg buffers (PROTOTYPE): ArgLayout, KernelArgs and ArgSchema, through Program::set_program_run_args and
// Program::update_program_run_args. Values written through arg IDs must land in the kernel's arg buffers exactly where
// the kernel reads them.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <bit>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/arg_schema.hpp>
#include <tt-metalium/workload/run_args/kernel_args.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace flat_run_args_test {

using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramRunArgsTestGen1;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

const NodeCoord kNodeA{0, 0};
const NodeCoord kNodeB{1, 0};
const NodeRangeSet kNodes{NodeRange{kNodeA, kNodeB}};

ProgramSpec MakeSpec(const KernelSpec::RuntimeArgSchema& schema) {
    auto kernel = MakeMinimalGen1DMKernel("dm_kernel");
    kernel.runtime_arg_schema = schema;
    ProgramSpec spec;
    spec.name = "kernel_args";
    spec.kernels = {kernel};
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", kNodes, {"dm_kernel"})};
    return spec;
}

// Untyped: RTAs [a, x0, x1, x2] (4 words), CRTAs [c, e].
KernelSpec::RuntimeArgSchema UntypedSchema() {
    return {
        .runtime_arg_names = {"a"},
        .common_runtime_arg_names = {"c", "e"},
        .runtime_array_args = {{.name = "x", .size = 3}},
    };
}

// Typed: RTAs f (float, word 0), big (uint64_t, words 1-2), i (int32_t, word 3), then array y (2, words 4-5).
// CRTAs d (float, word 0), n (uint32_t, word 1).
KernelSpec::RuntimeArgSchema TypedSchema() {
    return {
        .runtime_arg_names = {"f", "big", "i"},
        .common_runtime_arg_names = {"d", "n"},
        .runtime_array_args = {{.name = "y", .size = 2}},
        .runtime_arg_types = {ArgType::F32, ArgType::U64, ArgType::I32},
        .common_runtime_arg_types = {ArgType::F32, ArgType::U32},
    };
}

ProgramRunArgs Wrap(KernelRunArgs args) {
    ProgramRunArgs params;
    params.kernel_run_args.push_back(std::move(args));
    return params;
}

std::vector<uint32_t> RtaWords(const Program& program, const NodeCoord& node) {
    const auto& rta = program.impl().get_kernel_by_spec_name("dm_kernel")->runtime_args_data(node);
    return {rta.data(), rta.data() + rta.size()};
}

std::vector<uint32_t> CrtaWords(const Program& program) {
    const auto& crta = program.impl().get_kernel_by_spec_name("dm_kernel")->common_runtime_args_data();
    return {crta.data(), crta.data() + crta.size()};
}

// Untyped args with every value offset by `base`.
KernelRunArgs MakeUntypedArgs(const std::shared_ptr<const ArgLayout>& layout, uint32_t base) {
    KernelRunArgs kra{.kernel = KernelSpecName{"dm_kernel"}};
    KernelArgs& args = kra.args.emplace(layout, kNodes);
    const auto a = layout->rta<uint32_t>("a");
    const auto x = layout->rta_array("x");
    const std::vector<uint32_t> xa{base + 10, base + 11, base + 12};
    const std::vector<uint32_t> xb{base + 20, base + 21, base + 22};
    args.set(kNodeB, a, base + 2);  // any order
    args.set(kNodeA, a, base + 1);
    args.set(kNodeA, x, xa);
    args.set(kNodeB, x, xb);
    args.set(layout->crta<uint32_t>("c"), base + 50);
    args.set(layout->crta<uint32_t>("e"), base + 51);
    return kra;
}

void ExpectUntypedWithBase(const Program& program, uint32_t base) {
    EXPECT_THAT(RtaWords(program, kNodeA), ElementsAre(base + 1, base + 10, base + 11, base + 12));
    EXPECT_THAT(RtaWords(program, kNodeB), ElementsAre(base + 2, base + 20, base + 21, base + 22));
    EXPECT_THAT(CrtaWords(program), ElementsAre(base + 50, base + 51));
}

// ============================================================================
// Layout
// ============================================================================

TEST(ArgLayoutTest, CPU_TypedScalarsThenArrays) {
    const ArgLayout layout = ArgLayout::from_schema(TypedSchema());
    EXPECT_EQ(layout.per_node().words, 6u);
    EXPECT_EQ(layout.rta<float>("f").word_offset, 0u);
    EXPECT_EQ(layout.rta<uint64_t>("big").word_offset, 1u);
    EXPECT_EQ(layout.rta<int32_t>("i").word_offset, 3u);
    EXPECT_EQ(layout.rta_array("y").word_offset, 4u);
    EXPECT_EQ(layout.common().words, 2u);
    EXPECT_EQ(layout.crta<uint32_t>("n").word_offset, 1u);
}

TEST(ArgLayoutTest, CPU_WrongTypeOrNameFails) {
    const ArgLayout layout = ArgLayout::from_schema(TypedSchema());
    EXPECT_THAT(
        [&] { (void)layout.rta<uint32_t>("f"); },
        ThrowsMessage<std::runtime_error>(HasSubstr("declared F32, but is used as U32")));
    EXPECT_THAT(
        [&] { (void)layout.rta<float>("nope"); },
        ThrowsMessage<std::runtime_error>(HasSubstr("No runtime arg 'nope'")));
}

TEST(ArgLayoutTest, CPU_TypeCountMustMatchNames) {
    KernelSpec::RuntimeArgSchema schema = TypedSchema();
    schema.runtime_arg_types.pop_back();
    EXPECT_THAT(
        [&] { (void)ArgLayout::from_schema(schema); },
        ThrowsMessage<std::runtime_error>(HasSubstr("lists 2 types for 3 scalar args")));
}

TEST(KernelArgsTest, CPU_NodeOutsideTheSetFails) {
    const auto layout = std::make_shared<const ArgLayout>(ArgLayout::from_schema(UntypedSchema()));
    KernelArgs args(layout, kNodes);
    EXPECT_THAT(
        [&] { args.set(NodeCoord{2, 0}, layout->rta<uint32_t>("a"), 1u); },
        ThrowsMessage<std::runtime_error>(HasSubstr("is not one of this KernelArgs' nodes")));
}

// ============================================================================
// Program::set_program_run_args / update_program_run_args
// ============================================================================

TEST_F(ProgramRunArgsTestGen1, CPU_KernelArgsLandInNamedSection) {
    Program program(*mesh_device_, MakeSpec(UntypedSchema()));
    const auto layout = std::make_shared<const ArgLayout>(ArgLayout::from_schema(UntypedSchema()));

    program.set_program_run_args(Wrap(MakeUntypedArgs(layout, 0)));  // first call: allocates
    ExpectUntypedWithBase(program, 0);

    program.set_program_run_args(Wrap(MakeUntypedArgs(layout, 1000)));  // fast path: in place
    ExpectUntypedWithBase(program, 1000);
}

TEST_F(ProgramRunArgsTestGen1, CPU_KernelArgsMatchNamed) {
    Program program(*mesh_device_, MakeSpec(UntypedSchema()));
    KernelRunArgs kra{.kernel = KernelSpecName{"dm_kernel"}};
    kra.runtime_arg_values["a"][kNodeA] = 1;
    kra.runtime_arg_values["a"][kNodeB] = 2;
    kra.runtime_array_arg_values["x"][kNodeA] = {10, 11, 12};
    kra.runtime_array_arg_values["x"][kNodeB] = {20, 21, 22};
    kra.common_runtime_arg_values["c"] = 50;
    kra.common_runtime_arg_values["e"] = 51;
    program.set_program_run_args(Wrap(kra));
    ExpectUntypedWithBase(program, 0);
}

TEST_F(ProgramRunArgsTestGen1, CPU_UpdateCopiesOnlyWrittenNodes) {
    Program program(*mesh_device_, MakeSpec(UntypedSchema()));
    const auto layout = std::make_shared<const ArgLayout>(ArgLayout::from_schema(UntypedSchema()));
    program.set_program_run_args(Wrap(MakeUntypedArgs(layout, 0)));

    // A fresh KernelArgs with only node B written: node A and the common args keep their values.
    KernelRunArgs update{.kernel = KernelSpecName{"dm_kernel"}};
    KernelArgs& args = update.args.emplace(layout, kNodes);
    args.set(kNodeB, layout->rta<uint32_t>("a"), 7u);
    program.update_program_run_args(Wrap(update));
    EXPECT_THAT(RtaWords(program, kNodeA), ElementsAre(1u, 10u, 11u, 12u));
    EXPECT_THAT(RtaWords(program, kNodeB), ElementsAre(7u, 0u, 0u, 0u));  // a written node's whole buffer
    EXPECT_THAT(CrtaWords(program), ElementsAre(50u, 51u));

    // After clear_dirty, only what is written next is copied.
    args.clear_dirty();
    args.set(layout->crta<uint32_t>("e"), 61u);
    program.update_program_run_args(Wrap(update));
    EXPECT_THAT(RtaWords(program, kNodeB), ElementsAre(7u, 0u, 0u, 0u));
    EXPECT_THAT(CrtaWords(program), ElementsAre(0u, 61u));
}

TEST_F(ProgramRunArgsTestGen1, CPU_TypedArgsLandAsTheKernelReadsThem) {
    Program program(*mesh_device_, MakeSpec(TypedSchema()));
    const auto layout = std::make_shared<const ArgLayout>(ArgLayout::from_schema(TypedSchema()));
    KernelRunArgs kra{.kernel = KernelSpecName{"dm_kernel"}};
    KernelArgs& args = kra.args.emplace(layout, kNodes);
    const auto f = layout->rta<float>("f");
    const auto big = layout->rta<uint64_t>("big");
    const auto i = layout->rta<int32_t>("i");
    const auto y = layout->rta_array("y");
    for (const NodeCoord& node : {kNodeA, kNodeB}) {
        args.set(node, f, 1.5f);
        args.set(node, big, 0x0000000500000007ull);
        args.set(node, i, -2);
        args.set(node, y, std::vector<uint32_t>{8, 9});
    }
    args.set(layout->crta<float>("d"), -0.25f);
    args.set(layout->crta<uint32_t>("n"), 3u);
    program.set_program_run_args(Wrap(kra));

    EXPECT_THAT(
        RtaWords(program, kNodeA),
        ElementsAre(std::bit_cast<uint32_t>(1.5f), 7u, 5u, std::bit_cast<uint32_t>(int32_t{-2}), 8u, 9u));
    EXPECT_THAT(CrtaWords(program), ElementsAre(std::bit_cast<uint32_t>(-0.25f), 3u));
}

// ============================================================================
// Validation
// ============================================================================

TEST_F(ProgramRunArgsTestGen1, CPU_TypedArgByNameFails) {
    Program program(*mesh_device_, MakeSpec(TypedSchema()));
    KernelRunArgs kra{.kernel = KernelSpecName{"dm_kernel"}};
    kra.runtime_arg_values["f"][kNodeA] = 1;
    kra.runtime_arg_values["f"][kNodeB] = 1;
    EXPECT_THAT(
        [&] { program.set_program_run_args(Wrap(kra), ValidationMode::SKIP); },
        ThrowsMessage<std::runtime_error>(HasSubstr("must be set through KernelArgs")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_LayoutOfAnotherSchemaFailsEvenWithoutValidation) {
    Program program(*mesh_device_, MakeSpec(UntypedSchema()));
    const auto layout = std::make_shared<const ArgLayout>(ArgLayout::from_schema(TypedSchema()));
    KernelRunArgs kra{.kernel = KernelSpecName{"dm_kernel"}};
    kra.args.emplace(layout, kNodes);
    EXPECT_THAT(
        [&] { program.set_program_run_args(Wrap(kra), ValidationMode::SKIP); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Was the ArgLayout built from this kernel's schema?")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_UnsetArgIsReportedByName) {
    Program program(*mesh_device_, MakeSpec(UntypedSchema()));
    const auto layout = std::make_shared<const ArgLayout>(ArgLayout::from_schema(UntypedSchema()));
    KernelRunArgs kra{.kernel = KernelSpecName{"dm_kernel"}};
    KernelArgs& args = kra.args.emplace(layout, kNodes);
    args.set(kNodeA, layout->rta<uint32_t>("a"), 1u);
    args.set(kNodeB, layout->rta<uint32_t>("a"), 2u);
    args.set(kNodeA, layout->rta_array("x"), std::vector<uint32_t>{1, 2, 3});  // node B's array is left unset
    args.set(layout->crta<uint32_t>("c"), 1u);
    args.set(layout->crta<uint32_t>("e"), 1u);
    EXPECT_THAT(
        [&] { program.set_program_run_args(Wrap(kra)); },
        ThrowsMessage<std::runtime_error>(HasSubstr("runtime arg 'x' was never set")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_KernelArgsAndNamedTogetherFail) {
    Program program(*mesh_device_, MakeSpec(UntypedSchema()));
    const auto layout = std::make_shared<const ArgLayout>(ArgLayout::from_schema(UntypedSchema()));
    KernelRunArgs kra = MakeUntypedArgs(layout, 0);
    kra.runtime_arg_values["a"][kNodeA] = 1;
    EXPECT_THAT(
        [&] { program.set_program_run_args(Wrap(kra)); },
        ThrowsMessage<std::runtime_error>(HasSubstr("both through KernelArgs and by name")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_PerNodeOnlyLayoutWithNamedCommonArgs) {
    Program program(*mesh_device_, MakeSpec(UntypedSchema()));
    const auto layout = std::make_shared<const ArgLayout>(ArgLayout::per_node_only(UntypedSchema()));
    KernelRunArgs kra{.kernel = KernelSpecName{"dm_kernel"}};
    KernelArgs& args = kra.args.emplace(layout, kNodes);
    for (const NodeCoord& node : {kNodeA, kNodeB}) {
        args.set(node, layout->rta<uint32_t>("a"), 4u);
        args.set(node, layout->rta_array("x"), std::vector<uint32_t>{5, 6, 7});
    }
    kra.common_runtime_arg_values["c"] = 50;
    kra.common_runtime_arg_values["e"] = 51;
    program.set_program_run_args(Wrap(kra));
    EXPECT_THAT(RtaWords(program, kNodeB), ElementsAre(4u, 5u, 6u, 7u));
    EXPECT_THAT(CrtaWords(program), ElementsAre(50u, 51u));
}

// ============================================================================
// ArgSchema
// ============================================================================

TEST(ArgSchemaTest, CPU_CompileTimeIdsMatchTheLayout) {
    constexpr ArgSchema<Rta<"f", float>, Rta<"big", uint64_t>, Rta<"i", int32_t>, Crta<"d", float>, Crta<"n", uint32_t>>
        schema{};
    static_assert(schema.num_rtas == 3 && schema.num_crtas == 2);
    static_assert(schema.rta<"f">().word_offset == 0);
    static_assert(schema.rta<"big">().word_offset == 1);
    static_assert(schema.rta<"i">().word_offset == 3);
    static_assert(std::is_same_v<decltype(schema.rta<"big">()), RtaId<uint64_t>>);
    static_assert(schema.crta<"n">().word_offset == 1);

    const ArgLayout& layout = *schema.layout();
    EXPECT_EQ(layout.rta<uint64_t>("big").word_offset, schema.rta<"big">().word_offset);
    EXPECT_EQ(layout.rta<int32_t>("i").word_offset, schema.rta<"i">().word_offset);
    EXPECT_EQ(layout.crta<uint32_t>("n").word_offset, schema.crta<"n">().word_offset);
    EXPECT_THAT(schema.rta_names(), ElementsAre("f", "big", "i"));
    EXPECT_THAT(schema.rta_types(), ElementsAre(ArgType::F32, ArgType::U64, ArgType::I32));
}

TEST(ArgSchemaTest, CPU_AllUint32SchemaHasNoTypes) {
    constexpr ArgSchema<Rta<"num_pages", uint32_t>, Rta<"start_id", uint32_t>> schema{};
    EXPECT_TRUE(schema.rta_types().empty());  // keeps today's header and compile hash
    EXPECT_TRUE(schema.layout()->per_node().covered);
    EXPECT_FALSE(schema.layout()->common().covered);  // common args stay name-keyed
}

TEST(ArgSchemaTest, CPU_SetNodeWritesInSchemaOrder) {
    constexpr ArgSchema<Rta<"num_pages", uint32_t>, Rta<"start_id", uint32_t>> schema{};
    KernelArgs args(schema.layout(), kNodes);
    schema.set_node(args, kNodeB, 8, std::size_t{16});
    EXPECT_THAT(args.rta_words(args.index_of(kNodeB)), ElementsAre(8u, 16u));
    EXPECT_FALSE(args.first_unwritten_rta_word(args.index_of(kNodeB)).has_value());
    EXPECT_TRUE(args.first_unwritten_rta_word(args.index_of(kNodeA)).has_value());
}

}  // namespace flat_run_args_test
}  // namespace tt::tt_metal::experimental
