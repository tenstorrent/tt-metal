// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Flat run args (PROTOTYPE): KernelRunArgs::flat_rta_nodes / flat_rta_values / flat_crta_values, and ArgSchema.
// Flat rows must land in the kernel's arg buffers exactly where the name-keyed tables put the same values.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/arg_schema.hpp>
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

// One DM kernel on kNodeA and kNodeB:
//   RTAs:  scalar "a", array "x" (3)  -> per-node named section [a, x0, x1, x2] (W = 4)
//   CRTAs: scalars "c", "e"           -> named CRTA section [c, e]
ProgramSpec MakeSpec() {
    auto kernel = MakeMinimalGen1DMKernel("dm_kernel");
    kernel.runtime_arg_schema = {
        .runtime_arg_names = {"a"},
        .common_runtime_arg_names = {"c", "e"},
        .runtime_array_args = {{.name = "x", .size = 3}},
    };
    ProgramSpec spec;
    spec.name = "flat_run_args";
    spec.kernels = {kernel};
    spec.work_units = std::vector<WorkUnitSpec>{
        MakeMinimalWorkUnit("work_unit", NodeRangeSet{NodeRange{kNodeA, kNodeB}}, {"dm_kernel"})};
    return spec;
}

ProgramRunArgs::KernelRunArgs MakeFlatArgs(uint32_t base) {
    ProgramRunArgs::KernelRunArgs args{.kernel = KernelSpecName{"dm_kernel"}};
    args.flat_rta_nodes = {kNodeB, kNodeA};  // any order
    args.flat_rta_values = {base + 2, base + 20, base + 21, base + 22, base + 1, base + 10, base + 11, base + 12};
    args.flat_crta_values = {base + 50, base + 51};
    return args;
}

ProgramRunArgs Wrap(ProgramRunArgs::KernelRunArgs args) {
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

void ExpectArgsWithBase(const Program& program, uint32_t base) {
    EXPECT_THAT(RtaWords(program, kNodeA), ElementsAre(base + 1, base + 10, base + 11, base + 12));
    EXPECT_THAT(RtaWords(program, kNodeB), ElementsAre(base + 2, base + 20, base + 21, base + 22));
    EXPECT_THAT(CrtaWords(program), ElementsAre(base + 50, base + 51));
}

TEST_F(ProgramRunArgsTestGen1, CPU_FlatRowsLandInNamedSection) {
    Program program(*mesh_device_, MakeSpec());

    program.set_program_run_args(Wrap(MakeFlatArgs(0)));  // first call: allocates
    ExpectArgsWithBase(program, 0);

    program.set_program_run_args(Wrap(MakeFlatArgs(1000)));  // fast path: in place
    ExpectArgsWithBase(program, 1000);
}

TEST_F(ProgramRunArgsTestGen1, CPU_FlatMatchesNamed) {
    Program named(*mesh_device_, MakeSpec());
    ProgramRunArgs::KernelRunArgs args{.kernel = KernelSpecName{"dm_kernel"}};
    args.runtime_arg_values["a"][kNodeA] = 1;
    args.runtime_arg_values["a"][kNodeB] = 2;
    args.runtime_array_arg_values["x"][kNodeA] = {10, 11, 12};
    args.runtime_array_arg_values["x"][kNodeB] = {20, 21, 22};
    args.common_runtime_arg_values["c"] = 50;
    args.common_runtime_arg_values["e"] = 51;
    named.set_program_run_args(Wrap(args));
    ExpectArgsWithBase(named, 0);
}

TEST_F(ProgramRunArgsTestGen1, CPU_FlatUpdateSubsetOfNodes) {
    Program program(*mesh_device_, MakeSpec());
    program.set_program_run_args(Wrap(MakeFlatArgs(0)));

    ProgramRunArgs::KernelRunArgs update{.kernel = KernelSpecName{"dm_kernel"}};
    update.flat_rta_nodes = {kNodeB};
    update.flat_rta_values = {7, 8, 9, 10};
    program.update_program_run_args(Wrap(update));

    EXPECT_THAT(RtaWords(program, kNodeA), ElementsAre(1u, 10u, 11u, 12u));  // untouched
    EXPECT_THAT(RtaWords(program, kNodeB), ElementsAre(7u, 8u, 9u, 10u));
    EXPECT_THAT(CrtaWords(program), ElementsAre(50u, 51u));  // untouched

    ProgramRunArgs::KernelRunArgs crta_update{.kernel = KernelSpecName{"dm_kernel"}};
    crta_update.flat_crta_values = {60, 61};
    program.update_program_run_args(Wrap(crta_update));
    EXPECT_THAT(CrtaWords(program), ElementsAre(60u, 61u));
}

TEST_F(ProgramRunArgsTestGen1, CPU_FlatMixedWithNamedCrtas) {
    // Flat per-node rows with name-keyed common args.
    Program program(*mesh_device_, MakeSpec());
    auto args = MakeFlatArgs(0);
    args.flat_crta_values.clear();
    args.common_runtime_arg_values["c"] = 50;
    args.common_runtime_arg_values["e"] = 51;
    program.set_program_run_args(Wrap(args));
    ExpectArgsWithBase(program, 0);
}

TEST_F(ProgramRunArgsTestGen1, CPU_FlatWrongRowSizeFailsEvenWithoutValidation) {
    Program program(*mesh_device_, MakeSpec());
    auto args = MakeFlatArgs(0);
    args.flat_rta_values.pop_back();
    EXPECT_THAT(
        [&] { program.set_program_run_args(Wrap(args), ValidationMode::SKIP); },
        ThrowsMessage<std::runtime_error>(HasSubstr("each node's row is 4 words")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_FlatWrongCrtaSizeFails) {
    Program program(*mesh_device_, MakeSpec());
    auto args = MakeFlatArgs(0);
    args.flat_crta_values.push_back(99);
    EXPECT_THAT(
        [&] { program.set_program_run_args(Wrap(args), ValidationMode::SKIP); },
        ThrowsMessage<std::runtime_error>(HasSubstr("the named CRTA section is 2 words")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_FlatMissingNodeFails) {
    Program program(*mesh_device_, MakeSpec());
    auto args = MakeFlatArgs(0);
    args.flat_rta_nodes = {kNodeA};
    args.flat_rta_values = {1, 10, 11, 12};
    EXPECT_THAT(
        [&] { program.set_program_run_args(Wrap(args)); },
        ThrowsMessage<std::runtime_error>(HasSubstr("runs on 2 nodes, but flat RTAs were given for 1")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_FlatAndNamedRtasTogetherFail) {
    Program program(*mesh_device_, MakeSpec());
    auto args = MakeFlatArgs(0);
    args.runtime_arg_values["a"][kNodeA] = 1;
    EXPECT_THAT(
        [&] { program.set_program_run_args(Wrap(args)); },
        ThrowsMessage<std::runtime_error>(HasSubstr("both flat (flat_rta_values) and by name")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_FlatDuplicateNodeFails) {
    Program program(*mesh_device_, MakeSpec());
    auto args = MakeFlatArgs(0);
    args.flat_rta_nodes = {kNodeA, kNodeA};
    EXPECT_THAT(
        [&] { program.set_program_run_args(Wrap(args)); }, ThrowsMessage<std::runtime_error>(HasSubstr("twice")));
}

// ============================================================================
// ArgSchema
// ============================================================================

TEST(ArgSchemaTest, CPU_SlotsNamesAndRows) {
    constexpr ArgSchema<"num_pages", "start_id"> schema{};
    static_assert(schema.size == 2);
    static_assert(schema.slot<"num_pages">() == 0);
    static_assert(schema.slot<"start_id">() == 1);
    EXPECT_THAT(schema.names(), ElementsAre("num_pages", "start_id"));

    ProgramRunArgs::KernelRunArgs args{.kernel = KernelSpecName{"k"}};
    schema.reserve_rows(args, 2);
    schema.add_row(args, kNodeA, 8u, 0u);
    schema.add_row(args, kNodeB, 7, -1);
    EXPECT_THAT(args.flat_rta_nodes, ElementsAre(kNodeA, kNodeB));
    EXPECT_THAT(args.flat_rta_values, ElementsAre(8u, 0u, 7u, 0xFFFFFFFFu));

    schema.set_common(args, 3u, 4u);
    EXPECT_THAT(args.flat_crta_values, ElementsAre(3u, 4u));
}

}  // namespace flat_run_args_test
}  // namespace tt::tt_metal::experimental
