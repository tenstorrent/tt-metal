// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

//---------------------------------------------------------------------------------
// The API idioms that must keep compiling with ArgValue.
//
// Argument values were plain uint32_t before ArgValue existed, and use sites rely on the
// implicit conversions into it. This file is mostly a compile test: if an idiom here stops
// compiling, existing user code breaks the same way. The EXPECTs check that the idioms also
// produce the values they did before.
//---------------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <tt-metalium/execution/command_list.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

namespace tt::tt_metal::experimental {
namespace {

TEST(ApiIdiomsTest, CPU_CompileTimeArgIdiomsCompile) {
    KernelSpec k{.compile_time_args = {{"Ht", 8}}, .runtime_arg_schema = {.runtime_arg_names = {"a", "b"}}};
    k.compile_time_args["Wt"] = 4u;
    k.compile_time_args.emplace("flag", true);
    k.compile_time_args.insert({"neg", -1});

    EXPECT_TRUE(*k.compile_time_args.get("Ht") == 8u);
    EXPECT_EQ(k.compile_time_args.get("flag")->to_uint32(), 1u);
    EXPECT_EQ(k.compile_time_args.get("neg")->to_uint32(), 0xFFFFFFFFu);
}

TEST(ApiIdiomsTest, CPU_RunArgsIdiomsCompile) {
    KernelRunArgs r{.kernel = KernelSpecName{"k"}};
    r.runtime_arg_values["a"][NodeCoord{0, 0}] = 1;
    std::size_t n = 12;
    uint32_t u = 3;
    bool flag = true;
    r.runtime_arg_values["a"][NodeCoord{0, 1}] = n;
    r.runtime_arg_values["a"][NodeCoord{0, 2}] = -1;  // wraps, as for a uint32_t
    r.runtime_arg_values["a"][NodeCoord{0, 3}] = flag;
    AddRuntimeArgsForNode(r.runtime_arg_values, NodeCoord{0, 0}, {{"b", 2}, {"c", u}});

    EXPECT_EQ((r.runtime_arg_values["a"][NodeCoord{0, 1}].to_uint32()), 12u);
    EXPECT_EQ((r.runtime_arg_values["a"][NodeCoord{0, 2}].to_uint32()), 0xFFFFFFFFu);
    EXPECT_EQ((r.runtime_arg_values["a"][NodeCoord{0, 3}].to_uint32()), 1u);
    EXPECT_EQ((r.runtime_arg_values["c"][NodeCoord{0, 0}].to_uint32()), 3u);

    r.runtime_arg_values = MakeRuntimeArgsForSingleNode(NodeCoord{0, 0}, {{"a", 1}});
    r.common_runtime_arg_values = {{"c", 3}};
    EXPECT_EQ(r.runtime_arg_values.size(), 1u);
    EXPECT_TRUE(*r.common_runtime_arg_values.get("c") == 3);

    // A legacy name -> value table, iterated into the run args.
    Table<std::string, uint32_t> legacy = {{"lead", 4}};
    for (const auto& [name, value] : legacy) {
        r.runtime_arg_values[name][NodeCoord{1, 1}] = value;
    }
    EXPECT_EQ((r.runtime_arg_values["lead"][NodeCoord{1, 1}].to_uint32()), 4u);
}

TEST(ApiIdiomsTest, CPU_ArrayArgIdiomsCompile) {
    std::size_t n = 12;
    const std::vector<uint32_t> page_sizes = {64, 128, 256};

    KernelSpec k{
        .compile_time_array_args = {{"page_sizes", page_sizes}},
        .runtime_arg_schema =
            {
                .runtime_array_args = {{.name = "x", .size = 4}},
                .common_runtime_array_args = {{.name = "dims", .size = 2}},
            },
    };
    k.compile_time_array_args["mixed"] = {1u, n, -1, true};
    k.runtime_arg_schema.runtime_array_args.push_back(ArrayArgDecl{.name = "more", .size = 2});

    KernelRunArgs r{.kernel = KernelSpecName{"k"}};
    r.runtime_array_arg_values["x"][NodeCoord{0, 0}] = {1, 2, 3, n};
    r.runtime_array_arg_values["x"][NodeCoord{0, 1}] = std::vector<uint32_t>{5, 6, 7, 8};
    r.common_runtime_array_arg_values = {{"dims", {32, 32}}};

    EXPECT_EQ(k.compile_time_array_args.get("page_sizes")->size(), 3u);
    EXPECT_EQ((*k.compile_time_array_args.get("mixed"))[2].to_uint32(), 0xFFFFFFFFu);
    EXPECT_EQ((r.runtime_array_arg_values["x"][NodeCoord{0, 0}][3].to_uint32()), 12u);
    EXPECT_EQ((r.runtime_array_arg_values["x"][NodeCoord{0, 1}][0].to_uint32()), 5u);
    EXPECT_EQ(r.common_runtime_array_arg_values.get("dims")->size(), 2u);
}

TEST(ApiIdiomsTest, CPU_CommandListPatchIdiomsCompile) {
    std::size_t n = 9;
    const std::vector<uint32_t> weights = {10, 20, 30};
    CmdListArgPatch patch{
        .runtime_args = {{CmdListRuntimeArgName{"p"}, 5}},
        .common_runtime_args = {{CmdListCommonRuntimeArgName{"q"}, n}},
        .runtime_array_args = {{CmdListRuntimeArrayArgName{"ra"}, {1, n, -1, true}}},
        .common_runtime_array_args = {{CmdListCommonRuntimeArrayArgName{"ca"}, weights}},
    };
    patch.runtime_args[CmdListRuntimeArgName{"r"}] = -1;
    patch.runtime_array_args[CmdListRuntimeArrayArgName{"rb"}] = std::vector<uint32_t>{4, 5};
    patch.common_runtime_array_args[CmdListCommonRuntimeArrayArgName{"cb"}] = {7u, 8u};

    EXPECT_EQ(patch.common_runtime_args.get(CmdListCommonRuntimeArgName{"q"})->to_uint32(), 9u);
    EXPECT_EQ(patch.runtime_args.get(CmdListRuntimeArgName{"r"})->to_uint32(), 0xFFFFFFFFu);
    EXPECT_EQ(patch.runtime_array_args.get(CmdListRuntimeArrayArgName{"ra"})->size(), 4u);
    EXPECT_EQ((*patch.runtime_array_args.get(CmdListRuntimeArrayArgName{"ra"}))[2].to_uint32(), 0xFFFFFFFFu);
    EXPECT_EQ(patch.runtime_array_args.get(CmdListRuntimeArrayArgName{"rb"})->size(), 2u);
    EXPECT_EQ((*patch.common_runtime_array_args.get(CmdListCommonRuntimeArrayArgName{"ca"}))[1].to_uint32(), 20u);
    EXPECT_EQ((*patch.common_runtime_array_args.get(CmdListCommonRuntimeArrayArgName{"cb"}))[0].to_uint32(), 7u);
}

}  // namespace
}  // namespace tt::tt_metal::experimental
