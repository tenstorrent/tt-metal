// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Scratchpad LLK operands on hardware: an operand made at a tile offset starts that many tiles into the scratchpad,
// and in LLK debug mode, is_access_valid of a tile of an operand reports whether the whole tile is inside the
// scratchpad.

#include <gtest/gtest.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/execution/distributed.hpp>

#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/program_spec_hw_fixture.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::MakeMinimalGen1ComputeKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecHWTest;

const NodeCoord kNode{0, 0};
constexpr uint32_t kTileBytes = 2048;  // one Float16_b 32x32 tile
// The L1 address where the kernel reports the result of is_access_valid.
constexpr uint32_t kReportAddr = 100 * 1024;
// The reported word: is_access_valid returned false, true, or no value (no check applies).
constexpr uint32_t kReportedOutside = 0;
constexpr uint32_t kReportedInside = 1;
constexpr uint32_t kReportedUnchecked = 2;

// Reports is_access_valid of tile `tile` of the LLK operand that scratchpad "pad" makes at `report_addr`:
// 0 (outside), 1 (inside) or 2 (no value).
constexpr const char* kReportOperandTileValiditySource = R"(
#include <cstdint>
#include <optional>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    using Op = LLKOperandFrom<scratch::pad>;
    const std::optional<bool> valid = is_access_valid(pad.operand<Op>(), get_arg(args::tile));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = valid.has_value() ? static_cast<uint32_t>(*valid) : 2u;
}
)";

// Reports at `report_addr` is_access_valid of tile `tile` of the LLK operand that scratchpad "pad" makes at tile
// `first_tile`: 0 (outside), 1 (inside) or 2 (no value).
constexpr const char* kReportOffsetOperandTileValiditySource = R"(
#include <cstdint>
#include <optional>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    using Op = LLKOperandFrom<scratch::pad>;
    const Op op = pad.operand<Op>(TileOffset{get_arg(args::first_tile)});
    const std::optional<bool> valid = is_access_valid(op, get_arg(args::tile));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = valid.has_value() ? static_cast<uint32_t>(*valid) : 2u;
}
)";

// Reports at `report_addr` the distance, in 16-byte L1 words, from the LLK operand that scratchpad "pad" makes at its
// base to the one it makes at tile `first_tile`.
constexpr const char* kReportOffsetOperandAddressSource = R"(
#include <cstdint>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    using Op = LLKOperandFrom<scratch::pad>;
    const Op at_base = pad.operand<Op>();
    const Op at_offset = pad.operand<Op>(TileOffset{get_arg(args::first_tile)});
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = at_offset.l1_address - at_base.l1_address;
}
)";

// Test helper (not a public API): a ProgramSpec with a Float16_b scratchpad "pad" of `num_tiles` tiles, and a
// Gen1 compute kernel "compute" in LLK debug mode `llk_debug_mode` on kNode that reports at `report_addr` (a runtime
// arg) is_access_valid of tile `tile` (a runtime arg) of the LLK operand that "pad" makes.
ProgramSpec MakeTileValidityReportingProgramSpec(uint32_t num_tiles, LLKDebugMode llk_debug_mode) {
    KernelSpec kernel = MakeMinimalGen1ComputeKernel("compute");
    kernel.source = KernelSpec::SourceCode{kReportOperandTileValiditySource};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"tile", "report_addr"}};
    kernel.advanced_options.llk_debug_mode = llk_debug_mode;
    kernel.scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});
    return ProgramSpec{
        .name = "scratchpad_operand_bounds",
        .kernels = {kernel},
        .scratchpads = {ScratchpadSpec{
            .unique_id = ScratchpadSpecName{"pad"},
            .size_per_node = num_tiles * kTileBytes,
            .data_format_metadata = tt::DataFormat::Float16_b,
        }},
        .work_units = {MakeMinimalWorkUnit("work_unit", kNode, {"compute"})},
    };
}

// Reports at `report_addr` is_access_valid of tile `tile` of the LLK operand that scratchpad "pad", made with
// BoundsCheck::Off, makes at tile `first_tile`: 0 (outside), 1 (inside) or 2 (no value).
constexpr const char* kReportUncheckedOperandTileValiditySource = R"(
#include <cstdint>
#include <optional>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad, BoundsCheck::Off);
    using Op = LLKOperandFrom<scratch::pad>;
    const Op op = pad.operand<Op>(TileOffset{get_arg(args::first_tile)});
    const std::optional<bool> valid = is_access_valid(op, get_arg(args::tile));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = valid.has_value() ? static_cast<uint32_t>(*valid) : 2u;
}
)";

// Test helper (not a public API): a ProgramSpec with a Float16_b scratchpad "pad" of `num_tiles` tiles, and a
// Gen1 compute kernel "compute" of source `source` in LLK debug mode on kNode, with runtime args "first_tile", "tile"
// and "report_addr".
ProgramSpec MakeOffsetReportingProgramSpec(const std::string& source, uint32_t num_tiles) {
    KernelSpec kernel = MakeMinimalGen1ComputeKernel("compute");
    kernel.source = KernelSpec::SourceCode{source};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"first_tile", "tile", "report_addr"}};
    kernel.advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    kernel.scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});
    return ProgramSpec{
        .name = "scratchpad_operand_offset",
        .kernels = {kernel},
        .scratchpads = {ScratchpadSpec{
            .unique_id = ScratchpadSpecName{"pad"},
            .size_per_node = num_tiles * kTileBytes,
            .data_format_metadata = tt::DataFormat::Float16_b,
        }},
        .work_units = {MakeMinimalWorkUnit("work_unit", kNode, {"compute"})},
    };
}

// Test helper (not a public API): clears the report word at kReportAddr on kNode, runs `spec` with runtime args
// "first_tile" = `first_tile`, "tile" = `tile` and "report_addr" = kReportAddr, and returns the reported word.
uint32_t RunAndReadOffsetReport(
    distributed::MeshDevice& mesh_device, const ProgramSpec& spec, uint32_t first_tile, uint32_t tile) {
    distributed::MeshWorkload workload(mesh_device, spec);
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{
        .kernel_run_args = {{
            .kernel = KernelSpecName{"compute"},
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                kNode, {{"first_tile", first_tile}, {"tile", tile}, {"report_addr", kReportAddr}}),
        }},
    });
    std::vector<uint32_t> poison{0xDEADBEEFu};
    slow_dispatch::WriteToL1(mesh_device, kNode, kReportAddr, poison);
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(), workload, /*blocking=*/true);
    std::vector<uint32_t> report;
    slow_dispatch::ReadFromL1(mesh_device, kNode, kReportAddr, sizeof(uint32_t), report);
    return report.at(0);
}

// Test helper (not a public API): clears the report word at kReportAddr on kNode, runs `spec` with runtime arg
// "tile" = `tile` and "report_addr" = kReportAddr, and returns the reported word.
uint32_t RunAndReadReport(distributed::MeshDevice& mesh_device, const ProgramSpec& spec, uint32_t tile) {
    distributed::MeshWorkload workload(mesh_device, spec);
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{
        .kernel_run_args = {{
            .kernel = KernelSpecName{"compute"},
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(kNode, {{"tile", tile}, {"report_addr", kReportAddr}}),
        }},
    });
    std::vector<uint32_t> poison{0xDEADBEEFu};
    slow_dispatch::WriteToL1(mesh_device, kNode, kReportAddr, poison);
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(), workload, /*blocking=*/true);
    std::vector<uint32_t> report;
    slow_dispatch::ReadFromL1(mesh_device, kNode, kReportAddr, sizeof(uint32_t), report);
    return report.at(0);
}

TEST_F(ProgramSpecHWTest, IsAccessValidOfTheLastTileOfAScratchpadOperandIsTrue) {
    // In LLK debug mode, the last tile that fits in a scratchpad is valid for its LLK operand.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    const ProgramSpec spec = MakeTileValidityReportingProgramSpec(/*num_tiles=*/2, LLKDebugMode::ENABLE);

    EXPECT_EQ(RunAndReadReport(*mesh_device, spec, /*tile=*/1), kReportedInside);
}

TEST_F(ProgramSpecHWTest, IsAccessValidOfATilePastTheEndOfAScratchpadOperandIsFalse) {
    // In LLK debug mode, a tile past the end of a scratchpad is not valid for its LLK operand.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    const ProgramSpec spec = MakeTileValidityReportingProgramSpec(/*num_tiles=*/2, LLKDebugMode::ENABLE);

    EXPECT_EQ(RunAndReadReport(*mesh_device, spec, /*tile=*/2), kReportedOutside);
}

TEST_F(ProgramSpecHWTest, IsAccessValidOfAScratchpadOperandHasNoValueWhenLlkDebugModeIsDisabled) {
    // A kernel with llk_debug_mode DISABLE has no bounds check, so is_access_valid of a scratchpad operand tile has
    // no value.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    const ProgramSpec spec = MakeTileValidityReportingProgramSpec(/*num_tiles=*/2, LLKDebugMode::DISABLE);

    EXPECT_EQ(RunAndReadReport(*mesh_device, spec, /*tile=*/2), kReportedUnchecked);
}

TEST_F(ProgramSpecHWTest, ScratchpadOperandAtATileOffsetStartsThatManyTilesIn) {
    // An LLK operand that a Scratchpad makes at TileOffset{1} starts one tile after the scratchpad's base.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    const ProgramSpec spec = MakeOffsetReportingProgramSpec(kReportOffsetOperandAddressSource, /*num_tiles=*/2);

    EXPECT_EQ(RunAndReadOffsetReport(*mesh_device, spec, /*first_tile=*/1, /*tile=*/0), kTileBytes / 16);
}

TEST_F(ProgramSpecHWTest, IsAccessValidOfAScratchpadOperandAtATileOffsetCountsTilesFromTheOffset) {
    // In LLK debug mode, the bounds check of a scratchpad operand made at a tile offset counts tiles from the offset.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 2 tiles: from offset 1, tile 1 is past the end of the scratchpad.
    const ProgramSpec spec = MakeOffsetReportingProgramSpec(kReportOffsetOperandTileValiditySource, /*num_tiles=*/2);

    EXPECT_EQ(RunAndReadOffsetReport(*mesh_device, spec, /*first_tile=*/1, /*tile=*/1), kReportedOutside);
}

TEST_F(ProgramSpecHWTest, IsAccessValidOfTheLastTileOfAScratchpadOperandAtATileOffsetIsTrue) {
    // In LLK debug mode, the last tile of a scratchpad is valid for an operand made at a tile offset before it.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 2 tiles: from offset 1, tile 0 is the scratchpad's last tile.
    const ProgramSpec spec = MakeOffsetReportingProgramSpec(kReportOffsetOperandTileValiditySource, /*num_tiles=*/2);

    EXPECT_EQ(RunAndReadOffsetReport(*mesh_device, spec, /*first_tile=*/1, /*tile=*/0), kReportedInside);
}

TEST_F(ProgramSpecHWTest, IsAccessValidOfAScratchpadOperandWithBoundsCheckOffHasNoValue) {
    // An operand of a scratchpad made with BoundsCheck::Off has no check, so is_access_valid of its tile has no value.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 2 tiles: tile 2 is past the end of the scratchpad.
    const ProgramSpec spec = MakeOffsetReportingProgramSpec(kReportUncheckedOperandTileValiditySource, /*num_tiles=*/2);

    EXPECT_EQ(RunAndReadOffsetReport(*mesh_device, spec, /*first_tile=*/0, /*tile=*/2), kReportedUnchecked);
}

}  // namespace
}  // namespace tt::tt_metal::experimental
