// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Scratchpad bounds checks on hardware: an LLK operand made at a tile offset starts that many tiles into the
// scratchpad, and in LLK debug mode, check_memory_access of a range of tiles of an operand reports whether every tile
// is inside the scratchpad. On a DM core, check_memory_access of a range of elements or bytes of a scratchpad reports
// whether it is inside, and a NoC transfer that runs past the end of a scratchpad trips a device assert.

#include <gtest/gtest.h>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/execution/distributed.hpp>

#include "tt_metal/impl/context/metal_context.hpp"
#include "tt_metal/impl/debug/watcher_server.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/program_spec_hw_fixture.hpp"

namespace tt::tt_metal::experimental {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using test_helpers::MakeMinimalGen1ComputeKernel;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecHWTest;

const NodeCoord kNode{0, 0};
constexpr uint32_t kTileBytes = 2048;  // one Float16_b 32x32 tile
// The L1 address where the kernel reports the result of check_memory_access.
constexpr uint32_t kReportAddr = 100 * 1024;
// The reported word: the AccessValidity that check_memory_access returned. Valid: inside the scratchpad. Invalid:
// some of it is outside. Unknown: no check applies.
constexpr uint32_t kReportedValid = 0;
constexpr uint32_t kReportedInvalid = 1;
constexpr uint32_t kReportedUnknown = 2;

// Reports at `report_addr` the AccessValidity of the `num_tiles` tiles at tile `tile` of the LLK operand that
// scratchpad "pad" makes.
constexpr const char* kReportOperandTileValiditySource = R"(
#include <cstdint>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    using Op = LLKOperandFrom<scratch::pad>;
    const AccessValidity check =
        check_memory_access(pad.operand<Op>(), TileOffset{get_arg(args::tile)}, get_arg(args::num_tiles));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = static_cast<uint32_t>(check);
}
)";

// Reports at `report_addr` the AccessValidity of tile `tile` of the LLK operand that scratchpad "pad" makes at tile
// `first_tile`.
constexpr const char* kReportOffsetOperandTileValiditySource = R"(
#include <cstdint>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    using Op = LLKOperandFrom<scratch::pad>;
    const Op op = pad.operand<Op>(TileOffset{get_arg(args::first_tile)});
    const AccessValidity check = check_memory_access(op, TileOffset{get_arg(args::tile)});
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = static_cast<uint32_t>(check);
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
// arg) the AccessValidity of the `num_tiles` tiles (a runtime arg) at tile `tile` (a runtime arg) of the LLK operand
// that "pad" makes.
ProgramSpec MakeTileValidityReportingProgramSpec(uint32_t num_tiles, LLKDebugMode llk_debug_mode) {
    KernelSpec kernel = MakeMinimalGen1ComputeKernel("compute");
    kernel.source = KernelSpec::SourceCode{kReportOperandTileValiditySource};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"tile", "num_tiles", "report_addr"}};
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

// Reports at `report_addr` the AccessValidity of tile `tile` of the LLK operand that scratchpad "pad", made with
// BoundsCheckPolicy::Off, makes at tile `first_tile`.
constexpr const char* kReportUncheckedOperandTileValiditySource = R"(
#include <cstdint>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad, BoundsCheckPolicy::Off);
    using Op = LLKOperandFrom<scratch::pad>;
    const Op op = pad.operand<Op>(TileOffset{get_arg(args::first_tile)});
    const AccessValidity check = check_memory_access(op, TileOffset{get_arg(args::tile)});
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = static_cast<uint32_t>(check);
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

// Test helper (not a public API): clears the report word at kReportAddr on kNode, runs `spec` with runtime args
// "tile" = `tile`, "num_tiles" = `num_tiles` and "report_addr" = kReportAddr, and returns the reported word.
uint32_t RunAndReadReport(
    distributed::MeshDevice& mesh_device, const ProgramSpec& spec, uint32_t tile, uint32_t num_tiles = 1) {
    distributed::MeshWorkload workload(mesh_device, spec);
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{
        .kernel_run_args = {{
            .kernel = KernelSpecName{"compute"},
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                kNode, {{"tile", tile}, {"num_tiles", num_tiles}, {"report_addr", kReportAddr}}),
        }},
    });
    std::vector<uint32_t> poison{0xDEADBEEFu};
    slow_dispatch::WriteToL1(mesh_device, kNode, kReportAddr, poison);
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(), workload, /*blocking=*/true);
    std::vector<uint32_t> report;
    slow_dispatch::ReadFromL1(mesh_device, kNode, kReportAddr, sizeof(uint32_t), report);
    return report.at(0);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfTheLastTileOfAScratchpadOperandIsValid) {
    // In LLK debug mode, the last tile that fits in a scratchpad is valid for its LLK operand.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    const ProgramSpec spec = MakeTileValidityReportingProgramSpec(/*num_tiles=*/2, LLKDebugMode::ENABLE);

    EXPECT_EQ(RunAndReadReport(*mesh_device, spec, /*tile=*/1), kReportedValid);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfATilePastTheEndOfAScratchpadOperandIsInvalid) {
    // In LLK debug mode, a tile past the end of a scratchpad is not valid for its LLK operand.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    const ProgramSpec spec = MakeTileValidityReportingProgramSpec(/*num_tiles=*/2, LLKDebugMode::ENABLE);

    EXPECT_EQ(RunAndReadReport(*mesh_device, spec, /*tile=*/2), kReportedInvalid);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfEveryTileOfAScratchpadOperandIsValid) {
    // In LLK debug mode, a range of tiles that ends at the end of a scratchpad is valid for its LLK operand.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    const ProgramSpec spec = MakeTileValidityReportingProgramSpec(/*num_tiles=*/2, LLKDebugMode::ENABLE);

    EXPECT_EQ(RunAndReadReport(*mesh_device, spec, /*tile=*/0, /*num_tiles=*/2), kReportedValid);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfATileRangePastTheEndOfAScratchpadOperandIsInvalid) {
    // In LLK debug mode, a range of tiles that runs past the end of a scratchpad is not valid for its LLK operand.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    const ProgramSpec spec = MakeTileValidityReportingProgramSpec(/*num_tiles=*/2, LLKDebugMode::ENABLE);

    EXPECT_EQ(RunAndReadReport(*mesh_device, spec, /*tile=*/1, /*num_tiles=*/2), kReportedInvalid);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfAScratchpadOperandIsUnknownWhenLlkDebugModeIsDisabled) {
    // A kernel with llk_debug_mode DISABLE has no bounds check, so check_memory_access of a scratchpad operand tile is
    // Unknown.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    const ProgramSpec spec = MakeTileValidityReportingProgramSpec(/*num_tiles=*/2, LLKDebugMode::DISABLE);

    EXPECT_EQ(RunAndReadReport(*mesh_device, spec, /*tile=*/2), kReportedUnknown);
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

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfAScratchpadOperandAtATileOffsetCountsTilesFromTheOffset) {
    // In LLK debug mode, the bounds check of a scratchpad operand made at a tile offset counts tiles from the offset.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 2 tiles: from offset 1, tile 1 is past the end of the scratchpad.
    const ProgramSpec spec = MakeOffsetReportingProgramSpec(kReportOffsetOperandTileValiditySource, /*num_tiles=*/2);

    EXPECT_EQ(RunAndReadOffsetReport(*mesh_device, spec, /*first_tile=*/1, /*tile=*/1), kReportedInvalid);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfTheLastTileOfAScratchpadOperandAtATileOffsetIsValid) {
    // In LLK debug mode, the last tile of a scratchpad is valid for an operand made at a tile offset before it.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 2 tiles: from offset 1, tile 0 is the scratchpad's last tile.
    const ProgramSpec spec = MakeOffsetReportingProgramSpec(kReportOffsetOperandTileValiditySource, /*num_tiles=*/2);

    EXPECT_EQ(RunAndReadOffsetReport(*mesh_device, spec, /*first_tile=*/1, /*tile=*/0), kReportedValid);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfAScratchpadOperandWithBoundsCheckPolicyOffIsUnknown) {
    // An operand of a scratchpad made with BoundsCheckPolicy::Off has no check, so check_memory_access of its tile is
    // Unknown.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 2 tiles: tile 2 is past the end of the scratchpad.
    const ProgramSpec spec = MakeOffsetReportingProgramSpec(kReportUncheckedOperandTileValiditySource, /*num_tiles=*/2);

    EXPECT_EQ(RunAndReadOffsetReport(*mesh_device, spec, /*first_tile=*/0, /*tile=*/2), kReportedUnknown);
}

// The size of the scratchpad that the DM kernels below check: 2 tiles, 1024 uint32_t elements.
constexpr uint32_t kCheckedPadBytes = 2 * kTileBytes;
constexpr uint32_t kCheckedPadElements = kCheckedPadBytes / sizeof(uint32_t);

// ProgramSpecHWTest with the Watcher on, so that a failed device assert is reported to the host.
class ScratchpadNocCheckHWTest : public ProgramSpecHWTest {
protected:
    void SetUp() override {
        llrt::RunTimeOptions& rtoptions = MetalContext::instance().rtoptions();
        previous_watcher_enabled_ = rtoptions.get_watcher_enabled();
        previous_watcher_interval_ = rtoptions.get_watcher_interval();
        previous_watcher_noinline_ = rtoptions.get_watcher_noinline();
        previous_test_mode_ = rtoptions.get_test_mode_enabled();
        rtoptions.set_watcher_enabled(true);
        rtoptions.set_watcher_interval(kWatcherIntervalMs);
        rtoptions.set_watcher_noinline(true);
        rtoptions.set_test_mode_enabled(true);
        ProgramSpecHWTest::SetUp();
    }

    void TearDown() override {
        ProgramSpecHWTest::TearDown();
        llrt::RunTimeOptions& rtoptions = MetalContext::instance().rtoptions();
        rtoptions.set_watcher_enabled(previous_watcher_enabled_);
        rtoptions.set_watcher_interval(previous_watcher_interval_);
        rtoptions.set_watcher_noinline(previous_watcher_noinline_);
        rtoptions.set_test_mode_enabled(previous_test_mode_);
    }

    static constexpr int kWatcherIntervalMs = 250;

private:
    bool previous_watcher_enabled_{};
    int previous_watcher_interval_{};
    bool previous_watcher_noinline_{};
    bool previous_test_mode_{};
};

// Test helper (not a public API): the source of a DM kernel that reports at `report_addr` the AccessValidity of the
// `extent` units at `offset` of scratchpad "pad", made with constructor arguments `pad_args` (for example
// "scratch::pad, BoundsCheckPolicy::Off"), with offset type `offset_type` (ElementOffset or ByteOffset).
std::string MakeScratchpadRangeReportSource(const std::string& pad_args, const std::string& offset_type) {
    return R"(
#include <cstdint>
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    Scratchpad<uint32_t> pad()" +
           pad_args + R"();
    const AccessValidity check = check_memory_access(pad, )" +
           offset_type + R"({get_arg(args::offset)}, get_arg(args::extent));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = static_cast<uint32_t>(check);
}
)";
}

// Reads 32 bytes from the start of scratchpad "pad" into it at byte `dst_offset`, with a NoC read.
constexpr const char* kNocReadIntoScratchpadSource = R"(
#include <cstdint>
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
void kernel_main() {
    Scratchpad<uint32_t> pad(scratch::pad);
    Noc noc;
    noc.async_read(pad, pad, 32, {.offset_bytes = 0}, {.offset_bytes = get_arg(args::dst_offset)});
    noc.async_read_barrier();
}
)";

// Test helper (not a public API): a ProgramSpec with a scratchpad "pad" of kCheckedPadBytes bytes, and a Gen1 DM kernel
// "dm" of source `source` on kNode, with runtime args `runtime_arg_names`.
ProgramSpec MakeScratchpadDMProgramSpec(const std::string& source, std::vector<std::string> runtime_arg_names) {
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{source};
    kernel.runtime_arg_schema = {.runtime_arg_names = std::move(runtime_arg_names)};
    kernel.scratchpad_bindings.push_back(
        KernelSpec::ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});
    return ProgramSpec{
        .name = "scratchpad_dm_bounds",
        .kernels = {kernel},
        .scratchpads = {ScratchpadSpec{.unique_id = ScratchpadSpecName{"pad"}, .size_per_node = kCheckedPadBytes}},
        .work_units = {MakeMinimalWorkUnit("work_unit", kNode, {"dm"})},
    };
}

// Test helper (not a public API): clears the report word at kReportAddr on kNode, runs `spec` with runtime args
// "offset" = `offset`, "extent" = `extent` and "report_addr" = kReportAddr for kernel "dm", and returns the
// reported word.
uint32_t RunAndReadRangeReport(
    distributed::MeshDevice& mesh_device, const ProgramSpec& spec, uint32_t offset, uint32_t extent) {
    distributed::MeshWorkload workload(mesh_device, spec);
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{
        .kernel_run_args = {{
            .kernel = KernelSpecName{"dm"},
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                kNode, {{"offset", offset}, {"extent", extent}, {"report_addr", kReportAddr}}),
        }},
    });
    std::vector<uint32_t> poison{0xDEADBEEFu};
    slow_dispatch::WriteToL1(mesh_device, kNode, kReportAddr, poison);
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(), workload, /*blocking=*/true);
    std::vector<uint32_t> report;
    slow_dispatch::ReadFromL1(mesh_device, kNode, kReportAddr, sizeof(uint32_t), report);
    return report.at(0);
}

// Test helper (not a public API): runs `spec` with runtime arg "dst_offset" = `dst_offset` for kernel "dm", and returns
// the Watcher exception message, or an empty string when no device assert fired before two more Watcher dumps (at most
// 5 s).
std::string RunAndReadWatcherException(
    distributed::MeshDevice& mesh_device, const ProgramSpec& spec, uint32_t dst_offset) {
    distributed::MeshWorkload workload(mesh_device, spec);
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{
        .kernel_run_args = {{
            .kernel = KernelSpecName{"dm"},
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(kNode, {{"dst_offset", dst_offset}}),
        }},
    });
    try {
        distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(), workload, /*blocking=*/true);
    } catch (const std::runtime_error&) {
        // The host's wait aborts when the Watcher trips; the message is read below.
    }
    WatcherServer& watcher = *MetalContext::instance().watcher_server();
    const int target_dump_count = watcher.dump_count() + 2;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (watcher.exception_message().empty() && watcher.dump_count() < target_dump_count &&
           !watcher.killed_due_to_error() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return watcher.exception_message();
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfTheLastElementOfAScratchpadIsValid) {
    // check_memory_access of the last element of a scratchpad is Valid.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    const ProgramSpec spec = MakeScratchpadDMProgramSpec(
        MakeScratchpadRangeReportSource("scratch::pad", "ElementOffset"), {"offset", "extent", "report_addr"});

    EXPECT_EQ(
        RunAndReadRangeReport(*mesh_device, spec, /*offset=*/kCheckedPadElements - 1, /*extent=*/1), kReportedValid);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfAnElementRangePastTheEndOfAScratchpadIsInvalid) {
    // check_memory_access of a range of elements that runs past the end of a scratchpad is Invalid.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    const ProgramSpec spec = MakeScratchpadDMProgramSpec(
        MakeScratchpadRangeReportSource("scratch::pad", "ElementOffset"), {"offset", "extent", "report_addr"});

    EXPECT_EQ(
        RunAndReadRangeReport(*mesh_device, spec, /*offset=*/kCheckedPadElements - 1, /*extent=*/2), kReportedInvalid);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfAnEmptyByteRangeAtTheEndOfAScratchpadIsValid) {
    // An empty range touches no byte, so check_memory_access of it is Valid, even at the end of a scratchpad.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    const ProgramSpec spec = MakeScratchpadDMProgramSpec(
        MakeScratchpadRangeReportSource("scratch::pad", "ByteOffset"), {"offset", "extent", "report_addr"});

    EXPECT_EQ(RunAndReadRangeReport(*mesh_device, spec, /*offset=*/kCheckedPadBytes, /*extent=*/0), kReportedValid);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfAByteRangePastTheEndOfAScratchpadIsInvalid) {
    // check_memory_access of a range of bytes that starts inside a scratchpad and runs past its end is Invalid.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    const ProgramSpec spec = MakeScratchpadDMProgramSpec(
        MakeScratchpadRangeReportSource("scratch::pad", "ByteOffset"), {"offset", "extent", "report_addr"});

    EXPECT_EQ(
        RunAndReadRangeReport(*mesh_device, spec, /*offset=*/kCheckedPadBytes - 16, /*extent=*/32), kReportedInvalid);
}

TEST_F(ProgramSpecHWTest, CheckMemoryAccessOfAScratchpadWithBoundsCheckPolicyOffIsUnknown) {
    // A scratchpad made with BoundsCheckPolicy::Off has no check, so check_memory_access of an element past its end is
    // Unknown.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    const ProgramSpec spec = MakeScratchpadDMProgramSpec(
        MakeScratchpadRangeReportSource("scratch::pad, BoundsCheckPolicy::Off", "ElementOffset"),
        {"offset", "extent", "report_addr"});

    EXPECT_EQ(
        RunAndReadRangeReport(*mesh_device, spec, /*offset=*/kCheckedPadElements, /*extent=*/1), kReportedUnknown);
}

TEST_F(ScratchpadNocCheckHWTest, NocReadThatRunsPastTheEndOfAScratchpadAsserts) {
    // A NoC read into a scratchpad checks every byte it writes: one that starts inside and runs past the end trips a
    // device assert.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    const ProgramSpec spec = MakeScratchpadDMProgramSpec(kNocReadIntoScratchpadSource, {"dst_offset"});

    EXPECT_FALSE(RunAndReadWatcherException(*mesh_device, spec, /*dst_offset=*/kCheckedPadBytes - 16).empty());
}

TEST_F(ScratchpadNocCheckHWTest, NocReadThatEndsAtTheEndOfAScratchpadDoesNotAssert) {
    // A NoC read into the last bytes of a scratchpad passes the check.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    const ProgramSpec spec = MakeScratchpadDMProgramSpec(kNocReadIntoScratchpadSource, {"dst_offset"});

    EXPECT_EQ(RunAndReadWatcherException(*mesh_device, spec, /*dst_offset=*/kCheckedPadBytes - 32), "");
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
