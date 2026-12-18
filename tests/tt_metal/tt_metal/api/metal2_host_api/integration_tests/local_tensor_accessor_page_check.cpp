// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LocalTensorAccessor page checks on hardware, in LLK debug mode: is_access_valid reports which pages hold tensor data
// for an element or an LLK operand tile, on each node. Element access to a page with no data trips a device assert,
// and an LLK op on tiles that hold data passes the check. An LLK op on a tile with no data is not run: a device
// assert in the middle of an LLK op leaves the node's compute engine stuck after the test ends.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/allocator.hpp>

#include "tt_metal/impl/context/metal_context.hpp"
#include "tt_metal/impl/debug/watcher_server.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/program_spec_hw_fixture.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::BindTensorParameterToKernel;
using test_helpers::MakeMinimalGen1ComputeKernel;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalTensorParameter;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::MakeShardedTensorParameter;
using test_helpers::ProgramSpecHWTest;

const NodeCoord kNode0{0, 0};
const NodeCoord kNode1{1, 0};
// A bfloat16 32x32 tile is 2048 B: 512 uint32_t elements per page.
constexpr uint32_t kElementsPerPage = 512;
// The L1 address where a kernel reports the result of is_access_valid, one word per node.
constexpr uint32_t kReportAddr = 100 * 1024;
// The reported word: is_access_valid returned false, true, or no value (no page check applies).
constexpr uint32_t kReportedNoData = 0;
constexpr uint32_t kReportedHoldsData = 1;
constexpr uint32_t kReportedUnchecked = 2;

// ProgramSpecHWTest with the Watcher and LLK asserts on, so that a failed device assert is reported to the host.
class LtaPageCheckHWTest : public ProgramSpecHWTest {
protected:
    void SetUp() override {
        llrt::RunTimeOptions& rtoptions = MetalContext::instance().rtoptions();
        previous_watcher_enabled_ = rtoptions.get_watcher_enabled();
        previous_watcher_interval_ = rtoptions.get_watcher_interval();
        previous_watcher_noinline_ = rtoptions.get_watcher_noinline();
        previous_test_mode_ = rtoptions.get_test_mode_enabled();
        previous_llk_asserts_ = rtoptions.get_llk_asserts();
        rtoptions.set_watcher_enabled(true);
        rtoptions.set_watcher_interval(kWatcherIntervalMs);
        rtoptions.set_watcher_noinline(true);
        rtoptions.set_test_mode_enabled(true);
        rtoptions.set_llk_asserts(true);
        ProgramSpecHWTest::SetUp();
    }

    void TearDown() override {
        ProgramSpecHWTest::TearDown();
        llrt::RunTimeOptions& rtoptions = MetalContext::instance().rtoptions();
        rtoptions.set_watcher_enabled(previous_watcher_enabled_);
        rtoptions.set_watcher_interval(previous_watcher_interval_);
        rtoptions.set_watcher_noinline(previous_watcher_noinline_);
        rtoptions.set_test_mode_enabled(previous_test_mode_);
        rtoptions.set_llk_asserts(previous_llk_asserts_);
    }

    static constexpr int kWatcherIntervalMs = 250;

private:
    bool previous_watcher_enabled_{};
    int previous_watcher_interval_{};
    bool previous_watcher_noinline_{};
    bool previous_test_mode_{};
    bool previous_llk_asserts_{};
};

// Reads element `element` of binding "t" through LocalTensorAccessor::operator[].
constexpr const char* kReadElementSource = R"(
#include <cstdint>
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    volatile uint32_t element = t[get_arg(args::element)];
    (void)element;
}
)";

// Copies tile `tile` of binding "a" to tile 0 of binding "c", through LLK operands that LocalTensorAccessor makes.
constexpr const char* kCopyTileSource = R"(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/experimental/2_0/eltwise_binary.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/pack.h"
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> a(tensor::a);
    LocalTensorAccessor<uint32_t> c(tensor::c);
    using AOp = LLKOperandFrom<tensor::a>;
    using COp = LLKOperandFrom<tensor::c>;
    const uint32_t tile = get_arg(args::tile);

    compute_kernel_hw_startup(AOp{0}, AOp{0}, COp{0});
    ckernel::experimental::add_init(AOp{0}, /*acc_to_dest=*/false);
    tile_regs_acquire();
    ckernel::experimental::add_tiles(a.operand<AOp>(), a.operand<AOp>(), tile, tile, 0);
    tile_regs_commit();
    tile_regs_wait();
    ckernel::experimental::pack_tile(c.operand<COp>(), 0, 0);
    tile_regs_release();
}
)";

// Reports is_access_valid of element `element` of binding "t" at `report_addr`: 0 (no data), 1 (data) or 2 (no value).
constexpr const char* kReportElementValiditySource = R"(
#include <cstdint>
#include <optional>
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    const std::optional<bool> valid = is_access_valid(t, get_arg(args::element));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = valid.has_value() ? static_cast<uint32_t>(*valid) : 2u;
}
)";

// Reports is_access_valid of tile `tile` of the LLK operand that binding "t" makes at `report_addr`: 0 (no data),
// 1 (data) or 2 (no value).
constexpr const char* kReportOperandTileValiditySource = R"(
#include <cstdint>
#include <optional>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    using Op = LLKOperandFrom<tensor::t>;
    const std::optional<bool> valid = is_access_valid(t.operand<Op>(), get_arg(args::tile));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = valid.has_value() ? static_cast<uint32_t>(*valid) : 2u;
}
)";

// Reports is_access_valid of tile `tile` of an LLK operand made from the raw L1 address of binding "t" at
// `report_addr`: 0 (no data), 1 (data) or 2 (no value).
constexpr const char* kReportRawOperandTileValiditySource = R"(
#include <cstdint>
#include <optional>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    using Op = LLKOperandFrom<tensor::t>;
    const std::optional<bool> valid = is_access_valid(Op{t.operand<Op>().l1_address}, get_arg(args::tile));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = valid.has_value() ? static_cast<uint32_t>(*valid) : 2u;
}
)";

// Reports is_access_valid of tile `tile` of the LLK operand that binding "t" makes at tile `first_tile` at
// `report_addr`: 0 (no data), 1 (data) or 2 (no value).
constexpr const char* kReportOffsetOperandTileValiditySource = R"(
#include <cstdint>
#include <optional>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    using Op = LLKOperandFrom<tensor::t>;
    const Op op = t.operand<Op>(TileOffset{get_arg(args::first_tile)});
    const std::optional<bool> valid = is_access_valid(op, get_arg(args::tile));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = valid.has_value() ? static_cast<uint32_t>(*valid) : 2u;
}
)";

// Test helper (not a public API): a Gen1 DM kernel that reads element `element` (a runtime arg) of TensorParameter
// "t" through LocalTensorAccessor::operator[].
KernelSpec MakeElementReadingDMKernel() {
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{kReadElementSource};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"element"}};
    BindTensorParameterToKernel(kernel, "t", "t");
    return kernel;
}

// Test helper (not a public API): a Gen1 compute kernel that copies tile `tile` (a runtime arg) of TensorParameter
// "a" to tile 0 of TensorParameter "c", through LocalTensorAccessor::operand().
KernelSpec MakeTileCopyingComputeKernel() {
    KernelSpec kernel = MakeMinimalGen1ComputeKernel("compute");
    kernel.source = KernelSpec::SourceCode{kCopyTileSource};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"tile"}};
    BindTensorParameterToKernel(kernel, "a", "a");
    BindTensorParameterToKernel(kernel, "c", "c");
    return kernel;
}

// Test helper (not a public API): a Gen1 DM kernel that reports at `report_addr` (a runtime arg) is_access_valid of
// element `element` (a runtime arg) of TensorParameter "t".
KernelSpec MakeElementValidityReportingDMKernel() {
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{kReportElementValiditySource};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"element", "report_addr"}};
    BindTensorParameterToKernel(kernel, "t", "t");
    return kernel;
}

// Test helper (not a public API): a Gen1 compute kernel of source `source` that reports at `report_addr` (a runtime
// arg) is_access_valid of tile `tile` (a runtime arg) of an LLK operand on TensorParameter "t".
KernelSpec MakeTileValidityReportingComputeKernel(const char* source) {
    KernelSpec kernel = MakeMinimalGen1ComputeKernel("compute");
    kernel.source = KernelSpec::SourceCode{source};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"tile", "report_addr"}};
    BindTensorParameterToKernel(kernel, "t", "t");
    return kernel;
}

// Reports at `report_addr` the distance, in 16-byte L1 words, from the LLK operand that binding "t" makes at its base
// to the one it makes at tile `first_tile`.
constexpr const char* kReportOffsetOperandAddressSource = R"(
#include <cstdint>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t);
    using Op = LLKOperandFrom<tensor::t>;
    const Op at_base = t.operand<Op>();
    const Op at_offset = t.operand<Op>(TileOffset{get_arg(args::first_tile)});
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = at_offset.l1_address - at_base.l1_address;
}
)";

// Test helper (not a public API): the source of a compute kernel that reports at `report_addr` is_access_valid of tile
// `tile` of the LLK operand that binding "t" makes at tile `first_tile`, from a LocalTensorAccessor made with bounds
// check `bounds_check` (for example "BoundsCheck::Off"): 0 (no data), 1 (data) or 2 (no value).
std::string MakeBoundsCheckOperandTileValiditySource(const std::string& bounds_check) {
    return R"(
#include <cstdint>
#include <optional>
#include "api/compute/common.h"
#include "api/llk_operand_from_tokens.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t, )" +
           bounds_check + R"();
    using Op = LLKOperandFrom<tensor::t>;
    const Op op = t.operand<Op>(TileOffset{get_arg(args::first_tile)});
    const std::optional<bool> valid = is_access_valid(op, get_arg(args::tile));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = valid.has_value() ? static_cast<uint32_t>(*valid) : 2u;
}
)";
}

// Test helper (not a public API): the source of a DM kernel that copies page `page` of binding "t" to its page 0 with a
// NoC read, through a LocalTensorAccessor made with constructor arguments `accessor_args` (for example
// "tensor::t, BoundsCheck::Off").
std::string MakeNocPageCopySource(const std::string& accessor_args) {
    return R"(
#include <cstdint>
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
void kernel_main() {
    constexpr uint32_t kPageBytes = 2048;
    const LocalTensorAccessor<uint32_t> t()" +
           accessor_args + R"();
    Noc noc;
    noc.async_read(t, t, kPageBytes, {.offset_bytes = get_arg(args::page) * kPageBytes}, {.offset_bytes = 0});
    noc.async_read_barrier();
}
)";
}

// Test helper (not a public API): a Gen1 DM kernel of source `source` with runtime arg "page", bound to TensorParameter
// "t".
KernelSpec MakeNocPageCopyDMKernel(const std::string& source) {
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{source};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"page"}};
    BindTensorParameterToKernel(kernel, "t", "t");
    return kernel;
}

// Reports is_access_valid of element `element` of binding "t", made with BoundsCheck::Off, at `report_addr`: 0 (no
// data), 1 (data) or 2 (no value).
constexpr const char* kReportUncheckedElementValiditySource = R"(
#include <cstdint>
#include <optional>
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/risc_attribs.h"
void kernel_main() {
    LocalTensorAccessor<uint32_t> t(tensor::t, BoundsCheck::Off);
    const std::optional<bool> valid = is_access_valid(t, get_arg(args::element));
    auto* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = valid.has_value() ? static_cast<uint32_t>(*valid) : 2u;
}
)";

// Test helper (not a public API): a Gen1 compute kernel of source `source` that reports at `report_addr` (a runtime
// arg) about the LLK operand that TensorParameter "t" makes at tile `first_tile` (a runtime arg), with runtime arg
// "tile" for the tile it checks.
KernelSpec MakeOffsetOperandReportingComputeKernel(const std::string& source) {
    KernelSpec kernel = MakeMinimalGen1ComputeKernel("compute");
    kernel.source = KernelSpec::SourceCode{source};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"first_tile", "tile", "report_addr"}};
    BindTensorParameterToKernel(kernel, "t", "t");
    return kernel;
}

// Test helper (not a public API): a MeshWorkload that runs `kernel` on kNode0 and kNode1 of every device, with
// TensorParameters `parameters`.
distributed::MeshWorkload MakeTwoNodeWorkload(
    distributed::MeshDevice& mesh_device, const KernelSpec& kernel, std::vector<TensorParameter> parameters) {
    ProgramSpec spec{
        .name = "lta_page_check",
        .kernels = {kernel},
        .tensor_parameters = std::move(parameters),
        .work_units = {MakeMinimalWorkUnit("work_unit", NodeRange{kNode0, kNode1}, {kernel.unique_id.get()})},
    };
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device.shape()), Program(mesh_device, spec));
    return workload;
}

// Test helper (not a public API): binds run args to the one Program of `workload`: runtime args `runtime_args` for
// kernel `kernel_name` on kNode0 and kNode1, and each tensor to the TensorParameter of the same name.
void SetRunArgs(
    distributed::MeshWorkload& workload,
    const std::string& kernel_name,
    std::initializer_list<std::pair<std::string, ArgValue>> runtime_args,
    const std::vector<std::pair<std::string, const MeshTensor*>>& tensors) {
    ProgramRunArgs::KernelRunArgs::RuntimeArgValues runtime_arg_values;
    for (const NodeCoord& node : {kNode0, kNode1}) {
        AddRuntimeArgsForNode(runtime_arg_values, node, runtime_args);
    }
    ProgramRunArgs run_args{
        .kernel_run_args = {{.kernel = KernelSpecName{kernel_name}, .runtime_arg_values = runtime_arg_values}}};
    for (const auto& [name, tensor] : tensors) {
        run_args.tensor_args.insert({TensorParamName{name}, TensorArgument{*tensor}});
    }
    workload.get_programs().begin()->second.set_program_run_args(run_args);
}

// Test helper (not a public API): runs `workload` and returns the Watcher exception message, or an empty string when
// no device assert fired before two more Watcher dumps (at most 5 s).
std::string RunAndReadWatcherException(distributed::MeshDevice& mesh_device, distributed::MeshWorkload& workload) {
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

// Test helper (not a public API): clears the report word at kReportAddr on kNode0 and kNode1, runs `workload`, and
// returns the word each node reported, in that order.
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

// Test helper (not a public API): an L1 interleaved bfloat16 TensorParameter of `num_tiles` tiles in one tile row.
TensorParameter MakeL1InterleavedTileTensorParameter(std::string name, uint32_t num_tiles) {
    TensorParameter parameter = MakeMinimalTensorParameter(std::move(name), BufferType::L1);
    parameter.spec = TensorSpec(
        Shape{32, 32 * num_tiles},
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), parameter.spec.memory_config()));
    return parameter;
}

TEST_F(LtaPageCheckHWTest, ElementAccessToAPaddingPageAsserts) {
    // operator[] on a page of a partial shard that holds no tensor data trips a device assert.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    // 3 tiles high, 2 tiles per shard: local page 1 of node (1, 0) is padding.
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(*mesh_device, MakeElementReadingDMKernel(), {t});
    SetRunArgs(workload, "dm", {{"element", 1 * kElementsPerPage}}, {{"t", &tensor}});

    EXPECT_FALSE(RunAndReadWatcherException(*mesh_device, workload).empty());
}

TEST_F(LtaPageCheckHWTest, LlkOperandOnDataTilesDoesNotAssert) {
    // An LLK op that reads a tile that holds tensor data on every node passes the page check.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 3 tiles high, 2 tiles per shard: local tile 0 holds data on both nodes.
    const TensorParameter a = MakeShardedTensorParameter("a", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    const TensorParameter c = MakeShardedTensorParameter("c", Shape{2 * 32, 32}, {32, 32}, /*num_cores=*/2);
    MeshTensor a_tensor = MeshTensor::allocate_on_device(*mesh_device, a.spec);
    MeshTensor c_tensor = MeshTensor::allocate_on_device(*mesh_device, c.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(*mesh_device, MakeTileCopyingComputeKernel(), {a, c});
    SetRunArgs(workload, "compute", {{"tile", 0}}, {{"a", &a_tensor}, {"c", &c_tensor}});

    EXPECT_EQ(RunAndReadWatcherException(*mesh_device, workload), "");
}

TEST_F(LtaPageCheckHWTest, IsAccessValidReportsWhichNodeHoldsDataInAnElementsPage) {
    // is_access_valid of an element reports whether the element's page holds tensor data on each node.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    // 3 tiles high, 2 tiles per shard: local page 1 holds data on node (0, 0) and is padding on node (1, 0).
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(*mesh_device, MakeElementValidityReportingDMKernel(), {t});
    SetRunArgs(workload, "dm", {{"element", 1 * kElementsPerPage}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(kReportedHoldsData, kReportedNoData));
}

TEST_F(LtaPageCheckHWTest, IsAccessValidOfAnElementHasNoValueWhenLlkDebugModeIsDisabled) {
    // A kernel with llk_debug_mode DISABLE has no page check, so is_access_valid of an element has no value.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    // 3 tiles high, 2 tiles per shard: local page 1 is padding on node (1, 0).
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    KernelSpec kernel = MakeElementValidityReportingDMKernel();
    kernel.advanced_options.llk_debug_mode = LLKDebugMode::DISABLE;
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(*mesh_device, kernel, {t});
    SetRunArgs(workload, "dm", {{"element", 1 * kElementsPerPage}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    EXPECT_THAT(
        RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(kReportedUnchecked, kReportedUnchecked));
}

TEST_F(LtaPageCheckHWTest, IsAccessValidReportsWhichNodeHoldsDataInAnLlkOperandTile) {
    // is_access_valid of an LLK operand tile reports whether the tile holds tensor data on each node.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 3 tiles high, 2 tiles per shard: local tile 1 holds data on node (0, 0) and is padding on node (1, 0).
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(
        *mesh_device, MakeTileValidityReportingComputeKernel(kReportOperandTileValiditySource), {t});
    SetRunArgs(workload, "compute", {{"tile", 1}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(kReportedHoldsData, kReportedNoData));
}

TEST_F(LtaPageCheckHWTest, IsAccessValidOfAnLlkOperandFromARawAddressHasNoValue) {
    // An LLK operand made from a raw L1 address does not know its pages, so is_access_valid of its tile has no value.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 3 tiles high, 2 tiles per shard: local tile 1 is padding on node (1, 0).
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(
        *mesh_device, MakeTileValidityReportingComputeKernel(kReportRawOperandTileValiditySource), {t});
    SetRunArgs(workload, "compute", {{"tile", 1}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    EXPECT_THAT(
        RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(kReportedUnchecked, kReportedUnchecked));
}

TEST_F(LtaPageCheckHWTest, IsAccessValidFollowsTheBoundShapeOfADynamicShapeTensor) {
    // With dynamic_tensor_shape, is_access_valid follows the shape of the bound tensor, not the declared shape.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    // Declared 4 tiles high (no padding); the bound tensor is 3 tiles high, so local page 1 of node (1, 0) is padding.
    TensorParameter t = MakeShardedTensorParameter("t", Shape{4 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    t.relaxations = TensorSpecRelaxations{.dynamic_tensor_shape = true};
    MeshTensor tensor = MeshTensor::allocate_on_device(
        *mesh_device, MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2).spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(*mesh_device, MakeElementValidityReportingDMKernel(), {t});
    SetRunArgs(workload, "dm", {{"element", 1 * kElementsPerPage}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(kReportedHoldsData, kReportedNoData));
}

TEST_F(LtaPageCheckHWTest, IsAccessValidReportsDataInTheFirstSlotOfEveryInterleavedBank) {
    // is_access_valid of an element in an interleaved bank's first slot reports data on every node.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    // One more tile than banks: local slot 0 holds a page on every bank.
    const TensorParameter t =
        MakeL1InterleavedTileTensorParameter("t", mesh_device->allocator()->get_num_banks(BufferType::L1) + 1);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(*mesh_device, MakeElementValidityReportingDMKernel(), {t});
    SetRunArgs(workload, "dm", {{"element", 0}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    EXPECT_THAT(
        RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(kReportedHoldsData, kReportedHoldsData));
}

TEST_F(LtaPageCheckHWTest, IsAccessValidReportsPaddingInAnInterleavedSlotPastTheLastPage) {
    // is_access_valid of an element in an interleaved bank's slot that holds no page reports no data.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    // One more tile than banks: only bank 0 holds a page in local slot 1, so at least one of the nodes has padding.
    const TensorParameter t =
        MakeL1InterleavedTileTensorParameter("t", mesh_device->allocator()->get_num_banks(BufferType::L1) + 1);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(*mesh_device, MakeElementValidityReportingDMKernel(), {t});
    SetRunArgs(workload, "dm", {{"element", 1 * kElementsPerPage}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::Contains(kReportedNoData));
}

TEST_F(LtaPageCheckHWTest, IsAccessValidOfAnLlkOperandAtATileOffsetCountsTilesFromTheOffset) {
    // is_access_valid of an LLK operand made at a tile offset checks the tile that many tiles after the offset.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 3 tiles high, 2 tiles per shard: local tile 1 holds data on node (0, 0) and is padding on node (1, 0).
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(
        *mesh_device, MakeOffsetOperandReportingComputeKernel(kReportOffsetOperandTileValiditySource), {t});
    SetRunArgs(workload, "compute", {{"first_tile", 1}, {"tile", 0}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(kReportedHoldsData, kReportedNoData));
}

TEST_F(LtaPageCheckHWTest, LlkOperandAtATileOffsetStartsThatManyTilesIn) {
    // An LLK operand that a LocalTensorAccessor makes at TileOffset{1} starts one tile after the region's base.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(
        *mesh_device, MakeOffsetOperandReportingComputeKernel(kReportOffsetOperandAddressSource), {t});
    SetRunArgs(workload, "compute", {{"first_tile", 1}, {"tile", 0}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    // A bfloat16 32x32 tile is 2048 B: 128 16-byte L1 words.
    EXPECT_THAT(RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(128u, 128u));
}

TEST_F(LtaPageCheckHWTest, IsAccessValidOfAnLlkOperandOfAnAccessorWithBoundsCheckOffHasNoValue) {
    // An LLK operand of a LocalTensorAccessor made with BoundsCheck::Off has no check, so is_access_valid of its tile
    // has no value.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Blackhole-only: the 2.0 compute API does not compile on other architectures";
    }
    // 3 tiles high, 2 tiles per shard: local tile 1 is padding on node (1, 0).
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(
        *mesh_device,
        MakeOffsetOperandReportingComputeKernel(MakeBoundsCheckOperandTileValiditySource("BoundsCheck::Off")),
        {t});
    SetRunArgs(workload, "compute", {{"first_tile", 0}, {"tile", 1}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    EXPECT_THAT(
        RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(kReportedUnchecked, kReportedUnchecked));
}

TEST_F(LtaPageCheckHWTest, NocReadFromAPaddingPageAsserts) {
    // A NoC read from a page of a partial shard that holds no tensor data trips a device assert.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    // 3 tiles high, 2 tiles per shard: local page 1 of node (1, 0) is padding.
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload =
        MakeTwoNodeWorkload(*mesh_device, MakeNocPageCopyDMKernel(MakeNocPageCopySource("tensor::t")), {t});
    SetRunArgs(workload, "dm", {{"page", 1}}, {{"t", &tensor}});

    EXPECT_FALSE(RunAndReadWatcherException(*mesh_device, workload).empty());
}

TEST_F(LtaPageCheckHWTest, NocReadFromAPaddingPageOfAnAccessorWithBoundsCheckOffDoesNotAssert) {
    // A LocalTensorAccessor made with BoundsCheck::Off does not check NoC transfers, so reading a padding page passes.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    // 3 tiles high, 2 tiles per shard: local page 1 of node (1, 0) is padding.
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(
        *mesh_device, MakeNocPageCopyDMKernel(MakeNocPageCopySource("tensor::t, BoundsCheck::Off")), {t});
    SetRunArgs(workload, "dm", {{"page", 1}}, {{"t", &tensor}});

    EXPECT_EQ(RunAndReadWatcherException(*mesh_device, workload), "");
}

TEST_F(LtaPageCheckHWTest, IsAccessValidOfAnElementOfAnAccessorWithBoundsCheckOffHasNoValue) {
    // A LocalTensorAccessor made with BoundsCheck::Off has no page check, so is_access_valid of an element has no
    // value.
    std::shared_ptr<distributed::MeshDevice> mesh_device = devices_.at(0);
    // 3 tiles high, 2 tiles per shard: local page 1 holds data on node (0, 0) and is padding on node (1, 0).
    const TensorParameter t = MakeShardedTensorParameter("t", Shape{3 * 32, 32}, {2 * 32, 32}, /*num_cores=*/2);
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device, t.spec);
    KernelSpec kernel = MakeElementValidityReportingDMKernel();
    kernel.source = KernelSpec::SourceCode{kReportUncheckedElementValiditySource};
    distributed::MeshWorkload workload = MakeTwoNodeWorkload(*mesh_device, kernel, {t});
    SetRunArgs(workload, "dm", {{"element", 1 * kElementsPerPage}, {"report_addr", kReportAddr}}, {{"t", &tensor}});

    EXPECT_THAT(
        RunAndReadReports(*mesh_device, workload), ::testing::ElementsAre(kReportedUnchecked, kReportedUnchecked));
}

}  // namespace
}  // namespace tt::tt_metal::experimental
