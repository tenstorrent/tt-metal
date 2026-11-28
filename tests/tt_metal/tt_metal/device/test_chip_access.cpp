// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The contract of a Metal context opened without chip access (impl/context/chip_access.hpp): its host state is the
// live board's, nothing reaches a chip, and the next normal open runs programs again.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <initializer_list>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <unistd.h>

#include <tt-umd/pcie/pci_device.hpp>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <internal/dry_run.hpp>
#include <tt-metalium/experimental/dry_run.hpp>
#include <tt-metalium/experimental/kernel_cache.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/data_movement_hardware_config.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "context/metal_env_accessor.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/chip_access.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/device/device_manager.hpp"
#include "impl/device/firmware/fabric_firmware_initializer.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build_cache_telemetry.hpp"
#include "jit_build/build_env_manager.hpp"
#include "llrt/hal.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt {
// The cluster's chip I/O switch is MetalContext's alone. This is the tests' way to it, and to the one checked method
// that is private: a friend of tt::Cluster.
struct ChipIoSwitchForTest {
    static void set(Cluster& cluster, bool enabled) { cluster.set_chip_io_enabled(enabled); }
    static void assert_risc_reset(Cluster& cluster) { cluster.assert_risc_reset(); }
};
}  // namespace tt

namespace tt::tt_metal {
// The tests' way to a device manager's failed open: a friend of DeviceManager.
struct DeviceManagerFaultForTest {
    static void throw_after_activation(DeviceManager& manager, bool on) {
        manager.throw_after_activation_for_test_ = on;
    }
    // As in a process whose first open is the one that fails: no open has succeeded yet.
    static void forget_that_an_open_succeeded(DeviceManager& manager) { manager.is_initialized_ = false; }
    // Whether the fabric firmware initializer of the manager's last open counts as initialized.
    static bool fabric_initialized(DeviceManager& manager) {
        const auto it = manager.initializers_.find(FabricFirmwareInitializer::key);
        return it != manager.initializers_.end() && it->second->is_initialized();
    }
};
}  // namespace tt::tt_metal

// A named namespace: these tests are compiled in one unit with the other device tests.
namespace tt::tt_metal::chip_access_test {

// One data-movement kernel that writes its second runtime arg to the L1 address in its first.
constexpr const char* MARKER_KERNEL = "tests/tt_metal/tt_metal/test_kernels/misc/write_l1_marker.cpp";
constexpr const char* BLANK_DATAFLOW_KERNEL = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";
constexpr const char* BLANK_COMPUTE_KERNEL = "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp";
const CoreCoord CORE{0, 0};

struct Opened {
    uint64_t build_key = 0;
    uint32_t compiled = 0;          // compiler and linker runs between making the corpus and the end of its enqueue
    bool has_marker = false;        // the corpus has the marker kernel (not on Quasar)
    uint32_t marker_read_back = 0;  // only on a device with chip access, and with the marker kernel
};

// Meshes the tests open, closed again by the fixture when a check or a throw ended a test before its own close: a
// device left open would fail every later test at its request for chip access.
std::vector<std::shared_ptr<distributed::MeshDevice>>& opened_meshes() {
    static std::vector<std::shared_ptr<distributed::MeshDevice>> meshes;
    return meshes;
}
std::shared_ptr<distributed::MeshDevice> remember(std::shared_ptr<distributed::MeshDevice> mesh) {
    opened_meshes().push_back(mesh);
    return mesh;
}
void close_remembered_meshes() {
    for (auto& mesh : opened_meshes()) {
        try {
            if (mesh && mesh->is_initialized()) {
                mesh->close();
            }
        } catch (const std::exception&) {
        }
    }
    opened_meshes().clear();
}

bool is_quasar(distributed::MeshDevice& mesh) {
    return mesh.impl().metal_context().hal().get_arch() == tt::ARCH::QUASAR;
}

// A ProgramSpec with one data-movement kernel on node (0, 0).
ProgramSpec make_one_kernel_spec() {
    ProgramSpec spec;
    spec.name = "chip_access_spec";
    spec.kernels = {KernelSpec{
        .unique_id = KernelSpecName{"dm_kernel"},
        .source = KernelSpec::SourceCode{"void kernel_main() {}"},
        .num_threads = 1,
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}}}};
    spec.work_units = std::vector<WorkUnitSpec>{
        WorkUnitSpec{.name = "work_unit", .kernels = {KernelSpecName{"dm_kernel"}}, .target_nodes = NodeCoord{0, 0}}};
    return spec;
}

// A small corpus: a data-movement kernel with runtime args, one with compile-time args and defines, a compute kernel.
// On Quasar, whose kernels are other classes that these legacy configs do not make, the corpus is the one-kernel
// ProgramSpec: there is no marker to read back there.
// `variant` is a define of one kernel: a value no run has used gives that kernel a hash no run has built.
distributed::MeshWorkload make_corpus(
    distributed::MeshDevice& mesh, uint32_t marker_addr, uint32_t marker, const std::string& variant = "1") {
    if (is_quasar(mesh)) {
        return distributed::MeshWorkload(mesh, make_one_kernel_spec());
    }
    Program program = CreateProgram(mesh);
    KernelHandle marker_kernel = CreateKernel(
        program,
        MARKER_KERNEL,
        CORE,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    SetRuntimeArgs(program, marker_kernel, CORE, {marker_addr, marker});
    CreateKernel(
        program,
        BLANK_DATAFLOW_KERNEL,
        CORE,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = {7, 11},
            .defines = {{"CHIP_ACCESS_TEST", variant}}});
    CreateKernel(program, BLANK_COMPUTE_KERNEL, CORE, ComputeConfig{});
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh.shape()), std::move(program));
    return workload;
}

uint32_t scratch_address(IDevice* device) {
    // Nothing is allocated in these tests, so the allocator's base is free scratch.
    return static_cast<uint32_t>(device->allocator()->get_base_allocator_addr(HalMemType::L1));
}

// Open device 0 with the access asked for, enqueue the corpus, close.
Opened open_enqueue_close(ChipAccess access, uint32_t marker, const std::string& variant = "1") {
    MetalContext::request_default_chip_access(access);
    auto mesh = remember(distributed::MeshDevice::create_unit_mesh(0));
    MetalContext& context = mesh->impl().metal_context();
    EXPECT_EQ(context.chip_access(), access);
    EXPECT_EQ(context.get_cluster().chip_io_enabled(), access == ChipAccess::Live);
    EXPECT_EQ(context.get_cluster().launches_firmware(), access == ChipAccess::Live);
    EXPECT_TRUE(mesh->is_initialized());

    Opened opened;
    auto* device = mesh->impl().get_devices().at(0);
    opened.build_key = context.build_env_manager().get_device_build_env(device->build_id()).build_key();
    const uint32_t addr = scratch_address(device);
    opened.has_marker = !is_quasar(*mesh);
    if (access == ChipAccess::Live && opened.has_marker) {
        std::vector<uint32_t> zero{0};
        detail::WriteToDeviceL1(device, CORE, addr, zero);
    }
    auto& telemetry = BuildCacheTelemetry::inst();
    const bool telemetry_was_enabled = telemetry.is_enabled();
    if (!telemetry_was_enabled) {
        telemetry.enable();
    }
    const uint32_t compiled_before = telemetry.get_compile_count();
    auto workload = make_corpus(*mesh, addr, marker, variant);
    auto& cq = mesh->mesh_command_queue();
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    distributed::Finish(cq);
    opened.compiled = telemetry.get_compile_count() - compiled_before;
    if (!telemetry_was_enabled) {
        telemetry.disable();
    }
    if (access == ChipAccess::Live && opened.has_marker) {
        std::vector<uint32_t> words;
        detail::ReadFromDeviceL1(device, CORE, addr, sizeof(uint32_t), words);
        opened.marker_read_back = words.at(0);
    }
    mesh->close();
    return opened;
}

// The Live open ran the corpus: its marker kernel wrote `marker`. Where the corpus has no marker kernel (Quasar) the
// enqueue and the finish returning is all there is to see.
void expect_program_ran(const Opened& live, uint32_t marker) {
    if (live.has_marker) {
        EXPECT_EQ(live.marker_read_back, marker);
    }
}

bool on_a_simulator() { return std::getenv("TT_METAL_SIMULATOR") != nullptr; }

// Whether the default context of this process would be a board's. Asked of the host and the environment, not of a
// Metal context: on a host without a board, creating the default context is the first thing that fails.
bool host_has_a_board() {
    if (on_a_simulator() || std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") != nullptr ||
        experimental::is_mock_mode_registered()) {
        return false;
    }
    return !tt::umd::PCIDevice::enumerate_devices().empty();
}

// A board or a simulator: the targets a request for no chip access is granted on.
bool host_has_a_board_or_simulator() {
    return host_has_a_board() || (on_a_simulator() && !experimental::is_mock_mode_registered());
}

// The option of this process's environment that keeps chip access (MetalContext::decide_chip_access), with the reason
// the context counts it under; none: {nullptr, nullptr}.
std::pair<const char*, const char*> environment_option_that_needs_the_chip() {
    for (const auto& [variable, reason] : std::initializer_list<std::pair<const char*, const char*>>{
             {"TT_METAL_WATCHER", "watcher"},
             {"TT_METAL_DEVICE_PROFILER", "profiler"},
             {"TT_METAL_STREAMING_PROFILER", "streaming profiler"},
             {"TT_METAL_DPRINT_CORES", "dprint"}}) {
        if (std::getenv(variable) != nullptr) {
            return {variable, reason};
        }
    }
    return {nullptr, nullptr};
}

// Runs in fast and in slow dispatch, on a board and under a simulator (TT_METAL_SIMULATOR): what a context without
// chip access promises does not depend on either.
class ChipAccessFixture : public ::testing::Test {
protected:
    void SetUp() override {
        if (!host_has_a_board_or_simulator()) {
            GTEST_SKIP() << "Needs a board or a simulator: the point is the target's description without its chips.";
        }
        if (const char* variable = environment_option_that_needs_the_chip().first) {
            GTEST_SKIP() << variable << " is set: every open keeps chip access (see ChipAccessOptions).";
        }
    }

    void TearDown() override {
        if (!host_has_a_board_or_simulator()) {
            return;
        }
        close_remembered_meshes();
        MetalContext::request_default_chip_access(ChipAccess::Live);
        // The builds a context without chip access queued are of no use to the next test.
        experimental::dry_run::finish_queued_builds();
    }
};

// What an open without chip access lists for the build stage is what a Live open then needs: the same build key, and
// after the stage the Live open's enqueue of the same programs compiles nothing. One kernel of the corpus has a
// hash no run has built before, so the kernel cache on disk cannot stand in for the queue.
TEST_F(ChipAccessFixture, TheBuildStageBuildsWhatALiveOpenNeeds) {
    const uint64_t ticks = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string variant = std::to_string(ticks ^ (static_cast<uint64_t>(::getpid()) << 40));

    const Opened none = open_enqueue_close(ChipAccess::None, 0xC0FFEE01, variant);
    const auto builds = internal::dry_run::finish_queued_builds(/*drop_queued=*/false);
    EXPECT_EQ(builds.failed, 0u);
    if (none.has_marker) {
        // The legacy corpus is listed, not compiled, by the open without chip access; its new kernel is the stage's.
        EXPECT_EQ(none.compiled, 0u) << "the enqueue on a device without chip access compiled";
        EXPECT_GE(builds.built, 1u) << "the stage did not build the kernel no run has built before";
    }

    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE01, variant);
    expect_program_ran(live, 0xC0FFEE01);
    EXPECT_EQ(none.build_key, live.build_key);
    EXPECT_EQ(live.compiled, 0u) << "the Live open compiled a kernel the open without chip access did not list";
}

TEST_F(ChipAccessFixture, NoClusterIoIsAttemptedAndADirectAttemptThrows) {
    Cluster& cluster = MetalContext::instance().get_cluster();
    const size_t blocked_before = cluster.blocked_chip_io();

    MetalContext::request_default_chip_access(ChipAccess::None);
    auto mesh = remember(distributed::MeshDevice::create_unit_mesh(0));
    ASSERT_EQ(mesh->impl().metal_context().chip_access(), ChipAccess::None);
    auto* device = mesh->impl().get_devices().at(0);
    auto workload = make_corpus(*mesh, scratch_address(device), 0xC0FFEE02);
    auto& cq = mesh->mesh_command_queue();
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/true);
    distributed::Finish(cq);
    // Every method of the cluster that reaches a chip throws and counts while the switch is off, so an unchanged
    // count means that the open and the enqueue did not try one.
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before);

    // What a device without chip access answers in place of a chip read.
    EXPECT_EQ(device->get_clock_rate_mhz(), 0);
    EXPECT_FALSE(mesh->impl().metal_context().device_manager()->is_dispatch_firmware_active());
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before);

    std::vector<uint32_t> words;
    EXPECT_ANY_THROW(detail::ReadFromDeviceL1(device, CORE, scratch_address(device), sizeof(uint32_t), words));
    const size_t blocked_by_the_read = cluster.blocked_chip_io();
    EXPECT_GT(blocked_by_the_read, blocked_before);
    // The way around the cluster's own methods is closed too: the driver is not handed out.
    EXPECT_ANY_THROW((void)cluster.get_driver());
    const size_t blocked_by_both = cluster.blocked_chip_io();
    EXPECT_EQ(blocked_by_both, blocked_by_the_read + 1);
    EXPECT_NO_THROW((void)cluster.get_driver_unchecked());

    mesh->close();
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_by_both) << "the close tried to reach a chip";
    // Closed, and still without chip access: that ends when Live is asked for.
    EXPECT_FALSE(cluster.chip_io_enabled());
    MetalContext::request_default_chip_access(ChipAccess::Live);
    EXPECT_TRUE(cluster.chip_io_enabled());
    EXPECT_TRUE(cluster.launches_firmware());
}

TEST_F(ChipAccessFixture, ALiveOpenAfterItRunsAProgram) {
    open_enqueue_close(ChipAccess::None, 0xC0FFEE03);
    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE04);
    expect_program_ran(live, 0xC0FFEE04);
}

TEST_F(ChipAccessFixture, AskingForLiveWithSuchADeviceOpenIsFatal) {
    MetalContext::request_default_chip_access(ChipAccess::None);
    auto mesh = remember(distributed::MeshDevice::create_unit_mesh(0));
    ASSERT_EQ(mesh->impl().metal_context().chip_access(), ChipAccess::None);
    MetalContext& context = mesh->impl().metal_context();
    EXPECT_ANY_THROW(MetalContext::request_default_chip_access(ChipAccess::Live));
    // The open context is as it was.
    EXPECT_EQ(context.chip_access(), ChipAccess::None);
    mesh->close();
    mesh.reset();

    // And so is the request: a refused one is not kept, so the next open is again without chip access.
    mesh = remember(distributed::MeshDevice::create_unit_mesh(0));
    EXPECT_EQ(context.chip_access(), ChipAccess::None);
    mesh->close();

    // With no device open the request is taken, and the context is torn down in that call.
    EXPECT_NO_THROW(MetalContext::request_default_chip_access(ChipAccess::Live));
    EXPECT_EQ(context.chip_access(), ChipAccess::Live);
    EXPECT_TRUE(context.get_cluster().chip_io_enabled());
}

// The Metal 2.0 invariant on a device without chip access, where work is not sent although no dry run is on (the way
// the precompile plugin's dry pass opens its devices): the three constructors from a ProgramSpec return compiled
// objects, as anywhere else, and enqueuing one reaches no chip.
TEST_F(ChipAccessFixture, SpecConstructorsCompileOnADeviceWithoutChipAccess) {
    MetalContext::request_default_chip_access(ChipAccess::None);
    auto mesh = remember(distributed::MeshDevice::create_unit_mesh(0));
    ASSERT_EQ(mesh->impl().metal_context().chip_access(), ChipAccess::None);
    ASSERT_FALSE(experimental::dry_run::active());
    ASSERT_TRUE(internal::dry_run::active(*mesh));
    Cluster& cluster = mesh->impl().metal_context().get_cluster();
    const size_t blocked_before = cluster.blocked_chip_io();

    const ProgramSpec spec = make_one_kernel_spec();
    const distributed::MeshCoordinateRange devices(mesh->shape());
    {
        Program program(*mesh, spec);
        EXPECT_TRUE(program.impl().is_compiled());

        distributed::MeshWorkload from_one_spec(*mesh, spec);
        distributed::MeshWorkload from_specs(
            *mesh, std::unordered_map<distributed::MeshCoordinateRange, ProgramSpec>{{devices, spec}});
        for (distributed::MeshWorkload* workload : {&from_one_spec, &from_specs}) {
            ASSERT_EQ(workload->get_programs().size(), 1u);
            for (auto& [range, lowered] : workload->get_programs()) {
                EXPECT_TRUE(lowered.impl().is_compiled()) << "range " << range;
            }
        }

        auto& cq = mesh->mesh_command_queue();
        distributed::EnqueueMeshWorkload(cq, from_one_spec, /*blocking=*/true);
        distributed::Finish(cq);
    }
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before);
    mesh->close();
}

// A None initialize that throws inside MetalContext::initialize(), before the watcher server exists, as on the first
// initialization of a process. The context is left half-built and marked; nothing is torn down while the failure
// unwinds. The next open tears it down and starts from nothing: without that it would be handed the half-built
// context, which has no firmware initializer and no watcher server.
TEST_F(ChipAccessFixture, AnInitializeWithoutChipAccessThatThrowsIsTornDownBeforeTheNextOpen) {
    open_enqueue_close(ChipAccess::None, 0xC0FFEE0B);
    MetalContext& context = MetalContext::instance();
    Cluster& cluster = context.get_cluster();
    auto& rtoptions = context.rtoptions();
    const size_t blocked_before = cluster.blocked_chip_io();
    // From nothing: no watcher server, and the initialize below runs whatever its parameters are.
    context.teardown();

    // initialize() resolves the mesh coordinates of the debug features after it has taken its chip access and marked
    // the context initialized, and before it creates the watcher server; a coordinate outside the system mesh is
    // refused there. dprint itself stays off, so the request for no chip access is granted.
    const auto dprint = tt::llrt::RunTimeDebugFeatureDprint;
    const bool all_chips = rtoptions.get_feature_all_chips(dprint);
    rtoptions.set_feature_mesh_coords(dprint, {{1000, 1000}});
    EXPECT_THAT(
        [&] { context.initialize(context.resolve_dispatch_core_config(), 1, {}, DEFAULT_WORKER_L1_SIZE); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("is out of bounds for system mesh shape")));
    rtoptions.set_feature_mesh_coords(dprint, {});
    rtoptions.set_feature_all_chips(dprint, all_chips);

    // Still without chip access, and no chip was touched.
    EXPECT_EQ(context.chip_access(), ChipAccess::None);
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before);

    // The next opens work, without chip access and with it.
    open_enqueue_close(ChipAccess::None, 0xC0FFEE0C);
    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE0D);
    expect_program_ran(live, 0xC0FFEE0D);
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before);
}

// The same failure, then chip access asked back with no open in between: the half-built context is torn down in that
// call.
TEST_F(ChipAccessFixture, AnInitializeWithoutChipAccessThatThrowsIsTornDownWhenLiveIsAskedFor) {
    open_enqueue_close(ChipAccess::None, 0xC0FFEE0F);
    MetalContext& context = MetalContext::instance();
    Cluster& cluster = context.get_cluster();
    auto& rtoptions = context.rtoptions();
    context.teardown();
    const auto dprint = tt::llrt::RunTimeDebugFeatureDprint;
    const bool all_chips = rtoptions.get_feature_all_chips(dprint);
    rtoptions.set_feature_mesh_coords(dprint, {{1000, 1000}});
    EXPECT_ANY_THROW(context.initialize(context.resolve_dispatch_core_config(), 1, {}, DEFAULT_WORKER_L1_SIZE));
    rtoptions.set_feature_mesh_coords(dprint, {});
    rtoptions.set_feature_all_chips(dprint, all_chips);
    ASSERT_EQ(context.chip_access(), ChipAccess::None);

    EXPECT_NO_THROW(MetalContext::request_default_chip_access(ChipAccess::Live));
    EXPECT_EQ(context.chip_access(), ChipAccess::Live);
    EXPECT_TRUE(cluster.chip_io_enabled());
    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE10);
    expect_program_ran(live, 0xC0FFEE10);
}

// A normal initialize that throws after the context was marked initialized and before its firmware initializer exists.
// The context is left as a Live one, as main leaves it, and its teardown and the next open work.
// What this does not cover: a failure in the launch phase, after internal routing was switched on, where the teardown
// has to assert the cores and reset the routing. That needs fault injection in RiscFirmwareInitializer, which does not
// exist.
TEST_F(ChipAccessFixture, ALiveInitializeThatThrowsBeforeTheLaunchLeavesALiveContext) {
    open_enqueue_close(ChipAccess::Live, 0xC0FFEE05);
    MetalContext& context = MetalContext::instance();
    Cluster& cluster = context.get_cluster();
    auto& rtoptions = context.rtoptions();
    const size_t blocked_before = cluster.blocked_chip_io();
    // From nothing, so that the initialize below runs whatever its parameters are.
    context.teardown();

    // MetalContext::initialize refuses this pair of options after it has set the context up to the debug servers.
    rtoptions.set_watcher_enabled(true);
    rtoptions.set_experimental_noc_debug_dump_enabled(true);
    EXPECT_ANY_THROW(context.initialize(context.resolve_dispatch_core_config(), 1, {}, DEFAULT_WORKER_L1_SIZE));
    rtoptions.set_experimental_noc_debug_dump_enabled(false);
    rtoptions.set_watcher_enabled(false);

    EXPECT_EQ(context.chip_access(), ChipAccess::Live);
    EXPECT_TRUE(cluster.chip_io_enabled());
    EXPECT_TRUE(cluster.launches_firmware());
    EXPECT_NO_THROW(context.teardown());
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before);

    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE06);
    expect_program_ran(live, 0xC0FFEE06);
}

// An open without chip access that throws while the device manager opens the devices (the context itself was
// initialized by an earlier open): the context is left as the same failure leaves a context with chip access, and the
// next opens work.
TEST_F(ChipAccessFixture, AnOpenWithoutChipAccessThatThrowsInTheDeviceManagerLeavesTheContextUsable) {
    open_enqueue_close(ChipAccess::None, 0xC0FFEE07);
    MetalContext& context = MetalContext::instance();
    Cluster& cluster = context.get_cluster();
    // Closed and still initialized without chip access, which is what the open below meets.
    ASSERT_EQ(context.chip_access(), ChipAccess::None);
    ASSERT_FALSE(cluster.chip_io_enabled());
    const size_t blocked_before = cluster.blocked_chip_io();

    // The context's own parameters are the same, so its initialize() has nothing to do; the device's allocator then
    // refuses a small-L1 region larger than L1.
    EXPECT_ANY_THROW((void)distributed::MeshDevice::create_unit_mesh(0, /*l1_small_size=*/size_t{1} << 30));

    EXPECT_EQ(context.chip_access(), ChipAccess::None);
    EXPECT_FALSE(cluster.chip_io_enabled());
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before) << "the failed open tried to reach a chip";

    // The next opens work, without chip access and with it.
    open_enqueue_close(ChipAccess::None, 0xC0FFEE08);
    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE09);
    expect_program_ran(live, 0xC0FFEE09);
}

// An open without chip access that throws after it activated its devices closes them: no mesh owns them, and chip
// access could not be asked back over them for the rest of the process. Also when no open of the context has
// succeeded before (the first open of a process). The caller gets the open's own error, and no chip is reached.
// Nothing is opened after the failed open here: chip access is given back at once.
TEST_F(ChipAccessFixture, AnOpenWithoutChipAccessThatThrowsAfterActivationClosesItsDevices) {
    open_enqueue_close(ChipAccess::None, 0xC0FFEE11);
    MetalContext& context = MetalContext::instance();
    DeviceManager& manager = *context.device_manager();
    const size_t blocked_before = context.get_cluster().blocked_chip_io();
    DeviceManagerFaultForTest::forget_that_an_open_succeeded(manager);

    DeviceManagerFaultForTest::throw_after_activation(manager, true);
    EXPECT_THAT(
        [] { (void)distributed::MeshDevice::create_unit_mesh(0); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("Test fault")));
    DeviceManagerFaultForTest::throw_after_activation(manager, false);
    EXPECT_TRUE(manager.get_all_active_devices().empty()) << "the failed open left a device active";
    EXPECT_EQ(context.get_cluster().blocked_chip_io(), blocked_before) << "closing the devices tried to reach a chip";

    EXPECT_NO_THROW(MetalContext::request_default_chip_access(ChipAccess::Live));
    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE12);
    expect_program_ran(live, 0xC0FFEE12);
}

// A mesh that is open while another open of the context throws keeps its devices: the failed open closes devices only
// when none was open before it. Chip access is still not given back over the open mesh.
TEST_F(ChipAccessFixture, AFailedOpenWithoutChipAccessLeavesTheDevicesOfAnOpenMesh) {
    MetalContext::request_default_chip_access(ChipAccess::None);
    auto mesh = remember(distributed::MeshDevice::create_unit_mesh(0));
    MetalContext& context = mesh->impl().metal_context();
    DeviceManager& manager = *context.device_manager();

    DeviceManagerFaultForTest::throw_after_activation(manager, true);
    EXPECT_ANY_THROW((void)distributed::MeshDevice::create_unit_mesh(0));
    DeviceManagerFaultForTest::throw_after_activation(manager, false);
    EXPECT_FALSE(manager.get_all_active_devices().empty()) << "the failed open closed the devices of an open mesh";
    EXPECT_TRUE(mesh->is_initialized());
    EXPECT_ANY_THROW(MetalContext::request_default_chip_access(ChipAccess::Live));
    EXPECT_EQ(context.chip_access(), ChipAccess::None);

    mesh->close();
    EXPECT_TRUE(manager.get_all_active_devices().empty());
    EXPECT_NO_THROW(MetalContext::request_default_chip_access(ChipAccess::Live));
    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE15);
    expect_program_ran(live, 0xC0FFEE15);
}

// The same with a fault of Metal's own, on a board that has it: on an N300 the tensix mux extension finds no mux cores
// with ethernet dispatch cores on the ROW axis (what ttnn resolves for a mux config there), and open_devices throws
// right after it activated both chips. No test fault is used, and nothing is opened between the failed open and the
// request for chip access.
TEST_F(ChipAccessFixture, AMuxOpenOnTheRowAxisWithoutChipAccessThrowsAndClosesItsDevices) {
    MetalContext::request_default_chip_access(ChipAccess::None);
    MetalContext& context = MetalContext::instance();
    const Cluster& cluster = context.get_cluster();
    if (cluster.arch() != tt::ARCH::WORMHOLE_B0 || cluster.number_of_devices() != 2 ||
        cluster.number_of_pci_devices() != 1) {
        GTEST_SKIP() << "Needs an N300: the fault is its missing mux cores on the ROW axis.";
    }
    const size_t blocked_before = cluster.blocked_chip_io();

    tt::tt_fabric::SetFabricConfig(
        tt::tt_fabric::FabricConfig::FABRIC_1D,
        tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
        std::nullopt,
        tt::tt_fabric::FabricTensixConfig::MUX);
    std::string error;
    try {
        remember(distributed::MeshDevice::create(
                     distributed::MeshDeviceConfig(distributed::SystemMesh::instance().shape()),
                     DEFAULT_L1_SMALL_SIZE,
                     DEFAULT_TRACE_REGION_SIZE,
                     1,
                     DispatchCoreConfig(DispatchCoreType::ETH, DispatchCoreAxis::ROW)))
            ->close();
    } catch (const std::exception& e) {
        error = e.what();
    }
    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
    // On this board the open has to end with that fault: another ending means the test no longer reaches the fix.
    // The fault is main's. When it is fixed this test goes; the test with the injected fault above and the one below
    // still cover a failed open.
    ASSERT_THAT(error, ::testing::HasSubstr("No logical fabric mux cores"));
    EXPECT_TRUE(context.device_manager()->get_all_active_devices().empty()) << "the failed open left a device active";
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before) << "the failed open tried to reach a chip";

    EXPECT_NO_THROW(MetalContext::request_default_chip_access(ChipAccess::Live));
    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE16);
    expect_program_ran(live, 0xC0FFEE16);
}

// A throw inside the activation itself: with fabric configured, a unit mesh of one chip of a board that has a chip
// behind it is refused after that chip was activated ("Device 1 is not active", in add_devices_to_pool). Without chip
// access the chip it activated is closed as well, the next open without chip access works, and chip access is given
// back.
TEST_F(ChipAccessFixture, AFabricUnitMeshBesideARemoteChipThrowsAndClosesTheChipItActivated) {
    MetalContext::request_default_chip_access(ChipAccess::None);
    MetalContext& context = MetalContext::instance();
    const Cluster& cluster = context.get_cluster();
    if (cluster.number_of_pci_devices() == cluster.number_of_devices() || cluster.is_galaxy_cluster()) {
        GTEST_SKIP() << "Needs a chip that is not on PCIe (N300, T3K).";
    }
    const size_t blocked_before = cluster.blocked_chip_io();

    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D);
    EXPECT_THAT(
        [] { (void)distributed::MeshDevice::create_unit_mesh(0); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("is not active")));
    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
    EXPECT_TRUE(context.device_manager()->get_all_active_devices().empty()) << "the failed open left a device active";
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before) << "the failed open tried to reach a chip";

    // What a dry pass does next: another open on the same device manager, which initializes the closed chip again.
    open_enqueue_close(ChipAccess::None, 0xC0FFEE19);
    EXPECT_NO_THROW(MetalContext::request_default_chip_access(ChipAccess::Live));
    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE18);
    expect_program_ran(live, 0xC0FFEE18);
}

// A second context, on a mock cluster, beside a board's context without chip access: each cluster has its own switch.
TEST_F(ChipAccessFixture, AMockContextBesideItIsNotAffected) {
    MetalContext::request_default_chip_access(ChipAccess::None);
    auto mesh = remember(distributed::MeshDevice::create_unit_mesh(0));
    MetalContext& board_context = mesh->impl().metal_context();
    ASSERT_EQ(board_context.chip_access(), ChipAccess::None);

    {
        MetalEnv mock_env(MetalEnvDescriptor{
            .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
        auto mock_mesh = distributed::MeshDevice::open_mesh_device(
            mock_env, distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
        MetalContext& mock_context = mock_mesh->impl().metal_context();
        EXPECT_NE(&mock_context, &board_context);
        EXPECT_EQ(mock_context.chip_access(), ChipAccess::Live);
        EXPECT_TRUE(mock_context.get_cluster().chip_io_enabled());
        EXPECT_FALSE(mock_context.get_cluster().launches_firmware());
        EXPECT_NO_THROW(mock_context.get_cluster().l1_barrier(0));
        // And the board's context is still without chip access.
        EXPECT_EQ(board_context.chip_access(), ChipAccess::None);
        EXPECT_FALSE(board_context.get_cluster().chip_io_enabled());
        mock_mesh->close();
    }

    mesh->close();
}

// --- Fabric without chip access ---
//
// Every comparison starts cold for fabric kernels (forget_fabric_kernels): nothing in the process remembers having
// built or queued one and none is on disk, so the cache afterwards lists exactly the fabric kernels the open built or
// queued, not what an earlier run left there.

// The fabric kernels ("<name>/<hash>": routers, muxes) in the given kernel roots.
std::set<std::string> fabric_kernels_in(const std::set<std::string>& kernel_roots) {
    std::set<std::string> kernels;
    for (const auto& root : kernel_roots) {
        if (!std::filesystem::exists(root)) {
            continue;
        }
        for (const auto& name : std::filesystem::directory_iterator(root)) {
            if (name.path().filename().string().find("fabric") == std::string::npos) {
                continue;
            }
            for (const auto& hash : std::filesystem::directory_iterator(name.path())) {
                kernels.insert(name.path().filename().string() + "/" + hash.path().filename().string());
            }
        }
    }
    return kernels;
}

void forget_fabric_kernels(const std::set<std::string>& kernel_roots) {
    experimental::ClearKernelCache();
    for (const auto& root : kernel_roots) {
        if (!std::filesystem::exists(root)) {
            continue;
        }
        for (const auto& name : std::filesystem::directory_iterator(root)) {
            if (name.path().filename().string().find("fabric") != std::string::npos) {
                std::filesystem::remove_all(name.path());
            }
        }
    }
}

size_t fallbacks(const MetalContext& context) {
    size_t total = 0;
    for (const auto& [reason, count] : context.chip_access_fallbacks()) {
        total += count;
    }
    return total;
}

struct MeshOpened {
    size_t blocked = 0;                    // chip accesses blocked by the open, the close and the DISABLED after it
    size_t fallbacks = 0;                  // opens that kept chip access although None was asked
    std::set<std::string> kernel_roots;    // of every device of the mesh (chips can differ in build key)
    std::set<std::string> fabric_kernels;  // in those roots after the close, queued builds finished
};

enum class Fabric { None, ForTheMesh };

// Open the system mesh with the access asked for, with fabric (FABRIC_1D where the mesh is a line, FABRIC_2D
// otherwise) or without a fabric config, close it, disable fabric as a fixture does, finish what was queued.
MeshOpened open_system_mesh_and_close(ChipAccess access, Fabric fabric) {
    MetalContext::request_default_chip_access(access);
    const auto shape = distributed::SystemMesh::instance().shape();
    if (fabric == Fabric::ForTheMesh) {
        const bool line = shape.dims() == 2 && (shape[0] == 1 || shape[1] == 1);
        tt::tt_fabric::SetFabricConfig(
            line ? tt::tt_fabric::FabricConfig::FABRIC_1D : tt::tt_fabric::FabricConfig::FABRIC_2D);
    }
    MetalContext& context = MetalContext::instance();
    const size_t blocked_before = context.get_cluster().blocked_chip_io();
    const size_t fallbacks_before = fallbacks(context);

    auto mesh = remember(distributed::MeshDevice::create(distributed::MeshDeviceConfig(shape)));
    EXPECT_EQ(mesh->impl().metal_context().chip_access(), access);
    MeshOpened opened;
    for (auto* device : mesh->impl().get_devices()) {
        opened.kernel_roots.insert(
            context.build_env_manager().get_device_build_env(device->build_id()).build_env.get_out_kernel_root_path());
    }
    mesh->close();
    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
    experimental::dry_run::finish_queued_builds(/*drop_queued=*/false);

    opened.blocked = context.get_cluster().blocked_chip_io() - blocked_before;
    opened.fallbacks = fallbacks(context) - fallbacks_before;
    opened.fabric_kernels = fabric_kernels_in(opened.kernel_roots);
    return opened;
}

class ChipAccessFabricFixture : public ChipAccessFixture {
protected:
    void SetUp() override {
        ChipAccessFixture::SetUp();
        if (IsSkipped()) {
            return;
        }
        if (MetalContext::instance().get_cluster().number_of_devices() < 2) {
            GTEST_SKIP() << "Fabric needs at least two chips.";
        }
        // The kernel roots of the system mesh, from an open without chip access and without fabric (it builds no
        // fabric kernel).
        kernel_roots_ = open_system_mesh_and_close(ChipAccess::None, Fabric::None).kernel_roots;
    }

    std::set<std::string> kernel_roots_;
};

// A fabric mesh opened without chip access is not a fallback, reaches no chip, and queues the fabric kernels a normal
// open needs: from cold, the normal open after it compiles no fabric kernel of its own, and launches and syncs its
// routers (its open returns).
TEST_F(ChipAccessFabricFixture, WithoutChipAccessThenLive) {
    forget_fabric_kernels(kernel_roots_);
    const MeshOpened none = open_system_mesh_and_close(ChipAccess::None, Fabric::ForTheMesh);
    EXPECT_EQ(none.fallbacks, 0u);
    EXPECT_EQ(none.blocked, 0u);
    EXPECT_FALSE(none.fabric_kernels.empty()) << "the open without chip access queued no fabric kernel";

    experimental::ClearKernelCache();  // the binaries stay on disk: the normal open compiles only what is missing
    const MeshOpened live = open_system_mesh_and_close(ChipAccess::Live, Fabric::ForTheMesh);
    EXPECT_EQ(live.blocked, 0u);
    EXPECT_EQ(live.fabric_kernels, none.fabric_kernels) << "the normal open compiled fabric kernels the queue missed";
}

// The other order, each from cold: the fabric kernels an open without chip access queues are the ones a normal open
// compiles, and a normal open after it still launches its routers.
TEST_F(ChipAccessFabricFixture, LiveThenWithoutChipAccessThenLive) {
    forget_fabric_kernels(kernel_roots_);
    const MeshOpened live = open_system_mesh_and_close(ChipAccess::Live, Fabric::ForTheMesh);
    EXPECT_FALSE(live.fabric_kernels.empty());

    forget_fabric_kernels(kernel_roots_);
    const MeshOpened none = open_system_mesh_and_close(ChipAccess::None, Fabric::ForTheMesh);
    EXPECT_EQ(none.fallbacks, 0u);
    EXPECT_EQ(none.blocked, 0u);
    EXPECT_EQ(none.fabric_kernels, live.fabric_kernels);

    const MeshOpened live_again = open_system_mesh_and_close(ChipAccess::Live, Fabric::ForTheMesh);
    EXPECT_EQ(live_again.blocked, 0u);
    EXPECT_EQ(live_again.fabric_kernels, live.fabric_kernels);
}

// A mesh with a remote chip and no fabric config: the device manager turns fabric on for dispatch. Without chip access
// that is no fallback, reaches no chip, and queues the fabric kernels (routers, relay mux) a normal open of the same
// mesh compiles.
TEST_F(ChipAccessFabricFixture, FabricForDispatchWithoutChipAccess) {
    if (!MetalContext::instance().rtoptions().get_fast_dispatch()) {
        GTEST_SKIP() << "Slow dispatch: the device manager turns fabric on for dispatch in fast dispatch only.";
    }
    Cluster& cluster = MetalContext::instance().get_cluster();
    if (cluster.number_of_pci_devices() == cluster.number_of_devices() && !cluster.is_galaxy_cluster()) {
        GTEST_SKIP() << "Every chip is on PCIe: dispatch needs no fabric here.";
    }
    forget_fabric_kernels(kernel_roots_);
    const MeshOpened none = open_system_mesh_and_close(ChipAccess::None, Fabric::None);
    EXPECT_EQ(none.fallbacks, 0u);
    EXPECT_EQ(none.blocked, 0u);
    EXPECT_FALSE(none.fabric_kernels.empty());

    experimental::ClearKernelCache();
    const MeshOpened live = open_system_mesh_and_close(ChipAccess::Live, Fabric::None);
    EXPECT_EQ(live.blocked, 0u);
    EXPECT_EQ(live.fabric_kernels, none.fabric_kernels);
}

// Not covered here: the manager-mode matrix of that route (FabricManagerMode::ENABLED builds layouts and queues
// nothing), which needs a fabric manager on the board; a mock never takes it (it compiles in line,
// FabricFirmwareInitializer::router_build_without_firmware).

// No board needed: the predicate and the throw on a mock cluster, and a request for None that a mock does not get.
TEST(ChipAccessMock, CPU_PredicateThrowAndRefusedRequest) {
    MetalEnv mock_env(MetalEnvDescriptor{
        .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    const ContextId context_id{MetalEnvAccessor(mock_env).impl().ensure_context_registered(mock_env)};
    MetalContext& context = MetalContext::instance(context_id);
    context.request_chip_access(ChipAccess::None);
    auto mesh = distributed::MeshDevice::open_mesh_device(
        mock_env, distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
    ASSERT_EQ(&mesh->impl().metal_context(), &context);

    // A mock keeps its own way of reaching no chip: the request is not granted, and that is counted.
    EXPECT_EQ(context.chip_access(), ChipAccess::Live);
    ASSERT_EQ(context.chip_access_fallbacks().size(), 1u);
    EXPECT_GE(context.chip_access_fallbacks().begin()->second, 1u);
    Cluster& cluster = context.get_cluster();
    EXPECT_TRUE(cluster.chip_io_enabled());
    EXPECT_FALSE(cluster.launches_firmware());
    EXPECT_NO_THROW(cluster.l1_barrier(0));

    // The cluster's switch by itself: every chip access throws and is counted, and nothing else changes.
    const size_t blocked_before = cluster.blocked_chip_io();
    ChipIoSwitchForTest::set(cluster, false);
    EXPECT_FALSE(cluster.launches_firmware());
    EXPECT_ANY_THROW(cluster.l1_barrier(0));
    EXPECT_ANY_THROW((void)cluster.get_device_aiclk(0));
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before + 2);
    ChipIoSwitchForTest::set(cluster, true);
    EXPECT_NO_THROW(cluster.l1_barrier(0));
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before + 2);

    mesh->close();
}

// Guard coverage. Every public method of tt::Cluster that reads or writes a chip, and get_driver(), called with the
// switch off: each throws before it reaches the driver and counts once. The rows are the "checked" list of
// tt_cluster.hpp; a chip I/O method added to the class needs its check and its row here.
TEST(ChipAccessMock, CPU_EveryChipIoMethodOfTheClusterThrowsAndCountsWhileSwitchedOff) {
    MetalEnv mock_env(MetalEnvDescriptor{
        .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    auto mesh = distributed::MeshDevice::open_mesh_device(
        mock_env, distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
    MetalContext& context = mesh->impl().metal_context();
    Cluster& cluster = context.get_cluster();

    const ChipId chip = 0;
    const CoreCoord virtual_core{1, 1};
    const tt_cxy_pair core(chip, virtual_core);
    const uint64_t addr = 0;
    uint32_t word = 0;
    std::vector<uint32_t> words;
    const std::vector<std::pair<const char*, std::function<void()>>> chip_io_methods = {
        {"get_device_aiclk", [&] { (void)cluster.get_device_aiclk(chip); }},
        {"get_arc_timer_heartbeat", [&] { (void)cluster.get_arc_timer_heartbeat(chip); }},
        {"deassert_risc_reset_at_core", [&] { cluster.deassert_risc_reset_at_core(core, tt::umd::RiscType::ALL); }},
        {"assert_risc_reset_at_core", [&] { cluster.assert_risc_reset_at_core(core, tt::umd::RiscType::ALL); }},
        {"write_dram_vec", [&] { cluster.write_dram_vec(&word, sizeof(word), chip, /*dram_view=*/0, addr); }},
        {"read_dram_vec", [&] { cluster.read_dram_vec(&word, sizeof(word), chip, /*dram_view=*/0, addr); }},
        {"write_core", [&] { cluster.write_core(&word, sizeof(word), core, addr); }},
        {"write_core_immediate", [&] { cluster.write_core_immediate(&word, sizeof(word), core, addr); }},
        {"read_core, to a pointer", [&] { cluster.read_core(&word, sizeof(word), core, addr); }},
        {"read_core, to a vector", [&] { cluster.read_core(words, sizeof(word), core, addr); }},
        {"write_reg", [&] { cluster.write_reg(&word, core, addr); }},
        {"read_reg", [&] { cluster.read_reg(&word, core, addr); }},
        {"noc_multicast_write, core pairs",
         [&] { cluster.noc_multicast_write(&word, sizeof(word), core, core, addr); }},
        {"noc_multicast_write, chip and cores",
         [&] { cluster.noc_multicast_write(&word, sizeof(word), chip, virtual_core, virtual_core, addr); }},
        {"write_sysmem", [&] { cluster.write_sysmem(&word, sizeof(word), addr, chip, /*channel=*/0); }},
        {"read_sysmem", [&] { cluster.read_sysmem(&word, sizeof(word), addr, chip, /*channel=*/0); }},
        {"advance_device_execution", [&] { cluster.advance_device_execution(chip); }},
        {"dram_barrier", [&] { cluster.dram_barrier(chip); }},
        {"l1_barrier, a chip", [&] { cluster.l1_barrier(chip); }},
        {"l1_barrier, cores", [&] { cluster.l1_barrier(chip, std::set<CoreCoord>{virtual_core}); }},
        {"rediscover_ethernet_links", [&] { cluster.rediscover_ethernet_links(); }},
        {"configure_ethernet_cores_for_remote_transfers",
         [&] { cluster.configure_ethernet_cores_for_remote_transfers(chip, {}); }},
        {"set_internal_routing_info_for_ethernet_cores",
         [&] { cluster.set_internal_routing_info_for_ethernet_cores(context.get_control_plane(), true); }},
        {"get_driver", [&] { (void)cluster.get_driver(); }},
        {"assert_risc_reset", [&] { ChipIoSwitchForTest::assert_risc_reset(cluster); }},
    };

    ChipIoSwitchForTest::set(cluster, false);
    for (const auto& [name, call] : chip_io_methods) {
        const size_t blocked_before = cluster.blocked_chip_io();
        EXPECT_ANY_THROW(call()) << name;
        EXPECT_EQ(cluster.blocked_chip_io(), blocked_before + 1) << name;
    }
    // What is not a context's chip I/O answers as before.
    const size_t blocked = cluster.blocked_chip_io();
    EXPECT_NO_THROW((void)cluster.get_driver_unchecked());
    EXPECT_NO_THROW((void)cluster.get_cluster_desc());
    EXPECT_NO_THROW((void)cluster.get_soc_desc(chip));
    EXPECT_EQ(cluster.blocked_chip_io(), blocked);
    ChipIoSwitchForTest::set(cluster, true);

    mesh->close();
}

// An open that asked for no chip access with an option that needs the chip: it is a Live open, and the context counts
// it under the option's name. Returns the count after the open.
size_t opens_refused_for(const std::string& reason) {
    MetalContext::request_default_chip_access(ChipAccess::None);
    auto mesh = distributed::MeshDevice::create_unit_mesh(0);
    MetalContext& context = mesh->impl().metal_context();
    EXPECT_EQ(context.chip_access(), ChipAccess::Live) << reason;
    EXPECT_TRUE(context.get_cluster().chip_io_enabled()) << reason;
    EXPECT_TRUE(context.get_cluster().launches_firmware()) << reason;
    const auto& counts = context.chip_access_fallbacks();
    const auto counted = counts.find(reason);
    const size_t opens = counted == counts.end() ? 0 : counted->second;
    mesh->close();
    MetalContext::request_default_chip_access(ChipAccess::Live);
    return opens;
}

// Set (or clear) one environment variable for the object's life and put the old value back.
class ScopedEnvironmentVariable {
public:
    ScopedEnvironmentVariable(const char* name, const std::optional<std::string>& value) : name_(name) {
        if (const char* old = std::getenv(name)) {
            old_ = old;
        }
        apply(value);
    }
    ~ScopedEnvironmentVariable() { apply(old_); }
    ScopedEnvironmentVariable(const ScopedEnvironmentVariable&) = delete;
    ScopedEnvironmentVariable& operator=(const ScopedEnvironmentVariable&) = delete;

private:
    void apply(const std::optional<std::string>& value) {
        if (value.has_value()) {
            setenv(name_, value->c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }
    const char* name_;
    std::optional<std::string> old_;
};

// The whole list of reasons to keep chip access, asked of MetalContext::reason_to_keep_chip_access() with runtime
// options built from the environment a user would set, the way a MetalEnv builds them. No board: every row runs in
// every test job, the two profilers included.
TEST(ChipAccessDecision, CPU_EveryOptionThatNeedsTheChipIsAReasonToKeepChipAccess) {
    // The debug features (dprint among them) are read from the environment with a Hal: a mock environment's.
    MetalEnv mock_env(MetalEnvDescriptor{
        .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    const Hal& hal = MetalEnvAccessor(mock_env).impl().get_hal();
    const std::vector<std::pair<const char*, const char*>> variables = {
        {"TT_METAL_WATCHER", "1"},
        {"TT_METAL_DEVICE_PROFILER", "1"},
        {"TT_METAL_STREAMING_PROFILER", "1"},
        {"TT_METAL_DPRINT_CORES", "0,0"},
    };
    const auto reason_with = [&](const char* set) -> std::string {
        // Only `set` of the four is in the environment the options are built from.
        std::vector<std::unique_ptr<ScopedEnvironmentVariable>> environment;
        for (const auto& [name, value] : variables) {
            environment.push_back(std::make_unique<ScopedEnvironmentVariable>(
                name, set != nullptr && std::string(set) == name ? std::optional<std::string>(value) : std::nullopt));
        }
        tt::llrt::RunTimeOptions rtoptions;
        rtoptions.ParseAllFeatureEnv(hal);
        const char* reason = MetalContext::reason_to_keep_chip_access(
            /*mock_or_emulated=*/false, /*more_than_one_rank=*/false, rtoptions);
        return reason == nullptr ? "" : reason;
    };
    EXPECT_EQ(reason_with(nullptr), "");
    EXPECT_EQ(reason_with("TT_METAL_WATCHER"), "watcher");
    EXPECT_EQ(reason_with("TT_METAL_DEVICE_PROFILER"), "profiler");
    EXPECT_EQ(reason_with("TT_METAL_STREAMING_PROFILER"), "streaming profiler");
    EXPECT_EQ(reason_with("TT_METAL_DPRINT_CORES"), "dprint");

    // A mock or emulated cluster, and a job of more than one rank, keep chip access whatever the options are.
    std::vector<std::unique_ptr<ScopedEnvironmentVariable>> environment;
    for (const auto& [name, value] : variables) {
        environment.push_back(std::make_unique<ScopedEnvironmentVariable>(name, std::nullopt));
    }
    tt::llrt::RunTimeOptions rtoptions;
    rtoptions.ParseAllFeatureEnv(hal);
    EXPECT_STREQ(MetalContext::reason_to_keep_chip_access(true, false, rtoptions), "mock or emulated cluster");
    EXPECT_STREQ(MetalContext::reason_to_keep_chip_access(false, true, rtoptions), "multi-host");
    EXPECT_EQ(MetalContext::reason_to_keep_chip_access(false, false, rtoptions), nullptr);
}

// The wiring of that list on a board: with an option set, an open that asked for no chip access is a Live one and is
// counted under the option's name.
TEST(ChipAccessOptions, AnOptionThatNeedsTheChipKeepsChipAccessAndIsCounted) {
    if (!host_has_a_board()) {
        GTEST_SKIP() << "Needs a board.";
    }
    if (const char* reason = environment_option_that_needs_the_chip().second) {
        const size_t first = opens_refused_for(reason);
        EXPECT_GE(first, 1u) << reason;
        EXPECT_EQ(opens_refused_for(reason), first + 1) << reason;
        return;
    }

    // One option is enough for the wiring; the list itself is ChipAccessDecision's, with no device. Not the watcher:
    // its two opens took 7.7 minutes on an N300.
    const std::vector<std::pair<const char*, std::function<void(llrt::RunTimeOptions&, bool)>>> options = {
        {"dprint",
         [](llrt::RunTimeOptions& rtoptions, bool on) {
             rtoptions.set_feature_enabled(tt::llrt::RunTimeDebugFeatureDprint, on);
         }},
    };
    for (const auto& [reason, set] : options) {
        auto& rtoptions = MetalContext::instance().rtoptions();
        set(rtoptions, true);
        const size_t first = opens_refused_for(reason);
        EXPECT_GE(first, 1u) << reason;
        EXPECT_EQ(opens_refused_for(reason), first + 1) << reason;
        set(rtoptions, false);
    }

    // With the options off again the request is granted.
    open_enqueue_close(ChipAccess::None, 0xC0FFEE0A);
    MetalContext::request_default_chip_access(ChipAccess::Live);
    experimental::dry_run::finish_queued_builds();
}

// On a mock cluster a fabric mesh launches no router, and its close does not terminate any. The close still resets the
// fabric initializer, as the close of a board's mesh does: main left it initialized there, holding the devices of the
// closed mesh. No board is needed.
TEST(ChipAccessMock, CPU_ClosingAMockFabricMeshResetsTheFabricInitializer) {
    MetalEnv env(MetalEnvDescriptor{
        .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 2)});
    env.configure_fabric({
        .fabric_config = tt::tt_fabric::FabricConfig::FABRIC_1D,
        .reliability_mode = tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE,
    });
    auto mesh =
        distributed::MeshDevice::open_mesh_device(env, distributed::MeshDeviceConfig{distributed::MeshShape{1u, 2u}});
    DeviceManager& manager = *mesh->impl().metal_context().device_manager();
    EXPECT_EQ(mesh->impl().metal_context().get_fabric_config(), tt::tt_fabric::FabricConfig::FABRIC_1D);
    EXPECT_TRUE(DeviceManagerFaultForTest::fabric_initialized(manager));
    mesh->close();
    EXPECT_FALSE(DeviceManagerFaultForTest::fabric_initialized(manager));
    EXPECT_TRUE(manager.get_all_active_devices().empty());
}

}  // namespace tt::tt_metal::chip_access_test
