// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// PrefetcherPipe hardware tests on the Metal 2.0 host API.
//
// A PrefetcherPipeSpace reserves persistent L1, pipes are carved from it, and every Program is
// built from a ProgramSpec that declares a PrefetcherPipeParameter with the pipe's geometry.
// Kernels reach the pipe through pipe::<accessor>; relay DFBs alias the ring through
// DFBAdvancedOptions::prefetcher_pipe_relays; the live pipe object arrives through
// AdvancedProgramRunArgs::prefetcher_pipe_args.

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/mesh/sub_device.hpp>

#include <tt-metalium/execution/command_list.hpp>
#include <tt-metalium/experimental/command_list.hpp>
#include <tt-metalium/experimental/dispatch_context.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include "impl/allocator/allocator.hpp"
#include "impl/dataflow_buffer/dataflow_buffer_impl.hpp"
#include "impl/dataflow_buffer/prefetcher_pipe.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "impl/program/dispatch.hpp"
#include "impl/context/metal_context.hpp"
#include "mesh_dispatch_fixture.hpp"
#include "tests/tt_metal/tt_metal/api/cross_node_dfb_test_utils.hpp"
#include "hostdev/remote_dfb_config_layout.h"
#include "hostdev/remote_dfb_constants.h"
#include "tests/tt_metal/tt_metal/api/prefetcher_pipe_test_utils.hpp"

namespace tt::tt_metal {

class PrefetcherPipeFixture : public MeshDispatchFixture {
protected:
    void SetUp() override { MeshDispatchFixture::SetUp(); }
    void TearDown() override {
        // Test-body pipes are gone by now; release the spaces they were carved from.
        spaces_.clear();
        MeshDispatchFixture::TearDown();
    }

    // A space sized for exactly one pipe, and that pipe carved from it. The space must outlive
    // the pipe (the pipe does not own it), so it is parked on the fixture until TearDown.
    experimental::PrefetcherPipe make_pipe(
        distributed::MeshDevice* device,
        CoreCoord sender,
        const CoreRangeSet& receivers,
        uint32_t ring_size,
        uint32_t num_credit_lanes = 1);

    bool is_fast_dispatch() const { return MetalContext::instance().rtoptions().get_fast_dispatch(); }

    bool is_quasar() const { return this->arch_ == tt::ARCH::QUASAR; }

    // Returns a skip reason if the worker grid is too small for the test mapping; empty otherwise.
    // Callers must GTEST_SKIP() << reason in the test body (GTEST_SKIP in a helper only returns
    // from the helper).
    std::string insufficient_worker_grid_reason(uint32_t min_x, uint32_t min_y = 1) const {
        const CoreCoord grid = devices_[0]->compute_with_storage_grid_size();
        if (grid.x < min_x || grid.y < min_y) {
            return "Requires worker grid >= " + std::to_string(min_x) + "x" + std::to_string(min_y) + " (got " +
                   std::to_string(grid.x) + "x" + std::to_string(grid.y) + ")";
        }
        return {};
    }

private:
    std::vector<experimental::PrefetcherPipeSpace> spaces_;
};

namespace {

namespace m2 = tt::tt_metal;

bool is_quasar_arch() { return MetalContext::instance().get_cluster().arch() == tt::ARCH::QUASAR; }

constexpr const char* sender_kernel_path = "tests/tt_metal/tt_metal/test_kernels/dataflow/prefetcher_pipe_sender.cpp";
constexpr const char* receiver_kernel_path =
    "tests/tt_metal/tt_metal/test_kernels/dataflow/prefetcher_pipe_receiver.cpp";
constexpr const char* relay_receiver_kernel_path =
    "tests/tt_metal/tt_metal/test_kernels/dataflow/prefetcher_pipe_relay_receiver.cpp";
constexpr const char* relay_trisc_kernel_path =
    "tests/tt_metal/tt_metal/test_kernels/compute/prefetcher_pipe_relay_trisc.cpp";
constexpr const char* blank_kernel_path = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";

// The one PrefetcherPipeParameter of a single-pipe Program.
const experimental::PrefetcherPipeParamName pipe_param{"pipe"};

// ============================================================================
// Persistent resources
// ============================================================================

experimental::PrefetcherPipeSpaceConfig one_pipe_space_config(
    CoreCoord sender, const CoreRangeSet& receivers, uint32_t ring_size) {
    return experimental::PrefetcherPipeSpaceConfig{
        .sender_cores = CoreRangeSet(CoreRange(sender)),
        .receiver_domain = receivers,
        .ring_size = ring_size,
        .max_receivers_per_pipe = receivers.num_cores(),
    };
}

// ============================================================================
// ProgramSpec building blocks
// ============================================================================

// DM / compute KernelSpecs for the running arch. Gen1 pins every DM kernel to RISCV_0/NOC_0, which
// is fine here because the pipe tests never place two DM kernels on one node.
m2::KernelSpec make_dm_kernel(const std::string& name, const std::string& source, uint32_t num_threads = 1) {
    m2::KernelSpec kernel{
        .unique_id = m2::KernelSpecName{name},
        .source = std::filesystem::path{source},
        .num_threads = num_threads,
    };
    if (is_quasar_arch()) {
        kernel.hw_config = m2::DataMovementHardwareConfig{};
    } else {
        TT_FATAL(num_threads == 1, "Non-Quasar PrefetcherPipe tests only support 1 DM thread");
        kernel.hw_config = m2::DataMovementHardwareConfig{
            .config_1xx =
                m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = DataMovementProcessor::RISCV_0,
                    .noc = NOC::NOC_0,
                },
        };
    }
    return kernel;
}

m2::KernelSpec make_compute_kernel(const std::string& name, const std::string& source, uint32_t num_threads = 1) {
    m2::KernelSpec kernel{
        .unique_id = m2::KernelSpecName{name},
        .source = std::filesystem::path{source},
        .num_threads = num_threads,
    };
    if (is_quasar_arch()) {
        kernel.hw_config = m2::ComputeHardwareConfig{};
    } else {
        TT_FATAL(num_threads == 1, "Non-Quasar PrefetcherPipe tests only support 1 compute thread");
        kernel.hw_config = m2::ComputeHardwareConfig{};
    }
    return kernel;
}

m2::WorkUnitSpec work_unit(const std::string& name, const std::vector<std::string>& kernels, m2::Nodes nodes) {
    m2::WorkUnitSpec wu{.name = name, .kernels = {}, .target_nodes = std::move(nodes)};
    for (const std::string& kernel : kernels) {
        wu.kernels.push_back(m2::KernelSpecName{kernel});
    }
    return wu;
}

experimental::PrefetcherPipeParameter pipe_parameter(
    const experimental::PrefetcherPipeParamName& name,
    const CoreRangeSet& receivers,
    uint32_t ring_size,
    uint32_t entry_size) {
    return experimental::PrefetcherPipeParameter{
        .unique_id = name,
        .receivers = receivers,
        .ring_size = ring_size,
        .entry_size = entry_size,
    };
}

// The parameter describing `pipe`, consumed at `entry_size`.
experimental::PrefetcherPipeParameter pipe_parameter(
    const experimental::PrefetcherPipeParamName& name, const experimental::PrefetcherPipe& pipe, uint32_t entry_size) {
    return pipe_parameter(name, pipe.receiver_cores(), pipe.ring_size(), entry_size);
}

void bind_pipe(
    m2::KernelSpec& kernel,
    std::vector<experimental::PrefetcherPipeParamName> pipes,
    const std::string& accessor,
    const CoreRangeSet& extra_nodes = {}) {
    kernel.advanced_options.prefetcher_pipe_bindings.push_back(experimental::PrefetcherPipeBinding{
        .pipe_parameter_names = std::move(pipes), .accessor_name = accessor, .extra_nodes = extra_nodes});
}

struct SenderKernelParams {
    uint32_t entry_size = 256;
    uint32_t num_entries = 4;
    // See prefetcher_pipe_sender.cpp: 0=broadcast, 1=strided, 2=write_to_receiver + push_back,
    // 3=per-receiver credit, 4=decoupled broadcast, 5=entry-major per-receiver credit,
    // 6=write_strided_and_push_back.
    uint32_t write_primitive = 0;
    uint32_t do_barrier = 0;
    uint32_t num_threads = 1;
    uint32_t counter_base = 0;  // pattern value of the first staged entry

    uint32_t data_pattern() const { return cross_node_dfb_test::data_pattern_for_write_primitive(write_primitive); }
};

// prefetcher_pipe_sender.cpp with accessor "out" naming `pipes`. Staging address is a per-node RTA.
m2::KernelSpec sender_kernel_spec(
    const std::string& name, std::vector<experimental::PrefetcherPipeParamName> pipes, const SenderKernelParams& p) {
    m2::KernelSpec kernel = make_dm_kernel(name, sender_kernel_path, p.num_threads);
    bind_pipe(kernel, std::move(pipes), "out");
    kernel.compile_time_args = {
        {"entry_size", p.entry_size},
        {"num_entries", p.num_entries},
        {"write_primitive", p.write_primitive},
        {"data_pattern", p.data_pattern()},
        {"do_barrier", p.do_barrier}};
    kernel.runtime_arg_schema.runtime_arg_names = {"staging_addr"};
    return kernel;
}

// prefetcher_pipe_receiver.cpp with accessor "in" naming `pipes`; `num_threads` is the pipe's P.
m2::KernelSpec receiver_kernel_spec(
    const std::string& name,
    std::vector<experimental::PrefetcherPipeParamName> pipes,
    uint32_t num_entries,
    uint32_t num_threads = 1) {
    m2::KernelSpec kernel = make_dm_kernel(name, receiver_kernel_path, num_threads);
    bind_pipe(kernel, std::move(pipes), "in");
    kernel.compile_time_args = {{"num_entries", num_entries}};
    return kernel;
}

// Staging RTA for kernel `kernel` on every sender core of `pipe`.
m2::ProgramRunArgs::KernelRunArgs sender_staging_args(
    const std::string& kernel, const experimental::PrefetcherPipe& pipe) {
    m2::ProgramRunArgs::KernelRunArgs args{.kernel = m2::KernelSpecName{kernel}};
    for (const CoreCoord& core : corerange_to_cores(pipe.sender_cores())) {
        m2::AddRuntimeArgsForNode(
            args.runtime_arg_values, core, {{"staging_addr", prefetcher_pipe_test::sender_l1_staging_address(pipe)}});
    }
    return args;
}

m2::ProgramRunArgs pipe_run_args(
    experimental::PrefetcherPipe& pipe, std::vector<m2::ProgramRunArgs::KernelRunArgs> kernels = {}) {
    m2::ProgramRunArgs args;
    args.kernel_run_args = std::move(kernels);
    args.advanced_options.prefetcher_pipe_args.emplace(pipe_param, experimental::PrefetcherPipeArgument{pipe});
    return args;
}

// ============================================================================
// Ready-to-enqueue Programs
// ============================================================================

// Sender-only Program: one sender kernel on the pipe's sender core. Staging is written and the
// pipe bound before return.
Program make_sender_program(
    distributed::MeshDevice& device, experimental::PrefetcherPipe& pipe, const SenderKernelParams& p) {
    m2::ProgramSpec spec{
        .name = "pipe_sender",
        .kernels = {sender_kernel_spec("sender", {pipe_param}, p)},
        .work_units = {work_unit("sender_wu", {"sender"}, pipe.sender_cores())},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, p.entry_size)}},
    };
    Program program(device, spec);
    prefetcher_pipe_test::write_sender_l1_staging(
        device,
        pipe.sender_cores(),
        pipe,
        p.data_pattern(),
        p.entry_size,
        p.num_entries,
        pipe.receiver_cores().num_cores(),
        p.counter_base);
    program.set_program_run_args(pipe_run_args(pipe, {sender_staging_args("sender", pipe)}));
    return program;
}

// Receiver-only Program: one receiver kernel (P = num_threads) on the pipe's receiver cores.
Program make_receiver_program(
    distributed::MeshDevice& device,
    experimental::PrefetcherPipe& pipe,
    uint32_t entry_size,
    uint32_t num_entries,
    uint32_t num_threads = 1) {
    m2::ProgramSpec spec{
        .name = "pipe_receiver",
        .kernels = {receiver_kernel_spec("receiver", {pipe_param}, num_entries, num_threads)},
        .work_units = {work_unit("receiver_wu", {"receiver"}, pipe.receiver_cores())},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, entry_size)}},
    };
    Program program(device, spec);
    program.set_program_run_args(pipe_run_args(pipe));
    return program;
}

// ============================================================================
// Dispatch helpers
// ============================================================================

distributed::MeshCoordinateRange persistent_unit_mesh_device_range() {
    return distributed::MeshCoordinateRange({0, 0}, {0, 0});
}

Program& persistent_run_on_mesh_device(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    Program program,
    distributed::MeshWorkload& workload_out) {
    const auto device_range = persistent_unit_mesh_device_range();
    workload_out = distributed::MeshWorkload{};
    workload_out.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload_out, false);
    distributed::Finish(mesh_device->mesh_command_queue(0));
    return workload_out.get_programs().at(device_range);
}

// Enqueue a blank kernel with a CB on `cores` and hand back its workload. While the workload is
// alive its Program keeps that program-local L1 placed, as an op held in the program cache does.
distributed::MeshWorkload run_program_with_cb(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const CoreRangeSet& cores) {
    Program program = CreateProgram(*mesh_device);
    CreateKernel(
        program,
        blank_kernel_path,
        cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    CreateCircularBuffer(
        program, cores, CircularBufferConfig(2048, {{0, tt::DataFormat::Float16_b}}).set_page_size(0, 2048));
    distributed::MeshWorkload workload;
    persistent_run_on_mesh_device(mesh_device, std::move(program), workload);
    return workload;
}

bool ranges_overlap(uint64_t a_begin, uint64_t a_end, uint64_t b_begin, uint64_t b_end) {
    return a_begin < b_end && b_begin < a_end;
}

// Allocate an L1 buffer while `space` is alive and expect the allocator to have placed it clear of
// the space's ring and config page.
void expect_l1_buffer_placed_clear_of(
    distributed::MeshDevice& mesh_device, const experimental::PrefetcherPipeSpace& space) {
    constexpr uint32_t buffer_size = 2048;
    auto buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = buffer_size},
        distributed::DeviceLocalBufferConfig{.page_size = buffer_size, .buffer_type = BufferType::L1},
        &mesh_device);
    const uint64_t buffer_begin = buffer->address();
    const uint64_t buffer_end = buffer_begin + buffer_size;
    EXPECT_FALSE(
        ranges_overlap(buffer_begin, buffer_end, space.buffer_address(), space.buffer_address() + space.ring_size()));
    EXPECT_FALSE(ranges_overlap(
        buffer_begin, buffer_end, space.config_address(), space.config_address() + space.config_page_size()));
}

// Overlap producer/consumer across two programs (cross-program shape). Prefer a single Program
// when both ends can share one LaunchProgram — more reliable on RTL sim.
// Slow dispatch: default Finish only tracks the last enqueue's cores; async SD merges the wait
// set. Fast dispatch already runs the two programs back to back.
void persistent_run_overlapping_programs(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, Program first_program, Program second_program) {
    const bool fast_dispatch = MetalContext::instance().rtoptions().get_fast_dispatch();
    if (!fast_dispatch) {
        experimental::DispatchContext::get().enable_asynchronous_slow_dispatch(mesh_device.get());
    }
    {
        const auto device_range = persistent_unit_mesh_device_range();
        distributed::MeshWorkload first_workload;
        first_workload.add_program(device_range, std::move(first_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), first_workload, false);
        distributed::MeshWorkload second_workload;
        second_workload.add_program(device_range, std::move(second_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), second_workload, false);
        distributed::Finish(mesh_device->mesh_command_queue(0));
    }
    if (!fast_dispatch) {
        experimental::DispatchContext::get().disable_asynchronous_slow_dispatch(mesh_device.get());
    }
}

// Run `num_pushes` entries of credit through the pipe with no payload, so both endpoints reach
// a counter state that would otherwise take that many entries of real traffic. Producer and
// consumer sit in one program so they run at the same time: the producer can only get a ring
// ahead, so this costs one NoC round trip per lap. Every counter and cursor moves the way it
// does under real traffic, because it is the same credit path that moves it.
void spin_pipe_credits(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    experimental::PrefetcherPipe& pipe,
    uint32_t entry_size,
    uint32_t num_pushes) {
    const auto spin_kernel = [&](const std::string& name, uint32_t is_sender) {
        m2::KernelSpec kernel =
            make_dm_kernel(name, "tests/tt_metal/tt_metal/test_kernels/dataflow/prefetcher_pipe_credit_spin.cpp");
        bind_pipe(kernel, {pipe_param}, "pipe");
        kernel.compile_time_args = {{"num_ops", num_pushes}, {"entries_per_op", 1u}, {"is_sender", is_sender}};
        return kernel;
    };
    m2::ProgramSpec spec{
        .name = "pipe_credit_spin",
        .kernels = {spin_kernel("spin_sender", 1u), spin_kernel("spin_receiver", 0u)},
        .work_units =
            {work_unit("sender_wu", {"spin_sender"}, pipe.sender_cores()),
             work_unit("receiver_wu", {"spin_receiver"}, pipe.receiver_cores())},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, entry_size)}},
    };
    Program program(*mesh_device, spec);
    program.set_program_run_args(pipe_run_args(pipe));

    distributed::MeshWorkload workload;
    persistent_run_on_mesh_device(mesh_device, std::move(program), workload);
}

uint32_t run_persistent_sender_push(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    experimental::PrefetcherPipe& pipe,
    uint32_t entry_size,
    uint32_t num_entries) {
    Program program = make_sender_program(
        *mesh_device, pipe, {.entry_size = entry_size, .num_entries = num_entries, .write_primitive = 2});
    distributed::MeshWorkload workload;
    persistent_run_on_mesh_device(mesh_device, std::move(program), workload);
    return 1u;
}

uint32_t run_persistent_receiver_pop(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    experimental::PrefetcherPipe& pipe,
    uint32_t entry_size,
    uint32_t num_entries) {
    distributed::MeshDevice& device = *mesh_device;
    Program program = make_receiver_program(device, pipe, entry_size, num_entries);
    distributed::MeshWorkload workload;
    persistent_run_on_mesh_device(mesh_device, std::move(program), workload);
    const uint32_t data_pattern = cross_node_dfb_test::data_pattern_for_write_primitive(2);
    const CoreCoord receiver = corerange_to_cores(pipe.receiver_cores()).front();
    return prefetcher_pipe_test::verify_receiver_ring(
               device, pipe, receiver, data_pattern, entry_size, num_entries, 0, 1)
               ? 1u
               : 0u;
}

// Cross-program 1:N: Program A pushes on the sender core; Program B pops on the receivers.
// Returns the number of receivers whose ring holds the expected bytes.
uint32_t run_persistent_1toN_cross_program(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    experimental::PrefetcherPipe& pipe,
    uint32_t entry_size,
    uint32_t num_entries,
    uint32_t write_primitive,
    bool simultaneous_subdevices = false,
    uint32_t num_sender_threads = 1) {
    distributed::MeshDevice& device = *mesh_device;
    const auto receivers = corerange_to_cores(pipe.receiver_cores());
    const uint32_t num_receivers = static_cast<uint32_t>(receivers.size());
    const SenderKernelParams sender_params{
        .entry_size = entry_size,
        .num_entries = num_entries,
        .write_primitive = write_primitive,
        .num_threads = num_sender_threads};

    Program sender_program = make_sender_program(device, pipe, sender_params);
    Program receiver_program = make_receiver_program(device, pipe, entry_size, num_entries);

    if (simultaneous_subdevices) {
        // Same pattern as remote-CB sub-device sync: launch sender, stall receiver SD so FD
        // can enqueue the consumer while the producer is live, then let both drain.
        distributed::MeshWorkload sender_workload;
        sender_workload.add_program(persistent_unit_mesh_device_range(), std::move(sender_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), sender_workload, false);

        mesh_device->set_sub_device_stall_group({{SubDeviceId{1}}});
        distributed::MeshWorkload receiver_workload;
        receiver_workload.add_program(persistent_unit_mesh_device_range(), std::move(receiver_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), receiver_workload, false);
        mesh_device->reset_sub_device_stall_group();
        distributed::Finish(mesh_device->mesh_command_queue(0));
    } else {
        // Two programs so producer/consumer overlap when the ring would otherwise fill before
        // the consumer is launched. (Do not merge into one Program when sender/receiver use
        // different num_threads — GO enables disagree.)
        persistent_run_overlapping_programs(mesh_device, std::move(sender_program), std::move(receiver_program));
    }

    uint32_t pass_count = 0;
    for (uint32_t ri = 0; ri < num_receivers; ++ri) {
        if (prefetcher_pipe_test::verify_receiver_ring(
                device,
                pipe,
                receivers[ri],
                sender_params.data_pattern(),
                entry_size,
                num_entries,
                ri,
                num_receivers)) {
            ++pass_count;
        }
    }
    return pass_count;
}

// Quasar multi-DM sender (partition-R via get_num_threads): same Flow C kernel as
// single-threaded, launched with num_threads > 1. APIs skip non-owned receivers.
uint32_t run_persistent_mt_sender_partition_r(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    experimental::PrefetcherPipe& pipe,
    uint32_t entry_size,
    uint32_t num_entries,
    uint32_t num_sender_threads,
    uint32_t write_primitive = 3) {
    TT_FATAL(is_quasar_arch(), "Multi-DM PrefetcherPipe sender tests require Quasar");
    TT_FATAL(num_sender_threads >= 2, "Multi-DM sender test requires num_sender_threads >= 2");
    TT_FATAL(pipe.receiver_cores().num_cores() >= 1, "Multi-DM sender test needs at least one receiver");
    return run_persistent_1toN_cross_program(
        mesh_device,
        pipe,
        entry_size,
        num_entries,
        write_primitive,
        /*simultaneous_subdevices=*/false,
        num_sender_threads);
}

// ============================================================================
// Relay DFB (pipe -> TRISC) helpers
// ============================================================================

uint32_t prefetcher_pipe_relay_expected_checksum(uint32_t total_entries, uint32_t counter_base = 0) {
    uint32_t checksum = 0;
    for (uint32_t i = 0; i < total_entries; ++i) {
        checksum += static_cast<uint32_t>(static_cast<uint8_t>(counter_base + i)) * 0x01010101u;
    }
    return checksum;
}

// PrefetcherPipe relay e2e params. Multi-thread surface is the local relay DFB: the receiver
// DM kernel's num_threads is the relay's num_producers and the pipe's credit lanes (P > 1
// activates lane credits, so wait_front(n)/pop_front(n) are n owned strides); the compute
// kernel's num_threads is num_consumers with access pattern `cap`. Optional num_sender_threads>1
// partitions senders.
struct PrefetcherPipeRelayParams {
    uint32_t entry_size = 256;
    uint32_t ring_depth = 4;
    uint32_t total_entries = 4;
    uint32_t batch_size = 1;
    uint32_t num_producers = 1;
    uint32_t num_consumers = 1;
    m2::DFBAccessPattern pap = m2::DFBAccessPattern::STRIDED;
    m2::DFBAccessPattern cap = m2::DFBAccessPattern::STRIDED;
    // Block size of the BLOCKED side, in relay entries. A BLOCKED producer's block is one pipe entry.
    uint32_t block_size = 0;
    // For resuming BLOCKED consumers in a later program: how many blocks came before this run (block b
    // of the run goes to consumer (first_block + b) % C) and the pattern value of its first pipe entry,
    // so a resumed run stages different bytes.
    uint32_t first_block = 0;
    uint32_t counter_base = 0;
    // After everything is consumed, the receiver re-pages its bound relay in place to this pipe entry
    // size and reports the relay's layout before and after, checked against the pipe's ring.
    uint32_t repage_entry_size = 0;
    std::optional<uint32_t> receiver_entry_size_override = std::nullopt;
    uint32_t trisc_delay_iterations = 0;
    // Relay entries per pipe entry: the relay pages each pipe entry this much finer (1 = like the
    // pipe). The receiver DM publishes that many relay entries per pipe entry.
    uint32_t relay_pages_per_entry = 1;
    // When true: one program with sender + relay receiver + TRISC (backpressure).
    // Supports num_sender_threads>1 (Quasar).
    bool same_program = false;
    // Quasar: >1 = stock sender with num_threads (Flows A–D partition-R).
    uint32_t num_sender_threads = 1;
};

// Receiver DM (relay producer) + TRISC (relay consumer) kernel specs and the relay DFB naming
// `pipes`.
struct RelayConsumerSpecs {
    m2::KernelSpec receiver;
    m2::KernelSpec compute;
    m2::DataflowBufferSpec relay;
};

struct RelayConsumerParams {
    uint32_t entry_size = 256;          // pipe entry
    uint32_t ring_depth = 4;            // whole pipe entries in the ring
    uint32_t pipe_total_entries = 4;    // pipe entries the receiver DM consumes over the run
    uint32_t pipe_batch_size = 1;       // pipe entries per wait_front / pop_front
    uint32_t entries_per_consumer = 4;  // relay entries each TRISC thread pops
    uint32_t trisc_batch_size = 1;
    uint32_t trisc_delay_iterations = 0;
    uint32_t num_producers = 1;  // receiver DM threads = pipe credit lanes
    uint32_t num_consumers = 1;  // TRISC threads
    m2::DFBAccessPattern pap = m2::DFBAccessPattern::STRIDED;
    m2::DFBAccessPattern cap = m2::DFBAccessPattern::STRIDED;
    uint32_t block_size = 0;             // block of the BLOCKED side, in relay entries
    uint32_t relay_pages_per_entry = 1;  // relay entries per pipe entry
    // BLOCKED consumers: blocks in this run (0 = every consumer pops entries_per_consumer) and how many
    // blocks came before it.
    uint32_t total_blocks = 0;
    uint32_t first_block = 0;
    // Receiver: after the run, re-page the bound relay to this pipe entry size (0 = never) and record
    // its layout at probe_addr.
    uint32_t repage_entry_size = 0;
    uint32_t probe_addr = 0;
};

RelayConsumerSpecs make_relay_consumer(
    std::vector<experimental::PrefetcherPipeParamName> pipes, const RelayConsumerParams& p) {
    const m2::DFBSpecName relay_name{"relay"};
    RelayConsumerSpecs c{
        .receiver = make_dm_kernel("receiver", relay_receiver_kernel_path, p.num_producers),
        .compute = make_compute_kernel("compute", relay_trisc_kernel_path, p.num_consumers),
        .relay =
            m2::DataflowBufferSpec{
                .unique_id = relay_name,
                .entry_size = p.entry_size / p.relay_pages_per_entry,
                .num_entries = p.ring_depth * p.relay_pages_per_entry,
                .data_format_metadata = tt::DataFormat::Float16_b,
                .advanced_options = {.prefetcher_pipe_relays = pipes},
            },
    };
    bind_pipe(c.receiver, std::move(pipes), "in");
    c.receiver.dfb_bindings.push_back(
        p.pap == m2::DFBAccessPattern::BLOCKED ? m2::BlockedProducerOf(relay_name, "relay", p.block_size)
                                               : m2::ProducerOf(relay_name, "relay"));
    c.receiver.compile_time_args = {
        {"total_entries", p.pipe_total_entries},
        {"batch_size", p.pipe_batch_size},
        {"relay_pages_per_entry", p.relay_pages_per_entry},
        {"repage_entry_size", p.repage_entry_size},
        {"probe_addr", p.probe_addr}};
    if (p.cap == m2::DFBAccessPattern::ALL) {
        c.compute.dfb_bindings.push_back(m2::AllConsumerOf(relay_name, "relay"));
    } else if (p.cap == m2::DFBAccessPattern::BLOCKED) {
        c.compute.dfb_bindings.push_back(m2::BlockedConsumerOf(relay_name, "relay", p.block_size));
    } else {
        c.compute.dfb_bindings.push_back(m2::StridedConsumerOf(relay_name, "relay"));
    }
    c.compute.compile_time_args = {
        {"entries_this_thread", p.entries_per_consumer},
        {"batch_size", p.trisc_batch_size},
        {"delay_iterations", p.trisc_delay_iterations},
        {"total_blocks", p.total_blocks},
        {"first_block", p.first_block},
        {"num_consumers", p.num_consumers}};
    c.compute.runtime_arg_schema.runtime_arg_names = {"result_addr"};
    return c;
}

m2::ProgramRunArgs::KernelRunArgs compute_result_args(const CoreRangeSet& receiver_cores, uint32_t result_addr) {
    m2::ProgramRunArgs::KernelRunArgs args{.kernel = m2::KernelSpecName{"compute"}};
    for (const CoreCoord& core : corerange_to_cores(receiver_cores)) {
        m2::AddRuntimeArgsForNode(args.runtime_arg_values, core, {{"result_addr", result_addr}});
    }
    return args;
}

// Per-receiver-core check of the TRISC relay consumer output. ALL: every thread saw every entry;
// STRIDED: the threads partition the entries. total_entries counts relay entries, relay_pages_per_entry
// of them per pipe entry, each starting with its pipe entry's pattern word. Returns the number of
// receiver cores that match.
uint32_t verify_relay_results(
    distributed::MeshDevice& device,
    const CoreRangeSet& receiver_cores,
    uint32_t result_addr,
    uint32_t num_consumers,
    m2::DFBAccessPattern cap,
    uint32_t entries_per_consumer,
    uint32_t total_entries,
    uint32_t relay_pages_per_entry = 1,
    uint32_t counter_base = 0,
    // Per-consumer expectations, used when consumers get different shares or each consumer's bytes are
    // known (empty: every consumer pops entries_per_consumer, no per-consumer checksum).
    std::span<const uint32_t> expected_entries_per_consumer = {},
    std::span<const uint32_t> expected_checksum_per_consumer = {}) {
    const uint32_t expected_checksum = relay_pages_per_entry * prefetcher_pipe_relay_expected_checksum(
                                                                   total_entries / relay_pages_per_entry, counter_base);
    uint32_t pass_count = 0;
    for (const CoreCoord& core : corerange_to_cores(receiver_cores)) {
        std::vector<uint32_t> result(num_consumers * 2, 0);
        slow_dispatch::ReadFromL1(
            device,
            core,
            result_addr,
            std::span<uint8_t>(reinterpret_cast<uint8_t*>(result.data()), result.size() * sizeof(uint32_t)),
            CoreType::WORKER);

        bool ok = true;
        uint32_t got_entries = 0;
        uint32_t got_checksum = 0;
        for (uint32_t tid = 0; tid < num_consumers; ++tid) {
            const uint32_t expected_entries =
                expected_entries_per_consumer.empty() ? entries_per_consumer : expected_entries_per_consumer[tid];
            const bool count_ok = result[tid * 2 + 0] == expected_entries;
            bool checksum_ok = true;
            if (cap == m2::DFBAccessPattern::ALL) {
                checksum_ok = result[tid * 2 + 1] == expected_checksum;
            } else if (!expected_checksum_per_consumer.empty()) {
                checksum_ok = result[tid * 2 + 1] == expected_checksum_per_consumer[tid];
            }
            if (!count_ok || !checksum_ok) {
                ok = false;
                log_error(
                    tt::LogTest,
                    "PrefetcherPipe relay mismatch on {} tid {}: count {} (expected {}), checksum 0x{:08x}",
                    core.str(),
                    tid,
                    result[tid * 2 + 0],
                    expected_entries,
                    result[tid * 2 + 1]);
            }
            got_entries += result[tid * 2 + 0];
            got_checksum += result[tid * 2 + 1];
        }
        if (cap != m2::DFBAccessPattern::ALL && (got_entries != total_entries || got_checksum != expected_checksum)) {
            ok = false;
            log_error(
                tt::LogTest,
                "PrefetcherPipe relay STRIDED aggregate mismatch on {}: count {} (expected {}), checksum 0x{:08x} "
                "(expected 0x{:08x})",
                core.str(),
                got_entries,
                total_entries,
                got_checksum,
                expected_checksum);
        }
        if (ok) {
            ++pass_count;
        }
    }
    return pass_count;
}

// Expected layout of a single-lane BLOCKED relay producer around an in-place re-page, derived from the
// pipe's ring: the relay entry is the pipe entry divided by relay_pages, the stride is one relay entry
// (a block is contiguous), the counter window is the ring's whole pipe entries, and the cursor is the
// pipe's rd pointer rounded up to the next block of the new page grid.
void verify_relay_repage_probe(
    distributed::MeshDevice& device,
    const experimental::PrefetcherPipe& pipe,
    const CoreRangeSet& receiver_cores,
    uint32_t probe_addr,
    const PrefetcherPipeRelayParams& params,
    uint32_t consumed_pipe_entries,
    uint32_t relay_pages) {
    const uint32_t ring_start = pipe.buffer_address();
    const uint32_t ring_size = pipe.ring_size();
    auto expected_at = [&](uint32_t pipe_entry, uint32_t cursor_bytes) {
        const uint32_t usable = ring_size - ring_size % pipe_entry;
        const uint32_t relay_entry = pipe_entry / relay_pages;
        return std::vector<uint32_t>{ring_start + cursor_bytes, relay_entry, relay_entry, usable, usable};
    };
    const uint32_t e1 = params.entry_size;
    const uint32_t e2 = params.repage_entry_size;
    const uint32_t usable_e1 = ring_size - ring_size % e1;
    const uint32_t usable_e2 = ring_size - ring_size % e2;
    const uint32_t cursor_e1 = (consumed_pipe_entries * e1) % usable_e1;
    // set_receiver_entry_size rounds the rd pointer up to the new entry size (wrapping at the new
    // usable limit); the producer's next block starts there, since one block is one pipe entry.
    uint32_t cursor_e2 = ((cursor_e1 + e2 - 1) / e2) * e2;
    if (cursor_e2 >= usable_e2) {
        cursor_e2 = 0;
    }
    std::vector<uint32_t> expected = expected_at(e1, cursor_e1);
    const std::vector<uint32_t> after = expected_at(e2, cursor_e2);
    expected.insert(expected.end(), after.begin(), after.end());
    for (const CoreCoord& core : corerange_to_cores(receiver_cores)) {
        std::vector<uint32_t> probe(10, 0);
        slow_dispatch::ReadFromL1(
            device,
            core,
            probe_addr,
            std::span<uint8_t>(reinterpret_cast<uint8_t*>(probe.data()), probe.size() * sizeof(uint32_t)),
            CoreType::WORKER);
        EXPECT_EQ(probe, expected) << "relay geometry around the re-page on " << core.str()
                                   << " ([write_ptr, stride, entry, window, span] before, then after)";
    }
}

// Prog A (or same-program): sender push. Prog B: receiver DM bind_relay + TRISC consume.
// Returns number of receiver cores whose per-thread results match the expected pattern.
uint32_t run_prefetcher_pipe_relay(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    experimental::PrefetcherPipe& pipe,
    const PrefetcherPipeRelayParams& params) {
    TT_FATAL(params.total_entries % params.batch_size == 0, "Relay test total_entries must be divisible by batch_size");
    TT_FATAL(params.ring_depth % params.batch_size == 0, "Relay test ring_depth must be divisible by batch_size");
    TT_FATAL(params.num_producers >= 1, "num_producers must be >= 1");
    TT_FATAL(params.num_consumers >= 1, "num_consumers must be >= 1");
    const uint32_t relay_pages = params.relay_pages_per_entry;
    TT_FATAL(relay_pages >= 1, "relay_pages_per_entry must be >= 1");
    TT_FATAL(
        relay_pages == 1 || (params.batch_size == 1 && !params.receiver_entry_size_override.has_value()),
        "A relay paged finer than the pipe is tested with batch_size 1 and one entry size");
    if (params.cap == m2::DFBAccessPattern::STRIDED) {
        TT_FATAL(
            (params.total_entries * relay_pages) % params.num_consumers == 0,
            "STRIDED: relay entries must be divisible by num_consumers");
    }
    TT_FATAL(
        (params.ring_depth * relay_pages) % std::max(params.num_producers, params.num_consumers) == 0,
        "relay depth must be divisible by max(P,C)");
    TT_FATAL(params.num_sender_threads >= 1, "num_sender_threads must be >= 1");
    if (params.num_producers > 1) {
        TT_FATAL(is_quasar_arch(), "Multi-producer PrefetcherPipe relay requires Quasar");
        TT_FATAL(
            params.total_entries % params.num_producers == 0,
            "Multi-producer: total_entries must be divisible by num_producers");
        TT_FATAL(
            (params.total_entries / params.num_producers) % params.batch_size == 0,
            "Multi-producer: per-hart entries must be divisible by batch_size");
    }
    TT_FATAL(
        pipe.num_credit_lanes() == params.num_producers,
        "Relay test: num_producers {} needs a pipe carved with that many credit lanes, but it has {}",
        params.num_producers,
        pipe.num_credit_lanes());
    if (params.num_sender_threads > 1) {
        TT_FATAL(is_quasar_arch(), "Multi-DM PrefetcherPipe requires Quasar");
    }

    distributed::MeshDevice& device = *mesh_device;
    const CoreRangeSet& receiver_cores = pipe.receiver_cores();
    const uint32_t recv_entry_size = params.receiver_entry_size_override.value_or(params.entry_size);
    // Whole entries only: a ring the entry does not divide leaves a trailing gap the pipe skips.
    const uint32_t recv_num_entries = pipe.ring_size() / recv_entry_size;
    TT_FATAL(
        recv_num_entries == params.ring_depth || params.receiver_entry_size_override.has_value(),
        "ring_depth must match pipe.ring_size/entry_size unless overriding recv entry size");

    const uint32_t recv_total_entries = (params.total_entries * params.entry_size) / recv_entry_size;
    TT_FATAL(
        (params.total_entries * params.entry_size) % recv_entry_size == 0,
        "pushed bytes must be divisible by recv entry size");
    TT_FATAL(recv_total_entries % params.batch_size == 0, "recv_total_entries must be divisible by batch_size");

    const uint32_t relay_total_entries = recv_total_entries * relay_pages;
    const uint32_t entries_per_consumer =
        (params.cap == m2::DFBAccessPattern::ALL) ? relay_total_entries : (relay_total_entries / params.num_consumers);
    TT_FATAL(entries_per_consumer % params.batch_size == 0, "entries_per_consumer must be divisible by batch_size");

    // Pipe-side batch for the relay receiver DM. The receiver publishes one relay entry per
    // push, round-robin over its consumer TCs (STRIDED cap with C > P gives each producer
    // C / P TCs). A TRISC batch of b on one TC therefore needs b * (C / P) pipe entries per
    // iteration, or the DM would block in pop_front waiting for consumers that are still
    // waiting for their batch. batch_size == 1 never needs the factor.
    uint32_t pipe_batch_size = params.batch_size;
    uint32_t trisc_batch_size = params.batch_size;
    if (params.batch_size > 1 && params.cap == m2::DFBAccessPattern::STRIDED &&
        params.num_consumers > params.num_producers) {
        TT_FATAL(
            params.num_consumers % params.num_producers == 0,
            "STRIDED relay: num_consumers must be a multiple of num_producers");
        pipe_batch_size *= params.num_consumers / params.num_producers;
    }
    // BLOCKED relays move whole shares per op, so the TRISC batch is the consumer share. A BLOCKED
    // consumer needs every block of a round published before the DM pops (pop_front waits for all of
    // this thread's acks), so the pipe batch covers one round of consumer blocks. A BLOCKED producer's
    // block is one pipe entry, so its pipe batch stays as given.
    const uint32_t bs = params.block_size;
    std::vector<uint32_t> expected_entries;    // per consumer, when the shares differ
    std::vector<uint32_t> expected_checksums;  // per consumer, when each one's entries are known
    uint32_t total_blocks = 0;
    if (params.cap == m2::DFBAccessPattern::BLOCKED) {
        TT_FATAL(bs > 0 && params.batch_size == 1, "BLOCKED consumer: set block_size and leave batch_size at 1");
        TT_FATAL(relay_total_entries % bs == 0, "BLOCKED consumer: the run must be whole blocks");
        trisc_batch_size = bs;
        total_blocks = relay_total_entries / bs;
        // Block b of the run goes to consumer (first_block + b) % C, so a run that is not a whole
        // number of rounds gives the consumers different shares.
        expected_entries.assign(params.num_consumers, 0);
        for (uint32_t b = 0; b < total_blocks; ++b) {
            expected_entries[(params.first_block + b) % params.num_consumers] += bs;
        }
        if (params.pap != m2::DFBAccessPattern::BLOCKED) {
            // With STRIDED lanes, relay entry e of the run lands in block e / bs and carries the pattern
            // word of pipe entry e / relay_pages, so each consumer's bytes are known.
            expected_checksums.assign(params.num_consumers, 0);
            for (uint32_t e = 0; e < relay_total_entries; ++e) {
                expected_checksums[(params.first_block + e / bs) % params.num_consumers] +=
                    static_cast<uint32_t>(static_cast<uint8_t>(params.counter_base + e / relay_pages)) * 0x01010101u;
            }
        }
        const uint32_t round = params.num_consumers * bs;
        if (total_blocks % params.num_consumers == 0) {
            TT_FATAL(
                round % (params.num_producers * relay_pages) == 0,
                "BLOCKED consumer: a round of blocks ({} relay entries) must be whole pipe entries per producer",
                round);
            pipe_batch_size = round / (params.num_producers * relay_pages);
        } else {
            // A partial round: the DM pops one block at a time (pop_front waits only for that block's
            // consumer).
            TT_FATAL(
                params.num_producers == 1 && bs % relay_pages == 0,
                "BLOCKED consumer partial round: one lane, and a block must be whole pipe entries");
            pipe_batch_size = bs / relay_pages;
        }
    } else if (params.pap == m2::DFBAccessPattern::BLOCKED) {
        TT_FATAL(
            bs == relay_pages, "BLOCKED relay producer: block_size must be relay_pages_per_entry (one pipe entry)");
        trisc_batch_size = params.cap == m2::DFBAccessPattern::ALL ? bs : bs / params.num_consumers;
        TT_FATAL(trisc_batch_size > 0, "BLOCKED producer with STRIDED consumers: num_consumers must divide the block");
    }
    TT_FATAL(
        !expected_entries.empty() || entries_per_consumer % trisc_batch_size == 0,
        "entries_per_consumer must be divisible by the TRISC batch");
    TT_FATAL(
        (recv_total_entries / params.num_producers) % pipe_batch_size == 0,
        "per-hart pipe entries {} must be divisible by pipe batch {}",
        recv_total_entries / params.num_producers,
        pipe_batch_size);
    TT_FATAL(
        (recv_num_entries / params.num_producers) >= pipe_batch_size,
        "per-hart ring depth {} must hold a pipe batch of {}",
        recv_num_entries / params.num_producers,
        pipe_batch_size);

    const uint32_t result_words = params.num_consumers * 2u;
    const uint32_t result_page_size = std::max(32u, result_words * static_cast<uint32_t>(sizeof(uint32_t)));
    auto result_buffer = cross_node_dfb_test::make_cross_node_data_buffer(device, receiver_cores, result_page_size, 1);
    const uint32_t result_addr = static_cast<uint32_t>(result_buffer->address());
    // Re-page probe: 10 words per receiver thread (layout before and after set_receiver_entry_size).
    decltype(result_buffer) probe_buffer;
    uint32_t probe_addr = 0;
    if (params.repage_entry_size != 0) {
        TT_FATAL(params.num_producers == 1, "the re-page probe expects a single-lane receiver");
        TT_FATAL(params.same_program, "the re-page probe runs the receiver and sender in one program");
        probe_buffer = cross_node_dfb_test::make_cross_node_data_buffer(device, receiver_cores, 64, 1);
        probe_addr = static_cast<uint32_t>(probe_buffer->address());
    }

    const SenderKernelParams sender_params{
        .entry_size = params.entry_size,
        .num_entries = params.total_entries,
        .write_primitive = 0,
        .num_threads = params.num_sender_threads,
        .counter_base = params.counter_base};
    RelayConsumerSpecs consumer = make_relay_consumer(
        {pipe_param},
        RelayConsumerParams{
            .entry_size = recv_entry_size,
            .ring_depth = recv_num_entries,
            .pipe_total_entries = recv_total_entries,
            .pipe_batch_size = pipe_batch_size,
            .entries_per_consumer = entries_per_consumer,
            .trisc_batch_size = trisc_batch_size,
            .trisc_delay_iterations = params.trisc_delay_iterations,
            .num_producers = params.num_producers,
            .num_consumers = params.num_consumers,
            .pap = params.pap,
            .cap = params.cap,
            .block_size = bs,
            .relay_pages_per_entry = relay_pages,
            .total_blocks = total_blocks,
            .first_block = params.first_block,
            .repage_entry_size = params.repage_entry_size,
            .probe_addr = probe_addr,
        });

    if (params.same_program) {
        TT_FATAL(!params.receiver_entry_size_override.has_value(), "same-program relay uses one entry size");
        m2::ProgramSpec spec{
            .name = "pipe_relay_same_program",
            .kernels = {sender_kernel_spec("sender", {pipe_param}, sender_params), consumer.receiver, consumer.compute},
            .dataflow_buffers = {consumer.relay},
            .work_units =
                {work_unit("sender_wu", {"sender"}, pipe.sender_cores()),
                 work_unit("receiver_wu", {"receiver", "compute"}, receiver_cores)},
            .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, params.entry_size)}},
        };
        Program program(device, spec);
        // The relay DFB has no address until the pipe binds.
        EXPECT_EQ(program.impl().get_dataflow_buffer(program.impl().get_dfb_handle("relay"))->borrowed_addr_, 0u);
        prefetcher_pipe_test::write_sender_l1_staging(
            device,
            pipe.sender_cores(),
            pipe,
            sender_params.data_pattern(),
            params.entry_size,
            params.total_entries,
            1,
            params.counter_base);
        program.set_program_run_args(pipe_run_args(
            pipe, {sender_staging_args("sender", pipe), compute_result_args(receiver_cores, result_addr)}));
        EXPECT_EQ(
            program.impl().get_dataflow_buffer(program.impl().get_dfb_handle("relay"))->borrowed_addr_,
            pipe.buffer_address());

        distributed::MeshWorkload workload;
        persistent_run_on_mesh_device(mesh_device, std::move(program), workload);
    } else {
        // Cross-program shape: the consumer and the sender bind the pipe from separate Programs.
        m2::ProgramSpec consumer_spec{
            .name = "pipe_relay_consumer",
            .kernels = {consumer.receiver, consumer.compute},
            .dataflow_buffers = {consumer.relay},
            .work_units = {work_unit("receiver_wu", {"receiver", "compute"}, receiver_cores)},
            .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, recv_entry_size)}},
        };
        Program program_consumer(device, consumer_spec);
        program_consumer.set_program_run_args(pipe_run_args(pipe, {compute_result_args(receiver_cores, result_addr)}));

        Program program_sender = make_sender_program(device, pipe, sender_params);
        persistent_run_overlapping_programs(mesh_device, std::move(program_sender), std::move(program_consumer));
    }

    const uint32_t verified = verify_relay_results(
        device,
        receiver_cores,
        result_addr,
        params.num_consumers,
        params.cap,
        entries_per_consumer,
        relay_total_entries,
        relay_pages,
        params.counter_base,
        expected_entries,
        expected_checksums);
    if (params.repage_entry_size != 0) {
        verify_relay_repage_probe(device, pipe, receiver_cores, probe_addr, params, recv_total_entries, relay_pages);
    }
    return verified;
}

// 1P1C relay with an optional receiver-side entry size that differs from the sender's.
uint32_t run_prefetcher_pipe_relay_cross_program(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    experimental::PrefetcherPipe& pipe,
    uint32_t entry_size,
    uint32_t ring_depth,
    uint32_t total_entries,
    uint32_t batch_size,
    std::optional<uint32_t> receiver_entry_size_override = std::nullopt,
    uint32_t trisc_delay_iterations = 0) {
    PrefetcherPipeRelayParams params{
        .entry_size = entry_size,
        .ring_depth = ring_depth,
        .total_entries = total_entries,
        .batch_size = batch_size,
        .receiver_entry_size_override = receiver_entry_size_override,
        .trisc_delay_iterations = trisc_delay_iterations,
    };
    // When entry size is overridden, ring_depth is in sender units; recv depth is recomputed inside.
    if (receiver_entry_size_override.has_value()) {
        params.ring_depth = pipe.ring_size() / *receiver_entry_size_override;
    }
    return run_prefetcher_pipe_relay(mesh_device, pipe, params);
}

// A Program whose receiver kernel runs `num_threads` on the pipe's receivers, optionally with a
// relay DFB (produced by that kernel, consumed by a TRISC kernel with `num_consumers` threads and
// access pattern `cap`). Built but not bound.
struct ReceiverProgramSpecParams {
    uint32_t entry_size = 256;
    uint32_t num_threads = 1;
    bool with_relay = false;
    uint32_t num_consumers = 1;
    m2::DFBAccessPattern cap = m2::DFBAccessPattern::STRIDED;
};

m2::ProgramSpec receiver_program_spec(const experimental::PrefetcherPipe& pipe, const ReceiverProgramSpecParams& p) {
    const uint32_t ring_depth = pipe.ring_size() / p.entry_size;
    if (!p.with_relay) {
        return m2::ProgramSpec{
            .name = "pipe_receiver_spec",
            .kernels = {receiver_kernel_spec("receiver", {pipe_param}, ring_depth, p.num_threads)},
            .work_units = {work_unit("receiver_wu", {"receiver"}, pipe.receiver_cores())},
            .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, p.entry_size)}},
        };
    }
    RelayConsumerSpecs consumer = make_relay_consumer(
        {pipe_param},
        RelayConsumerParams{
            .entry_size = p.entry_size,
            .ring_depth = ring_depth,
            .pipe_total_entries = ring_depth,
            .entries_per_consumer = ring_depth,
            .num_producers = p.num_threads,
            .num_consumers = p.num_consumers,
            .cap = p.cap,
        });
    return m2::ProgramSpec{
        .name = "pipe_relay_receiver_spec",
        .kernels = {consumer.receiver, consumer.compute},
        .dataflow_buffers = {consumer.relay},
        .work_units = {work_unit("receiver_wu", {"receiver", "compute"}, pipe.receiver_cores())},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, p.entry_size)}},
    };
}

// The slot's relay word (relay id | credit lanes) as dispatch packs it for `core`.
uint32_t slot_relay_word(const Program& program, const CoreCoord& core) {
    const auto payload = program_dispatch::build_prefetcher_pipe_config_payload(
        program.impl(), program.impl().get_per_core_prefetcher_pipes().at(core));
    return payload[REMOTE_DFB_REGION_HEADER_WORDS + 2];
}

}  // namespace

experimental::PrefetcherPipe PrefetcherPipeFixture::make_pipe(
    distributed::MeshDevice* device,
    CoreCoord sender,
    const CoreRangeSet& receivers,
    uint32_t ring_size,
    uint32_t num_credit_lanes) {
    spaces_.push_back(
        experimental::CreatePrefetcherPipeSpace(device->mesh_command_queue(0), one_pipe_space_config(sender, receivers, ring_size)));
    return spaces_.back().create_pipe(sender, receivers, num_credit_lanes);
}

// ============================================================================
// PrefetcherPipeSpace: reservation and carving
// ============================================================================

TEST_F(PrefetcherPipeFixture, PrefetcherPipeSpace_CarveRejects) {
    if (const auto reason = insufficient_worker_grid_reason(3); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    const CoreCoord sender(0, 0);
    const CoreRangeSet domain(CoreRange({1, 0}, {2, 0}));
    auto space = experimental::CreatePrefetcherPipeSpace(
        mesh_device->mesh_command_queue(0),
        experimental::PrefetcherPipeSpaceConfig{
            .sender_cores = CoreRangeSet(CoreRange(sender)),
            .receiver_domain = domain,
            .ring_size = 1024,
            .max_receivers_per_pipe = 1,
        });
    EXPECT_EQ(space.reservation_cores().num_cores(), 3u);
    EXPECT_EQ(space.unclaimed_cores().num_cores(), 3u);

    // Sender outside sender_cores; receivers outside the domain; receivers containing the
    // sender; no receivers; more receivers than the space was sized for.
    EXPECT_THROW(space.create_pipe(CoreCoord(1, 0), CoreRangeSet(CoreRange({2, 0}))), std::exception);
    EXPECT_THROW(space.create_pipe(sender, CoreRangeSet(CoreRange({0, 1}))), std::exception);
    EXPECT_THROW(space.create_pipe(sender, CoreRangeSet(CoreRange({0, 0}, {1, 0}))), std::exception);
    EXPECT_THROW(space.create_pipe(sender, CoreRangeSet{}), std::exception);
    EXPECT_THROW(space.create_pipe(sender, domain), std::exception);
    // Credit lanes outside [1, the lanes the space's pages reserve].
    EXPECT_THROW(space.create_pipe(sender, CoreRangeSet(CoreRange({1, 0})), 0), std::exception);
    EXPECT_THROW(
        space.create_pipe(sender, CoreRangeSet(CoreRange({1, 0})), PREFETCHER_PIPE_MAX_CREDIT_LANES + 1),
        std::exception);
    EXPECT_EQ(space.unclaimed_cores().num_cores(), 3u);

    {
        auto pipe = space.create_pipe(sender, CoreRangeSet(CoreRange({1, 0})));
        EXPECT_EQ(space.unclaimed_cores().num_cores(), 1u);
        EXPECT_TRUE(space.unclaimed_cores().contains(CoreCoord(2, 0)));
        // The sender and (1,0) are claimed by a live pipe.
        EXPECT_THROW(space.create_pipe(sender, CoreRangeSet(CoreRange({2, 0}))), std::exception);
    }
    // Destroying the pipe returns its cores.
    EXPECT_EQ(space.unclaimed_cores().num_cores(), 3u);
    EXPECT_NO_THROW(space.create_pipe(sender, CoreRangeSet(CoreRange({2, 0}))));
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipeSpace_ConfigRejects) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    const auto config = one_pipe_space_config(CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);

    auto with = [&](auto&& mutate) {
        auto c = config;
        mutate(c);
        return c;
    };
    EXPECT_THROW(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), with([](auto& c) { c.ring_size = 0; })), std::exception);
    EXPECT_THROW(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), with([](auto& c) { c.ring_size = 33; })), std::exception);
    EXPECT_THROW(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), with([](auto& c) { c.buffer_type = BufferType::DRAM; })),
        std::exception);
    EXPECT_THROW(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), with([](auto& c) { c.max_receivers_per_pipe = 0; })),
        std::exception);
    // A pipe cannot have more receivers than the domain it is carved from.
    EXPECT_THROW(
        experimental::CreatePrefetcherPipeSpace(
            mesh_device->mesh_command_queue(0), with([](auto& c) { c.max_receivers_per_pipe = c.receiver_domain.num_cores() + 1; })),
        std::exception);
    // No receiver domain: nothing could ever be carved.
    EXPECT_THROW(
        experimental::CreatePrefetcherPipeSpace(
            mesh_device->mesh_command_queue(0), with([](auto& c) { c.receiver_domain = CoreRangeSet{}; })),
        std::exception);
    EXPECT_THROW(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), with([](auto& c) {
            c.sender_cores = CoreRangeSet{};
            c.receiver_domain = CoreRangeSet{};
        })),
        std::exception);
    // Worker and DRAM sender capacity may coexist; exact DRAM senders are selected later.
    EXPECT_NO_THROW(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), with([](auto& c) { c.num_dram_senders = 1; })));
    // DRAM senders take their worker L1 from the allocator, never from the persistent arena.
    EXPECT_THROW(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), with([](auto& c) {
            c.num_dram_senders = 1;
            c.l1_source = experimental::PrefetcherPipeL1Source::PersistentArena;
        })),
        std::exception);
    EXPECT_NO_THROW(experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), config));
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipeSpace_PipesShareAddressesByContract) {
    if (const auto reason = insufficient_worker_grid_reason(4); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    // One space over two disjoint sender/receiver pairs: both pipes sit at the space's addresses.
    auto space = experimental::CreatePrefetcherPipeSpace(
        mesh_device->mesh_command_queue(0),
        experimental::PrefetcherPipeSpaceConfig{
            .sender_cores = CoreRangeSet(std::vector<CoreRange>{CoreRange({0, 0}), CoreRange({2, 0})}),
            .receiver_domain = CoreRangeSet(std::vector<CoreRange>{CoreRange({1, 0}), CoreRange({3, 0})}),
            .ring_size = 1024,
            .max_receivers_per_pipe = 1,
        });
    auto pipe0 = space.create_pipe(CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})));
    auto pipe1 = space.create_pipe(CoreCoord(2, 0), CoreRangeSet(CoreRange({3, 0})));
    EXPECT_EQ(pipe0.buffer_address(), space.buffer_address());
    EXPECT_EQ(pipe1.buffer_address(), space.buffer_address());
    EXPECT_EQ(pipe0.config_address(), space.config_address());
    EXPECT_EQ(pipe1.config_address(), space.config_address());
    EXPECT_EQ(pipe0.config_page_size(), space.config_page_size());
}

TEST_F(PrefetcherPipeFixture, PersistentArenaSharesAddressesAcrossDisjointSpaces) {
    if (const auto reason = insufficient_worker_grid_reason(4); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    // Two spaces on disjoint cores: the persistent arena places both at the same per-core L1.
    auto pipe0 = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);
    auto pipe1 = make_pipe(mesh_device.get(), CoreCoord(2, 0), CoreRangeSet(CoreRange({3, 0})), 1024);

    EXPECT_EQ(pipe0.buffer_address(), pipe1.buffer_address());
    EXPECT_EQ(pipe0.config_address(), pipe1.config_address());
}

TEST_F(PrefetcherPipeFixture, MultipleDisjointOneToNPipesShareL1Address) {
    if (const auto reason = insufficient_worker_grid_reason(3, 3); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t num_entries = 4;
    constexpr uint32_t ring_bytes = entry_size * num_entries;

    // M=3 independent 1:N pipes (N=2) carved from one space in one batch. Their cores are
    // disjoint, so every ring/config sits at the same per-core L1 address.
    auto space = experimental::CreatePrefetcherPipeSpace(
        mesh_device->mesh_command_queue(0),
        experimental::PrefetcherPipeSpaceConfig{
            .sender_cores = CoreRangeSet(CoreRange({0, 0}, {0, 2})),
            .receiver_domain = CoreRangeSet(CoreRange({1, 0}, {2, 2})),
            .ring_size = ring_bytes,
            .max_receivers_per_pipe = 2,
        });
    const std::vector<std::pair<CoreCoord, CoreRangeSet>> mappings = {
        {CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0}, {2, 0}))},
        {CoreCoord(0, 1), CoreRangeSet(CoreRange({1, 1}, {2, 1}))},
        {CoreCoord(0, 2), CoreRangeSet(CoreRange({1, 2}, {2, 2}))},
    };
    std::vector<experimental::PrefetcherPipe> pipes = space.create_pipes(mappings);
    ASSERT_EQ(pipes.size(), 3u);
    EXPECT_EQ(space.unclaimed_cores().num_cores(), 0u);

    for (const auto& pipe : pipes) {
        EXPECT_EQ(pipe.buffer_address(), space.buffer_address());
        EXPECT_EQ(pipe.config_address(), space.config_address());
    }
    for (auto& pipe : pipes) {
        EXPECT_EQ(
            run_persistent_1toN_cross_program(mesh_device, pipe, entry_size, num_entries, /*write_primitive=*/0), 2u);
    }
}

TEST_F(PrefetcherPipeFixture, PersistentArenaSerializesOverlappingSpacesAndReusesFreedSpace) {
    if (const auto reason = insufficient_worker_grid_reason(3); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    uint32_t first_ring_address = 0;
    uint32_t first_config_address = 0;
    experimental::PrefetcherPipeIdentity first_pipe_identity{0};
    {
        // Spaces are scoped here rather than parked on the fixture: the replacement below can only
        // land back at the first addresses once both spaces have released their persistent L1.
        // Each space is declared before its pipe so the pipe dies first.
        const CoreRangeSet shared_receiver = CoreRangeSet(CoreRange({1, 0}));
        auto space0 = experimental::CreatePrefetcherPipeSpace(
            mesh_device->mesh_command_queue(0), one_pipe_space_config(CoreCoord(0, 0), shared_receiver, 1024));
        auto pipe0 = space0.create_pipe(CoreCoord(0, 0), shared_receiver);
        first_ring_address = pipe0.buffer_address();
        first_config_address = pipe0.config_address();
        first_pipe_identity = pipe0.identity();

        // A second space sharing (1,0) cannot alias the first one's L1 there.
        auto space1 = experimental::CreatePrefetcherPipeSpace(
            mesh_device->mesh_command_queue(0), one_pipe_space_config(CoreCoord(2, 0), shared_receiver, 1024));
        auto pipe1 = space1.create_pipe(CoreCoord(2, 0), shared_receiver);
        EXPECT_GE(pipe1.buffer_address(), pipe0.config_address() + pipe0.config_page_size());
    }

    auto replacement = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);
    EXPECT_EQ(replacement.buffer_address(), first_ring_address);
    EXPECT_EQ(replacement.config_address(), first_config_address);
    EXPECT_NE(replacement.identity(), first_pipe_identity);
}

TEST_F(PrefetcherPipeFixture, DefaultL1SourceFollowsSenderType) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto config = one_pipe_space_config(CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);
    EXPECT_EQ(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), config).l1_source(),
        experimental::PrefetcherPipeL1Source::PersistentArena);
    config.num_dram_senders = 1;
    EXPECT_EQ(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), config).l1_source(),
        experimental::PrefetcherPipeL1Source::Allocator);
}

TEST_F(PrefetcherPipeFixture, AllocatorSpaceTakesItsL1FromTheAllocator) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto config = one_pipe_space_config(CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);
    config.l1_source = experimental::PrefetcherPipeL1Source::Allocator;

    uint32_t first_ring_address = 0;
    uint32_t first_config_address = 0;
    {
        auto space = experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), config);
        first_ring_address = space.buffer_address();
        first_config_address = space.config_address();
        EXPECT_EQ(space.config_address() % PREFETCHER_PIPE_CREDIT_BLOCK_ALIGN, 0u);
        EXPECT_TRUE(mesh_device->allocator_impl()->persistent_l1().occupied_ranges().empty());

        // The allocator places a later L1 buffer around the space.
        expect_l1_buffer_placed_clear_of(*mesh_device, space);
    }

    // Destroying the space handed its L1 back, so an identical space lands where it was.
    auto space = experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), config);
    EXPECT_EQ(space.buffer_address(), first_ring_address);
    EXPECT_EQ(space.config_address(), first_config_address);
}

TEST_F(PrefetcherPipeFixture, AllocatorSpaceCanBeCreatedAfterProgramLocalL1) {
    if (const auto reason = insufficient_worker_grid_reason(3); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    if (is_quasar()) {
        GTEST_SKIP() << "Places its CB through the legacy host API";
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t num_entries = 4;
    const CoreCoord sender(0, 0);
    const CoreRangeSet receivers(CoreRange({1, 0}, {2, 0}));
    const distributed::MeshWorkload cached_workload = run_program_with_cb(mesh_device, receivers);

    // The live program's CB seals the persistent arena on the receivers.
    auto config = one_pipe_space_config(sender, receivers, entry_size * num_entries);
    config.l1_source = experimental::PrefetcherPipeL1Source::PersistentArena;
    EXPECT_THROW(experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), config), std::exception);

    config.l1_source = experimental::PrefetcherPipeL1Source::Allocator;
    auto space = experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), config);
    auto pipe = space.create_pipe(sender, receivers);
    EXPECT_EQ(run_persistent_1toN_cross_program(mesh_device, pipe, entry_size, num_entries, /*write_primitive=*/0), 2u);
}

TEST_F(PrefetcherPipeFixture, SpacesCreatedTogetherShareL1) {
    if (const auto reason = insufficient_worker_grid_reason(4); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t num_entries = 4;
    std::vector<experimental::PrefetcherPipeSpaceConfig> configs = {
        one_pipe_space_config(CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * num_entries),
        one_pipe_space_config(CoreCoord(2, 0), CoreRangeSet(CoreRange({3, 0})), entry_size * num_entries),
    };
    for (auto& config : configs) {
        config.l1_source = experimental::PrefetcherPipeL1Source::Allocator;
    }

    // Spaces that share L1 addresses need disjoint cores and one source.
    EXPECT_THROW(
        experimental::CreatePrefetcherPipeSpaces(mesh_device->mesh_command_queue(0), std::vector{configs[0], configs[0]}), std::exception);
    auto mixed = configs;
    mixed[1].l1_source = experimental::PrefetcherPipeL1Source::PersistentArena;
    EXPECT_THROW(experimental::CreatePrefetcherPipeSpaces(mesh_device->mesh_command_queue(0), mixed), std::exception);

    std::vector<experimental::PrefetcherPipeSpace> spaces =
        experimental::CreatePrefetcherPipeSpaces(mesh_device->mesh_command_queue(0), configs);
    ASSERT_EQ(spaces.size(), 2u);
    EXPECT_EQ(spaces[0].buffer_address(), spaces[1].buffer_address());
    EXPECT_EQ(spaces[0].config_address(), spaces[1].config_address());
    {
        auto pipe0 = spaces[0].create_pipe(CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})));
        auto pipe1 = spaces[1].create_pipe(CoreCoord(2, 0), CoreRangeSet(CoreRange({3, 0})));
        EXPECT_EQ(
            run_persistent_1toN_cross_program(mesh_device, pipe0, entry_size, num_entries, /*write_primitive=*/0), 1u);
        EXPECT_EQ(
            run_persistent_1toN_cross_program(mesh_device, pipe1, entry_size, num_entries, /*write_primitive=*/0), 1u);
    }

    // The L1 stays allocated until the last space of the batch is gone.
    spaces.erase(spaces.begin());
    expect_l1_buffer_placed_clear_of(*mesh_device, spaces.front());
}

// ============================================================================
// ProgramSpec / ProgramRunArgs: slot reservation and binding
// ============================================================================

TEST_F(PrefetcherPipeFixture, ProgramSpec_EntrySizeRejects) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);

    // 0, not L1-aligned, larger than the ring.
    for (const uint32_t entry_size : {0u, 33u, 1280u}) {
        m2::ProgramSpec spec{
            .name = "bad_entry_size",
            .kernels = {sender_kernel_spec("sender", {pipe_param}, {.entry_size = entry_size})},
            .work_units = {work_unit("sender_wu", {"sender"}, pipe.sender_cores())},
            .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, entry_size)}},
        };
        EXPECT_THROW(Program(*mesh_device, spec), std::exception) << "entry_size=" << entry_size;
    }
    Program program = make_sender_program(*mesh_device, pipe, {.entry_size = 256});
    EXPECT_EQ(program.impl().num_prefetcher_pipe_slots(), 1u);
}

TEST_F(PrefetcherPipeFixture, ProgramSpec_RequiresRoleCompleteKernel) {
    if (const auto reason = insufficient_worker_grid_reason(4); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    const CoreRangeSet receiver_cores(CoreRange({2, 0}, {3, 0}));
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), receiver_cores, 1024);

    // Sender-only program: fine.
    EXPECT_NO_THROW(make_sender_program(*mesh_device, pipe, {.entry_size = 256}));
    // A receiver kernel on one of the two receivers is neither the sender nor the receiver set.
    {
        m2::ProgramSpec spec{
            .name = "partial_receivers",
            .kernels = {receiver_kernel_spec("receiver", {pipe_param}, 4)},
            .work_units = {work_unit("receiver_wu", {"receiver"}, CoreCoord(2, 0))},
            .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, 256)}},
        };
        EXPECT_THROW(Program(*mesh_device, spec), std::exception);
    }
    // Sender in one program, all receivers in another: fine.
    EXPECT_NO_THROW(make_sender_program(*mesh_device, pipe, {.entry_size = 256}));
    EXPECT_NO_THROW(make_receiver_program(*mesh_device, pipe, 256, 4));
}

TEST_F(PrefetcherPipeFixture, ProgramSpec_AssignsDistinctSlotsPerAccessor) {
    if (const auto reason = insufficient_worker_grid_reason(2, 2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe0 = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);
    auto pipe1 = make_pipe(mesh_device.get(), CoreCoord(0, 1), CoreRangeSet(CoreRange({1, 1})), 1024);
    const experimental::PrefetcherPipeParamName name0{"p0"};
    const experimental::PrefetcherPipeParamName name1{"p1"};

    // Two sender kernels, each binding its own pipe: two slots, id 0 and 1 in kernel order.
    m2::KernelSpec sender0 = make_dm_kernel("sender0", blank_kernel_path);
    bind_pipe(sender0, {name0}, "out");
    m2::KernelSpec sender1 = make_dm_kernel("sender1", blank_kernel_path);
    bind_pipe(sender1, {name1}, "out");
    m2::ProgramSpec spec{
        .name = "two_slots",
        .kernels = {sender0, sender1},
        .work_units =
            {work_unit("sender0_wu", {"sender0"}, pipe0.sender_cores()),
             work_unit("sender1_wu", {"sender1"}, pipe1.sender_cores())},
        .advanced_options =
            {.prefetcher_pipe_parameters = {pipe_parameter(name0, pipe0, 256), pipe_parameter(name1, pipe1, 256)}},
    };
    Program program(*mesh_device, spec);
    EXPECT_EQ(program.impl().num_prefetcher_pipe_slots(), 2u);
    const auto& per_core = program.impl().get_per_core_prefetcher_pipes();
    ASSERT_EQ(per_core.at(CoreCoord(0, 0)).size(), 1u);
    ASSERT_EQ(per_core.at(CoreCoord(0, 1)).size(), 1u);
    EXPECT_EQ(per_core.at(CoreCoord(0, 0))[0].prefetcher_pipe_id, 0u);
    EXPECT_EQ(per_core.at(CoreCoord(0, 1))[0].prefetcher_pipe_id, 1u);

    m2::ProgramRunArgs args;
    args.advanced_options.prefetcher_pipe_args = {
        {name0, experimental::PrefetcherPipeArgument{pipe0}}, {name1, experimental::PrefetcherPipeArgument{pipe1}}};
    program.set_program_run_args(args);
    EXPECT_EQ(per_core.at(CoreCoord(0, 0))[0].pipe_identity, pipe0.identity());
    EXPECT_EQ(per_core.at(CoreCoord(0, 1))[0].pipe_identity, pipe1.identity());

    program.impl().compile(mesh_device.get());
    program.impl().finalize_offsets(mesh_device.get());

    const auto& hal = MetalContext::instance().hal();
    const uint32_t index = hal.get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
    ASSERT_FALSE(program.impl().get_kernel_groups(index).empty());
    EXPECT_NE(
        program.impl().get_kernel_groups(index)[0]->launch_msg.view().kernel_config().prefetcher_pipe_offset(),
        REMOTE_DFB_OFFSET_NONE);
    EXPECT_EQ(
        program.impl().get_kernel_groups(index)[0]->launch_msg.view().kernel_config().cross_node_dfb_offset(),
        REMOTE_DFB_OFFSET_NONE);
}

TEST_F(PrefetcherPipeFixture, ProgramRunArgs_SameObjectMultiplePrograms) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);
    const uint32_t fifo_start = pipe.buffer_address();
    const uint32_t config_addr = pipe.config_address();

    Program program_a = make_sender_program(*mesh_device, pipe, {.entry_size = 256});
    Program program_b = make_sender_program(*mesh_device, pipe, {.entry_size = 256});

    const auto& per_core_a = program_a.impl().get_per_core_prefetcher_pipes().at(CoreCoord(0, 0));
    const auto& per_core_b = program_b.impl().get_per_core_prefetcher_pipes().at(CoreCoord(0, 0));
    EXPECT_EQ(per_core_a[0].config_page_addr, config_addr);
    EXPECT_EQ(per_core_b[0].config_page_addr, config_addr);
    EXPECT_EQ(per_core_a[0].pipe_identity, pipe.identity());
    EXPECT_EQ(per_core_b[0].pipe_identity, pipe.identity());
    EXPECT_EQ(pipe.buffer_address(), fifo_start);
}

TEST_F(PrefetcherPipeFixture, ProgramRunArgs_AddressStableAcrossRebuild) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);
    const uint32_t ring_addr = pipe.buffer_address();
    const uint32_t config_addr = pipe.config_address();

    {
        Program program = make_sender_program(*mesh_device, pipe, {.entry_size = 256});
        program.impl().compile(mesh_device.get());
        program.impl().finalize_offsets(mesh_device.get());
    }
    {
        Program program = make_sender_program(*mesh_device, pipe, {.entry_size = 256});
        EXPECT_EQ(pipe.buffer_address(), ring_addr);
        EXPECT_EQ(pipe.config_address(), config_addr);
        EXPECT_EQ(program.impl().get_per_core_prefetcher_pipes().at(CoreCoord(0, 0))[0].config_page_addr, config_addr);
    }
}

// ============================================================================
// Cross-program persistence
// ============================================================================

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_CrossProgramPersistence) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);
    const uint32_t ring_addr = pipe.buffer_address();

    EXPECT_EQ(run_persistent_sender_push(mesh_device, pipe, 256, 4), 1u);
    EXPECT_EQ(pipe.buffer_address(), ring_addr);
    EXPECT_EQ(run_persistent_receiver_pop(mesh_device, pipe, 256, 4), 1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_ProducerRelaunchWithOutstandingCredits) {
    // Same-epoch producer relaunch must not barrier on durable outstanding entries:
    // fill half the ring, relaunch sender to fill the rest, then drain once.
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    constexpr uint32_t first_push = 2;
    constexpr uint32_t second_push = 2;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);

    EXPECT_EQ(run_persistent_sender_push(mesh_device, pipe, entry_size, first_push), 1u);
    EXPECT_EQ(run_persistent_sender_push(mesh_device, pipe, entry_size, second_push), 1u);
    EXPECT_EQ(run_persistent_receiver_pop(mesh_device, pipe, entry_size, first_push + second_push), 1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_BackToBackRelaunch) {
    // Two cross-program push→pop cycles on the same PrefetcherPipe.
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), 1024);

    EXPECT_EQ(run_persistent_sender_push(mesh_device, pipe, 256, 4), 1u);
    EXPECT_EQ(run_persistent_receiver_pop(mesh_device, pipe, 256, 4), 1u);
    EXPECT_EQ(run_persistent_sender_push(mesh_device, pipe, 256, 4), 1u);
    EXPECT_EQ(run_persistent_receiver_pop(mesh_device, pipe, 256, 4), 1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_CrossSubDevicePersistence) {
    if (!is_fast_dispatch()) {
        GTEST_SKIP() << "Sub device managers are unsupported with slow dispatch";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    // Programs may only span one sub-device. Put the sender on SD0 and the receiver on SD1,
    // each program binds only its role cores, and share one PrefetcherPipe across both.
    auto mesh_device = devices_[0];
    const CoreCoord sender_core(0, 0);
    const CoreCoord receiver_core(1, 0);
    const CoreRangeSet sender_cores = CoreRangeSet(CoreRange(sender_core));
    const CoreRangeSet receiver_cores = CoreRangeSet(CoreRange(receiver_core));

    SubDevice sender_sub_device(std::array{sender_cores});
    SubDevice receiver_sub_device(std::array{receiver_cores});
    // local_l1_size=0: PrefetcherPipe ring/config stay on the global allocator so they can
    // cover cores from both sub-devices (same pattern as remote-CB sub-device tests).
    auto sub_device_manager =
        mesh_device->create_sub_device_manager({sender_sub_device, receiver_sub_device}, /*local_l1_size=*/0);
    mesh_device->load_sub_device_manager(sub_device_manager);

    {
        constexpr uint32_t entry_size = 256;
        constexpr uint32_t num_entries = 4;
        auto pipe = make_pipe(mesh_device.get(), sender_core, receiver_cores, entry_size * num_entries);
        const uint32_t ring_addr = pipe.buffer_address();

        EXPECT_EQ(run_persistent_sender_push(mesh_device, pipe, entry_size, num_entries), 1u);
        EXPECT_EQ(pipe.buffer_address(), ring_addr);
        EXPECT_EQ(run_persistent_receiver_pop(mesh_device, pipe, entry_size, num_entries), 1u);
    }

    mesh_device->clear_loaded_sub_device_manager();
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_CrossSubDevice_ABC_ReceiverRelaunch) {
    if (!is_fast_dispatch()) {
        GTEST_SKIP() << "Sub device managers are unsupported with slow dispatch";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    // A on SD0 pushes, B on SD1 pops and finishes, then C on SD1 pops a second push from A.
    // Confirms SD1 can relaunch a new consumer program against the same PrefetcherPipe.
    auto mesh_device = devices_[0];
    const CoreCoord sender_core(0, 0);
    const CoreCoord receiver_core(1, 0);
    const CoreRangeSet sender_cores = CoreRangeSet(CoreRange(sender_core));
    const CoreRangeSet receiver_cores = CoreRangeSet(CoreRange(receiver_core));

    SubDevice sender_sub_device(std::array{sender_cores});
    SubDevice receiver_sub_device(std::array{receiver_cores});
    auto sub_device_manager =
        mesh_device->create_sub_device_manager({sender_sub_device, receiver_sub_device}, /*local_l1_size=*/0);
    mesh_device->load_sub_device_manager(sub_device_manager);

    constexpr uint32_t entry_size = 256;
    constexpr uint32_t num_entries = 4;
    auto pipe = make_pipe(mesh_device.get(), sender_core, receiver_cores, entry_size * num_entries);

    EXPECT_EQ(run_persistent_sender_push(mesh_device, pipe, entry_size, num_entries), 1u);
    EXPECT_EQ(run_persistent_receiver_pop(mesh_device, pipe, entry_size, num_entries), 1u);
    EXPECT_EQ(run_persistent_sender_push(mesh_device, pipe, entry_size, num_entries), 1u);
    EXPECT_EQ(run_persistent_receiver_pop(mesh_device, pipe, entry_size, num_entries), 1u);

    mesh_device->clear_loaded_sub_device_manager();
}

// ============================================================================
// Sender write primitives
// ============================================================================

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_BasicPushPop_1to1) {
    if (!is_fast_dispatch()) {
        GTEST_SKIP() << "Sub device managers are unsupported with slow dispatch";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    const CoreCoord sender_core(0, 0);
    const CoreRangeSet receiver_cores(CoreRange({1, 0}, {1, 0}));
    SubDevice sender_sub_device(std::array{CoreRangeSet(CoreRange(sender_core))});
    SubDevice receiver_sub_device(std::array{receiver_cores});
    auto sub_device_manager =
        mesh_device->create_sub_device_manager({sender_sub_device, receiver_sub_device}, /*local_l1_size=*/0);
    mesh_device->load_sub_device_manager(sub_device_manager);

    auto pipe = make_pipe(mesh_device.get(), sender_core, receiver_cores, 1024);
    EXPECT_EQ(
        run_persistent_1toN_cross_program(
            mesh_device, pipe, 256, 4, /*write_primitive=*/2, /*simultaneous_subdevices=*/true),
        1u);

    mesh_device->clear_loaded_sub_device_manager();
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_WriteBroadcast_1to4) {
    if (!is_fast_dispatch()) {
        GTEST_SKIP() << "Sub device managers are unsupported with slow dispatch";
    }
    if (const auto reason = insufficient_worker_grid_reason(5); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    const CoreCoord sender_core(0, 0);
    const CoreRangeSet receiver_cores(CoreRange({1, 0}, {4, 0}));
    SubDevice sender_sub_device(std::array{CoreRangeSet(CoreRange(sender_core))});
    SubDevice receiver_sub_device(std::array{receiver_cores});
    auto sub_device_manager =
        mesh_device->create_sub_device_manager({sender_sub_device, receiver_sub_device}, /*local_l1_size=*/0);
    mesh_device->load_sub_device_manager(sub_device_manager);

    auto pipe = make_pipe(mesh_device.get(), sender_core, receiver_cores, 1024);
    EXPECT_EQ(
        run_persistent_1toN_cross_program(
            mesh_device, pipe, 256, 4, /*write_primitive=*/0, /*simultaneous_subdevices=*/true),
        4u);

    mesh_device->clear_loaded_sub_device_manager();
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_WriteStrided_1to4) {
    if (!is_fast_dispatch()) {
        GTEST_SKIP() << "Sub device managers are unsupported with slow dispatch";
    }
    if (const auto reason = insufficient_worker_grid_reason(5); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    const CoreCoord sender_core(0, 0);
    const CoreRangeSet receiver_cores(CoreRange({1, 0}, {4, 0}));
    SubDevice sender_sub_device(std::array{CoreRangeSet(CoreRange(sender_core))});
    SubDevice receiver_sub_device(std::array{receiver_cores});
    auto sub_device_manager =
        mesh_device->create_sub_device_manager({sender_sub_device, receiver_sub_device}, /*local_l1_size=*/0);
    mesh_device->load_sub_device_manager(sub_device_manager);

    auto pipe = make_pipe(mesh_device.get(), sender_core, receiver_cores, 1024);
    EXPECT_EQ(
        run_persistent_1toN_cross_program(
            mesh_device, pipe, 256, 4, /*write_primitive=*/1, /*simultaneous_subdevices=*/true),
        4u);

    mesh_device->clear_loaded_sub_device_manager();
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_WriteStridedAndPushBack_1to4) {
    if (const auto reason = insufficient_worker_grid_reason(5); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0}, {4, 0})), 1024);
    prefetcher_pipe_test::zero_receiver_rings(*mesh_device, pipe);
    EXPECT_EQ(run_persistent_1toN_cross_program(mesh_device, pipe, 256, 4, /*write_primitive=*/6), 4u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_WriteStrided_PageLargerThanBurst_1to2) {
    if (const auto reason = insufficient_worker_grid_reason(3); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    // Each page is one entry, larger than a NoC burst on Wormhole (8 KiB) and Blackhole (16 KiB) and a
    // multiple of neither, so it goes out as several packets, the last one partial.
    constexpr uint32_t entry_size = 25 * 1024;
    constexpr uint32_t num_entries = 2;
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(
        mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0}, {2, 0})), num_entries * entry_size);
    // Each run fills the ring exactly, so the next one starts again at the ring base.
    for (const uint32_t write_primitive : {1u, 6u}) {
        SCOPED_TRACE("write_primitive=" + std::to_string(write_primitive));
        prefetcher_pipe_test::zero_receiver_rings(*mesh_device, pipe);
        EXPECT_EQ(run_persistent_1toN_cross_program(mesh_device, pipe, entry_size, num_entries, write_primitive), 2u);
    }
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_WriteToReceiver_ReceiverContiguous) {
    if (const auto reason = insufficient_worker_grid_reason(5); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0}, {4, 0})), 1024);
    EXPECT_EQ(run_persistent_1toN_cross_program(mesh_device, pipe, 256, 4, /*write_primitive=*/2), 4u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RoundRobinPushBackToReceiver) {
    if (const auto reason = insufficient_worker_grid_reason(5); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0}, {4, 0})), 256);
    EXPECT_EQ(run_persistent_1toN_cross_program(mesh_device, pipe, 256, 1, /*write_primitive=*/3), 4u);
}

// Quasar 2x1: every sender write_primitive with 2 DM threads on 1S×1R (tid1 idle when R=1).
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDMSender_AllFlows_2P1C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-DM PrefetcherPipe sender requires Quasar DM clusters";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t num_entries = 4;
    constexpr uint32_t num_sender_threads = 2;
    // 0=broadcast, 1=strided, 2=receiver-contiguous+push_back, 3=Flow C,
    // 4=decoupled broadcast, 5=entry-major per-receiver credit.
    for (const uint32_t write_primitive : {0u, 1u, 2u, 3u, 4u, 5u}) {
        SCOPED_TRACE("write_primitive=" + std::to_string(write_primitive));
        auto pipe =
            make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * num_entries);
        EXPECT_EQ(
            run_persistent_mt_sender_partition_r(
                mesh_device, pipe, entry_size, num_entries, num_sender_threads, write_primitive),
            1u);
    }
}

// 2 sender DMs is partition-R (needs R>=2). This test is lane credits on 1S×1R: the receiver
// kernel runs P=2 threads (the pipe is carved with two credit lanes), while a single
// sender DM stripes pages_sent across lanes. (Sharing one receiver across sender DMs is deferred.)
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_2P2R_1S1R) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-DM PrefetcherPipe requires Quasar DM clusters";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    distributed::MeshDevice& device = *mesh_device;
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t num_entries = 4;
    constexpr uint32_t num_credit_lanes = 2;
    const CoreRangeSet receiver_cores = CoreRangeSet(CoreRange({1, 0}, {1, 0}));

    for (const uint32_t write_primitive : {0u, 1u, 2u, 3u, 4u, 5u}) {
        SCOPED_TRACE("write_primitive=" + std::to_string(write_primitive));
        log_info(tt::LogTest, "MultiDM_2P2R_1S1R: start write_primitive={}", write_primitive);
        auto pipe =
            make_pipe(mesh_device.get(), CoreCoord(0, 0), receiver_cores, entry_size * num_entries, num_credit_lanes);

        // Matching P on both ends, but still use two programs + async SD: a shared Program
        // has hung on RTL sim; async overlap is the proven path for lane-credit MultiDM.
        Program receiver_program = make_receiver_program(device, pipe, entry_size, num_entries, num_credit_lanes);
        const SenderKernelParams sender_params{
            .entry_size = entry_size, .num_entries = num_entries, .write_primitive = write_primitive};
        Program sender_program = make_sender_program(device, pipe, sender_params);

        persistent_run_overlapping_programs(mesh_device, std::move(sender_program), std::move(receiver_program));
        log_info(tt::LogTest, "MultiDM_2P2R_1S1R: programs finished write_primitive={}", write_primitive);

        EXPECT_TRUE(prefetcher_pipe_test::verify_receiver_ring(
            device, pipe, CoreCoord(1, 0), sender_params.data_pattern(), entry_size, num_entries, 0, 1));
        log_info(tt::LogTest, "MultiDM_2P2R_1S1R: done write_primitive={}", write_primitive);
    }
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDMSender_PartitionR_2P2C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-DM PrefetcherPipe sender requires Quasar DM clusters";
    }
    if (const auto reason = insufficient_worker_grid_reason(3); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t num_entries = 4;
    constexpr uint32_t num_sender_threads = 2;
    const CoreRangeSet receivers = CoreRangeSet(CoreRange({1, 0}, {2, 0}));
    // Both sender DMs are active (R=2): all write primitives.
    for (const uint32_t write_primitive : {0u, 1u, 2u, 3u, 4u, 5u}) {
        SCOPED_TRACE("write_primitive=" + std::to_string(write_primitive));
        auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), receivers, entry_size * num_entries);
        EXPECT_EQ(
            run_persistent_mt_sender_partition_r(
                mesh_device, pipe, entry_size, num_entries, num_sender_threads, write_primitive),
            2u);
    }
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDMSender_PartitionR_2P4C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-DM PrefetcherPipe sender requires Quasar DM clusters";
    }
    if (const auto reason = insufficient_worker_grid_reason(5); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t num_entries = 2;
    constexpr uint32_t num_sender_threads = 2;
    const CoreRangeSet receivers = CoreRangeSet(CoreRange({1, 0}, {4, 0}));
    for (const uint32_t write_primitive : {0u, 1u, 2u, 3u, 4u, 5u}) {
        SCOPED_TRACE("write_primitive=" + std::to_string(write_primitive));
        auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), receivers, entry_size * num_entries);
        EXPECT_EQ(
            run_persistent_mt_sender_partition_r(
                mesh_device, pipe, entry_size, num_entries, num_sender_threads, write_primitive),
            4u);
    }
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_PerReceiverCreditInterleaved_RingDepth4) {
    if (const auto reason = insufficient_worker_grid_reason(3); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0}, {2, 0})), 1024);
    EXPECT_EQ(run_persistent_1toN_cross_program(mesh_device, pipe, 256, 4, /*write_primitive=*/5), 2u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_CursorSurvivesCreditCounterWrap) {
    // entries_sent is a free-running uint32, so a cursor derived from it as (sent % ring_units)
    // only survives the 2^32 wrap when ring_units divides 2^32. This ring is 384 KiB = 24576
    // units, which does not. The spin below runs the pipe up to the last lap boundary before the
    // wrap; the data phase then writes and verifies a full ring across it.
    if (MetalContext::instance().rtoptions().get_simulator_enabled()) {
        // 2^32 units of credit is half a million NoC round trips. Under half a second on
        // silicon, six and a half minutes under simulation, where it would be the longest
        // test in the binary by two orders of magnitude. The property is architecture-
        // independent, so the hardware SKUs cover it.
        GTEST_SKIP() << "credit-wrap spin is too slow to be worth its runtime under simulation";
    }
    if (const auto reason = insufficient_worker_grid_reason(3); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 128 * 1024;
    constexpr uint32_t num_entries = 3;
    const CoreRangeSet receiver_cores(CoreRange({1, 0}, {2, 0}));
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), receiver_cores, entry_size * num_entries);

    const uint32_t l1_alignment = MetalContext::instance().hal().get_alignment(HalMemType::L1);
    const uint32_t entry_units = entry_size / l1_alignment;
    const uint32_t ring_units = entry_units * num_entries;
    ASSERT_NE(ring_units & (ring_units - 1), 0u) << "the wrap is only lossy when ring_units is not a power of two";
    // Stop on a lap boundary: the ring is empty and every cursor is back at its base, which is the
    // state the data phase's verification expects. What is left of the counter is then 2^32 mod
    // ring_units, a whole number of entries, so the wrap falls between two verified entries.
    const uint32_t spin_units = static_cast<uint32_t>((0x100000000ull / ring_units) * ring_units);
    const uint32_t units_to_wrap = static_cast<uint32_t>(0x100000000ull - spin_units);
    ASSERT_EQ(units_to_wrap % entry_units, 0u);
    ASSERT_LT(units_to_wrap / entry_units, num_entries) << "the wrap must leave a verified entry behind it";
    spin_pipe_credits(mesh_device, pipe, entry_size, spin_units / entry_units);

    // Entry `units_to_wrap / entry_units` crosses the wrap; a derived cursor would put the entry
    // after it back at the ring base, on top of the first.
    EXPECT_EQ(run_persistent_1toN_cross_program(mesh_device, pipe, entry_size, num_entries, /*write_primitive=*/0), 2u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_DecoupledWriteThenCredit) {
    if (const auto reason = insufficient_worker_grid_reason(5); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0}, {4, 0})), 1024);
    EXPECT_EQ(run_persistent_1toN_cross_program(mesh_device, pipe, 256, 4, /*write_primitive=*/4), 4u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_StaleCommitRejected) {
    // After set_entry_size updates word[5] (PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE),
    // commit() with a stale iface.fifo_page_size must not overwrite word[4]
    // (PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT). Push one entry (not a full ring) so the
    // good checkpoint is distinguishable from fifo_start and from the poison wr_ptr.
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    distributed::MeshDevice& device = *mesh_device;
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t new_entry_size = 512;
    constexpr uint32_t num_entries = 4;

    const CoreCoord sender_core(0, 0);
    auto pipe = make_pipe(mesh_device.get(), sender_core, CoreRangeSet(CoreRange({1, 0})), entry_size * num_entries);
    const uint32_t poison_wr_ptr = pipe.buffer_address() + 2 * entry_size;
    const uint32_t data_pattern = cross_node_dfb_test::data_pattern_for_write_primitive(2);

    m2::KernelSpec sender =
        make_dm_kernel("sender", "tests/tt_metal/tt_metal/test_kernels/dataflow/prefetcher_pipe_stale_commit.cpp");
    bind_pipe(sender, {pipe_param}, "out");
    sender.compile_time_args = {
        {"entry_size", entry_size}, {"new_entry_size", new_entry_size}, {"poison_wr_ptr", poison_wr_ptr}};
    sender.runtime_arg_schema.runtime_arg_names = {"staging_addr"};
    sender.compiler_options.defines = {{"PREFETCHER_PIPE_TEST_HELPERS", "1"}};
    m2::ProgramSpec spec{
        .name = "pipe_stale_commit",
        .kernels = {sender},
        .work_units = {work_unit("sender_wu", {"sender"}, pipe.sender_cores())},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, entry_size)}},
    };
    Program program(device, spec);
    prefetcher_pipe_test::write_sender_l1_staging(
        device, pipe.sender_cores(), pipe, data_pattern, entry_size, /*num_entries=*/1, 1);
    program.set_program_run_args(pipe_run_args(pipe, {sender_staging_args("sender", pipe)}));

    distributed::MeshWorkload workload;
    persistent_run_on_mesh_device(mesh_device, std::move(program), workload);

    const uint32_t expected_checkpoint = pipe.buffer_address() + entry_size;
    std::vector<uint32_t> words(2, 0);
    slow_dispatch::ReadFromL1(
        device,
        sender_core,
        pipe.config_address() + PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT * sizeof(uint32_t),
        std::span<uint8_t>(reinterpret_cast<uint8_t*>(words.data()), 2 * sizeof(uint32_t)),
        CoreType::WORKER);

    // PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT (word[4]) kept the good post-push checkpoint; poison from the stale
    // commit was rejected.
    EXPECT_EQ(words[0], expected_checkpoint);
    EXPECT_NE(words[0], poison_wr_ptr);
    EXPECT_NE(words[0], pipe.buffer_address());
    // PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE (word[5]) reflects the successful resize that created the new epoch.
    EXPECT_EQ(words[1], new_entry_size);
}

// ============================================================================
// Relay DFB: host-side relationship and lane programming
// ============================================================================

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_HostRelationshipValidation) {
    if (const auto reason = insufficient_worker_grid_reason(is_quasar() ? 2 : 3); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    const CoreCoord sender_core(0, 0);
    const CoreRangeSet receiver_cores =
        is_quasar() ? CoreRangeSet(CoreRange({1, 0}, {1, 0})) : CoreRangeSet(CoreRange({1, 0}, {2, 0}));
    auto pipe = make_pipe(mesh_device.get(), sender_core, receiver_cores, 1024);

    {
        Program program(*mesh_device, receiver_program_spec(pipe, {.entry_size = 256, .with_relay = true}));
        const uint32_t relay_host_id = program.impl().get_dfb_handle("relay");
        const auto* relay_dfb = program.impl().get_dataflow_buffer(relay_host_id).get();
        ASSERT_NE(relay_dfb, nullptr);
        EXPECT_TRUE(relay_dfb->config.is_relay);
        const auto prefetcher_pipe_id = program.impl().get_prefetcher_pipe_id_for_relay(relay_host_id);
        ASSERT_TRUE(prefetcher_pipe_id.has_value());
        EXPECT_EQ(*prefetcher_pipe_id, 0u);
        const uint8_t expected_slot = static_cast<uint8_t>(relay_dfb->device_slot);
        for (const CoreCoord& core : corerange_to_cores(receiver_cores)) {
            const auto& participant = program.impl().get_per_core_prefetcher_pipes().at(core).at(0);
            EXPECT_EQ(participant.relay_dfb_id, expected_slot);
        }
        // The relay has no address until the pipe binds; then it aliases the ring.
        EXPECT_EQ(relay_dfb->borrowed_addr_, 0u);
        program.set_program_run_args(pipe_run_args(pipe, {compute_result_args(receiver_cores, 0u)}));
        EXPECT_EQ(relay_dfb->borrowed_addr_, pipe.buffer_address());

        // Sender-only programs carry no relay.
        Program sender_program = make_sender_program(*mesh_device, pipe, {.entry_size = 256});
        EXPECT_EQ(
            sender_program.impl().get_per_core_prefetcher_pipes().at(sender_core).at(0).relay_dfb_id,
            std::numeric_limits<uint8_t>::max());

        // genfiles reads DataflowBufferBindingHandle.prefetcher_pipe_id when emitting
        // RelayDFBBindingToken. Mirror MakeDataflowBufferBindingHandles and verify the callback
        // genfiles uses sees the PrefetcherPipe slot (not the 0xFF default).
        DataflowBufferBindingHandleMap handles;
        handles.emplace(
            "relay_dfb",
            DataflowBufferBindingHandle{
                .logical_dfb_id = static_cast<uint16_t>(relay_dfb->device_slot),
                .is_relay = relay_dfb->config.is_relay,
                .prefetcher_pipe_id = *prefetcher_pipe_id});
        if (is_quasar()) {
            EXPECT_EQ(handles.at("relay_dfb").prefetcher_pipe_id, 0u);
            EXPECT_TRUE(handles.at("relay_dfb").is_relay);
            EXPECT_EQ(handles.at("relay_dfb").logical_dfb_id, expected_slot);
            EXPECT_FALSE(handles.at("relay_dfb").llk_metadata.has_value());
        } else {
            auto kernel = std::make_shared<ComputeKernel>(
                program.impl().get_context_id(),
                KernelSource::from_source("void kernel_main() {}"),
                receiver_cores,
                ComputeConfig{},
                /*is_metal2_kernel=*/true,
                handles);
            bool saw_binding = false;
            kernel->process_dataflow_buffer_binding_handles([&](const std::string& name,
                                                                uint16_t logical_id,
                                                                bool is_relay,
                                                                uint8_t prefetcher_pipe_id,
                                                                const std::optional<LLKMetadata>& llk_metadata,
                                                                uint8_t /*pap*/,
                                                                uint8_t /*cap*/,
                                                                uint8_t /*trisc_roles*/) {
                EXPECT_EQ(name, "relay_dfb");
                EXPECT_EQ(logical_id, expected_slot);
                EXPECT_TRUE(is_relay);
                EXPECT_EQ(prefetcher_pipe_id, 0u);
                EXPECT_FALSE(llk_metadata.has_value());
                saw_binding = true;
            });
            EXPECT_TRUE(saw_binding);
        }
    }

    {
        // A relay may page each pipe entry as a whole number of its own entries (two here).
        m2::ProgramSpec spec = receiver_program_spec(pipe, {.entry_size = 256, .with_relay = true});
        spec.dataflow_buffers[0].entry_size = 128;
        spec.dataflow_buffers[0].num_entries = 8;
        EXPECT_NO_THROW(Program(*mesh_device, spec));
    }

    {
        // A relay entry coarser than the pipe entry is rejected; the ring stays exactly covered.
        m2::ProgramSpec spec = receiver_program_spec(pipe, {.entry_size = 256, .with_relay = true});
        spec.dataflow_buffers[0].entry_size = 512;
        spec.dataflow_buffers[0].num_entries = 2;
        EXPECT_THROW(Program(*mesh_device, spec), std::exception);
    }

    {
        // A pipe entry the ring does not divide leaves a trailing gap the pipe skips at the wrap
        // (two 384 B entries of the 1024 B ring); the relay covers only those whole entries.
        m2::ProgramSpec spec = receiver_program_spec(pipe, {.entry_size = 384, .with_relay = true});
        EXPECT_NO_THROW(Program(*mesh_device, spec));
    }

    {
        // The same whole entries paged finer: six 128 B relay entries cover them, and eight, which
        // would also cover the gap, are rejected.
        m2::ProgramSpec spec = receiver_program_spec(pipe, {.entry_size = 384, .with_relay = true});
        spec.dataflow_buffers[0].entry_size = 128;
        spec.dataflow_buffers[0].num_entries = 6;
        EXPECT_NO_THROW(Program(*mesh_device, spec));
        spec.dataflow_buffers[0].num_entries = 8;
        EXPECT_THROW(Program(*mesh_device, spec), std::exception);
    }

    {
        // A relay whose producer does not bind the relayed pipe is rejected.
        m2::ProgramSpec spec = receiver_program_spec(pipe, {.entry_size = 256, .with_relay = true});
        spec.kernels[0].advanced_options.prefetcher_pipe_bindings.clear();
        EXPECT_THROW(Program(*mesh_device, spec), std::exception);
    }
}

// Host-only: the lanes a pipe is carved with reach every bound program's kernel-config slot, on
// sender and receiver cores alike, whichever program binds first; a receiver kernel whose
// num_threads differs from them, or more lanes than the page reserves, is rejected.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_CreditLanesHostProgramming) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Lane-credit capacity > 1 is Quasar-only";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    const CoreCoord sender_core(0, 0);
    const CoreCoord receiver_core(1, 0);
    const CoreRangeSet receiver_cores = CoreRangeSet(CoreRange(receiver_core));
    const auto new_pipe = [&](uint32_t num_credit_lanes = 1) {
        return make_pipe(mesh_device.get(), sender_core, receiver_cores, /*ring_size=*/1024, num_credit_lanes);
    };

    {
        // A 2-thread receiver kernel, no relay. The sender Program binds first and still packs P = 2.
        auto pipe = new_pipe(2);
        EXPECT_EQ(pipe.impl().credit_lane_capacity(), PREFETCHER_PIPE_MAX_CREDIT_LANES);
        EXPECT_EQ(pipe.num_credit_lanes(), 2u);
        Program sender_program = make_sender_program(*mesh_device, pipe, {.entry_size = 256});
        Program receiver_program(*mesh_device, receiver_program_spec(pipe, {.num_threads = 2}));
        receiver_program.set_program_run_args(pipe_run_args(pipe));
        // P is not in the persistent page; it travels in the program's kernel-config slot, packed
        // above relay_dfb_id, on sender and receiver cores alike. word[9] keeps the peer counter
        // offset, which for a worker sender is the same slot offset on the peer's page.
        const auto& sender_page = pipe.impl().config_page(sender_core);
        const auto& receiver_page = pipe.impl().config_page(receiver_core);
        EXPECT_EQ(
            sender_page[PREFETCHER_PIPE_CFG_PEER_COUNTER_OFFSET], sender_page[PREFETCHER_PIPE_CFG_PAGES_SENT_OFFSET]);
        EXPECT_EQ(
            receiver_page[PREFETCHER_PIPE_CFG_PEER_COUNTER_OFFSET],
            receiver_page[PREFETCHER_PIPE_CFG_PAGES_ACKED_OFFSET]);
        const uint32_t recv_word = slot_relay_word(receiver_program, receiver_core);
        EXPECT_EQ(prefetcher_pipe_slot_credit_lanes(recv_word), 2u);
        EXPECT_EQ(prefetcher_pipe_slot_relay_id(recv_word), std::numeric_limits<uint8_t>::max());
        const uint32_t send_word = slot_relay_word(sender_program, sender_core);
        EXPECT_EQ(prefetcher_pipe_slot_credit_lanes(send_word), 2u);
        EXPECT_EQ(prefetcher_pipe_slot_relay_id(send_word), std::numeric_limits<uint8_t>::max());

        // A single-lane pipe's slot is bit-identical to the pre-lane encoding.
        auto pipe_single = new_pipe();
        Program program_single = make_receiver_program(*mesh_device, pipe_single, 256, 4);
        EXPECT_EQ(
            slot_relay_word(program_single, receiver_core), static_cast<uint32_t>(std::numeric_limits<uint8_t>::max()));
    }

    {
        // Through a relay: the relay's num_producers is the receiver kernel's thread count. The
        // receiver slot carries the relay's device slot; the sender's does not.
        auto pipe = new_pipe(2);
        Program receiver_program(
            *mesh_device, receiver_program_spec(pipe, {.num_threads = 2, .with_relay = true, .num_consumers = 2}));
        receiver_program.set_program_run_args(pipe_run_args(pipe, {compute_result_args(receiver_cores, 0u)}));
        const uint32_t recv_word = slot_relay_word(receiver_program, receiver_core);
        EXPECT_EQ(prefetcher_pipe_slot_credit_lanes(recv_word), 2u);
        EXPECT_EQ(
            prefetcher_pipe_slot_relay_id(recv_word),
            receiver_program.impl().get_dataflow_buffer(receiver_program.impl().get_dfb_handle("relay"))->device_slot);
        Program sender_program = make_sender_program(*mesh_device, pipe, {.entry_size = 256});
        const uint32_t send_word = slot_relay_word(sender_program, sender_core);
        EXPECT_EQ(prefetcher_pipe_slot_credit_lanes(send_word), 2u);
        EXPECT_EQ(prefetcher_pipe_slot_relay_id(send_word), std::numeric_limits<uint8_t>::max());
    }

    {
        // Every receiver Program consumes with the pipe's lanes: one whose receiver runs a
        // different thread count is rejected at bind.
        auto pipe = new_pipe(2);
        EXPECT_NO_THROW(make_receiver_program(*mesh_device, pipe, 256, 4, /*num_threads=*/2));
        Program four(*mesh_device, receiver_program_spec(pipe, {.num_threads = 4}));
        EXPECT_THROW(four.set_program_run_args(pipe_run_args(pipe)), std::exception);
        Program one(*mesh_device, receiver_program_spec(pipe, {.num_threads = 1}));
        EXPECT_THROW(one.set_program_run_args(pipe_run_args(pipe)), std::exception);
    }

    {
        // More lanes than the page reserves is rejected at carve, and when the Program is built.
        EXPECT_THROW(new_pipe(PREFETCHER_PIPE_MAX_CREDIT_LANES + 1), std::exception);
        auto pipe = new_pipe();
        EXPECT_THROW(
            Program(*mesh_device, receiver_program_spec(pipe, {.num_threads = PREFETCHER_PIPE_MAX_CREDIT_LANES + 1})),
            std::exception);
    }

    {
        // Lane mode needs an exact entry ring with an entry count divisible by P.
        auto pipe = new_pipe(2);
        // 1024 % 384 != 0: trailing gap would never be credited with striped lanes.
        EXPECT_THROW(
            Program(*mesh_device, receiver_program_spec(pipe, {.entry_size = 384, .num_threads = 2})), std::exception);
        // 4 entries is not a multiple of 3 lanes.
        EXPECT_THROW(
            Program(*mesh_device, receiver_program_spec(pipe, {.entry_size = 256, .num_threads = 3})), std::exception);
        EXPECT_NO_THROW(make_receiver_program(*mesh_device, pipe, 256, 4, /*num_threads=*/2));
    }

    {
        // Multi-producer ALL relay: the DFB must be serialized lane-interleaved (stride P) so
        // producer h's TC walks the entries pipe lane h receives (h, h+P, ...), not a
        // contiguous per-producer block. A standalone ALL DFB keeps stride 1.
        auto pipe = new_pipe();
        m2::ProgramSpec spec = receiver_program_spec(
            pipe, {.num_threads = 2, .with_relay = true, .num_consumers = 2, .cap = m2::DFBAccessPattern::ALL});
        const m2::DFBSpecName plain_name{"plain"};
        spec.dataflow_buffers.push_back(m2::DataflowBufferSpec{
            .unique_id = plain_name,
            .entry_size = 256,
            .num_entries = 4,
            .data_format_metadata = tt::DataFormat::Float16_b,
        });
        spec.kernels[0].dfb_bindings.push_back(m2::ProducerOf(plain_name, "plain"));
        spec.kernels[1].dfb_bindings.push_back(m2::AllConsumerOf(plain_name, "plain"));
        Program program(*mesh_device, spec);
        const auto relay = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle("relay"));
        EXPECT_EQ(relay->stride_in_entries, 2u);
        EXPECT_EQ(relay->capacity, 2u);
        const auto plain = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle("plain"));
        EXPECT_EQ(plain->stride_in_entries, 1u);
    }
}

// ============================================================================
// Relay DFB: end to end (pipe -> receiver DM -> relay -> TRISC)
// ============================================================================

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_CrossProgram_DMToCompute) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    constexpr uint32_t total_entries = 4;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = total_entries,
                .batch_size = 1,
            }),
        1u);
}

// One Program: sender DM on (0,0), receiver DM + TRISC on (1,0) joined by a relay DFB, with
// more entries than the ring holds so the sender wraps under live backpressure.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_SenderRelayReceiver_SameProgram_1S1R) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    constexpr uint32_t total_entries = 8;
    const CoreCoord receiver_core(1, 0);
    auto pipe =
        make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange(receiver_core)), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = total_entries,
                .batch_size = 1,
                .same_program = true,
            }),
        1u);
    // After total_entries pushes the ring's slots hold the last ring_depth entries.
    EXPECT_TRUE(prefetcher_pipe_test::verify_receiver_ring(
        *mesh_device,
        pipe,
        receiver_core,
        cross_node_dfb_test::data_pattern_for_write_primitive(0),
        entry_size,
        ring_depth,
        0,
        1,
        total_entries - ring_depth));
}

// Quasar multi-TC relay matrix (PrefetcherPipe credits remain single-DM-owned).
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Parallel_STRIDED_1P2C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-consumer PrefetcherPipe relay uses Quasar DFB TC slots";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .batch_size = 1,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::STRIDED,
            }),
        1u);
}

// 1 sender Tensix × 1 receiver Tensix: 2 sender DMs (Flow A) + 2 TRISC relay consumers.
// Pipe receiver DM stays single-threaded (relay num_producers=1); tid0 owns wait/pop.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDMSender_2P_Relay_STRIDED_2C_1S1R) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-DM PrefetcherPipe sender + multi-TC relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .batch_size = 1,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::STRIDED,
                .num_sender_threads = 2,
            }),
        1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDMSender_2P_Relay_ALL_2C_1S1R) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-DM PrefetcherPipe sender + multi-TC relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .batch_size = 1,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::ALL,
                .num_sender_threads = 2,
            }),
        1u);
}

// Full stack on 1S×1R: 2 sender DMs + 2 pipe-consumer/relay-producer DMs + 2 TRISC
// relay consumers. Pipe consumers own STRIDED entries and publish into the relay.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_2P_RelayProducers2_Consumers2_1S1R) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-producer PrefetcherPipe relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(
        mesh_device.get(),
        CoreCoord(0, 0),
        CoreRangeSet(CoreRange({1, 0})),
        entry_size * ring_depth,
        /*num_credit_lanes=*/2);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .batch_size = 1,
                .num_producers = 2,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::STRIDED,
                .num_sender_threads = 2,
            }),
        1u);
}

// Lane credits: multi-producer pipe consumers batch owned strides (batch_size=2).
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_2P_RelayProducers2_Consumers2_Batch2) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-producer PrefetcherPipe relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 8;
    auto pipe = make_pipe(
        mesh_device.get(),
        CoreCoord(0, 0),
        CoreRangeSet(CoreRange({1, 0})),
        entry_size * ring_depth,
        /*num_credit_lanes=*/2);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 2,
                .num_producers = 2,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::STRIDED,
                .num_sender_threads = 2,
            }),
        1u);
}

// Multi-producer relay into ALL consumers (each TRISC sees every entry). The relay DFB is
// serialized lane-interleaved so producer h's TC follows pipe lane h (h, h+P, ...).
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_2P_RelayProducers2_Consumers2_ALL_1S1R) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-producer PrefetcherPipe relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(
        mesh_device.get(),
        CoreCoord(0, 0),
        CoreRangeSet(CoreRange({1, 0})),
        entry_size * ring_depth,
        /*num_credit_lanes=*/2);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .batch_size = 1,
                .num_producers = 2,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::ALL,
                .num_sender_threads = 2,
            }),
        1u);
}

// 2 sender DMs + 2 relay producers + 4 TRISC STRIDED consumers on 1S×1R.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_2P_RelayProducers2_Consumers4_1S1R) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-producer PrefetcherPipe relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 8;
    auto pipe = make_pipe(
        mesh_device.get(),
        CoreCoord(0, 0),
        CoreRangeSet(CoreRange({1, 0})),
        entry_size * ring_depth,
        /*num_credit_lanes=*/2);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 1,
                .num_producers = 2,
                .num_consumers = 4,
                .cap = m2::DFBAccessPattern::STRIDED,
                .num_sender_threads = 2,
            }),
        1u);
}

// Lane credits at capacity: 2 sender DMs + 4 pipe-consumer/relay-producer DMs + 4 TRISC.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_2P_RelayProducers4_Consumers4_ALL_1S1R) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-producer PrefetcherPipe relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 8;
    auto pipe = make_pipe(
        mesh_device.get(),
        CoreCoord(0, 0),
        CoreRangeSet(CoreRange({1, 0})),
        entry_size * ring_depth,
        /*num_credit_lanes=*/4);
    EXPECT_EQ(pipe.impl().credit_lane_capacity(), PREFETCHER_PIPE_MAX_CREDIT_LANES);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 1,
                .num_producers = 4,
                .num_consumers = 4,
                .cap = m2::DFBAccessPattern::ALL,
                .num_sender_threads = 2,
            }),
        1u);
}

// Lane credits: P=4 pipe consumers batch owned strides (batch_size=2).
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_2P_RelayProducers4_Consumers4_Batch2) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-producer PrefetcherPipe relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 8;
    auto pipe = make_pipe(
        mesh_device.get(),
        CoreCoord(0, 0),
        CoreRangeSet(CoreRange({1, 0})),
        entry_size * ring_depth,
        /*num_credit_lanes=*/4);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 2,
                .num_producers = 4,
                .num_consumers = 4,
                .cap = m2::DFBAccessPattern::STRIDED,
                .num_sender_threads = 2,
            }),
        1u);
}

// Same-program: 2 sender DMs + single pipe-consumer DM + 2 TRISC with delay (credit stall).
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDMSender_2P_Relay_STRIDED_2C_Backpressure) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-DM PrefetcherPipe sender + multi-TC relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 2;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 1,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::STRIDED,
                .trisc_delay_iterations = 50000,
                .same_program = true,
                .num_sender_threads = 2,
            }),
        1u);
}

// Same-program full stack under TRISC delay: 2 sender DMs + 2 relay producers + 2 TRISC.
// ring_depth must be > num_credit_lanes so each lane has >1 slot (depth=2 with P=2
// is a single-slot lane and same-program overwrite races TRISC reads).
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_RelayProducers2_Consumers2_Backpressure) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-producer PrefetcherPipe relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(
        mesh_device.get(),
        CoreCoord(0, 0),
        CoreRangeSet(CoreRange({1, 0})),
        entry_size * ring_depth,
        /*num_credit_lanes=*/2);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 1,
                .num_producers = 2,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::STRIDED,
                .trisc_delay_iterations = 50000,
                .same_program = true,
                .num_sender_threads = 2,
            }),
        1u);
}

// 2 sender DMs + batch_size=2 STRIDED TRISC consumers (num_producers=1).
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDMSender_2P_Relay_STRIDED_2C_Batch2) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-DM PrefetcherPipe sender + multi-TC relay requires Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .batch_size = 2,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::STRIDED,
                .num_sender_threads = 2,
            }),
        1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Parallel_STRIDED_1P4C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-consumer PrefetcherPipe relay uses Quasar DFB TC slots";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 8;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 1,
                .num_consumers = 4,
                .cap = m2::DFBAccessPattern::STRIDED,
            }),
        1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Parallel_ALL_1P2C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-consumer PrefetcherPipe relay uses Quasar DFB TC slots";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .batch_size = 1,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::ALL,
            }),
        1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Parallel_ALL_1P4C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-consumer PrefetcherPipe relay uses Quasar DFB TC slots";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 8;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 1,
                .num_consumers = 4,
                .cap = m2::DFBAccessPattern::ALL,
            }),
        1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Parallel_STRIDED_1P2C_Backpressure) {
    // Re-enabled after #55938 (wait_front blocks until WAIT_TILES resolves). Previously
    // Neo1's first owned entry often read as 0 under same-program STRIDED + TRISC delay.
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-consumer PrefetcherPipe relay uses Quasar DFB TC slots";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 2;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 1,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::STRIDED,
                .trisc_delay_iterations = 50000,
                .same_program = true,
            }),
        1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Parallel_ALL_1P2C_Backpressure) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-consumer PrefetcherPipe relay uses Quasar DFB TC slots";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 2;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 1,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::ALL,
                .trisc_delay_iterations = 1000,
                .same_program = true,
            }),
        1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Parallel_STRIDED_1P2C_Batch2) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-consumer PrefetcherPipe relay uses Quasar DFB TC slots";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .batch_size = 2,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::STRIDED,
            }),
        1u);
}

namespace {

// A relay paging each pipe entry as relay_pages relay entries, over a ring the pipe entry does not
// divide: the pipe runs on its two whole entries and skips the trailing half entry at every wrap,
// and the relay covers those whole entries. Sender and consumers share one program so the ring wraps.
constexpr uint32_t kGapRelayEntrySize = 256;
constexpr uint32_t kGapWholeEntries = 2;

uint32_t ring_with_half_entry_gap(uint32_t relay_pages) {
    const uint32_t entry_size = kGapRelayEntrySize * relay_pages;
    return (entry_size * kGapWholeEntries) + (entry_size / 2);
}

PrefetcherPipeRelayParams relay_over_ring_gap(uint32_t relay_pages, uint32_t num_consumers, m2::DFBAccessPattern cap) {
    return PrefetcherPipeRelayParams{
        .entry_size = kGapRelayEntrySize * relay_pages,
        .ring_depth = kGapWholeEntries,
        .total_entries = 3 * kGapWholeEntries,
        .batch_size = 1,
        .num_consumers = num_consumers,
        .cap = cap,
        .relay_pages_per_entry = relay_pages,
        .same_program = true,
    };
}

}  // namespace

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_TwoPagesPerEntry_RingGap) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe =
        make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), ring_with_half_entry_gap(2));
    EXPECT_EQ(
        run_prefetcher_pipe_relay(mesh_device, pipe, relay_over_ring_gap(2, 1, m2::DFBAccessPattern::STRIDED)), 1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Parallel_STRIDED_1P2C_EntryPerConsumer_RingGap) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-consumer PrefetcherPipe relay uses Quasar DFB TC slots";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe =
        make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), ring_with_half_entry_gap(2));
    EXPECT_EQ(
        run_prefetcher_pipe_relay(mesh_device, pipe, relay_over_ring_gap(2, 2, m2::DFBAccessPattern::STRIDED)), 1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Parallel_STRIDED_1P4C_EntryPerConsumer_RingGap) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-consumer PrefetcherPipe relay uses Quasar DFB TC slots";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe =
        make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), ring_with_half_entry_gap(4));
    EXPECT_EQ(
        run_prefetcher_pipe_relay(mesh_device, pipe, relay_over_ring_gap(4, 4, m2::DFBAccessPattern::STRIDED)), 1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Parallel_ALL_1P2C_TwoPagesPerEntry_RingGap) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "Multi-consumer PrefetcherPipe relay uses Quasar DFB TC slots";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    auto pipe =
        make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), ring_with_half_entry_gap(2));
    EXPECT_EQ(run_prefetcher_pipe_relay(mesh_device, pipe, relay_over_ring_gap(2, 2, m2::DFBAccessPattern::ALL)), 1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Backpressure_NoOverwrite) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 2;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .batch_size = 1,
                .trisc_delay_iterations = 1000,
                .same_program = true,
            }),
        1u);
}

// --- BLOCKED relays -------------------------------------------------------------------------
// A relay DFB is a normal local DFB, so either side may be BLOCKED. A producer-side block is one
// pipe entry (relay_pages_per_entry relay entries), which is what a credit lane already owns, so
// the pipe protocol does not change.

// STRIDED pipe lanes feeding a BLOCKED compute consumer: one consumer takes whole blocks of 4.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Blocked_SB_1P1C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "BLOCKED relay DFBs require Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 8;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 8,
                .cap = m2::DFBAccessPattern::BLOCKED,
                .block_size = 4,
            }),
        1u);
}

// Two BLOCKED consumers alternate blocks of 2 while the pipe keeps filling (same program, slow TRISC).
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Blocked_SB_1P2C_Backpressure) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "BLOCKED relay DFBs require Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 8;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 16,
                .num_consumers = 2,
                .cap = m2::DFBAccessPattern::BLOCKED,
                .block_size = 2,
                .trisc_delay_iterations = 1000,
                .same_program = true,
            }),
        1u);
}

// A second program resumes the relay at the saved checkpoint, which is on block 2, so each BLOCKED
// consumer must jump to its own next block (consumer 0 to block 2, consumer 1 to block 3). The second
// run stages different bytes and each consumer's sum is checked, so a consumer that did not jump
// cannot pass on the first run's stale bytes.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Blocked_SB_1P2C_CrossProgram_Resume) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "BLOCKED relay DFBs require Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 8;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    PrefetcherPipeRelayParams params{
        .entry_size = entry_size,
        .ring_depth = ring_depth,
        .total_entries = 4,
        .num_consumers = 2,
        .cap = m2::DFBAccessPattern::BLOCKED,
        .block_size = 2,
    };
    EXPECT_EQ(run_prefetcher_pipe_relay(mesh_device, pipe, params), 1u);
    params.first_block = 2;
    params.counter_base = 4;
    EXPECT_EQ(run_prefetcher_pipe_relay(mesh_device, pipe, params), 1u);
}

// A resumed program that does not start on a whole round, the first run gives block 0 to consumer 0
// only, so the second run must put consumer 1 on block 1 (two entries into the ring) and consumer 0
// on block 2. Different bytes per run and per-consumer sums catch a consumer that resumes too far.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Blocked_SB_1P2C_CrossProgram_Resume_PartialRound) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "BLOCKED relay DFBs require Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 8;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    PrefetcherPipeRelayParams params{
        .entry_size = entry_size,
        .ring_depth = ring_depth,
        .total_entries = 2,  // block 0 only
        .num_consumers = 2,
        .cap = m2::DFBAccessPattern::BLOCKED,
        .block_size = 2,
    };
    EXPECT_EQ(run_prefetcher_pipe_relay(mesh_device, pipe, params), 1u);
    params.total_entries = 6;  // blocks 1, 2 and 3: two for consumer 1, one for consumer 0
    params.first_block = 1;
    params.counter_base = 2;
    EXPECT_EQ(run_prefetcher_pipe_relay(mesh_device, pipe, params), 1u);
}

// A bound BLOCKED relay re-paged in place, once its blocks are consumed, the receiver switches the
// pipe entry from 512 to 1024 bytes with set_receiver_entry_size. The relay keeps two pages per pipe
// entry, so its entry and stride double, its counter window stays one ring, and its cursor lands on
// the next block of the new grid (the pipe's rd pointer, already on a 1024-byte boundary).
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_Blocked_Repage_KeepsBlockLayout) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "BLOCKED relay DFBs require Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 512;  // two relay entries of 256
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), entry_size * ring_depth);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 2,
                .pap = m2::DFBAccessPattern::BLOCKED,
                .cap = m2::DFBAccessPattern::ALL,
                .block_size = 2,
                .repage_entry_size = 1024,
                .relay_pages_per_entry = 2,
                .same_program = true,
            }),
        1u);
}

// BLOCKED producer lanes (one pipe entry = one block of 2 relay entries) feeding BLOCKED consumers.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_RelayProducers2_Blocked_BB_2P2C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "BLOCKED relay DFBs require Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 512;  // two relay entries of 256
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(
        mesh_device.get(),
        CoreCoord(0, 0),
        CoreRangeSet(CoreRange({1, 0})),
        entry_size * ring_depth,
        /*num_credit_lanes=*/2);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .num_producers = 2,
                .num_consumers = 2,
                .pap = m2::DFBAccessPattern::BLOCKED,
                .cap = m2::DFBAccessPattern::BLOCKED,
                .block_size = 2,
                .relay_pages_per_entry = 2,
                .num_sender_threads = 2,
            }),
        1u);
}

// BLOCKED producer lanes feeding STRIDED consumers, each consumer takes one entry of every block.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_RelayProducers2_Blocked_BS_2P2C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "BLOCKED relay DFBs require Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 512;  // two relay entries of 256
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(
        mesh_device.get(),
        CoreCoord(0, 0),
        CoreRangeSet(CoreRange({1, 0})),
        entry_size * ring_depth,
        /*num_credit_lanes=*/2);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .num_producers = 2,
                .num_consumers = 2,
                .pap = m2::DFBAccessPattern::BLOCKED,
                .cap = m2::DFBAccessPattern::STRIDED,
                .block_size = 2,
                .relay_pages_per_entry = 2,
                .num_sender_threads = 2,
            }),
        1u);
}

// BLOCKED producer lanes feeding one ALL consumer, which sees every block whole.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiDM_RelayProducers2_Blocked_BALL_2P1C) {
    if (!is_quasar_arch()) {
        GTEST_SKIP() << "BLOCKED relay DFBs require Quasar";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    constexpr uint32_t entry_size = 512;  // two relay entries of 256
    constexpr uint32_t ring_depth = 4;
    auto pipe = make_pipe(
        mesh_device.get(),
        CoreCoord(0, 0),
        CoreRangeSet(CoreRange({1, 0})),
        entry_size * ring_depth,
        /*num_credit_lanes=*/2);
    EXPECT_EQ(
        run_prefetcher_pipe_relay(
            mesh_device,
            pipe,
            PrefetcherPipeRelayParams{
                .entry_size = entry_size,
                .ring_depth = ring_depth,
                .total_entries = 4,
                .num_producers = 2,
                .num_consumers = 1,
                .pap = m2::DFBAccessPattern::BLOCKED,
                .cap = m2::DFBAccessPattern::ALL,
                .block_size = 2,
                .relay_pages_per_entry = 2,
                .num_sender_threads = 2,
            }),
        1u);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_RelayDFB_CrossProgram_DifferentEntrySize) {
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    // Full drain: A finishes on E1, then B binds the pipe at E2 with a matching relay.
    auto mesh_device = devices_[0];
    constexpr uint32_t e1 = 256;
    constexpr uint32_t e2 = 512;
    constexpr uint32_t ring_depth_e1 = 4;  // ring bytes = 1024 → 2 entries at E2
    constexpr uint32_t total_entries_e1 = 2;
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})), e1 * ring_depth_e1);
    EXPECT_EQ(
        run_prefetcher_pipe_relay_cross_program(
            mesh_device, pipe, e1, ring_depth_e1, total_entries_e1, /*batch_size=*/1, e2),
        1u);
}

// ============================================================================
// Extra nodes: a pipe kernel that also runs where the pipe has no endpoint
// ============================================================================

namespace {

constexpr const char* receiver_or_idle_kernel_path =
    "tests/tt_metal/tt_metal/test_kernels/dataflow/prefetcher_pipe_receiver_or_idle.cpp";
constexpr const char* sender_or_idle_kernel_path =
    "tests/tt_metal/tt_metal/test_kernels/dataflow/prefetcher_pipe_sender_or_idle.cpp";

void expect_receivers_got_every_entry(
    distributed::MeshDevice& device, experimental::PrefetcherPipe& pipe, uint32_t entry_size, uint32_t num_entries) {
    const auto receivers = corerange_to_cores(pipe.receiver_cores());
    const auto num_receivers = static_cast<uint32_t>(receivers.size());
    for (uint32_t ri = 0; ri < num_receivers; ++ri) {
        EXPECT_TRUE(prefetcher_pipe_test::verify_receiver_ring(
            device, pipe, receivers[ri], /*data_pattern=*/0, entry_size, num_entries, ri, num_receivers))
            << "receiver " << receivers[ri].str();
        const auto [sent, acked] = prefetcher_pipe_test::read_pipe_credits(device, pipe, receivers[ri]);
        EXPECT_EQ(sent, acked) << "receiver " << receivers[ri].str();
    }
}

}  // namespace

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_ReceiverKernelOnExtraNodes) {
    if (const auto reason = insufficient_worker_grid_reason(3, 2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    // Receivers (1,0) and (1,1). The receiver kernel covers (1,0)..(2,1) with (2,0) and (2,1) as extra nodes: they get
    // the receivers' slot entry and return without constructing the pipe.
    auto mesh_device = devices_[0];
    distributed::MeshDevice& device = *mesh_device;
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t num_entries = 4;
    const CoreRangeSet receiver_cores(CoreRange({1, 0}, {1, 1}));
    const CoreRange kernel_cores({1, 0}, {2, 1});
    const CoreRangeSet extra_nodes(CoreRange({2, 0}, {2, 1}));
    auto pipe = make_pipe(mesh_device.get(), CoreCoord(0, 0), receiver_cores, entry_size * num_entries);
    prefetcher_pipe_test::zero_receiver_rings(device, pipe);

    Program sender_program =
        make_sender_program(device, pipe, {.entry_size = entry_size, .num_entries = num_entries, .write_primitive = 0});

    m2::KernelSpec receiver = make_dm_kernel("receiver", receiver_or_idle_kernel_path);
    bind_pipe(receiver, {pipe_param}, "in", extra_nodes);
    receiver.compile_time_args = {{"num_entries", num_entries}};
    receiver.runtime_arg_schema.runtime_arg_names = {"is_receiver"};
    m2::ProgramSpec spec{
        .name = "pipe_receiver_on_extra_nodes",
        .kernels = {receiver},
        .work_units = {work_unit("receiver_wu", {"receiver"}, CoreRangeSet(kernel_cores))},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, entry_size)}},
    };
    Program receiver_program(device, spec);
    m2::ProgramRunArgs::KernelRunArgs receiver_args{.kernel = m2::KernelSpecName{"receiver"}};
    for (const CoreCoord& core : corerange_to_cores(CoreRangeSet(kernel_cores))) {
        m2::AddRuntimeArgsForNode(
            receiver_args.runtime_arg_values, core, {{"is_receiver", receiver_cores.contains(core) ? 1u : 0u}});
    }
    receiver_program.set_program_run_args(pipe_run_args(pipe, {receiver_args}));
    prefetcher_pipe_test::expect_one_multicast_rectangle(receiver_program, kernel_cores);

    persistent_run_overlapping_programs(mesh_device, std::move(sender_program), std::move(receiver_program));
    expect_receivers_got_every_entry(device, pipe, entry_size, num_entries);
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_SenderKernelOnExtraNode) {
    if (const auto reason = insufficient_worker_grid_reason(2, 2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    // The pipe's sender is (0,0). The sender kernel covers (0,0)..(0,1) with (0,1) as an extra node: it gets the
    // sender's slot entry and returns without constructing the pipe.
    auto mesh_device = devices_[0];
    distributed::MeshDevice& device = *mesh_device;
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t num_entries = 4;
    const CoreCoord sender_core(0, 0);
    const CoreRange kernel_cores({0, 0}, {0, 1});
    const CoreRangeSet receiver_cores(CoreRange({1, 0}, {1, 1}));
    auto pipe = make_pipe(mesh_device.get(), sender_core, receiver_cores, entry_size * num_entries);
    prefetcher_pipe_test::zero_receiver_rings(device, pipe);

    m2::KernelSpec sender = make_dm_kernel("sender", sender_or_idle_kernel_path);
    bind_pipe(sender, {pipe_param}, "out", CoreRangeSet(CoreRange({0, 1})));
    sender.compile_time_args = {{"entry_size", entry_size}, {"num_entries", num_entries}};
    sender.runtime_arg_schema.runtime_arg_names = {"is_sender", "staging_addr"};
    m2::ProgramSpec spec{
        .name = "pipe_sender_on_extra_node",
        .kernels = {sender},
        .work_units = {work_unit("sender_wu", {"sender"}, CoreRangeSet(kernel_cores))},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, entry_size)}},
    };
    Program sender_program(device, spec);
    prefetcher_pipe_test::write_sender_l1_staging(
        device, pipe.sender_cores(), pipe, /*data_pattern=*/0, entry_size, num_entries, receiver_cores.num_cores());
    m2::ProgramRunArgs::KernelRunArgs sender_args{.kernel = m2::KernelSpecName{"sender"}};
    for (const CoreCoord& core : corerange_to_cores(CoreRangeSet(kernel_cores))) {
        m2::AddRuntimeArgsForNode(
            sender_args.runtime_arg_values,
            core,
            {{"is_sender", core == sender_core ? 1u : 0u},
             {"staging_addr", prefetcher_pipe_test::sender_l1_staging_address(pipe)}});
    }
    sender_program.set_program_run_args(pipe_run_args(pipe, {sender_args}));
    prefetcher_pipe_test::expect_one_multicast_rectangle(sender_program, kernel_cores);

    Program receiver_program = make_receiver_program(device, pipe, entry_size, num_entries);
    persistent_run_overlapping_programs(mesh_device, std::move(sender_program), std::move(receiver_program));
    expect_receivers_got_every_entry(device, pipe, entry_size, num_entries);
}

// ============================================================================
// Coordinated live-peer resize
// ============================================================================

namespace {

// Where set_entry_size(E2) finds the ring in a coordinated resize.
enum class ResizePadRoom {
    FITS,     // the pad fits, so the sender resizes before any receiver Program is enqueued
    PENDING,  // the ring is full, so the sender resizes only once the E1 receiver frees room for the pad
};

// A 10,000-poll wait gets about 1M device clocks; on Quasar ttsim a poll takes about as long as the 1 ms sleep.
constexpr uint32_t ttsim_clocks_per_poll = 100;

// Waits one poll interval. ttsim only runs while the host clocks it, so a sleep gives it nothing; clock it instead.
void wait_one_poll(ChipId device_id) {
    if (MetalContext::instance().rtoptions().is_ttsim_simulator()) {
        for (uint32_t i = 0; i < ttsim_clocks_per_poll; ++i) {
            MetalContext::instance().get_cluster().advance_device_execution(device_id);
        }
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// Polls sem_addr on core until it reads 1 or `polls` polls pass.
bool poll_sem_set(distributed::MeshDevice& mesh_device, const CoreCoord& core, uint32_t sem_addr, uint32_t polls) {
    const auto device_id = mesh_device.get_device_ids()[0];
    const auto physical_core = mesh_device.worker_core_from_logical_core(core);
    for (uint32_t i = 0; i < polls; ++i) {
        const auto sem_vals =
            MetalContext::instance().get_cluster().read_core(device_id, physical_core, sem_addr, sizeof(uint32_t));
        if (!sem_vals.empty() && sem_vals[0] == 1u) {
            return true;
        }
        wait_one_poll(device_id);
    }
    return false;
}

// Live-peer E1 -> E2 resize across two sub-devices, the sender on SD0 and the receiver on SD1:
//   A (SD0): push E1 -> set_entry_size(E2) without draining -> signal -> wait go -> push E2
//   B (SD1): bound at E1, pop E1 -> set_receiver_entry_size(E2), finish
//   C (SD1): bound at E2 while A is still alive; consume E2
// The sub-device manager must be loaded, and resized_sem / go_sem allocated before the pipe. Both cursors
// start at sender_offset_e1. Returns whether C's E2 entries hold the expected bytes, starting from the E2
// grid point at or after that offset.
bool run_coordinated_resize(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    experimental::PrefetcherPipe& pipe,
    const GlobalSemaphore& resized_sem,
    const GlobalSemaphore& go_sem,
    uint32_t e1,
    uint32_t total_entries_e1,
    uint32_t e2,
    uint32_t total_entries_e2,
    uint32_t sender_offset_e1,
    ResizePadRoom pad_room) {
    distributed::MeshDevice& device = *mesh_device;
    constexpr uint32_t data_pattern = 0;  // multicast counter
    const CoreRangeSet sender_cores = pipe.sender_cores();
    const CoreRangeSet receiver_cores = pipe.receiver_cores();
    const CoreCoord sender_core = corerange_to_cores(sender_cores).front();
    const CoreCoord receiver_core = corerange_to_cores(receiver_cores).front();
    prefetcher_pipe_test::zero_receiver_rings(device, pipe);

    // --- Program A (SD0): push E1 -> resize without drain -> signal -> wait go -> push E2 ---
    m2::KernelSpec sender_kernel = make_dm_kernel(
        "sender", "tests/tt_metal/tt_metal/test_kernels/dataflow/prefetcher_pipe_coordinated_resize_sender.cpp");
    bind_pipe(sender_kernel, {pipe_param}, "out");
    sender_kernel.compile_time_args = {
        {"entry_size_e1", e1},
        {"num_entries_e1", total_entries_e1},
        {"entry_size_e2", e2},
        {"num_entries_e2", total_entries_e2}};
    sender_kernel.runtime_arg_schema.runtime_arg_names = {
        "staging_addr", "resized_sem_addr", "go_sem_addr", "credit_base_addr"};
    m2::ProgramSpec spec_a{
        .name = "resize_sender",
        .kernels = {sender_kernel},
        .work_units = {work_unit("sender_wu", {"sender"}, sender_cores)},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, e1)}},
    };
    Program program_a(device, spec_a);
    prefetcher_pipe_test::write_sender_l1_staging(
        device,
        sender_cores,
        pipe,
        data_pattern,
        e1,
        total_entries_e1,
        1,
        /*counter_base=*/0,
        e2,
        total_entries_e2);
    const uint32_t credit_base = pipe.config_address() + pipe.credit_reset_offset();
    program_a.set_program_run_args(pipe_run_args(
        pipe,
        {m2::ProgramRunArgs::KernelRunArgs{
            .kernel = m2::KernelSpecName{"sender"},
            .runtime_arg_values = m2::MakeRuntimeArgsForSingleNode(
                sender_core,
                {{"staging_addr", prefetcher_pipe_test::sender_l1_staging_address(pipe)},
                 {"resized_sem_addr", static_cast<uint32_t>(resized_sem.address())},
                 {"go_sem_addr", static_cast<uint32_t>(go_sem.address())},
                 {"credit_base_addr", credit_base}})}}));

    distributed::MeshWorkload workload_a;
    workload_a.add_program(persistent_unit_mesh_device_range(), std::move(program_a));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload_a, false);

    // Subsequent FD work waits for SD1 idle (not long-running A on SD0).
    mesh_device->set_sub_device_stall_group({{SubDeviceId{1}}});

    // On Quasar the sender's credit count is cached on the core so the host may read a stale value, so
    // probe the receiver's count instead; it is updated with NoC atomics and always reads correctly.
    const CoreCoord probe_core = is_quasar_arch() ? receiver_core : sender_core;
    if (pad_room == ResizePadRoom::PENDING) {
        // Wait until all E1 entries have arrived before checking that the resize is still blocked. A timeout
        // fails the test but lets the rest of it run, so B still releases A.
        const uint32_t l1_alignment = MetalContext::instance().hal().get_alignment(HalMemType::L1);
        const uint32_t e1_units = total_entries_e1 * (e1 / l1_alignment);
        const auto device_id = device.get_device_ids()[0];
        uint32_t sent = 0;
        uint32_t acked = 0;
        bool e1_arrived = false;
        for (uint32_t i = 0; i < 10000; ++i) {
            const auto credits = prefetcher_pipe_test::read_pipe_credits(device, pipe, probe_core);
            sent = credits.first;
            acked = credits.second;
            if (sent - acked >= e1_units) {
                e1_arrived = true;
                break;
            }
            wait_one_poll(device_id);
        }
        EXPECT_TRUE(e1_arrived)
            << "Timed out waiting for the E1 entries before checking resize backpressure; probe credits=" << sent << "/"
            << acked << " expected outstanding=" << e1_units;
    }

    // A resizes before any receiver is enqueued exactly when the pad fits.
    const bool resized_early =
        poll_sem_set(device, sender_core, resized_sem.address(), pad_room == ResizePadRoom::FITS ? 10000 : 100);
    const auto [sender_sent, sender_acked] = prefetcher_pipe_test::read_pipe_credits(device, pipe, sender_core);
    if (pad_room == ResizePadRoom::FITS) {
        EXPECT_TRUE(resized_early) << "Timed out waiting for barrier-free set_entry_size(E2); sender credits="
                                   << sender_sent << "/" << sender_acked;
    } else {
        EXPECT_FALSE(resized_early) << "set_entry_size(E2) published its pad into a full ring; sender credits="
                                    << sender_sent << "/" << sender_acked;
    }
    if (is_quasar_arch()) {
        const auto [recv_sent, recv_acked] = prefetcher_pipe_test::read_pipe_credits(device, pipe, probe_core);
        EXPECT_LT(recv_acked, recv_sent)
            << "E1 unexpectedly drained before its receiver program was enqueued; receiver credits=" << recv_sent << "/"
            << recv_acked << " sender credits=" << sender_sent << "/" << sender_acked;
    } else {
        EXPECT_LT(sender_acked, sender_sent) << "E1 unexpectedly drained before its receiver program was enqueued";
    }

    // --- Program B (SD1): consume E1, then consume resize pad credits at E2 ---
    m2::KernelSpec receiver_b = make_dm_kernel(
        "receiver", "tests/tt_metal/tt_metal/test_kernels/dataflow/prefetcher_pipe_coordinated_resize_receiver.cpp");
    bind_pipe(receiver_b, {pipe_param}, "in");
    receiver_b.compile_time_args = {{"num_entries_e1", total_entries_e1}, {"entry_size_e2", e2}};
    m2::ProgramSpec spec_b{
        .name = "resize_receiver",
        .kernels = {receiver_b},
        .work_units = {work_unit("receiver_wu", {"receiver"}, receiver_cores)},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, e1)}},
    };
    Program program_b(device, spec_b);
    program_b.set_program_run_args(pipe_run_args(pipe));
    distributed::MeshWorkload workload_b;
    workload_b.add_program(persistent_unit_mesh_device_range(), std::move(program_b));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload_b, false);

    if (pad_room == ResizePadRoom::PENDING) {
        EXPECT_TRUE(poll_sem_set(device, sender_core, resized_sem.address(), 10000))
            << "set_entry_size(E2) still waiting after the E1 receiver freed room for its pad";
    }

    // --- Program C (SD1): same-epoch bind at E2 while A is still alive ---
    Program program_c = make_receiver_program(device, pipe, e2, total_entries_e2);
    distributed::MeshWorkload workload_c;
    workload_c.add_program(persistent_unit_mesh_device_range(), std::move(program_c));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload_c, false);

    // Release A to push at E2; C is already bound/running on the peer sub-device.
    MetalContext::instance().get_cluster().write_core(
        device.get_device_ids()[0],
        device.worker_core_from_logical_core(sender_core),
        std::vector<uint32_t>{1},
        go_sem.address());

    mesh_device->reset_sub_device_stall_group();
    distributed::Finish(mesh_device->mesh_command_queue(0));

    // E2 entries start at the first E2 grid point at or after the E1 cursor and wrap at the usable limit.
    // Their expected counter values continue after the E1 entries.
    const uint32_t usable_e2 = pipe.ring_size() - pipe.ring_size() % e2;
    uint32_t first_offset_e2 = (sender_offset_e1 + e2 - 1) / e2 * e2;
    if (first_offset_e2 >= usable_e2) {
        first_offset_e2 = 0;
    }
    const auto expected = cross_node_dfb_test::expected_receiver_ring_bytes(
        data_pattern, e2, total_entries_e2, /*receiver_idx=*/0, /*num_receivers=*/1, total_entries_e1);
    const auto ring = prefetcher_pipe_test::read_receiver_ring_bytes(device, pipe, receiver_core, usable_e2);
    for (uint32_t k = 0; k < total_entries_e2; ++k) {
        const uint32_t offset = (first_offset_e2 + k * e2) % usable_e2;
        if (!std::equal(expected.begin() + k * e2, expected.begin() + (k + 1) * e2, ring.begin() + offset)) {
            return false;
        }
    }
    return true;
}

}  // namespace

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_CrossSubDevice_CoordinatedLivePeerNonDividingE2) {
    if (!is_fast_dispatch()) {
        GTEST_SKIP() << "Sub device managers are unsupported with slow dispatch";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    // A reaches set_entry_size before B is even enqueued, proving resize itself does
    // not wait for E1 acknowledgements. E2=384 has a 768-byte usable limit in the
    // 1024-byte allocation; the second E2 push credits the 256-byte trailing gap.
    auto mesh_device = devices_[0];
    constexpr uint32_t e1 = 256;
    constexpr uint32_t e2 = 384;
    constexpr uint32_t ring_depth_e1 = 4;  // 1024 bytes → 768 usable bytes / 2 entries at E2

    const CoreCoord sender_core(0, 0);
    const CoreRangeSet sender_cores = CoreRangeSet(CoreRange(sender_core));
    const CoreRangeSet receiver_cores = CoreRangeSet(CoreRange({1, 0}));

    SubDevice sender_sub_device(std::array{sender_cores});
    SubDevice receiver_sub_device(std::array{receiver_cores});
    auto sub_device_manager =
        mesh_device->create_sub_device_manager({sender_sub_device, receiver_sub_device}, /*local_l1_size=*/0);
    mesh_device->load_sub_device_manager(sub_device_manager);

    // Semaphores are allocated top-down before the PrefetcherPipe. The test-only
    // sender staging scratch is placed immediately above the persistent arena.
    auto resized_sem = CreateGlobalSemaphore(*mesh_device, sender_cores, /*initial_value=*/0);
    auto go_sem = CreateGlobalSemaphore(*mesh_device, sender_cores, /*initial_value=*/0);

    auto pipe = make_pipe(mesh_device.get(), sender_core, receiver_cores, e1 * ring_depth_e1);
    distributed::Synchronize(*mesh_device, std::nullopt);

    // Four E1 entries from cursor 0 bring the cursor back to 0, on the E2 grid: there is no pad.
    EXPECT_TRUE(run_coordinated_resize(
        mesh_device,
        pipe,
        resized_sem,
        go_sem,
        e1,
        /*total_entries_e1=*/ring_depth_e1,
        e2,
        /*total_entries_e2=*/2,
        /*sender_offset_e1=*/0,
        ResizePadRoom::FITS));

    mesh_device->clear_loaded_sub_device_manager();
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_CrossSubDevice_ResizePadWaitsForRoom) {
    if (!is_fast_dispatch()) {
        GTEST_SKIP() << "Sub device managers are unsupported with slow dispatch";
    }
    if (const auto reason = insufficient_worker_grid_reason(2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    // set_entry_size(E2) into a full ring whose cursor is off the E2 grid. One E1 entry through the pipe
    // first leaves both cursors at 256; four more fill the 1024-byte ring and bring the sender back to 256.
    // E2=384 then snaps it to 384, a 128-byte pad the full ring has no room for. Published at once, the
    // pad would push the outstanding credits past the ring, and the E2 pushes could then overwrite E1
    // entries the receiver has not read. The pad waits until B frees room for it.
    auto mesh_device = devices_[0];
    constexpr uint32_t e1 = 256;
    constexpr uint32_t e2 = 384;
    constexpr uint32_t ring_depth_e1 = 4;

    const CoreCoord sender_core(0, 0);
    const CoreRangeSet sender_cores = CoreRangeSet(CoreRange(sender_core));
    const CoreRangeSet receiver_cores = CoreRangeSet(CoreRange({1, 0}));

    SubDevice sender_sub_device(std::array{sender_cores});
    SubDevice receiver_sub_device(std::array{receiver_cores});
    auto sub_device_manager =
        mesh_device->create_sub_device_manager({sender_sub_device, receiver_sub_device}, /*local_l1_size=*/0);
    mesh_device->load_sub_device_manager(sub_device_manager);

    auto resized_sem = CreateGlobalSemaphore(*mesh_device, sender_cores, /*initial_value=*/0);
    auto go_sem = CreateGlobalSemaphore(*mesh_device, sender_cores, /*initial_value=*/0);

    auto pipe = make_pipe(mesh_device.get(), sender_core, receiver_cores, e1 * ring_depth_e1);
    distributed::Synchronize(*mesh_device, std::nullopt);

    run_persistent_sender_push(mesh_device, pipe, e1, 1);
    ASSERT_EQ(run_persistent_receiver_pop(mesh_device, pipe, e1, 1), 1u);

    EXPECT_TRUE(run_coordinated_resize(
        mesh_device,
        pipe,
        resized_sem,
        go_sem,
        e1,
        /*total_entries_e1=*/ring_depth_e1,
        e2,
        /*total_entries_e2=*/2,
        /*sender_offset_e1=*/e1,
        ResizePadRoom::PENDING));

    mesh_device->clear_loaded_sub_device_manager();
}

// ============================================================================
// Multi-pipe accessor: one kernel binary, several pipes resolved per node
// ============================================================================

// Two pipes from one space, one accessor per side, two Programs. Sender Program: one DM kernel on
// both sender nodes whose accessor "out" names {a, b}; each node pushes into its own pipe.
// Receiver Program: one DM kernel on both receiver nodes whose accessor "in" names {a, b},
// relaying to TRISC through one DFB that names both pipes. The space guarantees the two pipes
// share a ring address, which is what lets one relay DFB alias both.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_MultiPipeAccessor_CrossProgram_2S2R) {
    if (const auto reason = insufficient_worker_grid_reason(2, 2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    if (is_fast_dispatch()) {
        GTEST_SKIP() << "Two-program overlap uses asynchronous slow dispatch";
    }
    auto mesh_device = devices_[0];
    distributed::MeshDevice& device = *mesh_device;

    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    constexpr uint32_t ring_size = entry_size * ring_depth;
    constexpr uint32_t total_entries = 8;
    const CoreCoord sender_a(0, 0);
    const CoreCoord sender_b(1, 0);
    const CoreCoord receiver_a(0, 1);
    const CoreCoord receiver_b(1, 1);
    const CoreRangeSet receivers_a = CoreRangeSet(CoreRange(receiver_a));
    const CoreRangeSet receivers_b = CoreRangeSet(CoreRange(receiver_b));
    const CoreRangeSet sender_cores(CoreRange(sender_a, sender_b));
    const CoreRangeSet receiver_cores(CoreRange(receiver_a, receiver_b));

    auto space = experimental::CreatePrefetcherPipeSpace(
        mesh_device->mesh_command_queue(0),
        experimental::PrefetcherPipeSpaceConfig{
            .sender_cores = sender_cores,
            .receiver_domain = receiver_cores,
            .ring_size = ring_size,
            .max_receivers_per_pipe = 1,
        });
    const std::vector<std::pair<CoreCoord, CoreRangeSet>> mappings = {{sender_a, receivers_a}, {sender_b, receivers_b}};
    std::vector<experimental::PrefetcherPipe> pipes = space.create_pipes(mappings);
    ASSERT_EQ(pipes.size(), 2u);
    experimental::PrefetcherPipe& pipe_a = pipes[0];
    experimental::PrefetcherPipe& pipe_b = pipes[1];
    ASSERT_EQ(pipe_a.buffer_address(), pipe_b.buffer_address());
    auto result_buffer = cross_node_dfb_test::make_cross_node_data_buffer(device, receiver_cores, 32, 1);
    const uint32_t result_addr = static_cast<uint32_t>(result_buffer->address());

    const experimental::PrefetcherPipeParamName name_a{"a"};
    const experimental::PrefetcherPipeParamName name_b{"b"};
    const std::vector<experimental::PrefetcherPipeParameter> pipe_params = {
        pipe_parameter(name_a, pipe_a, entry_size),
        pipe_parameter(name_b, pipe_b, entry_size),
    };
    const auto two_pipe_args = [&](std::vector<m2::ProgramRunArgs::KernelRunArgs> kernels) {
        m2::ProgramRunArgs args;
        args.kernel_run_args = std::move(kernels);
        args.advanced_options.prefetcher_pipe_args = {
            {name_a, experimental::PrefetcherPipeArgument{pipe_a}},
            {name_b, experimental::PrefetcherPipeArgument{pipe_b}}};
        return args;
    };

    RelayConsumerSpecs consumer = make_relay_consumer(
        {name_a, name_b},
        RelayConsumerParams{
            .entry_size = entry_size,
            .ring_depth = ring_depth,
            .pipe_total_entries = total_entries,
            .entries_per_consumer = total_entries,
        });
    m2::ProgramSpec receiver_spec{
        .name = "pipe_2s2r_receivers",
        .kernels = {consumer.receiver, consumer.compute},
        .dataflow_buffers = {consumer.relay},
        .work_units = {work_unit("receiver_wu", {"receiver", "compute"}, receiver_cores)},
        .advanced_options = {.prefetcher_pipe_parameters = pipe_params},
    };
    Program receiver_program(device, receiver_spec);
    EXPECT_EQ(receiver_program.impl().num_prefetcher_pipe_slots(), 1u);
    receiver_program.set_program_run_args(two_pipe_args({compute_result_args(receiver_cores, result_addr)}));
    // Each receiver node's slot record resolved to the pipe present there.
    {
        const auto& per_core = receiver_program.impl().get_per_core_prefetcher_pipes();
        ASSERT_EQ(per_core.at(receiver_a).size(), 1u);
        ASSERT_EQ(per_core.at(receiver_b).size(), 1u);
        EXPECT_EQ(per_core.at(receiver_a)[0].pipe_identity, pipe_a.identity());
        EXPECT_EQ(per_core.at(receiver_b)[0].pipe_identity, pipe_b.identity());
    }

    const SenderKernelParams sender_params{
        .entry_size = entry_size, .num_entries = total_entries, .write_primitive = 0};
    m2::ProgramSpec sender_spec{
        .name = "pipe_2s2r_senders",
        .kernels = {sender_kernel_spec("sender", {name_a, name_b}, sender_params)},
        .work_units = {work_unit("sender_wu", {"sender"}, sender_cores)},
        .advanced_options = {.prefetcher_pipe_parameters = pipe_params},
    };
    Program sender_program(device, sender_spec);
    EXPECT_EQ(sender_program.impl().num_prefetcher_pipe_slots(), 1u);

    const uint32_t data_pattern = sender_params.data_pattern();
    prefetcher_pipe_test::write_sender_l1_staging(
        device, pipe_a.sender_cores(), pipe_a, data_pattern, entry_size, total_entries, 1);
    prefetcher_pipe_test::write_sender_l1_staging(
        device, pipe_b.sender_cores(), pipe_b, data_pattern, entry_size, total_entries, 1);
    {
        m2::ProgramRunArgs::KernelRunArgs sender_args{.kernel = m2::KernelSpecName{"sender"}};
        m2::AddRuntimeArgsForNode(
            sender_args.runtime_arg_values,
            sender_a,
            {{"staging_addr", prefetcher_pipe_test::sender_l1_staging_address(pipe_a)}});
        m2::AddRuntimeArgsForNode(
            sender_args.runtime_arg_values,
            sender_b,
            {{"staging_addr", prefetcher_pipe_test::sender_l1_staging_address(pipe_b)}});
        sender_program.set_program_run_args(two_pipe_args({std::move(sender_args)}));
    }

    persistent_run_overlapping_programs(mesh_device, std::move(sender_program), std::move(receiver_program));

    EXPECT_TRUE(prefetcher_pipe_test::verify_receiver_ring(
        device, pipe_a, receiver_a, data_pattern, entry_size, ring_depth, 0, 1, total_entries - ring_depth));
    EXPECT_TRUE(prefetcher_pipe_test::verify_receiver_ring(
        device, pipe_b, receiver_b, data_pattern, entry_size, ring_depth, 0, 1, total_entries - ring_depth));
    EXPECT_EQ(
        verify_relay_results(
            device, receiver_cores, result_addr, 1, m2::DFBAccessPattern::STRIDED, total_entries, total_entries),
        2u);
}

// ============================================================================
// Command lists: PrefetcherPipe parameters
// ============================================================================

// One Program relays pipes "a" and "b". They are carved from one space, so they share their addresses in the recorded
// commands, and here also one relay DFB.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_CommandList_PatchesPipeAndRelayAddresses) {
    if (!is_fast_dispatch() || is_quasar()) {
        GTEST_SKIP() << "Command lists require fast dispatch on Wormhole B0 or Blackhole";
    }
    if (const auto reason = insufficient_worker_grid_reason(2, 2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    distributed::MeshDevice& device = *mesh_device;
    auto& cq = mesh_device->mesh_command_queue();
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    constexpr uint32_t total_entries = 8;
    const CoreCoord sender_a(0, 0);
    const CoreCoord sender_b(1, 0);
    const CoreRangeSet senders(CoreRange(sender_a, sender_b));
    const CoreRangeSet receivers(CoreRange(CoreCoord(0, 1), CoreCoord(1, 1)));
    const std::vector<std::pair<CoreCoord, CoreRangeSet>> mappings = {
        {sender_a, CoreRangeSet(CoreRange(CoreCoord(0, 1)))}, {sender_b, CoreRangeSet(CoreRange(CoreCoord(1, 1)))}};
    const auto make_space = [&](uint32_t ring_size) {
        return experimental::CreatePrefetcherPipeSpace(
            mesh_device->mesh_command_queue(0),
            experimental::PrefetcherPipeSpaceConfig{
                .sender_cores = senders,
                .receiver_domain = receivers,
                .ring_size = ring_size,
                .max_receivers_per_pipe = 1,
            });
    };
    std::optional<experimental::PrefetcherPipeSpace> space{make_space(entry_size * ring_depth)};
    auto moved_space = make_space(entry_size * ring_depth);
    auto bigger_space = make_space(2 * entry_size * ring_depth);
    ASSERT_EQ(space->l1_source(), experimental::PrefetcherPipeL1Source::PersistentArena);
    ASSERT_EQ(moved_space.l1_source(), experimental::PrefetcherPipeL1Source::PersistentArena);
    std::vector<experimental::PrefetcherPipe> pipes = space->create_pipes(mappings);
    std::vector<experimental::PrefetcherPipe> moved = moved_space.create_pipes(mappings);
    std::vector<experimental::PrefetcherPipe> bigger = bigger_space.create_pipes(mappings);
    ASSERT_NE(moved[0].config_address(), pipes[0].config_address());
    ASSERT_NE(moved[0].buffer_address(), pipes[0].buffer_address());

    const experimental::PrefetcherPipeParamName name_a{"a"};
    const experimental::PrefetcherPipeParamName name_b{"b"};
    auto result_buffer = cross_node_dfb_test::make_cross_node_data_buffer(device, receivers, 32, 1);
    const uint32_t result_addr = static_cast<uint32_t>(result_buffer->address());
    const SenderKernelParams sender_params{.entry_size = entry_size, .num_entries = total_entries};
    RelayConsumerSpecs consumer = make_relay_consumer(
        {name_a, name_b},
        RelayConsumerParams{
            .entry_size = entry_size,
            .ring_depth = ring_depth,
            .pipe_total_entries = total_entries,
            .entries_per_consumer = total_entries,
        });
    m2::ProgramSpec spec{
        .name = "pipe_relay_command_list",
        .kernels = {sender_kernel_spec("sender", {name_a, name_b}, sender_params), consumer.receiver, consumer.compute},
        .dataflow_buffers = {consumer.relay},
        .work_units =
            {work_unit("sender_wu", {"sender"}, senders), work_unit("receiver_wu", {"receiver", "compute"}, receivers)},
        .advanced_options =
            {.prefetcher_pipe_parameters =
                 {pipe_parameter(name_a, pipes[0], entry_size), pipe_parameter(name_b, pipes[1], entry_size)}},
    };
    Program program(device, spec);
    {
        m2::ProgramRunArgs args;
        m2::ProgramRunArgs::KernelRunArgs sender_args{.kernel = m2::KernelSpecName{"sender"}};
        for (const auto& pipe : pipes) {
            prefetcher_pipe_test::write_sender_l1_staging(
                device, pipe.sender_cores(), pipe, sender_params.data_pattern(), entry_size, total_entries, 1);
            m2::AddRuntimeArgsForNode(
                sender_args.runtime_arg_values,
                pipe.sender_core(),
                {{"staging_addr", prefetcher_pipe_test::sender_l1_staging_address(pipe)}});
        }
        args.kernel_run_args = {std::move(sender_args), compute_result_args(receivers, result_addr)};
        args.advanced_options.prefetcher_pipe_args = {
            {name_a, experimental::PrefetcherPipeArgument{pipes[0]}},
            {name_b, experimental::PrefetcherPipeArgument{pipes[1]}}};
        program.set_program_run_args(args);
    }
    distributed::MeshWorkload workload;
    workload.add_program(persistent_unit_mesh_device_range(), std::move(program));
    const Program& recorded = workload.get_programs().begin()->second;

    const experimental::CmdListPrefetcherPipeArgName arg_a{"a"};
    const experimental::CmdListPrefetcherPipeArgName arg_b{"b"};
    const auto pipe_info = [&](const experimental::PrefetcherPipeParamName& name) {
        return std::vector<experimental::CmdListPrefetcherPipeArgInfo>{{.program = recorded, .param_name = name}};
    };
    const auto patch_args = [&](experimental::PrefetcherPipe& a, experimental::PrefetcherPipe* b) {
        CmdListArgPatch patch;
        patch.advanced_options.prefetcher_pipe_args.emplace(arg_a, experimental::PrefetcherPipeArgument{a});
        if (b != nullptr) {
            patch.advanced_options.prefetcher_pipe_args.emplace(arg_b, experimental::PrefetcherPipeArgument{*b});
        }
        return patch;
    };

    // A pipe sharing its addresses with a pipe whose parameter is not on the list cannot move.
    {
        CommandListBuilder builder(device);
        builder.add(
            cq,
            workload,
            CmdListParameters{.advanced_options = {.prefetcher_pipe_parameters = {{arg_a, pipe_info(name_a)}}}});
        auto list = builder.build(cq);
        EXPECT_ANY_THROW(list.update_args(patch_args(moved[0], nullptr)));
    }

    // Replays `list` and checks its senders wrote, and its relays read, the rings of `used` and not of `unused`.
    const auto expect_replay_uses = [&](CommandList& list,
                                        const std::vector<experimental::PrefetcherPipe>& used,
                                        const std::vector<experimental::PrefetcherPipe>& unused) {
        std::vector<uint32_t> zeros(2, 0);
        for (size_t i = 0; i < used.size(); ++i) {
            prefetcher_pipe_test::zero_receiver_rings(device, used[i]);
            slow_dispatch::WriteToL1(
                device, mappings[i].second.ranges().front().start_coord, result_addr, zeros, CoreType::WORKER);
        }
        for (const auto& pipe : unused) {
            prefetcher_pipe_test::zero_receiver_rings(device, pipe);
        }
        EnqueueCommandList(cq, list, /*blocking=*/true, /*check_memory_hazards=*/true);
        EXPECT_EQ(
            verify_relay_results(
                device, receivers, result_addr, 1, m2::DFBAccessPattern::STRIDED, total_entries, total_entries),
            2u);
        for (size_t i = 0; i < used.size(); ++i) {
            const CoreCoord receiver = mappings[i].second.ranges().front().start_coord;
            EXPECT_TRUE(prefetcher_pipe_test::verify_receiver_ring(
                device,
                used[i],
                receiver,
                sender_params.data_pattern(),
                entry_size,
                ring_depth,
                0,
                1,
                total_entries - ring_depth));
        }
        for (size_t i = 0; i < unused.size(); ++i) {
            const CoreCoord receiver = mappings[i].second.ranges().front().start_coord;
            const auto old_ring =
                prefetcher_pipe_test::read_receiver_ring_bytes(device, unused[i], receiver, unused[i].ring_size());
            EXPECT_TRUE(std::ranges::all_of(old_ring, [](uint8_t b) { return b == 0; }));
        }
    };

    CommandListBuilder builder(device);
    builder.add(
        cq,
        workload,
        CmdListParameters{
            .advanced_options = {
                .prefetcher_pipe_parameters = {{arg_a, pipe_info(name_a)}, {arg_b, pipe_info(name_b)}}}});
    auto list = builder.build(cq);
    auto unpatched = builder.build(cq);

    EXPECT_ANY_THROW({
        CmdListArgPatch patch;
        patch.advanced_options.prefetcher_pipe_args.emplace(
            experimental::CmdListPrefetcherPipeArgName{"unknown"}, experimental::PrefetcherPipeArgument{moved[0]});
        list.update_args(patch);
    });
    EXPECT_ANY_THROW(list.update_args(patch_args(bigger[0], &bigger[1])));
    EXPECT_ANY_THROW(list.update_args(patch_args(moved[0], nullptr)));
    EXPECT_ANY_THROW(list.update_args(patch_args(moved[0], &pipes[1])));
    // A rejected patch leaves the list on its pipes.
    expect_replay_uses(list, pipes, moved);

    list.update_args(patch_args(moved[0], &moved[1]));
    expect_replay_uses(list, moved, pipes);
    // A list built from the same recording keeps the old pipes.
    expect_replay_uses(unpatched, pipes, moved);

    // Drop recording state so only the unpatched list still names the original pipe identities.
    builder.clear();
    workload = distributed::MeshWorkload{};
    pipes.clear();
    space.reset();

    EXPECT_NO_THROW(expect_replay_uses(list, moved, pipes));
    try {
        EnqueueCommandList(cq, unpatched, /*blocking=*/true, /*check_memory_hazards=*/true);
        FAIL() << "Checked replay accepted destroyed pipes";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("destroyed or detached"), std::string::npos) << e.what();
    }
}

TEST_F(PrefetcherPipeFixture, PrefetcherPipe_CommandList_RejectsDetachedPipeWithLiveSharedAllocations) {
    if (!is_fast_dispatch() || is_quasar()) {
        GTEST_SKIP() << "Command lists require fast dispatch on Wormhole B0 or Blackhole";
    }
    if (const auto reason = insufficient_worker_grid_reason(4); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto& device = *devices_[0];
    auto& cq = device.mesh_command_queue();
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_size = 4 * entry_size;
    const CoreCoord sender{0, 0};
    const CoreRangeSet receivers(CoreRange(CoreCoord{1, 0}));
    for (const auto source :
         {experimental::PrefetcherPipeL1Source::PersistentArena, experimental::PrefetcherPipeL1Source::Allocator}) {
        SCOPED_TRACE(source == experimental::PrefetcherPipeL1Source::PersistentArena ? "PersistentArena" : "Allocator");
        auto config = one_pipe_space_config(sender, receivers, ring_size);
        auto sibling_config =
            one_pipe_space_config(CoreCoord{2, 0}, CoreRangeSet(CoreRange(CoreCoord{3, 0})), ring_size);
        config.l1_source = source;
        sibling_config.l1_source = source;
        auto spaces = experimental::CreatePrefetcherPipeSpaces(cq, std::vector{config, sibling_config});
        ASSERT_EQ(spaces.size(), 2u);
        std::optional<experimental::PrefetcherPipeSpace> owner{std::move(spaces[0])};
        auto sibling = std::move(spaces[1]);
        auto pipe = owner->create_pipe(sender, receivers);
        const auto record = experimental::make_prefetcher_pipe_liveness_record(pipe.impl());
        ASSERT_EQ(owner->buffer_address(), sibling.buffer_address());
        ASSERT_EQ(owner->config_address(), sibling.config_address());

        auto kernel = make_dm_kernel("blank", blank_kernel_path);
        bind_pipe(kernel, {pipe_param}, "out");
        m2::ProgramSpec spec{
            .name = "detached_pipe_command_list",
            .kernels = {kernel},
            .work_units = {work_unit("sender", {"blank"}, pipe.sender_cores())},
            .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(pipe_param, pipe, entry_size)}}};
        Program program(device, spec);
        m2::ProgramRunArgs args;
        args.advanced_options.prefetcher_pipe_args = {{pipe_param, experimental::PrefetcherPipeArgument{pipe}}};
        program.set_program_run_args(args);
        distributed::MeshWorkload workload;
        workload.add_program(persistent_unit_mesh_device_range(), std::move(program));
        CommandListBuilder builder(device);
        builder.add(cq, workload);
        auto list = builder.build(cq);
        ASSERT_NO_THROW(EnqueueCommandList(cq, list, /*blocking=*/true, /*check_memory_hazards=*/true));

        // The sibling owns the same allocations, so only detachment can invalidate this still-live pipe.
        owner.reset();
        ASSERT_EQ(pipe.identity(), record.identity);
        const auto& allocator = device.allocator_impl();
        if (source == experimental::PrefetcherPipeL1Source::PersistentArena) {
            EXPECT_TRUE(allocator->persistent_l1().is_allocation_live(
                record.data_allocation_id, record.data_address, record.data_size));
            EXPECT_TRUE(allocator->persistent_l1().is_allocation_live(
                record.config_allocation_id, record.config_address, record.config_size));
        } else {
            ASSERT_TRUE(record.data_buffer_id.has_value());
            ASSERT_TRUE(record.config_buffer_id.has_value());
            EXPECT_TRUE(allocator->is_buffer_allocated_at(*record.data_buffer_id, record.data_buffer_address));
            EXPECT_TRUE(allocator->is_buffer_allocated_at(*record.config_buffer_id, record.config_buffer_address));
        }
        try {
            EnqueueCommandList(cq, list, /*blocking=*/true, /*check_memory_hazards=*/true);
            FAIL() << "Checked replay accepted a detached pipe with live backing allocations";
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("destroyed or detached from its space"), std::string::npos)
                << e.what();
        }
    }
}

// A sender Program and a receiver Program on one pipe. update_args() must move both or neither when both are in the
// list, and may move either when the list holds only that one.
TEST_F(PrefetcherPipeFixture, PrefetcherPipe_CommandList_RejectsMovingOneSideOfAPipe) {
    if (!is_fast_dispatch() || is_quasar()) {
        GTEST_SKIP() << "Command lists require fast dispatch on Wormhole B0 or Blackhole";
    }
    if (const auto reason = insufficient_worker_grid_reason(1, 2); !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    auto mesh_device = devices_[0];
    distributed::MeshDevice& device = *mesh_device;
    auto& cq = mesh_device->mesh_command_queue();
    constexpr uint32_t entry_size = 256;
    constexpr uint32_t ring_depth = 4;
    constexpr uint32_t total_entries = 8;
    const CoreCoord sender(0, 0);
    const CoreRangeSet senders(CoreRange{sender});
    const CoreRangeSet receivers(CoreRange{CoreCoord(0, 1)});
    const std::vector<std::pair<CoreCoord, CoreRangeSet>> mappings = {{sender, receivers}};
    const auto make_space = [&] {
        return experimental::CreatePrefetcherPipeSpace(
            mesh_device->mesh_command_queue(0),
            experimental::PrefetcherPipeSpaceConfig{
                .sender_cores = senders,
                .receiver_domain = receivers,
                .ring_size = entry_size * ring_depth,
                .max_receivers_per_pipe = 1,
            });
    };
    auto space = make_space();
    auto moved_space = make_space();
    std::vector<experimental::PrefetcherPipe> pipes = space.create_pipes(mappings);
    std::vector<experimental::PrefetcherPipe> moved = moved_space.create_pipes(mappings);

    const experimental::PrefetcherPipeParamName name{"a"};
    auto result_buffer = cross_node_dfb_test::make_cross_node_data_buffer(device, receivers, 32, 1);
    const uint32_t result_addr = static_cast<uint32_t>(result_buffer->address());
    const auto pipe_args = [&](std::vector<m2::ProgramRunArgs::KernelRunArgs> kernels) {
        m2::ProgramRunArgs args;
        args.kernel_run_args = std::move(kernels);
        args.advanced_options.prefetcher_pipe_args = {{name, experimental::PrefetcherPipeArgument{pipes[0]}}};
        return args;
    };

    const SenderKernelParams sender_params{.entry_size = entry_size, .num_entries = total_entries};
    m2::ProgramSpec sender_spec{
        .name = "pipe_command_list_sender",
        .kernels = {sender_kernel_spec("sender", {name}, sender_params)},
        .work_units = {work_unit("sender_wu", {"sender"}, senders)},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(name, pipes[0], entry_size)}},
    };
    Program sender_program(device, sender_spec);
    {
        m2::ProgramRunArgs::KernelRunArgs sender_args{.kernel = m2::KernelSpecName{"sender"}};
        m2::AddRuntimeArgsForNode(
            sender_args.runtime_arg_values,
            sender,
            {{"staging_addr", prefetcher_pipe_test::sender_l1_staging_address(pipes[0])}});
        sender_program.set_program_run_args(pipe_args({std::move(sender_args)}));
    }
    RelayConsumerSpecs consumer = make_relay_consumer(
        {name},
        RelayConsumerParams{
            .entry_size = entry_size,
            .ring_depth = ring_depth,
            .pipe_total_entries = total_entries,
            .entries_per_consumer = total_entries,
        });
    m2::ProgramSpec receiver_spec{
        .name = "pipe_command_list_receiver",
        .kernels = {consumer.receiver, consumer.compute},
        .dataflow_buffers = {consumer.relay},
        .work_units = {work_unit("receiver_wu", {"receiver", "compute"}, receivers)},
        .advanced_options = {.prefetcher_pipe_parameters = {pipe_parameter(name, pipes[0], entry_size)}},
    };
    Program receiver_program(device, receiver_spec);
    receiver_program.set_program_run_args(pipe_args({compute_result_args(receivers, result_addr)}));

    distributed::MeshWorkload sender_workload;
    sender_workload.add_program(persistent_unit_mesh_device_range(), std::move(sender_program));
    distributed::MeshWorkload receiver_workload;
    receiver_workload.add_program(persistent_unit_mesh_device_range(), std::move(receiver_program));

    const experimental::CmdListPrefetcherPipeArgName tx{"tx"};
    const experimental::CmdListPrefetcherPipeArgName rx{"rx"};
    const auto parameters = [&](const experimental::CmdListPrefetcherPipeArgName& arg,
                                const distributed::MeshWorkload& workload) {
        return CmdListParameters{
            .advanced_options = {
                .prefetcher_pipe_parameters = {
                    {arg,
                     std::vector<experimental::CmdListPrefetcherPipeArgInfo>{
                         {.program = workload.get_programs().begin()->second, .param_name = name}}}}}};
    };
    const auto patch_of = [&](std::initializer_list<experimental::CmdListPrefetcherPipeArgName> args) {
        CmdListArgPatch patch;
        for (const auto& arg : args) {
            patch.advanced_options.prefetcher_pipe_args.emplace(arg, experimental::PrefetcherPipeArgument{moved[0]});
        }
        return patch;
    };

    // Both sides are command-list parameters.
    {
        CommandListBuilder builder(device);
        builder.add(cq, sender_workload, parameters(tx, sender_workload));
        builder.add(cq, receiver_workload, parameters(rx, receiver_workload));
        auto list = builder.build(cq);
        EXPECT_ANY_THROW(list.update_args(patch_of({tx})));
        EXPECT_ANY_THROW(list.update_args(patch_of({rx})));
        EXPECT_NO_THROW(list.update_args(patch_of({tx, rx})));
    }
    // The receiver is recorded but is not a command-list parameter, so the sender cannot leave it.
    {
        CommandListBuilder builder(device);
        builder.add(cq, sender_workload, parameters(tx, sender_workload));
        builder.add(cq, receiver_workload, CmdListParameters{});
        auto list = builder.build(cq);
        EXPECT_ANY_THROW(list.update_args(patch_of({tx})));
    }
    // The list holds only the sender. Its receiver runs outside the list, so the sender moves freely.
    {
        CommandListBuilder builder(device);
        builder.add(cq, sender_workload, parameters(tx, sender_workload));
        auto list = builder.build(cq);
        EXPECT_NO_THROW(list.update_args(patch_of({tx})));
    }
}

}  // namespace tt::tt_metal
