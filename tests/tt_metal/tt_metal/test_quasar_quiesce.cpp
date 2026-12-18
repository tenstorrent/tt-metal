// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"
#include "context/metal_context.hpp"
#include "device/device_manager.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "llrt/hal.hpp"
#include "llrt/hal/generated/dev_msgs.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/mesh_event.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/experimental/device_quiesce.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/memory/buffer/distributed_host_buffer.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/utils/memory_pin.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/data_movement_hardware_config.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

namespace tt::tt_metal {
namespace {

constexpr const char* kSimpleL1WriteKernel =
    OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/dataflow/simple_l1_write.cpp";
constexpr const char* kTaggedNocQuiesceKernel =
    OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/dataflow/quasar_quiesce_tagged_noc.cpp";

class QuasarDeviceQuiesceFixture : public AnyDispatchMeshDeviceSingleCardFixture {
protected:
    void SetUp() override {
        this->DetectDispatchMode();
        this->arch_ = tt::get_arch_from_string(tt::test_utils::get_umd_arch_name());
        if (this->arch_ != tt::ARCH::QUASAR) {
            GTEST_SKIP() << "Quasar-only quiesce test suite";
        }
        if (!MetalContext::instance().rtoptions().is_simulator_or_emulated()) {
            GTEST_SKIP() << "Device quiesce tests run under simulator";
        }
        if (MetalContext::instance().get_cluster().get_target_device_type() == tt::TargetDevice::Emule) {
            GTEST_SKIP() << "Device quiesce tests exercise RISC-V firmware loops (not tt-emule)";
        }
        this->create_devices();
        init_max_dfbs();
    }

    void TearDown() override {
        const bool parked = cores_parked_;
        if (parked && MetalContext::instance().quiesce_context_state() == MetalContext::QuiesceContextState::None) {
            // Raw-L1 quiesce tests park dispatch/worker cores directly without calling quiesce_for_soft_reset();
            // mark the context quiesced before close() so MeshDevice::close() skips sending FD terminate commands
            // to already-parked dispatch cores.
            MetalContext::instance().set_quiesce_context_state(MetalContext::QuiesceContextState::QuiescedForSoftReset);
        }
        for (auto& [device_id, dev] : id_to_device_) {
            if (dev && dev->is_initialized()) {
                dev->close();
            }
            dev.reset();
        }
        id_to_device_.clear();
        devices_.clear();
        if (parked || HasFailure() ||
            MetalContext::instance().quiesce_context_state() != MetalContext::QuiesceContextState::None) {
            // Simulate external AI-IP soft-reset between GTest cases in the same simulator process:
            // clear QuiesceContextState so teardown() runs reset_cores() and leaves a clean slate.
            MetalContext::instance().set_quiesce_context_state(MetalContext::QuiesceContextState::None);
            MetalContext::instance().teardown();
        }
        cores_parked_ = false;
    }

    ChipId chip_id() { return this->device().get_device_ids()[0]; }

    HalProgrammableCoreType programmable_type_for_virtual_core(const CoreCoord& virtual_core) {
        return this->device().get_programmable_core_type(virtual_core);
    }

    dev_msgs::quiesce_msg_t read_quiesce_slot_virtual(const CoreCoord& virtual_core) {
        auto& ctx = MetalContext::instance();
        const auto prog_type = programmable_type_for_virtual_core(virtual_core);
        const uint64_t addr = ctx.hal().get_dev_addr(prog_type, HalL1MemAddrType::QUIESCE);
        auto msg = ctx.hal().get_dev_msgs_factory(prog_type).create<dev_msgs::quiesce_msg_t>();
        ctx.get_cluster().read_core(msg.data(), msg.size(), tt_cxy_pair(chip_id(), virtual_core), addr);
        ctx.get_cluster().advance_device_execution(chip_id());
        return msg;
    }

    dev_msgs::quiesce_msg_t read_worker_quiesce_slot(const CoreCoord& logical_worker) {
        const CoreCoord virtual_core = this->device().worker_core_from_logical_core(logical_worker);
        return read_quiesce_slot_virtual(virtual_core);
    }

    void write_quiesce_control_virtual(const CoreCoord& virtual_core, uint32_t control_val) {
        auto& ctx = MetalContext::instance();
        const auto prog_type = programmable_type_for_virtual_core(virtual_core);
        const auto factory = ctx.hal().get_dev_msgs_factory(prog_type);
        const uint64_t base_addr = ctx.hal().get_dev_addr(prog_type, HalL1MemAddrType::QUIESCE);
        const uint64_t ctrl_addr =
            base_addr + factory.offset_of<dev_msgs::quiesce_msg_t>(dev_msgs::quiesce_msg_t::Field::control);
        ctx.get_cluster().write_core(
            &control_val, sizeof(control_val), tt_cxy_pair(chip_id(), virtual_core), ctrl_addr);
        ctx.get_cluster().l1_barrier(chip_id());
        cores_parked_ = true;
    }

    void write_worker_quiesce_control(const CoreCoord& logical_worker, uint32_t control_val) {
        const CoreCoord virtual_core = this->device().worker_core_from_logical_core(logical_worker);
        write_quiesce_control_virtual(virtual_core, control_val);
    }

    void wait_for_quiesced_virtual(
        const CoreCoord& virtual_core, std::chrono::milliseconds timeout = std::chrono::milliseconds(15000)) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            auto msg = read_quiesce_slot_virtual(virtual_core);
            if (msg.view().status() == dev_msgs::QUIESCE_STATUS_QUIESCED) {
                return;
            }
        }
        auto final_msg = read_quiesce_slot_virtual(virtual_core);
        FAIL() << "Timed out waiting for virtual core " << virtual_core.str() << " to reach QUIESCE_STATUS_QUIESCED; "
               << "last status=0x" << std::hex << final_msg.view().status() << " control=0x"
               << final_msg.view().control();
    }

    void wait_for_worker_quiesced(const CoreCoord& logical_worker) {
        wait_for_quiesced_virtual(this->device().worker_core_from_logical_core(logical_worker));
    }

    distributed::MeshWorkload make_simple_write_workload(
        const NodeCoord& node, uint32_t address, uint32_t value, const std::string& tag) {
        distributed::MeshWorkload wl;
        distributed::MeshCoordinateRange device_range(this->device().shape());
        const KernelSpecName kName{tag};
        KernelSpec spec_k{
            .unique_id = kName,
            .source = kSimpleL1WriteKernel,
            .num_threads = 1,
            .runtime_arg_schema = {.runtime_arg_names = {"address"}, .common_runtime_arg_names = {"value"}},
            .hw_config = DataMovementHardwareConfig{},
        };
        WorkUnitSpec wu{.name = "main", .kernels = {kName}, .target_nodes = node};
        ProgramSpec pspec{.name = "quiesce_write_" + tag, .kernels = {spec_k}, .work_units = {wu}};
        Program prog(this->device(), pspec);
        ProgramRunArgs run_args;
        run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
            .kernel = kName,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"address", address}}),
            .common_runtime_arg_values = {{"value", value}},
        }};
        prog.set_program_run_args(run_args);
        wl.add_program(device_range, std::move(prog));
        return wl;
    }

    // Gate kernel layout (offsets from DEFAULT_UNRESERVED): handshake words [0] = started, [1] = gate on the gate
    // worker, 7 * 16B staging slots on the gate worker, and 7 * 16B destination slots on the peer worker.
    static constexpr uint32_t kGateHandshakeOffset = 0U;
    static constexpr uint32_t kGateStageOffset = 64U;
    static constexpr uint32_t kGateOutputOffset = 256U;
    static constexpr uint32_t kGateNumWrites = 7U;
    static constexpr uint32_t kKernelStartedMagic = 0xB007ED01U;
    static constexpr uint32_t kGateOpenMagic = 0x6A7E0001U;

    static uint32_t unreserved_l1_base() {
        return MetalContext::instance().hal().get_dev_addr(
            HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    }

    // The gate kernel spins on DM2 and DM3 until open_gate(), then issues 7 tagged NOC writes (TRIDs 1..7) from
    // gate_worker to peer_worker without a kernel-side barrier.
    distributed::MeshWorkload make_gate_workload(
        const NodeCoord& gate_worker, const NodeCoord& peer_worker, const std::string& tag) {
        const uint32_t base_l1 = unreserved_l1_base();
        const CoreCoord peer_noc = this->device().virtual_noc0_coordinate(
            NOC::NOC_0, this->device().worker_core_from_logical_core(peer_worker));
        distributed::MeshWorkload wl;
        distributed::MeshCoordinateRange device_range(this->device().shape());
        const KernelSpecName kName{tag};
        KernelSpec spec_k{
            .unique_id = kName,
            .source = kTaggedNocQuiesceKernel,
            .num_threads = 2,
            .runtime_arg_schema =
                {.runtime_arg_names = {"handshake_addr", "src_stage_addr", "dst_noc_x", "dst_noc_y", "dst_l1_addr"}},
            .hw_config = DataMovementHardwareConfig{},
        };
        WorkUnitSpec wu{.name = "main", .kernels = {kName}, .target_nodes = gate_worker};
        ProgramSpec pspec{.name = "quiesce_gate_" + tag, .kernels = {spec_k}, .work_units = {wu}};
        Program prog(this->device(), pspec);
        ProgramRunArgs run_args;
        run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
            .kernel = kName,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                gate_worker,
                {{"handshake_addr", base_l1 + kGateHandshakeOffset},
                 {"src_stage_addr", base_l1 + kGateStageOffset},
                 {"dst_noc_x", peer_noc.x},
                 {"dst_noc_y", peer_noc.y},
                 {"dst_l1_addr", base_l1 + kGateOutputOffset}}),
        }};
        prog.set_program_run_args(run_args);
        wl.add_program(device_range, std::move(prog));
        return wl;
    }

    void reset_gate(const NodeCoord& gate_worker, const NodeCoord& peer_worker) {
        std::vector<uint32_t> zero_handshake(2, 0U);
        std::vector<uint32_t> zero_output(kGateNumWrites * 4, 0U);
        slow_dispatch::WriteToL1(
            this->device(), gate_worker, unreserved_l1_base() + kGateHandshakeOffset, zero_handshake);
        slow_dispatch::WriteToL1(this->device(), peer_worker, unreserved_l1_base() + kGateOutputOffset, zero_output);
    }

    bool wait_for_gate_kernel_started(const NodeCoord& gate_worker) {
        auto& cluster = MetalContext::instance().get_cluster();
        const tt_cxy_pair core(chip_id(), this->device().worker_core_from_logical_core(gate_worker));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        uint32_t started_word = 0U;
        while (std::chrono::steady_clock::now() < deadline) {
            cluster.read_core(&started_word, sizeof(started_word), core, unreserved_l1_base() + kGateHandshakeOffset);
            cluster.advance_device_execution(chip_id());
            if (started_word == kKernelStartedMagic) {
                return true;
            }
        }
        return false;
    }

    // Without the barrier the gate kernel may still be running when the caller's next action starts.
    void open_gate(const NodeCoord& gate_worker, bool barrier = true) {
        auto& cluster = MetalContext::instance().get_cluster();
        const tt_cxy_pair core(chip_id(), this->device().worker_core_from_logical_core(gate_worker));
        cluster.write_core(
            &kGateOpenMagic,
            sizeof(kGateOpenMagic),
            core,
            unreserved_l1_base() + kGateHandshakeOffset + sizeof(uint32_t));
        if (barrier) {
            cluster.l1_barrier(chip_id());
        }
    }

    static void expect_gate_writes_landed(ChipId cid, const CoreCoord& peer_virtual) {
        std::vector<uint32_t> words(kGateNumWrites * 4, 0U);
        MetalContext::instance().get_cluster().read_core(
            words.data(),
            words.size() * sizeof(uint32_t),
            tt_cxy_pair(cid, peer_virtual),
            unreserved_l1_base() + kGateOutputOffset);
        for (uint32_t i = 0; i < kGateNumWrites; ++i) {
            EXPECT_EQ(words[i * 4], 0x721D0001U + i) << "Tagged NOC write on TRID " << (i + 1);
        }
    }

    // Ops write first_value + i to 16B slot i. Quiesce may cut a queue of ops anywhere between programs, so the ops
    // that ran must form a prefix of the queue; returns its length.
    static uint32_t expect_ran_ops_form_prefix(
        const std::vector<uint32_t>& slot_words, uint32_t num_ops, uint32_t first_value) {
        uint32_t ran = 0;
        while (ran < num_ops && slot_words[ran * 4] != 0U) {
            EXPECT_EQ(slot_words[ran * 4], first_value + ran) << "Op " << ran;
            ++ran;
        }
        for (uint32_t op = ran; op < num_ops; ++op) {
            EXPECT_EQ(slot_words[op * 4], 0U) << "Op " << op << " ran after op " << ran << " was skipped";
        }
        return ran;
    }

    void reset_and_reopen_device() {
        if (cores_parked_ &&
            MetalContext::instance().quiesce_context_state() == MetalContext::QuiesceContextState::None) {
            MetalContext::instance().set_quiesce_context_state(MetalContext::QuiesceContextState::QuiescedForSoftReset);
        }
        for (auto& [device_id, dev] : id_to_device_) {
            if (dev && dev->is_initialized()) {
                dev->close();
            }
            dev.reset();
        }
        id_to_device_.clear();
        devices_.clear();
        MetalContext::instance().set_quiesce_context_state(MetalContext::QuiesceContextState::None);
        MetalContext::instance().teardown();
        cores_parked_ = false;
        this->create_devices();
        init_max_dfbs();
    }

    bool cores_parked_ = false;
};

class QuasarDeviceQuiesceMultiCQFixture : public QuasarDeviceQuiesceFixture {
protected:
    size_t num_command_queues() const override { return 2; }
};

TEST_F(QuasarDeviceQuiesceFixture, BootInitializesQuiesceSlotRunning) {
    const auto& hal = MetalContext::instance().hal();
    EXPECT_EQ(hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::QUIESCE), 64U);
    EXPECT_EQ(hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::QUIESCE) % 64U, 0U);
    EXPECT_EQ(hal.get_dev_size(HalProgrammableCoreType::DISPATCH, HalL1MemAddrType::QUIESCE), 64U);
    EXPECT_EQ(hal.get_dev_addr(HalProgrammableCoreType::DISPATCH, HalL1MemAddrType::QUIESCE) % 64U, 0U);

    const CoreCoord grid = this->device().compute_with_storage_grid_size();
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            auto msg = read_worker_quiesce_slot(CoreCoord{x, y});
            auto view = msg.view();
            EXPECT_EQ(view.status(), 0x51551001U) << "Worker (" << x << "," << y << ")";
            EXPECT_EQ(view.control(), 0U) << "Worker (" << x << "," << y << ")";
        }
    }

    if (!this->IsSlowDispatch()) {
        const auto dispatch_cores = MetalContext::instance().device_manager()->get_virtual_dispatch_cores(chip_id());
        ASSERT_FALSE(dispatch_cores.empty());
        const bool uses_soc_dispatch_tiles =
            !MetalContext::instance().rtoptions().get_use_quasar_tensix_dispatch_cores();
        for (const CoreCoord& disp_core : dispatch_cores) {
            if (uses_soc_dispatch_tiles) {
                EXPECT_EQ(programmable_type_for_virtual_core(disp_core), HalProgrammableCoreType::DISPATCH)
                    << "Dispatch core " << disp_core.str();
            }
            auto msg = read_quiesce_slot_virtual(disp_core);
            auto view = msg.view();
            EXPECT_EQ(view.status(), 0x51551001U) << "Dispatch core " << disp_core.str();
            EXPECT_EQ(view.control(), 0U) << "Dispatch core " << disp_core.str();
        }
    }
}

TEST_F(QuasarDeviceQuiesceFixture, IdleWorkersQuiesceParkAllSubordinatesAndReinitCleanly) {
    const NodeCoord worker0{0, 0};
    const uint32_t scratch_addr = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);

    // Run a warmup op so DM and TRISC harts on worker0 have executed at least one launch and triggered
    // sync-register init, while the rest of the compute grid remains idle since boot.
    {
        auto wl = make_simple_write_workload(worker0, scratch_addr, 0x11223344U, "warmup");
        distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), wl, /*blocking=*/true);
        std::vector<uint32_t> readback(1, 0);
        slow_dispatch::ReadFromL1(this->device(), worker0, scratch_addr, sizeof(uint32_t), readback);
        ASSERT_EQ(readback[0], 0x11223344U);
    }

    if (!this->IsSlowDispatch()) {
        // Phase 1: Drain and park all dispatch cores first when Fast Dispatch is active.
        const auto dispatch_cores = MetalContext::instance().device_manager()->get_virtual_dispatch_cores(chip_id());
        for (const CoreCoord& disp_core : dispatch_cores) {
            write_quiesce_control_virtual(disp_core, dev_msgs::QUIESCE_CTRL_NEXT_OP);
        }
        for (const CoreCoord& disp_core : dispatch_cores) {
            wait_for_quiesced_virtual(disp_core);
        }
    }

    // Phase 2: Request quiesce across the full worker grid (covering both the warmed-up worker and idle workers)
    // and verify every worker parks with all subordinates DONE (0).
    const CoreCoord grid = this->device().compute_with_storage_grid_size();
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            write_worker_quiesce_control(CoreCoord{x, y}, dev_msgs::QUIESCE_CTRL_NEXT_OP);
        }
    }
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            wait_for_worker_quiesced(CoreCoord{x, y});
        }
    }

    // Verify subordinate_sync map is completely zeroed on every worker (all subordinate DMs and Neo TRISCs acked
    // DONE before entering their nop spin).
    const auto& hal = MetalContext::instance().hal();
    const auto factory = hal.get_dev_msgs_factory(HalProgrammableCoreType::TENSIX);
    const uint64_t sub_sync_addr =
        hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::MAILBOX) +
        factory.offset_of<dev_msgs::mailboxes_t>(dev_msgs::mailboxes_t::Field::subordinate_sync);
    auto sub_sync = factory.create<dev_msgs::subordinate_sync_msg_t>();
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            MetalContext::instance().get_cluster().read_core(
                sub_sync.data(),
                sub_sync.size(),
                tt_cxy_pair(chip_id(), this->device().worker_core_from_logical_core(CoreCoord{x, y})),
                sub_sync_addr);
            for (size_t i = 0; i < sub_sync.view().map().size(); ++i) {
                EXPECT_EQ(sub_sync.view().map()[i], 0U)
                    << "Worker (" << x << "," << y << ") subordinate_sync byte " << i << " not DONE after park";
            }
        }
    }

    // Step 4 verification: reset & re-initialize device and confirm Workload 2 runs from a clean state.
    reset_and_reopen_device();
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            EXPECT_EQ(read_worker_quiesce_slot(CoreCoord{x, y}).view().status(), dev_msgs::QUIESCE_STATUS_RUNNING)
                << "Worker (" << x << "," << y << ")";
        }
    }

    auto wl2 = make_simple_write_workload(worker0, scratch_addr, 0x55667788U, "post_reinit");
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), wl2, /*blocking=*/true);
    std::vector<uint32_t> post_reinit_readback(1, 0);
    slow_dispatch::ReadFromL1(this->device(), worker0, scratch_addr, sizeof(uint32_t), post_reinit_readback);
    EXPECT_EQ(post_reinit_readback[0], 0x55667788U);
}

TEST_F(QuasarDeviceQuiesceFixture, SlowDispatchMidKernelQuiesceFinishesOpAndDrainsUserTrids) {
    if (!this->IsSlowDispatch()) {
        GTEST_SKIP() << "Slow Dispatch mid-kernel quiesce test requires TT_METAL_SLOW_DISPATCH_MODE=1";
    }

    const NodeCoord src_worker{0, 0};
    const NodeCoord dst_worker{1, 0};
    reset_gate(src_worker, dst_worker);

    // Launch non-blocking so host can write QUIESCE_CTRL_NEXT_OP while the kernel is mid-execution.
    auto wl = make_gate_workload(src_worker, dst_worker, "tagged_noc_quiesce");
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), wl, /*blocking=*/false);

    // 1. Wait until the kernel has entered kernel_main() and published KERNEL_STARTED_MAGIC.
    ASSERT_TRUE(wait_for_gate_kernel_started(src_worker)) << "Worker kernel did not signal KERNEL_STARTED_MAGIC";

    // 2. Write QUIESCE_CTRL_NEXT_OP while the kernel is actively spinning inside kernel_main().
    write_worker_quiesce_control(src_worker, dev_msgs::QUIESCE_CTRL_NEXT_OP);

    // Advance execution several times and confirm the worker does NOT prematurely report QUIESCED mid-kernel.
    for (int i = 0; i < 8; ++i) {
        EXPECT_EQ(read_worker_quiesce_slot(src_worker).view().status(), 0x51551001U);
    }

    // 3. Open the gate so DM2 and DM3 issue tagged NOC writes on TRIDs 1..7 and return from kernel_main().
    open_gate(src_worker);

    // 4. Finish() waits on RUN_MSG_DONE; afterwards DM0 loops back to GW, drains all TRIDs, parks, and sets QUIESCED.
    distributed::Finish(this->device().mesh_command_queue(0));
    wait_for_worker_quiesced(src_worker);

    // 5. Verify all 7 tagged NOC writes (TRIDs 1..7) landed intact on dst_worker.
    expect_gate_writes_landed(chip_id(), this->device().worker_core_from_logical_core(dst_worker));
}

TEST_F(QuasarDeviceQuiesceFixture, FastDispatchMidStreamQuiesceRunsPrefixAndDropsQueuedWork) {
    if (this->IsSlowDispatch()) {
        GTEST_SKIP() << "Fast Dispatch mid-stream quiesce test requires Fast Dispatch (e.g. Quasar RTL simulator)";
    }

    const NodeCoord gate_worker{0, 0};
    const NodeCoord peer_worker{1, 0};
    const uint32_t results_addr = unreserved_l1_base() + 512U;
    constexpr uint32_t kQueuedOps = 8U;
    constexpr uint32_t kLateOps = 4U;
    constexpr uint32_t kTotalOps = kQueuedOps + kLateOps;
    constexpr uint32_t kFirstValue = 0xABCD0001U;

    reset_gate(gate_worker, peer_worker);
    std::vector<uint32_t> zero_slots(kTotalOps * 4, 0U);
    slow_dispatch::WriteToL1(this->device(), gate_worker, results_addr, zero_slots);

    distributed::DeviceLocalBufferConfig local_cfg{.page_size = 64, .buffer_type = BufferType::L1};
    distributed::ReplicatedBufferConfig repl_cfg{.size = 64};
    auto mesh_buf = distributed::MeshBuffer::create(repl_cfg, local_cfg, &this->device());
    std::vector<uint32_t> pre_gate_sink(16, 0U);
    std::vector<std::vector<uint32_t>> host_sinks(kQueuedOps, std::vector<uint32_t>(16, 0U));

    auto& cq = this->device().mesh_command_queue(0);
    auto gate_wl = make_gate_workload(gate_worker, peer_worker, "fd_stream_gate");
    std::vector<distributed::MeshWorkload> op_wls;
    op_wls.reserve(kTotalOps);
    for (uint32_t op = 0; op < kTotalOps; ++op) {
        op_wls.push_back(make_simple_write_workload(
            gate_worker, results_addr + op * 16U, kFirstValue + op, "fd_stream_" + std::to_string(op)));
    }

    // Stop host completion-queue reader threads before issuing the initial read so completion-queue pages remain
    // genuinely un-popped when cq_dispatch quiesces.
    this->device().impl().stop_command_queue_readers_for_quiesce();

    // Queue an initial read ahead of the gate so at least one D2H completion write lands un-popped, followed by ops
    // (each paired with a read) behind the gate kernel.
    distributed::ReadShard(cq, pre_gate_sink, mesh_buf, distributed::MeshCoordinate{0, 0}, /*blocking=*/false);
    distributed::EnqueueMeshWorkload(cq, gate_wl, /*blocking=*/false);
    for (uint32_t op = 0; op < kQueuedOps; ++op) {
        distributed::EnqueueMeshWorkload(cq, op_wls[op], /*blocking=*/false);
        distributed::ReadShard(cq, host_sinks[op], mesh_buf, distributed::MeshCoordinate{0, 0}, /*blocking=*/false);
    }
    this->device().wait_for_thread_pool();
    this->device().impl().stop_command_queue_readers_for_quiesce();
    ASSERT_TRUE(wait_for_gate_kernel_started(gate_worker)) << "Gate kernel did not signal KERNEL_STARTED_MAGIC";

    const auto dispatch_cores = MetalContext::instance().device_manager()->get_virtual_dispatch_cores(chip_id());
    ASSERT_FALSE(dispatch_cores.empty());
    for (const CoreCoord& disp_core : dispatch_cores) {
        write_quiesce_control_virtual(disp_core, dev_msgs::QUIESCE_CTRL_NEXT_OP);
    }

    // Ops enqueued after the request sit behind wherever the prefetcher stops, so they must never run.
    for (uint32_t op = kQueuedOps; op < kTotalOps; ++op) {
        distributed::EnqueueMeshWorkload(cq, op_wls[op], /*blocking=*/false);
    }
    this->device().wait_for_thread_pool();

    // Phase 1: release the gate; dispatch drains the in-flight programs and parks.
    open_gate(gate_worker);
    for (const CoreCoord& disp_core : dispatch_cores) {
        wait_for_quiesced_virtual(disp_core);
    }

    // Phase 2: park workers.
    write_worker_quiesce_control(gate_worker, dev_msgs::QUIESCE_CTRL_NEXT_OP);
    write_worker_quiesce_control(peer_worker, dev_msgs::QUIESCE_CTRL_NEXT_OP);
    wait_for_worker_quiesced(gate_worker);
    wait_for_worker_quiesced(peer_worker);

    expect_gate_writes_landed(chip_id(), this->device().worker_core_from_logical_core(peer_worker));

    std::vector<uint32_t> slot_results(kTotalOps * 4, 0U);
    slow_dispatch::ReadFromL1(
        this->device(), gate_worker, results_addr, slot_results.size() * sizeof(uint32_t), slot_results);
    const uint32_t ran = expect_ran_ops_form_prefix(slot_results, kTotalOps, kFirstValue);
    // Each read stalls the prefetcher until the op before it completes, so the prefetcher cannot have relayed the
    // whole queue while the gate was closed.
    EXPECT_LT(ran, kQueuedOps);
    RecordProperty("queued_ops_run", static_cast<int>(ran));
}

TEST_F(QuasarDeviceQuiesceFixture, FastDispatchMidTraceQuiesceRunsPrefixAndDropsQueuedWork) {
    if (this->IsSlowDispatch()) {
        GTEST_SKIP() << "Fast Dispatch trace quiesce test requires Fast Dispatch (e.g. Quasar RTL simulator)";
    }

    const NodeCoord gate_worker{0, 0};
    const NodeCoord peer_worker{1, 0};
    const uint32_t results_addr = unreserved_l1_base() + 512U;
    constexpr uint32_t kTraceOps = 8U;
    constexpr uint32_t kTotalOps = kTraceOps + 1U;  // plus one op enqueued after the quiesce request
    constexpr uint32_t kFirstValue = 0x10000001U;

    auto& cq = this->device().mesh_command_queue(0);
    auto gate_wl = make_gate_workload(gate_worker, peer_worker, "trace_gate");
    std::vector<distributed::MeshWorkload> op_wls;
    op_wls.reserve(kTraceOps);
    for (uint32_t op = 0; op < kTraceOps; ++op) {
        op_wls.push_back(make_simple_write_workload(
            gate_worker, results_addr + op * 16U, kFirstValue + op, "trace_op" + std::to_string(op)));
    }
    auto late_wl = make_simple_write_workload(
        gate_worker, results_addr + kTraceOps * 16U, kFirstValue + kTraceOps, "trace_late_op");

    // Warm up, then capture a trace of [gate, op0..op7] so the gate holds the replay back mid-trace.
    reset_gate(gate_worker, peer_worker);
    distributed::EnqueueMeshWorkload(cq, gate_wl, /*blocking=*/false);
    for (auto& wl : op_wls) {
        distributed::EnqueueMeshWorkload(cq, wl, /*blocking=*/false);
    }
    ASSERT_TRUE(wait_for_gate_kernel_started(gate_worker)) << "Warmup gate kernel did not start";
    open_gate(gate_worker);
    distributed::Finish(cq);

    distributed::MeshTraceId trace_id = this->device().begin_mesh_trace(cq);
    distributed::EnqueueMeshWorkload(cq, gate_wl, /*blocking=*/false);
    for (auto& wl : op_wls) {
        distributed::EnqueueMeshWorkload(cq, wl, /*blocking=*/false);
    }
    this->device().end_mesh_trace(cq, trace_id);

    reset_gate(gate_worker, peer_worker);
    std::vector<uint32_t> zero_slots(kTotalOps * 4, 0U);
    slow_dispatch::WriteToL1(this->device(), gate_worker, results_addr, zero_slots);

    this->device().replay_mesh_trace(cq, trace_id, /*blocking=*/false);
    this->device().wait_for_thread_pool();
    ASSERT_TRUE(wait_for_gate_kernel_started(gate_worker)) << "Traced gate kernel did not start";

    const auto dispatch_cores = MetalContext::instance().device_manager()->get_virtual_dispatch_cores(chip_id());
    ASSERT_FALSE(dispatch_cores.empty());
    for (const CoreCoord& disp_core : dispatch_cores) {
        write_quiesce_control_virtual(disp_core, dev_msgs::QUIESCE_CTRL_NEXT_OP);
    }

    distributed::EnqueueMeshWorkload(cq, late_wl, /*blocking=*/false);
    this->device().wait_for_thread_pool();

    open_gate(gate_worker);
    for (const CoreCoord& disp_core : dispatch_cores) {
        wait_for_quiesced_virtual(disp_core);
    }

    write_worker_quiesce_control(gate_worker, dev_msgs::QUIESCE_CTRL_NEXT_OP);
    write_worker_quiesce_control(peer_worker, dev_msgs::QUIESCE_CTRL_NEXT_OP);
    wait_for_worker_quiesced(gate_worker);
    wait_for_worker_quiesced(peer_worker);

    expect_gate_writes_landed(chip_id(), this->device().worker_core_from_logical_core(peer_worker));

    std::vector<uint32_t> slot_results(kTotalOps * 4, 0U);
    slow_dispatch::ReadFromL1(
        this->device(), gate_worker, results_addr, slot_results.size() * sizeof(uint32_t), slot_results);
    const uint32_t ran = expect_ran_ops_form_prefix(slot_results, kTotalOps, kFirstValue);
    EXPECT_LE(ran, kTraceOps) << "Op enqueued after the quiesce request ran";
    RecordProperty("trace_ops_run", static_cast<int>(ran));

    this->device().release_mesh_trace(trace_id);
}

TEST_F(QuasarDeviceQuiesceMultiCQFixture, FastDispatchCrossCQEventWaitDoesNotBlockQuiesce) {
    if (this->IsSlowDispatch()) {
        GTEST_SKIP() << "Cross-CQ event quiesce test requires Fast Dispatch (e.g. Quasar RTL simulator)";
    }

    const NodeCoord gate_worker{0, 0};
    const NodeCoord peer_worker{1, 0};
    const uint32_t producer_addr = unreserved_l1_base() + 512U;
    const uint32_t consumer_addr = unreserved_l1_base() + 528U;
    constexpr uint32_t kProducerValue = 0x2C000001U;
    constexpr uint32_t kConsumerValue = 0x2C000002U;

    reset_gate(gate_worker, peer_worker);
    std::vector<uint32_t> zero_slots(8, 0U);
    slow_dispatch::WriteToL1(this->device(), gate_worker, producer_addr, zero_slots);

    auto& cq0 = this->device().mesh_command_queue(0);
    auto& cq1 = this->device().mesh_command_queue(1);
    auto gate_wl = make_gate_workload(gate_worker, peer_worker, "cross_cq_gate");
    auto producer_wl = make_simple_write_workload(gate_worker, producer_addr, kProducerValue, "cross_cq_producer");
    auto consumer_wl = make_simple_write_workload(gate_worker, consumer_addr, kConsumerValue, "cross_cq_consumer");

    // The first record stalls CQ0's prefetcher until the gate kernel completes, so quiesce cuts CQ0 right after it,
    // before the producer and the record CQ1 waits on. CQ1 takes sub-device ownership via enqueue_wait_for_event()
    // and queues consumer_wl on the same worker; quiesce must release the event wait and drop consumer_wl without
    // corrupting gate_worker while gate_wl is still running.
    distributed::EnqueueMeshWorkload(cq0, gate_wl, /*blocking=*/false);
    (void)cq0.enqueue_record_event();
    distributed::EnqueueMeshWorkload(cq0, producer_wl, /*blocking=*/false);
    const distributed::MeshEvent producer_done = cq0.enqueue_record_event();

    const distributed::MeshEvent cq1_reached_wait = cq1.enqueue_record_event_to_host();
    cq1.enqueue_wait_for_event(producer_done);
    distributed::EnqueueMeshWorkload(cq1, consumer_wl, /*blocking=*/false);
    this->device().wait_for_thread_pool();
    distributed::EventSynchronize(cq1_reached_wait);
    ASSERT_TRUE(wait_for_gate_kernel_started(gate_worker)) << "Gate kernel did not signal KERNEL_STARTED_MAGIC";

    const auto dispatch_cores = MetalContext::instance().device_manager()->get_virtual_dispatch_cores(chip_id());
    ASSERT_FALSE(dispatch_cores.empty());
    for (const CoreCoord& disp_core : dispatch_cores) {
        write_quiesce_control_virtual(disp_core, dev_msgs::QUIESCE_CTRL_NEXT_OP);
    }
    open_gate(gate_worker);

    // CQ1's dispatcher is spinning on an event CQ0 will now never record; it must release the wait, drop consumer_wl,
    // and reach its TERMINATE cleanly.
    for (const CoreCoord& disp_core : dispatch_cores) {
        wait_for_quiesced_virtual(disp_core);
    }

    write_worker_quiesce_control(gate_worker, dev_msgs::QUIESCE_CTRL_NEXT_OP);
    write_worker_quiesce_control(peer_worker, dev_msgs::QUIESCE_CTRL_NEXT_OP);
    wait_for_worker_quiesced(gate_worker);
    wait_for_worker_quiesced(peer_worker);

    expect_gate_writes_landed(chip_id(), this->device().worker_core_from_logical_core(peer_worker));
    std::vector<uint32_t> out_slots(8, 0U);
    slow_dispatch::ReadFromL1(
        this->device(), gate_worker, producer_addr, out_slots.size() * sizeof(uint32_t), out_slots);
    EXPECT_EQ(out_slots[0], 0U) << "CQ0 ran past the quiesce cut, so this test did not exercise the event wait";
    EXPECT_EQ(out_slots[4], 0U) << "CQ1 ran consumer_wl past an unfulfilled cross-CQ event wait";
}

TEST_F(QuasarDeviceQuiesceFixture, HostApiQuiescesMidKernelClosesAndReopensCleanly) {
    const NodeCoord src_worker{0, 0};
    const NodeCoord dst_worker{1, 0};
    const ChipId cid = chip_id();
    const CoreCoord dst_virtual = this->device().worker_core_from_logical_core(dst_worker);
    const uint32_t base_l1 = unreserved_l1_base();
    reset_gate(src_worker, dst_worker);

    auto wl = make_gate_workload(src_worker, dst_worker, "host_api_tagged_noc_quiesce");
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), wl, /*blocking=*/false);
    ASSERT_TRUE(wait_for_gate_kernel_started(src_worker)) << "Worker kernel did not signal KERNEL_STARTED_MAGIC";

    // Release the spin gate without advancing simulator cycles or calling Finish() so the kernel is still
    // in-flight when quiesce_for_soft_reset() writes QUIESCE_CTRL_NEXT_OP and begins polling.
    open_gate(src_worker, /*barrier=*/false);

    auto res = experimental::quiesce_for_soft_reset(
        this->device(), experimental::QuiesceOptions{.timeout = std::chrono::seconds{15}});
    EXPECT_TRUE(res.ok());
    EXPECT_EQ(res.status, experimental::QuiesceStatus::Quiesced);
    EXPECT_TRUE(res.unquiesced_cores.empty());

    // MeshDevice must be closed inline by quiesce_for_soft_reset(), and subsequent close() is an idempotent no-op
    // while calling quiesce_for_soft_reset() again on an already-closed MeshDevice fails fast.
    EXPECT_FALSE(this->device().is_initialized());
    EXPECT_TRUE(this->device().close());
    EXPECT_ANY_THROW((void)experimental::quiesce_for_soft_reset(this->device()));

    // Verify all 7 tagged NOC writes (TRIDs 1..7) landed intact before the worker parked.
    expect_gate_writes_landed(cid, dst_virtual);

    // Reopen a fresh MeshDevice in the same process WITHOUT manually calling MetalContext::teardown():
    // QuiescedForSoftReset + force_reinit_ must silently tear down host state, reset cores, relaunch FW,
    // and execute Workload 2 cleanly.
    id_to_device_.clear();
    devices_.clear();
    this->create_devices();
    init_max_dfbs();

    const uint32_t reopen_addr = base_l1 + 512U;
    std::vector<uint32_t> zero_word{0U};
    slow_dispatch::WriteToL1(this->device(), src_worker, reopen_addr, zero_word);
    auto wl2 = make_simple_write_workload(src_worker, reopen_addr, 0xCAFEBEEFU, "post_reopen_workload");
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), wl2, /*blocking=*/true);

    std::vector<uint32_t> reopen_out{0U};
    slow_dispatch::ReadFromL1(this->device(), src_worker, reopen_addr, sizeof(uint32_t), reopen_out);
    EXPECT_EQ(reopen_out[0], 0xCAFEBEEFU);
}

TEST_F(QuasarDeviceQuiesceFixture, HostApiTimesOutOnStuckKernelAndFailsSafely) {
    // Non-positive timeout must fail fast as caller misuse.
    EXPECT_ANY_THROW((void)experimental::quiesce_for_soft_reset(
        this->device(), experimental::QuiesceOptions{.timeout = std::chrono::milliseconds{0}}));

    const NodeCoord src_worker{0, 0};
    const NodeCoord dst_worker{1, 0};
    const ChipId cid = chip_id();
    const CoreCoord src_virtual = this->device().worker_core_from_logical_core(src_worker);
    reset_gate(src_worker, dst_worker);

    auto wl = make_gate_workload(src_worker, dst_worker, "stuck_kernel_timeout_quiesce");
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), wl, /*blocking=*/false);
    ASSERT_TRUE(wait_for_gate_kernel_started(src_worker)) << "Worker kernel did not signal KERNEL_STARTED_MAGIC";

    // Intentionally DO NOT open the gate — src_worker spins indefinitely inside kernel_main(), simulating a
    // deadlocked / infinite-loop workload.
    constexpr auto kShortTimeout = std::chrono::milliseconds{250};
    auto res =
        experimental::quiesce_for_soft_reset(this->device(), experimental::QuiesceOptions{.timeout = kShortTimeout});
    EXPECT_FALSE(res.ok());
    EXPECT_FALSE(static_cast<bool>(res));
    EXPECT_GE(res.elapsed, kShortTimeout);
    ASSERT_FALSE(res.unquiesced_cores.empty());

    if (this->IsSlowDispatch()) {
        EXPECT_EQ(res.status, experimental::QuiesceStatus::TimedOutInWorkers);
        bool found_stuck_worker = false;
        for (const auto& diag : res.unquiesced_cores) {
            if (diag.chip_id == cid && diag.virtual_core == src_virtual) {
                found_stuck_worker = true;
                EXPECT_EQ(diag.core_type, HalProgrammableCoreType::TENSIX);
                EXPECT_EQ(diag.raw_status, dev_msgs::QUIESCE_STATUS_RUNNING);
                EXPECT_EQ(diag.control, dev_msgs::QUIESCE_CTRL_NEXT_OP);
            }
        }
        EXPECT_TRUE(found_stuck_worker) << "Expected stuck worker core " << src_virtual.str() << " in unquiesced_cores";
    } else {
        // Under Fast Dispatch, Phase 1 waits for cq_dispatch to drain in-flight workers before parking, so a
        // deadlocked worker causes Phase 1 to time out on the dispatcher core.
        EXPECT_EQ(res.status, experimental::QuiesceStatus::TimedOutInDispatch);
        const auto dispatch_cores = MetalContext::instance().device_manager()->get_virtual_dispatch_cores(cid);
        const HalProgrammableCoreType expected_dispatch_type =
            MetalContext::instance().rtoptions().get_use_quasar_tensix_dispatch_cores()
                ? HalProgrammableCoreType::TENSIX
                : HalProgrammableCoreType::DISPATCH;
        bool found_blocked_dispatcher = false;
        for (const auto& diag : res.unquiesced_cores) {
            if (diag.chip_id == cid && dispatch_cores.contains(diag.virtual_core)) {
                found_blocked_dispatcher = true;
                EXPECT_EQ(diag.core_type, expected_dispatch_type);
                EXPECT_EQ(diag.raw_status, dev_msgs::QUIESCE_STATUS_RUNNING);
                EXPECT_EQ(diag.control, dev_msgs::QUIESCE_CTRL_NEXT_OP);
            }
        }
        EXPECT_TRUE(found_blocked_dispatcher) << "Expected blocked dispatch core in unquiesced_cores";
    }

    // On timeout, MeshDevice was not closed inline, yet closing it must not hang, and attempting to re-initialize
    // without an external SoC reset must fail fast.
    EXPECT_TRUE(this->device().is_initialized());
    EXPECT_TRUE(this->device().close());
    EXPECT_ANY_THROW(this->create_devices());
    cores_parked_ = true;
}

TEST_F(QuasarDeviceQuiesceFixture, HostApiRejectsLiveSubmeshAndQuiescesAfterRelease) {
    auto submesh = this->devices_.at(0)->create_submesh(distributed::MeshShape(1, 1));
    ASSERT_NE(submesh, nullptr);
    ASSERT_FALSE(this->device().get_submeshes().empty());

    // Reject both the root MeshDevice (while a child submesh is alive) and the submesh itself
    // before stopping any CQ readers or writing any quiesce control words.
    EXPECT_ANY_THROW((void)experimental::quiesce_for_soft_reset(this->device()));
    EXPECT_ANY_THROW((void)experimental::quiesce_for_soft_reset(*submesh));
    EXPECT_TRUE(this->device().is_initialized());

    // Verify normal execution still works after rejected quiesce calls.
    const NodeCoord worker{0, 0};
    const uint32_t addr = this->device().allocator()->get_base_allocator_addr(HalMemType::L1);
    std::vector<uint32_t> zero_word{0U};
    slow_dispatch::WriteToL1(this->device(), worker, addr, zero_word);
    auto wl = make_simple_write_workload(worker, addr, 0x50B3E541U, "after_submesh_reject");
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), wl, /*blocking=*/true);
    std::vector<uint32_t> out{0U};
    slow_dispatch::ReadFromL1(this->device(), worker, addr, sizeof(uint32_t), out);
    EXPECT_EQ(out[0], 0x50B3E541U);

    // Once the child submesh is closed and released, quiesce_for_soft_reset() succeeds cleanly.
    EXPECT_TRUE(submesh->close());
    submesh.reset();
    ASSERT_TRUE(this->device().get_submeshes().empty());

    auto res = experimental::quiesce_for_soft_reset(this->device());
    EXPECT_TRUE(res.ok()) << "status=" << static_cast<int>(res.status);
    EXPECT_FALSE(this->device().is_initialized());
    cores_parked_ = true;
}

TEST(QuasarDeviceQuiesceExplicitEnvTest, ReopensAfterQuiesceWithoutRegisteredEnvContext) {
    if (MetalContext::instance_exists(DEFAULT_CONTEXT_ID)) {
        if (MetalContext::instance().rtoptions().is_simulator_or_emulated()) {
            GTEST_SKIP() << "libttsim permits only one Cluster initialization per process; run "
                            "QuasarDeviceQuiesceExplicitEnvTest.* standalone on simulator";
        }
        MetalContext::destroy_instance(/*check_device_count=*/false, DEFAULT_CONTEXT_ID);
    }

    {
        // Fresh MetalEnv without calling get_system_mesh(): TransitContextGuard creates a mesh-owned
        // MetalContext (destroy_metal_context_instance_on_close_ = true).
        MetalEnv env;
        if (env.get_device_properties().arch() != tt::ARCH::QUASAR) {
            GTEST_SKIP() << "Quasar-only quiesce test";
        }

        auto mesh =
            distributed::MeshDevice::open_mesh_device(env, distributed::MeshDeviceConfig(distributed::MeshShape{1, 1}));
        if (!mesh->impl().metal_context().rtoptions().is_simulator_or_emulated() ||
            mesh->impl().metal_context().get_cluster().get_target_device_type() == tt::TargetDevice::Emule) {
            mesh->close();
            GTEST_SKIP() << "Device quiesce tests run under Quasar RISC-V simulator";
        }

        auto res = experimental::quiesce_for_soft_reset(*mesh);
        ASSERT_TRUE(res.ok()) << "status=" << static_cast<int>(res.status);
        EXPECT_FALSE(mesh->is_initialized());
        mesh.reset();

        // Reopen on the same MetalEnv: must reuse the adopted context and reinitialize cleanly
        // rather than throwing "context_id 0 is already in use".
        auto mesh2 =
            distributed::MeshDevice::open_mesh_device(env, distributed::MeshDeviceConfig(distributed::MeshShape{1, 1}));
        ASSERT_TRUE(mesh2->is_initialized());
        EXPECT_TRUE(mesh2->close());
        mesh2.reset();
    }

    // ~MetalEnv() must have torn down the adopted MetalContext cleanly.
    EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));
}

TEST(QuasarDeviceQuiesceExplicitEnvTest, MeshOwnedContextExplicitCloseThenDestroyIsSafe) {
    // Non-Quasar mock MetalEnv without get_system_mesh(): open_mesh_device creates a mesh-owned
    // MetalContext that close() destroys; ~MeshDevice() then invokes close_impl() a second time
    // and must not dereference the destroyed MetalContext.
    MetalEnv mock_env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    auto mesh = distributed::MeshDevice::open_mesh_device(
        mock_env, distributed::MeshDeviceConfig(distributed::MeshShape{1, 1}));
    const ContextId context_id = mesh->impl().get_context_id();
    ASSERT_TRUE(MetalContext::instance_exists(context_id));

    EXPECT_TRUE(mesh->close());
    EXPECT_FALSE(MetalContext::instance_exists(context_id));

    // Destroying mesh invokes close_impl() again after MetalContext was destroyed.
    mesh.reset();
    EXPECT_FALSE(MetalContext::instance_exists(context_id));
}

TEST_F(QuasarDeviceQuiesceMultiCQFixture, MultiCQConcurrentReadsStopWithoutDeadlockAndDeferPinRelease) {
    if (this->IsSlowDispatch()) {
        GTEST_SKIP() << "Multi-CQ FD reader test requires Fast Dispatch";
    }

    auto& ctx = MetalContext::instance();
    const uint32_t page_size = 1024;
    distributed::DeviceLocalBufferConfig local_cfg{.page_size = page_size, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig global_cfg{.size = page_size};
    auto mesh_buf = distributed::MeshBuffer::create(global_cfg, local_cfg, &this->device());
    std::vector<uint32_t> write_data(page_size / sizeof(uint32_t), 0x12345678U);
    distributed::EnqueueWriteMeshBuffer(this->device().mesh_command_queue(0), mesh_buf, write_data, /*blocking=*/true);

    // Launch a gated kernel on CQ1 so a subsequent non-blocking read on CQ1 blocks CQ1's reader
    // thread while holding the shared FDMeshCommandQueue::reader_thread_pool_mutex_.
    const NodeCoord src_worker{0, 0};
    const NodeCoord dst_worker{1, 0};
    reset_gate(src_worker, dst_worker);
    auto gate_wl = make_gate_workload(src_worker, dst_worker, "multi_cq_reads_gate");
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(1), gate_wl, /*blocking=*/false);
    ASSERT_TRUE(wait_for_gate_kernel_started(src_worker)) << "Gate kernel on CQ1 did not start";

    // Enqueue non-blocking reads on CQ1 first (so CQ1's reader acquires reader_thread_pool_mutex_
    // and blocks waiting on CQ1 completion data), then on CQ0 (so CQ0's reader blocks behind CQ1
    // on reader_thread_pool_mutex_). Track their MemoryPins via custom ref-count callbacks and
    // drop the DistributedHostBuffers so only the CQ readers/queues own the pins.
    auto cq1_storage = std::make_shared<std::vector<uint32_t>>(page_size / sizeof(uint32_t), 0U);
    auto cq0_storage = std::make_shared<std::vector<uint32_t>>(page_size / sizeof(uint32_t), 0U);
    std::atomic<int> cq1_pin_refs{0};
    std::atomic<int> cq0_pin_refs{0};
    std::atomic<bool> cq1_pin_released_after_quiesced{false};
    std::atomic<bool> cq0_pin_released{false};

    {
        MemoryPin cq1_pin(
            [&]() { cq1_pin_refs.fetch_add(1, std::memory_order_acq_rel); },
            [&, storage = cq1_storage]() {
                if (cq1_pin_refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    cq1_pin_released_after_quiesced.store(
                        ctx.quiesce_context_state() == MetalContext::QuiesceContextState::QuiescedForSoftReset,
                        std::memory_order_release);
                }
            });
        HostBuffer hb1(ttsl::Span<uint32_t>(cq1_storage->data(), cq1_storage->size()), std::move(cq1_pin));
        auto dhb1 = DistributedHostBuffer::create(this->device().shape());
        dhb1.emplace_shard(distributed::MeshCoordinate{0, 0}, [&]() { return hb1; });
        this->device().mesh_command_queue(1).enqueue_read(mesh_buf, dhb1, /*shards=*/std::nullopt, /*blocking=*/false);
    }

    // Give CQ1's reader a moment to pop its descriptor and acquire reader_thread_pool_mutex_.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    {
        MemoryPin cq0_pin(
            [&]() { cq0_pin_refs.fetch_add(1, std::memory_order_acq_rel); },
            [&, storage = cq0_storage]() {
                if (cq0_pin_refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    cq0_pin_released.store(true, std::memory_order_release);
                }
            });
        HostBuffer hb0(ttsl::Span<uint32_t>(cq0_storage->data(), cq0_storage->size()), std::move(cq0_pin));
        auto dhb0 = DistributedHostBuffer::create(this->device().shape());
        dhb0.emplace_shard(distributed::MeshCoordinate{0, 0}, [&]() { return hb0; });
        this->device().mesh_command_queue(0).enqueue_read(mesh_buf, dhb0, /*shards=*/std::nullopt, /*blocking=*/false);
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    // Open the gate asynchronously while quiesce runs. If stop_command_queue_readers_for_quiesce()
    // joined CQ0 before signaling CQ1, quiesce would deadlock here.
    std::thread ungate([this, src_worker]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        open_gate(src_worker);
    });

    auto res = experimental::quiesce_for_soft_reset(
        this->device(), experimental::QuiesceOptions{.timeout = std::chrono::seconds(10)});
    ungate.join();

    EXPECT_TRUE(res.ok()) << "status=" << static_cast<int>(res.status);
    EXPECT_FALSE(this->device().is_initialized());
    // CQ1's deferred pin must have been held until QuiescedForSoftReset was set, then released cleanly.
    EXPECT_TRUE(cq1_pin_released_after_quiesced.load(std::memory_order_acquire));
    EXPECT_TRUE(cq0_pin_released.load(std::memory_order_acquire));
    cores_parked_ = true;
}

}  // namespace
}  // namespace tt::tt_metal
