// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"
#include "context/metal_context.hpp"
#include "dispatch/dispatch_engine_cores.hpp"
#include "host_api/temp_quasar_api.hpp"
#include "impl/program/program_impl.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

#include <fmt/ranges.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "llrt/rtoptions.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

using namespace tt;
using namespace tt::tt_metal;

namespace {

// Every kernel in this suite writes a status block into its own L1, slot 0 being a result word.
// Each kernel stamps the result on entry and again on exit, and the host clears the block before
// launch, so the word separates a kernel that never ran (zero) from one that ran and stalled (the
// entry stamp) from one that ran to the end (kComplete) from one whose wait expired (a per-kernel
// failure code naming the step; the codes are documented in each kernel file).
constexpr uint32_t kSlotResult = 0;
constexpr uint32_t kComplete = 0x5A5A0002;

// Slots past the result word in the standard dispatch-engine kernel
// (quasar_dispatch_engine_signal.cpp).
constexpr uint32_t kSlotDoneCount = 1;
constexpr uint32_t kSlotCreditedQuietGroup = 2;
constexpr uint32_t kNumHandshakeDispatchSlots = 3;
constexpr uint32_t kNumHandshakeWorkerSlots = 1;

// Depth of the group register arrays, which both sides carry one of. Group 0 is the idle value on
// the wire, and groups 14 and 15 are the ready tokens of the kernels' initial handshake, leaving
// groups 1..13 to hand out.
constexpr uint32_t kNumAssignableGroups = 13;

constexpr uint32_t kGroupId = 1;
// A timeout, not a wait: every loop exits as soon as its signal lands, so this is spent only on a
// failure, where it buys a readable status word instead of a hang.
constexpr uint32_t kPollIterations = 70000;
// Length of the windows in which a kernel asserts that nothing appears. These have no early exit,
// so they run to the end and set how long the suite takes. A window that closes too early does
// not fail, it passes without testing.
constexpr uint32_t kSilenceIterations = 8000;

std::vector<CoreCoord> all_dispatch_engine_cores(distributed::MeshDevice& mesh_device) {
    const auto device_id = mesh_device.get_device_ids()[0];
    return detail::get_quasar_soc_dispatch_engine_logical_cores(
        MetalContext::instance().get_cluster().get_soc_desc(device_id));
}

std::string fds_tests_skip_reason(const distributed::MeshDevice& mesh_device) {
    if (!MetalContext::instance().rtoptions().is_simulator_or_emulated()) {
        return "This test can only be run under the simulator or emulator. "
               "Set TT_METAL_SIMULATOR or TT_METAL_EMULE_MODE=1.";
    }
    if (MetalContext::instance().rtoptions().get_fast_dispatch()) {
        return "This test can only run in slow dispatch mode. Set TT_METAL_SLOW_DISPATCH_MODE=1.";
    }
    if (MetalContext::instance().rtoptions().get_use_quasar_tensix_dispatch_cores()) {
        return "This test requires dispatch engines. Unset TT_METAL_TENSIX_DISPATCH_CORES.";
    }
    if (detail::sd_cq_kernel_tests_should_skip(mesh_device)) {
        return "No dispatch engines detected.";
    }
    return {};
}

bool are_group_status_registers_sticky() {
    const auto ip_variant = MetalContext::instance().get_cluster().get_quasar_ip_variant();
    return ip_variant != IpVariant::GRENDEL;
}

std::string fds_kernel_path(const std::string& kernel_name) {
    return OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/misc/fds/" + kernel_name;
}

const CoreRangeSet kSingleWorkerCore(CoreRange({0, 0}, {0, 0}));

// One group's worth of workers. Each set is launched with its own group id.
struct WorkerSet {
    CoreRangeSet cores;
    uint32_t group_id = kGroupId;
};

struct WorkerReport {
    CoreCoord core;
    uint32_t group_id = 0;
    std::vector<uint32_t> status;

    bool ran() const { return status[kSlotResult] != 0; }
    bool saw_own_go() const { return status[kSlotResult] == kComplete; }
    uint32_t result_word() const { return status[kSlotResult]; }
};

struct HandshakeResult {
    CoreCoord dispatch_core;
    std::vector<uint32_t> dispatch_status;
    std::vector<WorkerReport> workers;

    bool dispatch_ran() const { return dispatch_status[kSlotResult] != 0; }
    bool collected_all_dones() const { return dispatch_status[kSlotResult] == kComplete; }
    uint32_t result_word() const { return dispatch_status[kSlotResult]; }
    uint32_t done_count() const { return dispatch_status[kSlotDoneCount]; }
    uint32_t credited_quiet_group() const { return dispatch_status[kSlotCreditedQuietGroup]; }
};

std::vector<uint32_t> read_status(
    distributed::MeshDevice& mesh_device,
    const CoreCoord& core,
    uint32_t addr,
    uint32_t num_words,
    CoreType core_type) {
    const auto device_id = mesh_device.get_device_ids()[0];
    const CoreCoord virtual_core = mesh_device.virtual_core_from_logical_core(core, core_type);
    return MetalContext::instance().get_cluster().read_core(
        device_id, virtual_core, addr, num_words * sizeof(uint32_t));
}

struct CoreStatus {
    CoreCoord core;
    std::vector<uint32_t> status;
};

struct FdsProgramResult {
    std::vector<CoreStatus> dispatch;
    std::vector<CoreStatus> workers;
};

// One instantiation of the worker kernel: the cores to run it on and the arguments they run with.
// Several are needed only when one program must give different groups different arguments.
struct WorkerGroup {
    CoreRangeSet cores;
    std::unordered_map<std::string, uint32_t> args;
};

// What one epoch of this suite launches. The l1_address arguments are filled in by the launcher, so
// no caller states them.
struct FdsProgram {
    std::vector<CoreCoord> dispatch_cores;
    std::string dispatch_kernel;
    std::unordered_map<std::string, uint32_t> dispatch_args;
    uint32_t num_dispatch_slots = 1;
    std::string worker_kernel;
    std::vector<WorkerGroup> worker_groups;
    uint32_t num_worker_slots = 1;
};

// Runs one epoch: the named kernel on each dispatch engine, the named kernel on each worker group,
// status blocks cleared before launch and read back after. One data movement core per node: a node
// has a single FDS register block shared by all of its data movement cores, so two cores on one
// node would overwrite each other's configuration and consume each other's status.
FdsProgramResult run_fds_program(distributed::MeshDevice& mesh_device, FdsProgram spec) {
    const Hal& hal = MetalContext::instance().hal();
    const uint32_t dispatch_l1 =
        hal.get_dev_addr(HalProgrammableCoreType::DISPATCH, HalL1MemAddrType::DEFAULT_UNRESERVED);
    const uint32_t worker_l1 = hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    spec.dispatch_args["l1_address"] = dispatch_l1;

    std::vector<uint32_t> cleared_dispatch(spec.num_dispatch_slots, 0);
    std::vector<uint32_t> cleared_worker(spec.num_worker_slots, 0);

    Program program = CreateProgram(mesh_device);
    for (const CoreCoord& core : spec.dispatch_cores) {
        slow_dispatch::WriteToL1(mesh_device, core, dispatch_l1, cleared_dispatch, CoreType::DISPATCH);
        detail::CreateDispatchEngineKernel(
            program,
            spec.dispatch_kernel,
            core,
            experimental::quasar::QuasarDataMovementConfig{
                .num_threads_per_cluster = 1, .named_compile_args = spec.dispatch_args});
    }

    std::vector<CoreCoord> worker_cores;
    for (WorkerGroup& group : spec.worker_groups) {
        group.args["l1_address"] = worker_l1;
        for (const CoreCoord& core : corerange_to_cores(group.cores)) {
            slow_dispatch::WriteToL1(mesh_device, core, worker_l1, cleared_worker, CoreType::WORKER);
            worker_cores.push_back(core);
        }
        experimental::quasar::CreateKernel(
            program,
            spec.worker_kernel,
            group.cores,
            experimental::quasar::QuasarDataMovementConfig{
                .num_threads_per_cluster = 1, .named_compile_args = group.args});
    }

    LaunchProgram(mesh_device, std::move(program));
    const auto device_id = mesh_device.get_device_ids()[0];
    MetalContext::instance().get_cluster().l1_barrier(device_id);

    FdsProgramResult result;
    for (const CoreCoord& core : spec.dispatch_cores) {
        result.dispatch.push_back(
            CoreStatus{core, read_status(mesh_device, core, dispatch_l1, spec.num_dispatch_slots, CoreType::DISPATCH)});
    }
    for (const CoreCoord& core : worker_cores) {
        result.workers.push_back(
            CoreStatus{core, read_status(mesh_device, core, worker_l1, spec.num_worker_slots, CoreType::WORKER)});
    }
    return result;
}

// Runs one epoch of the handshake on the named dispatch engine. The engine sends a go for
// signalled_group only and waits for a done from every worker in that group; each worker waits for
// its own group's go and answers. Every other group named by worker_sets is configured on the
// dispatch side but never signalled, so its done count is evidence about leakage between groups.
HandshakeResult run_handshake(
    distributed::MeshDevice& mesh_device,
    const CoreCoord& dispatch_core,
    const std::vector<WorkerSet>& worker_sets,
    uint32_t signalled_group) {
    // Only the signalled group's workers can answer, so only they count towards the wait; every
    // worker, whatever its group, signals ready and so gates the go.
    uint32_t done_threshold = 0;
    uint32_t num_workers = 0;
    uint32_t quiet_group_mask = 0;
    std::vector<WorkerGroup> worker_groups;
    worker_groups.reserve(worker_sets.size());
    for (const WorkerSet& set : worker_sets) {
        const uint32_t set_size = set.cores.num_cores();
        num_workers += set_size;
        if (set.group_id == signalled_group) {
            done_threshold += set_size;
        } else {
            quiet_group_mask |= 1u << set.group_id;
        }
        worker_groups.push_back(WorkerGroup{
            .cores = set.cores, .args = {{"group_id", set.group_id}, {"poll_iterations", kPollIterations}}});
    }

    const FdsProgramResult program_result = run_fds_program(
        mesh_device,
        FdsProgram{
            .dispatch_cores = {dispatch_core},
            .dispatch_kernel = fds_kernel_path("quasar_dispatch_engine_signal.cpp"),
            .dispatch_args =
                {{"group_id", signalled_group},
                 {"done_threshold", done_threshold},
                 {"num_workers", num_workers},
                 {"quiet_group_mask", quiet_group_mask},
                 {"poll_iterations", kPollIterations}},
            .num_dispatch_slots = kNumHandshakeDispatchSlots,
            .worker_kernel = fds_kernel_path("quasar_fds_worker_signal.cpp"),
            .worker_groups = std::move(worker_groups),
            .num_worker_slots = kNumHandshakeWorkerSlots});

    // The launcher reports workers in the order it created them, which is the order of worker_sets,
    // so the group each core belongs to is recovered by walking the sets the same way.
    HandshakeResult result;
    result.dispatch_core = dispatch_core;
    result.dispatch_status = program_result.dispatch[0].status;
    size_t worker_index = 0;
    for (const WorkerSet& set : worker_sets) {
        for (uint32_t i = 0; i < set.cores.num_cores(); i++, worker_index++) {
            const CoreStatus& reported = program_result.workers[worker_index];
            result.workers.push_back(
                WorkerReport{.core = reported.core, .group_id = set.group_id, .status = reported.status});
        }
    }
    return result;
}

// Names what each side ended up seeing, so a partial result is readable without a rerun.
void log_handshake(const HandshakeResult& result) {
    for (const WorkerReport& worker : result.workers) {
        log_info(
            tt::LogTest,
            "worker core {} group {}: result={:#x}",
            worker.core.str(),
            worker.group_id,
            worker.result_word());
    }
    log_info(
        tt::LogTest,
        "dispatch core {}: result={:#x} done count={} credited quiet group={}",
        result.dispatch_core.str(),
        result.result_word(),
        result.done_count(),
        result.credited_quiet_group());
}

void log_fds_program(const FdsProgramResult& result) {
    for (const CoreStatus& reported : result.dispatch) {
        log_info(tt::LogTest, "dispatch core {}: status={:#x}", reported.core.str(), fmt::join(reported.status, " "));
    }
    for (const CoreStatus& reported : result.workers) {
        log_info(tt::LogTest, "worker core {}: status={:#x}", reported.core.str(), fmt::join(reported.status, " "));
    }
}

}  // namespace

class QuasarFdsFixture : public QuasarMeshDeviceSingleCardFixture {
protected:
    void SetUp() override {
        QuasarMeshDeviceSingleCardFixture::SetUp();
        if (IsSkipped()) {
            return;
        }
        if (const std::string reason = fds_tests_skip_reason(this->device()); !reason.empty()) {
            GTEST_SKIP() << reason;
        }
    }

    CoreRangeSet full_worker_grid() {
        const CoreCoord worker_grid = this->device().compute_with_storage_grid_size();
        return CoreRangeSet(CoreRange({0, 0}, {worker_grid.x - 1, worker_grid.y - 1}));
    }
};

// Drives the Quasar FDS sideband end to end between each dispatch engine and one worker: the
// dispatch engine kernel writes L1, sends a go signal and waits for the worker's done signal; the
// worker kernel waits for the go and answers with done. Every engine on the chip takes its turn,
// because a sideband that works from one engine says nothing about the others: each engine reaches
// a worker over its own set of wires.
//
// Engines take turns rather than signalling together. A worker answers a group with a single done,
// so two engines signalling the same group at once would produce one done with nothing to say which
// engine's go released it.
TEST_F(QuasarFdsFixture, DispatchEngineSingleWorker) {
    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const HandshakeResult result =
            run_handshake(this->device(), dispatch_core, {WorkerSet{.cores = kSingleWorkerCore}}, kGroupId);
        log_handshake(result);

        if (!result.dispatch_ran()) {
            ADD_FAILURE() << "dispatch engine kernel did not run";
            continue;
        }
        if (!result.workers[0].ran()) {
            ADD_FAILURE() << "worker kernel did not run";
            continue;
        }

        EXPECT_TRUE(result.workers[0].saw_own_go()) << "worker never observed the go signal";
        EXPECT_TRUE(result.collected_all_dones()) << "dispatch engine never observed the worker's done signal";
    }
}

// The same handshake fanned out to every worker node the device offers, repeated for every dispatch
// engine on the chip, which is what a real worker-completion path has to do. One worker cannot
// distinguish a correct implementation from a wrong one: a go aimed at the wrong lane, a mask
// covering more lanes than exist, or a done count that stops at the first arrival all still pass
// with a single worker. Here the dispatch engine must accumulate one done per node before its wait
// is satisfied, which also proves each node lands on its own lane: a live count of N is a popcount
// over N distinct captured registers.
TEST_F(QuasarFdsFixture, DispatchEngineAllWorkers) {
    const CoreRangeSet worker_cores = full_worker_grid();
    const uint32_t num_workers = worker_cores.num_cores();
    if (num_workers < 2) {
        GTEST_SKIP() << "Test requires at least two worker nodes";
    }

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const HandshakeResult result =
            run_handshake(this->device(), dispatch_core, {WorkerSet{.cores = worker_cores}}, kGroupId);
        log_handshake(result);

        if (!result.dispatch_ran()) {
            ADD_FAILURE() << "dispatch engine kernel did not run";
            continue;
        }

        for (const WorkerReport& worker : result.workers) {
            if (!worker.ran()) {
                ADD_FAILURE() << "worker kernel did not run on core " << worker.core.str();
                continue;
            }
            EXPECT_TRUE(worker.saw_own_go())
                << "worker on core " << worker.core.str() << " never observed the go signal";
        }

        EXPECT_TRUE(result.collected_all_dones())
            << "dispatch engine collected " << result.done_count() << " of " << num_workers << " worker done signals";
    }
}

// Confirms that a go addressed to one group reaches only that group's workers: a launch for one
// group must not release the workers of another.
//
// As many disjoint worker sets are formed as there are assignable groups, because a group filter
// that admits one wrong group need not admit every wrong group: the fewer groups compete, the less
// a passing run says.
//
// The dispatch side carries the discriminating check: no quiet group's done count may leave zero
// while the signalled group's reaches its full total, which exercises the per-group count decode
// (and only because the quiet groups are given a full enable mask — an unconfigured group counts
// nothing, whatever leaks). The worker side also asserts that quiet nodes never observe a go for
// their own group, but each engine drives a single value that workers decode themselves, so that
// direction can only fail if go delivery is rebuilt outright; it is insurance, not the test.
TEST_F(QuasarFdsFixture, DispatchEngineGroupIsolation) {
    // The initial handshake gates the go on every worker's ready token, all carried in one 32-lane
    // status word, so even split into groups this test cannot cover more nodes than lanes.
    const CoreRangeSet all_workers = full_worker_grid();
    const uint32_t num_workers = all_workers.num_cores();
    if (num_workers < 2) {
        GTEST_SKIP() << "Test requires at least two worker nodes";
    }

    const uint32_t num_groups = std::min(num_workers, kNumAssignableGroups);

    // Cut the flat list of worker nodes into that many runs, as evenly as the count divides, the
    // first signalled and the rest not. Splitting the list rather than a grid axis keeps this
    // correct for a grid of any shape.
    std::vector<WorkerSet> worker_sets;
    worker_sets.reserve(num_groups);
    for (uint32_t group_index = 0; group_index < num_groups; group_index++) {
        const uint32_t first_worker = num_workers * group_index / num_groups;
        const uint32_t last_worker = num_workers * (group_index + 1) / num_groups - 1;
        worker_sets.push_back(WorkerSet{
            .cores = select_from_corerangeset(all_workers, first_worker, last_worker),
            .group_id = kGroupId + group_index});
    }
    const uint32_t signalled_workers = worker_sets[0].cores.num_cores();

    // The group filter belongs to each engine's own configuration, so isolation has to hold from
    // whichever engine sends the go, not only from the first one.
    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const HandshakeResult result = run_handshake(this->device(), dispatch_core, worker_sets, kGroupId);
        log_handshake(result);

        if (!result.dispatch_ran()) {
            ADD_FAILURE() << "dispatch engine kernel did not run";
            continue;
        }

        for (const WorkerReport& worker : result.workers) {
            if (!worker.ran()) {
                ADD_FAILURE() << "worker kernel did not run on core " << worker.core.str();
                continue;
            }
            if (worker.group_id == kGroupId) {
                EXPECT_TRUE(worker.saw_own_go()) << "worker on core " << worker.core.str() << " in signalled group "
                                                 << kGroupId << " never observed its go signal";
                continue;
            }
            EXPECT_FALSE(worker.saw_own_go()) << "worker on core " << worker.core.str() << " accepted a go for group "
                                              << worker.group_id << ", which was never signalled";
        }

        EXPECT_EQ(result.credited_quiet_group(), 0u)
            << "group " << result.credited_quiet_group()
            << " was configured but never signalled, and was credited a done signal anyway";
        EXPECT_TRUE(result.collected_all_dones()) << "dispatch engine collected " << result.done_count() << " of "
                                                  << signalled_workers << " done signals from group " << kGroupId;
    }
}

// Several consecutive go/done rounds on the same group in one program, which is the re-signalling
// path a real launch sequence exercises and the single-round tests never do. Capture is
// change-triggered, so the protocol's clearing discipline — the engine dropping its go to zero
// between rounds, each worker dropping its done — is exactly what makes round N+1 observable. A
// capture that never re-arms after the intervening zero passes round one and fails round two, and
// a count that accumulated instead of falling fails round one's teardown. A model that simply
// followed the wire level passes here; DispatchEngineCaptureIsChangeTriggered is what catches it.
TEST_F(QuasarFdsFixture, DispatchEngineConsecutivePhases) {
    constexpr uint32_t kNumPhases = 3;
    // Slots and result codes of quasar_fds_phases_dispatch.cpp / quasar_fds_phases_worker.cpp.
    constexpr uint32_t kSlotPhasesDone = 1;
    constexpr uint32_t kNumSlots = 2;

    const CoreRangeSet workers = full_worker_grid();

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_phases_dispatch.cpp"),
                .dispatch_args =
                    {{"group_id", kGroupId},
                     {"done_threshold", workers.num_cores()},
                     {"num_phases", kNumPhases},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumSlots,
                .worker_kernel = fds_kernel_path("quasar_fds_phases_worker.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = workers,
                    .args =
                        {{"group_id", kGroupId}, {"num_phases", kNumPhases}, {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumSlots});
        log_fds_program(result);

        const std::vector<uint32_t>& dispatch_status = result.dispatch[0].status;
        EXPECT_EQ(dispatch_status[kSlotResult], kComplete)
            << "dispatch engine completed " << dispatch_status[kSlotPhasesDone] << " of " << kNumPhases << " phases";
        for (const CoreStatus& worker : result.workers) {
            EXPECT_EQ(worker.status[kSlotResult], kComplete)
                << "worker on core " << worker.core.str() << " completed " << worker.status[kSlotPhasesDone] << " of "
                << kNumPhases << " phases";
        }
    }
}

// The decisive capture-semantics case: a software clear of an input register sticks while the
// sender holds its value, a rewrite of the identical value is not recaptured, and a change through
// zero is. A model that latched the level, or re-triggered on the write rather than on the wire
// changing, fails a different one of the three steps, and the worker's result word names which.
TEST_F(QuasarFdsFixture, DispatchEngineCaptureIsChangeTriggered) {
    // Slots of quasar_fds_capture_worker.cpp; the dispatch side carries only the result word.
    constexpr uint32_t kSlotObservedValue = 1;
    constexpr uint32_t kNumWorkerSlots = 2;

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_capture_dispatch.cpp"),
                .dispatch_args = {{"group_id", kGroupId}, {"poll_iterations", kPollIterations}},
                .worker_kernel = fds_kernel_path("quasar_fds_capture_worker.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = kSingleWorkerCore,
                    .args =
                        {{"group_id", kGroupId},
                         {"silence_iterations", kSilenceIterations},
                         {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumWorkerSlots});
        log_fds_program(result);

        EXPECT_EQ(result.dispatch[0].status[kSlotResult], kComplete);
        const std::vector<uint32_t>& worker_status = result.workers[0].status;
        EXPECT_EQ(worker_status[kSlotResult], kComplete)
            << "value observed during a silence window: " << worker_status[kSlotObservedValue];
    }
}

// Status, count and the interrupt are recomputed from the input registers every cycle; nothing
// accumulates. The dispatch-side kernel asserts the three observable consequences: the enable mask
// filters counting but never status, the count falls back to zero when the input registers are
// cleared under held senders, and, where group status is live, group 0's status is nothing but the
// map of idle lanes.
TEST_F(QuasarFdsFixture, DispatchEngineCountIsDerived) {
    // Slots of quasar_fds_derived_count_dispatch.cpp.
    constexpr uint32_t kSlotCountUnderEmptyEnable = 1;
    constexpr uint32_t kSlotStatusAfterClear = 2;
    constexpr uint32_t kSlotIdleStatus = 3;
    constexpr uint32_t kNumSlots = 4;

    const CoreRangeSet workers = full_worker_grid();

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_derived_count_dispatch.cpp"),
                .dispatch_args =
                    {{"group_id", kGroupId},
                     {"num_workers", workers.num_cores()},
                     {"silence_iterations", kSilenceIterations},
                     {"poll_iterations", kPollIterations},
                     {"group_status_is_live", static_cast<uint32_t>(!are_group_status_registers_sticky())}},
                .num_dispatch_slots = kNumSlots,
                .worker_kernel = fds_kernel_path("quasar_fds_worker_signal.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = workers, .args = {{"group_id", kGroupId}, {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumHandshakeWorkerSlots});
        log_fds_program(result);

        const std::vector<uint32_t>& dispatch_status = result.dispatch[0].status;
        EXPECT_EQ(dispatch_status[kSlotResult], kComplete)
            << "count under empty enable=" << dispatch_status[kSlotCountUnderEmptyEnable] << " status after clear=0x"
            << std::hex << dispatch_status[kSlotStatusAfterClear] << " idle status=0x"
            << dispatch_status[kSlotIdleStatus];
        for (const CoreStatus& worker : result.workers) {
            EXPECT_EQ(worker.status[kSlotResult], kComplete) << "worker on core " << worker.core.str();
        }
    }
}

// Every dispatch engine signals the same group at once, and one worker refuses to answer until its
// own group status shows every engine's go held simultaneously. This is the only test of the
// worker-side group decode across its input lanes — the standard worker polls raw registers with a
// threshold of one. The simultaneity requirement proves the lanes do not collapse onto one
// register; it cannot prove full independence, since one engine's go mirrored onto every lane
// would pass just the same.
TEST_F(QuasarFdsFixture, DispatchEngineConcurrentEngines) {
    const std::vector<CoreCoord> engines = all_dispatch_engine_cores(this->device());
    if (engines.size() < 2) {
        GTEST_SKIP() << "Test requires at least two dispatch engines";
    }

    // Slots of quasar_fds_aggregate_worker.cpp; the dispatch side is the standard handshake kernel.
    constexpr uint32_t kSlotStatusMask = 1;
    constexpr uint32_t kNumWorkerSlots = 2;
    constexpr uint32_t kDonesPerEngine = 1;

    const FdsProgramResult result = run_fds_program(
        this->device(),
        FdsProgram{
            .dispatch_cores = engines,
            .dispatch_kernel = fds_kernel_path("quasar_dispatch_engine_signal.cpp"),
            .dispatch_args =
                {{"group_id", kGroupId},
                 {"done_threshold", kDonesPerEngine},
                 {"num_workers", kDonesPerEngine},
                 {"quiet_group_mask", 0},
                 {"poll_iterations", kPollIterations}},
            .num_dispatch_slots = kNumHandshakeDispatchSlots,
            .worker_kernel = fds_kernel_path("quasar_fds_aggregate_worker.cpp"),
            .worker_groups = {WorkerGroup{
                .cores = kSingleWorkerCore,
                .args =
                    {{"group_id", kGroupId},
                     {"num_engines", static_cast<uint32_t>(engines.size())},
                     {"poll_iterations", kPollIterations}}}},
            .num_worker_slots = kNumWorkerSlots});
    log_fds_program(result);

    for (const CoreStatus& engine : result.dispatch) {
        EXPECT_EQ(engine.status[kSlotResult], kComplete)
            << "dispatch engine " << engine.core.str() << " never observed the worker's done signal";
    }
    const std::vector<uint32_t>& worker_status = result.workers[0].status;
    EXPECT_EQ(worker_status[kSlotResult], kComplete)
        << "worker observed go lanes 0x" << std::hex << worker_status[kSlotStatusMask] << " and needed " << std::dec
        << engines.size() << " held at once";
}

// The de-glitch filter passes a value held stable, at a long threshold and at the specification's
// floor threshold of 7. That is all the architecture promises: a value held for the threshold plus
// a small fixed slack is captured. Nothing is promised about a shorter pulse being lost, so nothing
// here checks it. Every other test runs with the filter off, so this is the only case where the
// threshold register's value matters at all.
TEST_F(QuasarFdsFixture, DispatchEngineDeglitchFilter) {
    // Far above the couple of cycles a write lives on the wire, far below the wait budgets.
    constexpr uint32_t kLongFilter = 5000;
    // The specification's minimum, set by wire-skew analysis.
    constexpr uint32_t kFloorFilter = 7;
    // Slots of quasar_fds_filter_worker.cpp; the dispatch side carries only the result word.
    constexpr uint32_t kNumWorkerSlots = 1;

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_filter_dispatch.cpp"),
                .dispatch_args = {{"poll_iterations", kPollIterations}},
                .worker_kernel = fds_kernel_path("quasar_fds_filter_worker.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = kSingleWorkerCore,
                    .args =
                        {{"long_filter", kLongFilter},
                         {"floor_filter", kFloorFilter},
                         {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumWorkerSlots});
        log_fds_program(result);

        EXPECT_EQ(result.dispatch[0].status[kSlotResult], kComplete);
        EXPECT_EQ(result.workers[0].status[kSlotResult], kComplete);
    }
}

// Worker-side auto dispatch, the mode the specification's programming rules assume workers use for
// their dones: a done write is diverted into the queue rather than the output register — the stale
// register readback is the architected signature of the queued path — and the queued value is
// released onto the wire and reaches the engine. That the released value also holds after the
// queue drains is part of the architecture but not asserted here: the engine's captured input
// cannot tell a held wire from a pulse.
TEST_F(QuasarFdsFixture, DispatchEngineAutoDispatchDone) {
    // Release interval of the worker's queue, in its core cycles. Nothing here paces more than one
    // value, so it only needs to be sane.
    constexpr uint32_t kAutoDispatchCycles = 64;
    // Slots of quasar_fds_auto_done_worker.cpp; the dispatch side carries only the result word.
    constexpr uint32_t kSlotDoneReadback = 1;
    constexpr uint32_t kNumWorkerSlots = 2;

    // A distinct group id per engine, as insurance: the same worker core serves every iteration,
    // and if the queue's last released value survived the teardown it would satisfy the next
    // engine the moment the worker re-enables its queue — before it writes a done — and the
    // register readback cannot tell that apart, since zero is the correct answer either way.
    // Distinct ids keep any leftover unable to satisfy the wait, so each engine's pass requires a
    // done that really travelled through the queue. The kernels' static_assert against the ready
    // tokens bounds the range.
    uint32_t group_id = kGroupId;
    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str() + " group " + std::to_string(group_id));
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_auto_done_dispatch.cpp"),
                .dispatch_args = {{"group_id", group_id}, {"poll_iterations", kPollIterations}},
                .worker_kernel = fds_kernel_path("quasar_fds_auto_done_worker.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = kSingleWorkerCore,
                    .args =
                        {{"group_id", group_id},
                         {"auto_dispatch_cycles", kAutoDispatchCycles},
                         {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumWorkerSlots});
        log_fds_program(result);

        EXPECT_EQ(result.dispatch[0].status[kSlotResult], kComplete)
            << "dispatch engine never observed the queued done";
        const std::vector<uint32_t>& worker_status = result.workers[0].status;
        EXPECT_EQ(worker_status[kSlotResult], kComplete)
            << "output register readback after the queued done: " << worker_status[kSlotDoneReadback];
        group_id++;
    }
}

// Auto dispatch ordering on the engine's four-deep queue: six go values written back to back,
// counting upwards so every release is a change and every value is unique. The engine waits out
// the queue-full flag before each write rather than writing into a full queue. Queued values leave
// in order, so the worker's captures are burst values in increasing order, ending with the last.
// Which values it sees in between depends on its polling, since a capture replaces the one before;
// nothing is promised about the queue ever filling, so neither is checked. Releases are at least
// kAutoDispatchCycles + 1 engine cycles apart, so the last cannot reach the worker sooner than
// (kBurstLength - 1) times that after the first write; nothing bounds how late it can be.
TEST_F(QuasarFdsFixture, DispatchEngineAutoDispatchPacing) {
    constexpr uint32_t kBurstLength = 6;
    // Release interval in engine core cycles: far above the burst's write time, so the burst can
    // outrun it.
    constexpr uint32_t kAutoDispatchCycles = 8192;
    // Slots of quasar_fds_auto_pacing_dispatch.cpp.
    constexpr uint32_t kSlotElapsedCycles = 1;
    constexpr uint32_t kNumDispatchSlots = 2;
    constexpr uint32_t kMinElapsedCycles = (kBurstLength - 1) * (kAutoDispatchCycles + 1);
    // Slots of quasar_fds_record_worker.cpp and the burst values, mirrored from it.
    constexpr uint32_t kSlotRecordedCount = 1;
    constexpr uint32_t kSlotFirstValue = 2;
    constexpr uint32_t kBurstValueBase = 2;

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_auto_pacing_dispatch.cpp"),
                .dispatch_args =
                    {{"burst_length", kBurstLength},
                     {"auto_dispatch_cycles", kAutoDispatchCycles},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumDispatchSlots,
                .worker_kernel = fds_kernel_path("quasar_fds_record_worker.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = kSingleWorkerCore,
                    .args = {{"burst_length", kBurstLength}, {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kSlotFirstValue + kBurstLength});
        log_fds_program(result);

        EXPECT_EQ(result.dispatch[0].status[kSlotResult], kComplete);
        EXPECT_GE(result.dispatch[0].status[kSlotElapsedCycles], kMinElapsedCycles)
            << "the burst reached the worker faster than the pacing allows";

        const std::vector<uint32_t>& worker_status = result.workers[0].status;
        EXPECT_EQ(worker_status[kSlotResult], kComplete) << "worker never saw the last burst value";
        const uint32_t recorded = worker_status[kSlotRecordedCount];
        ASSERT_GE(recorded, 1u);
        ASSERT_LE(recorded, kBurstLength);
        for (uint32_t i = 0; i < recorded; i++) {
            const uint32_t value = worker_status[kSlotFirstValue + i];
            EXPECT_GE(value, kBurstValueBase) << "value " << i << " is not a burst value";
            EXPECT_LT(value, kBurstValueBase + kBurstLength) << "value " << i << " is not a burst value";
            if (i > 0) {
                EXPECT_GT(value, worker_status[kSlotFirstValue + i - 1]) << "value " << i << " arrived out of order";
            }
        }
        EXPECT_EQ(worker_status[kSlotFirstValue + recorded - 1], kBurstValueBase + kBurstLength - 1)
            << "the last value recorded is not the last of the burst";
    }
}

// The auto dispatch trigger compares the full untruncated write address, while ordinary register
// decode uses only the low nine bits — the one place the OFFSET-form and ADDR-form register macros
// do not alias. An outbox programmed with the OFFSET form silently delivers nothing
// against the ADDR-form write the shipped fds_go issues; the matching ADDR form delivers. A model
// that truncated the comparison would deliver in both cases and hide the shipped hazard.
TEST_F(QuasarFdsFixture, DispatchEngineAutoDispatchOutboxMismatch) {
    constexpr uint32_t kAutoDispatchCycles = 64;
    // Slots of quasar_fds_outbox_mismatch_worker.cpp; the dispatch side carries only the result
    // word.
    constexpr uint32_t kSlotObservedValue = 1;
    constexpr uint32_t kNumWorkerSlots = 2;
    // fds_outbox::kFormsAlias in quasar_fds_common.h.
    constexpr uint32_t kFormsAlias = 0x5A5A0062;

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_outbox_mismatch_dispatch.cpp"),
                .dispatch_args = {{"auto_dispatch_cycles", kAutoDispatchCycles}, {"poll_iterations", kPollIterations}},
                .worker_kernel = fds_kernel_path("quasar_fds_outbox_mismatch_worker.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = kSingleWorkerCore,
                    .args = {{"silence_iterations", kSilenceIterations}, {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumWorkerSlots});
        log_fds_program(result);

        if (result.dispatch[0].status[kSlotResult] == kFormsAlias) {
            GTEST_SKIP() << "The OFFSET and ADDR forms are the same address";
        }
        EXPECT_EQ(result.dispatch[0].status[kSlotResult], kComplete);
        const std::vector<uint32_t>& worker_status = result.workers[0].status;
        EXPECT_EQ(worker_status[kSlotResult], kComplete)
            << "value observed on the wire: " << worker_status[kSlotObservedValue];
    }
}

// An FDS done-threshold level reaches every dispatch engine as one machine external interrupt,
// names the configured group at the PLIC, and stays quiet after the handler clears its inputs.
TEST_F(QuasarFdsFixture, DispatchEngineInterruptOnDoneThreshold) {
    // Slots of quasar_fds_interrupt_dispatch.cpp.
    constexpr uint32_t kSlotInterruptCount = 1;
    constexpr uint32_t kSlotClaimedSource = 2;
    constexpr uint32_t kSlotMcauseLow = 3;
    constexpr uint32_t kSlotHartId = 4;
    constexpr uint32_t kNumDispatchSlots = 5;

    const CoreRangeSet workers = full_worker_grid();

    uint32_t group_id = kGroupId;
    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str() + " group " + std::to_string(group_id));
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_interrupt_dispatch.cpp"),
                .dispatch_args =
                    {{"group_id", group_id},
                     {"done_threshold", workers.num_cores()},
                     {"num_workers", workers.num_cores()},
                     {"silence_iterations", kSilenceIterations},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumDispatchSlots,
                .worker_kernel = fds_kernel_path("quasar_fds_worker_signal.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = workers, .args = {{"group_id", group_id}, {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumHandshakeWorkerSlots});
        log_fds_program(result);

        const std::vector<uint32_t>& dispatch_status = result.dispatch[0].status;
        EXPECT_EQ(dispatch_status[kSlotResult], kComplete)
            << "interrupt count=" << dispatch_status[kSlotInterruptCount]
            << " claimed source=" << dispatch_status[kSlotClaimedSource]
            << " mcause low=" << dispatch_status[kSlotMcauseLow] << " hart=" << dispatch_status[kSlotHartId];
        EXPECT_EQ(dispatch_status[kSlotInterruptCount], 1u) << "claimed source=" << dispatch_status[kSlotClaimedSource];
        EXPECT_EQ(dispatch_status[kSlotClaimedSource], 16u + group_id)
            << "interrupt count=" << dispatch_status[kSlotInterruptCount];
        for (const CoreStatus& worker : result.workers) {
            EXPECT_EQ(worker.status[kSlotResult], kComplete)
                << "worker on core " << worker.core.str() << " result=" << worker.status[kSlotResult];
        }
        group_id++;
    }
}

// Arming below an already-overshot count must stay silent until one lane is cleared back to exact
// equality, separating the FDS equality comparator from a meets-or-exceeds implementation.
TEST_F(QuasarFdsFixture, DispatchEngineInterruptIsEquality) {
    // Slots of quasar_fds_interrupt_equality_dispatch.cpp.
    constexpr uint32_t kSlotInterruptCount = 1;
    constexpr uint32_t kSlotStatusObservedAtArm = 2;
    constexpr uint32_t kNumDispatchSlots = 3;

    const CoreRangeSet workers = full_worker_grid();
    const uint32_t num_workers = workers.num_cores();
    if (num_workers < 2) {
        GTEST_SKIP() << "Test requires at least two worker nodes";
    }

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_interrupt_equality_dispatch.cpp"),
                .dispatch_args =
                    {{"group_id", kGroupId},
                     {"num_workers", num_workers},
                     {"silence_iterations", kSilenceIterations},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumDispatchSlots,
                .worker_kernel = fds_kernel_path("quasar_fds_worker_signal.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = workers, .args = {{"group_id", kGroupId}, {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumHandshakeWorkerSlots});
        log_fds_program(result);

        const std::vector<uint32_t>& dispatch_status = result.dispatch[0].status;
        EXPECT_EQ(dispatch_status[kSlotResult], kComplete)
            << "interrupt count=" << dispatch_status[kSlotInterruptCount] << " status observed at arm=0x" << std::hex
            << dispatch_status[kSlotStatusObservedAtArm];
        EXPECT_EQ(dispatch_status[kSlotInterruptCount], 1u)
            << "status observed at arm=0x" << std::hex << dispatch_status[kSlotStatusObservedAtArm];
        EXPECT_EQ(static_cast<uint32_t>(__builtin_popcount(dispatch_status[kSlotStatusObservedAtArm])), num_workers)
            << "status observed at arm=0x" << std::hex << dispatch_status[kSlotStatusObservedAtArm];
        for (const CoreStatus& worker : result.workers) {
            EXPECT_EQ(worker.status[kSlotResult], kComplete)
                << "worker on core " << worker.core.str() << " result=" << worker.status[kSlotResult];
        }
    }
}

// Completing a PLIC claim while the FDS level still stands must deliver the source again; clearing
// the input before the second completion must then leave it quiet.
TEST_F(QuasarFdsFixture, DispatchEngineInterruptCompleteWithoutClearRePends) {
    // Slots of quasar_fds_interrupt_repend_dispatch.cpp.
    constexpr uint32_t kSlotInterruptCount = 1;
    constexpr uint32_t kNumDispatchSlots = 2;

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_interrupt_repend_dispatch.cpp"),
                .dispatch_args =
                    {{"group_id", kGroupId},
                     {"silence_iterations", kSilenceIterations},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumDispatchSlots,
                .worker_kernel = fds_kernel_path("quasar_fds_worker_signal.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = kSingleWorkerCore,
                    .args = {{"group_id", kGroupId}, {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumHandshakeWorkerSlots});
        log_fds_program(result);

        const std::vector<uint32_t>& dispatch_status = result.dispatch[0].status;
        EXPECT_EQ(dispatch_status[kSlotResult], kComplete)
            << "interrupt count=" << dispatch_status[kSlotInterruptCount];
        EXPECT_EQ(dispatch_status[kSlotInterruptCount], 2u) << "result=" << std::hex << dispatch_status[kSlotResult];
        EXPECT_EQ(result.workers[0].status[kSlotResult], kComplete)
            << "worker result=" << result.workers[0].status[kSlotResult];
    }
}

// Arming a reset-zero threshold produces an interrupt without traffic, clearing zero-valued inputs
// cannot quiet that level, and disarming the group can.
TEST_F(QuasarFdsFixture, DispatchEngineInterruptResetStateStorm) {
    // Slots of quasar_fds_interrupt_storm_dispatch.cpp.
    constexpr uint32_t kSlotInterruptCount = 1;
    constexpr uint32_t kNumDispatchSlots = 2;

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_interrupt_storm_dispatch.cpp"),
                .dispatch_args =
                    {{"group_id", kGroupId},
                     {"silence_iterations", kSilenceIterations},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumDispatchSlots,
                .worker_kernel = "",
                .worker_groups = {}});
        log_fds_program(result);

        const std::vector<uint32_t>& dispatch_status = result.dispatch[0].status;
        EXPECT_EQ(dispatch_status[kSlotResult], kComplete)
            << "interrupt count=" << dispatch_status[kSlotInterruptCount];
        EXPECT_EQ(dispatch_status[kSlotInterruptCount], 2u) << "result=" << std::hex << dispatch_status[kSlotResult];
    }
}

// A worker arms before advertising readiness and receives the dispatch engine's go through the
// worker-side FDS register map as one machine external interrupt.
TEST_F(QuasarFdsFixture, WorkerInterruptOnGo) {
    // Slots of quasar_fds_interrupt_worker.cpp.
    constexpr uint32_t kSlotInterruptCount = 1;
    constexpr uint32_t kSlotClaimedSource = 2;
    constexpr uint32_t kSlotGoLane = 3;
    constexpr uint32_t kNumWorkerSlots = 4;

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_dispatch_engine_signal.cpp"),
                .dispatch_args =
                    {{"group_id", kGroupId},
                     {"done_threshold", 1},
                     {"num_workers", 1},
                     {"quiet_group_mask", 0},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumHandshakeDispatchSlots,
                .worker_kernel = fds_kernel_path("quasar_fds_interrupt_worker.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = kSingleWorkerCore,
                    .args = {{"group_id", kGroupId}, {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumWorkerSlots});
        log_fds_program(result);

        EXPECT_EQ(result.dispatch[0].status[kSlotResult], kComplete)
            << "dispatch result=" << result.dispatch[0].status[kSlotResult];
        const std::vector<uint32_t>& worker_status = result.workers[0].status;
        EXPECT_EQ(worker_status[kSlotResult], kComplete)
            << "interrupt count=" << worker_status[kSlotInterruptCount]
            << " claimed source=" << worker_status[kSlotClaimedSource] << " go lane=" << worker_status[kSlotGoLane];
        EXPECT_EQ(worker_status[kSlotInterruptCount], 1u) << "claimed source=" << worker_status[kSlotClaimedSource];
        EXPECT_EQ(worker_status[kSlotClaimedSource], 16u + kGroupId) << "go lane=" << worker_status[kSlotGoLane];
    }
}

// With two equally configured groups held at different counts, arming only the group away from
// threshold stays silent; arming the group already at threshold must claim that group's source.
TEST_F(QuasarFdsFixture, DispatchEngineInterruptEnableIsPerGroup) {
    // Slots of quasar_fds_interrupt_group_mask_dispatch.cpp.
    constexpr uint32_t kQuietGroupId = 2;
    constexpr uint32_t kSlotInterruptCount = 1;
    constexpr uint32_t kSlotClaimedSource = 2;
    constexpr uint32_t kNumDispatchSlots = 3;

    const CoreRangeSet workers = full_worker_grid();

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_fds_interrupt_group_mask_dispatch.cpp"),
                .dispatch_args =
                    {{"group_id", kGroupId},
                     {"quiet_group_id", kQuietGroupId},
                     {"num_workers", workers.num_cores()},
                     {"silence_iterations", kSilenceIterations},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumDispatchSlots,
                .worker_kernel = fds_kernel_path("quasar_fds_worker_signal.cpp"),
                .worker_groups = {WorkerGroup{
                    .cores = workers, .args = {{"group_id", kGroupId}, {"poll_iterations", kPollIterations}}}},
                .num_worker_slots = kNumHandshakeWorkerSlots});
        log_fds_program(result);

        const std::vector<uint32_t>& dispatch_status = result.dispatch[0].status;
        EXPECT_EQ(dispatch_status[kSlotResult], kComplete) << "interrupt count=" << dispatch_status[kSlotInterruptCount]
                                                           << " claimed source=" << dispatch_status[kSlotClaimedSource];
        EXPECT_EQ(dispatch_status[kSlotInterruptCount], 1u) << "claimed source=" << dispatch_status[kSlotClaimedSource];
        EXPECT_EQ(dispatch_status[kSlotClaimedSource], 16u + kGroupId)
            << "quiet group source would be " << 16u + kQuietGroupId;
        for (const CoreStatus& worker : result.workers) {
            EXPECT_EQ(worker.status[kSlotResult], kComplete)
                << "worker on core " << worker.core.str() << " result=" << worker.status[kSlotResult];
        }
    }
}

// The three tests below run the firmware's machine-external interrupt dispatcher
// (internal/tt-2xx/machine_external_interrupts.h) from a dispatch engine kernel. The kernels raise
// their own PLIC sources through FDS groups left at the reset threshold, so no worker kernel runs.

// Two PLIC sources with a handler each share the machine-external interrupt: every claim reaches the
// handler registered for its source, the claim is completed so the source can fire again, an
// unregistered source goes quiet, and the mie helpers gate delivery.
TEST_F(QuasarFdsFixture, DispatchEngineExternalInterruptRoutesBySource) {
    // Slots of quasar_external_interrupt_routing_dispatch.cpp.
    constexpr uint32_t kSecondGroupId = 2;
    constexpr uint32_t kSlotFirstCount = 1;
    constexpr uint32_t kSlotFirstSource = 2;
    constexpr uint32_t kSlotSecondCount = 3;
    constexpr uint32_t kSlotSecondSource = 4;
    constexpr uint32_t kNumDispatchSlots = 5;
    // Deliveries the kernel provokes on each source when every step passes.
    constexpr uint32_t kFirstDeliveries = 4;
    constexpr uint32_t kSecondDeliveries = 2;

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_external_interrupt_routing_dispatch.cpp"),
                .dispatch_args =
                    {{"group_id", kGroupId},
                     {"second_group_id", kSecondGroupId},
                     {"silence_iterations", kSilenceIterations},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumDispatchSlots,
                .worker_kernel = "",
                .worker_groups = {}});
        log_fds_program(result);

        const std::vector<uint32_t>& dispatch_status = result.dispatch[0].status;
        EXPECT_EQ(dispatch_status[kSlotResult], kComplete)
            << "result=" << std::hex << dispatch_status[kSlotResult] << std::dec
            << " first source: count=" << dispatch_status[kSlotFirstCount]
            << " handed=" << dispatch_status[kSlotFirstSource]
            << " second source: count=" << dispatch_status[kSlotSecondCount]
            << " handed=" << dispatch_status[kSlotSecondSource];
        EXPECT_EQ(dispatch_status[kSlotFirstCount], kFirstDeliveries);
        EXPECT_EQ(dispatch_status[kSlotFirstSource], 16u + kGroupId);
        EXPECT_EQ(dispatch_status[kSlotSecondCount], kSecondDeliveries);
        EXPECT_EQ(dispatch_status[kSlotSecondSource], 16u + kSecondGroupId);
    }
}

// A source that is enabled at the PLIC with no handler registered: the dispatcher completes the
// claim and disables that source alone, and the registered source is still delivered.
TEST_F(QuasarFdsFixture, DispatchEngineExternalInterruptDisablesUnregisteredSource) {
    // Slots and skip code of quasar_external_interrupt_unregistered_dispatch.cpp.
    constexpr uint32_t kUnregisteredGroupId = 2;
    constexpr uint32_t kSlotRegisteredCount = 1;
    constexpr uint32_t kSlotRegisteredSource = 2;
    constexpr uint32_t kNumDispatchSlots = 3;
    constexpr uint32_t kAssertsEnabled = 0x5A5A0090;

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_external_interrupt_unregistered_dispatch.cpp"),
                .dispatch_args =
                    {{"group_id", kGroupId},
                     {"second_group_id", kUnregisteredGroupId},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumDispatchSlots,
                .worker_kernel = "",
                .worker_groups = {}});
        log_fds_program(result);

        const std::vector<uint32_t>& dispatch_status = result.dispatch[0].status;
        if (dispatch_status[kSlotResult] == kAssertsEnabled) {
            GTEST_SKIP() << "The dispatcher asserts on an unregistered source, which hangs the core when kernel "
                            "asserts are compiled in. Run without the watcher and without lightweight asserts.";
        }
        EXPECT_EQ(dispatch_status[kSlotResult], kComplete)
            << "result=" << std::hex << dispatch_status[kSlotResult] << std::dec
            << " registered source: count=" << dispatch_status[kSlotRegisteredCount]
            << " handed=" << dispatch_status[kSlotRegisteredSource];
        EXPECT_EQ(dispatch_status[kSlotRegisteredCount], 1u);
        EXPECT_EQ(dispatch_status[kSlotRegisteredSource], 16u + kGroupId);
    }
}

// A claim left open by an earlier program holds its source back at the PLIC. Registering a handler
// for the source has to release it, or the source never reaches the handler.
TEST_F(QuasarFdsFixture, DispatchEngineExternalInterruptRegisterReleasesStaleClaim) {
    // Slots and skip code of quasar_external_interrupt_stale_claim_dispatch.cpp.
    constexpr uint32_t kSlotInterruptCount = 1;
    constexpr uint32_t kSlotClaimedSource = 2;
    constexpr uint32_t kNumDispatchSlots = 3;
    constexpr uint32_t kClaimDoesNotBlock = 0x5A5A00A1;

    for (const CoreCoord& dispatch_core : all_dispatch_engine_cores(this->device())) {
        SCOPED_TRACE("dispatch engine " + dispatch_core.str());
        const FdsProgramResult result = run_fds_program(
            this->device(),
            FdsProgram{
                .dispatch_cores = {dispatch_core},
                .dispatch_kernel = fds_kernel_path("quasar_external_interrupt_stale_claim_dispatch.cpp"),
                .dispatch_args =
                    {{"group_id", kGroupId},
                     {"silence_iterations", kSilenceIterations},
                     {"poll_iterations", kPollIterations}},
                .num_dispatch_slots = kNumDispatchSlots,
                .worker_kernel = "",
                .worker_groups = {}});
        log_fds_program(result);

        const std::vector<uint32_t>& dispatch_status = result.dispatch[0].status;
        if (dispatch_status[kSlotResult] == kClaimDoesNotBlock) {
            GTEST_SKIP() << "This PLIC delivered a source again while its claim was still open, so there is no "
                            "stale claim for a registration to release.";
        }
        EXPECT_EQ(dispatch_status[kSlotResult], kComplete)
            << "result=" << std::hex << dispatch_status[kSlotResult] << std::dec
            << " interrupt count=" << dispatch_status[kSlotInterruptCount]
            << " claimed source=" << dispatch_status[kSlotClaimedSource];
        EXPECT_EQ(dispatch_status[kSlotInterruptCount], 1u);
        EXPECT_EQ(dispatch_status[kSlotClaimedSource], 16u + kGroupId);
    }
}
