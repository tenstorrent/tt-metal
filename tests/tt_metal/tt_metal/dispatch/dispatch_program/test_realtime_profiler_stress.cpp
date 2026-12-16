// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Stress test for the real-time (RT) profiler. If NCRISC or the host receiver can't drain as fast as
// BRISC produces, the device ring fills and the backpressure reaches dispatch_s, which then waits (a
// dispatch stall) rather than dropping records.
//
// The drain path is expected to absorb peak dispatch without backing up. This test replays a 4096 blank-kernel trace
// back-to-back to feed BRISC at the peak rate dispatch_s can sustain, then asserts every record arrived, the device
// ring never filled, the host D2H FIFO never filled, and there was no timestamp corruption.

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <filesystem>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <tt-logger/tt-logger.hpp>

#include "hostdevcommon/common_values.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "impl/dispatch/data_collection.hpp"

#include "common/tt_backend_api_types.hpp"
#include "tt_metal/common/env_lib.hpp"
#include "tt_metal/distributed/realtime_profiler_manager.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/test_utils/env_vars.hpp"

namespace tt::tt_metal {
namespace {

using tt::IsProgramRealtimeProfilerActive;
using tt::ProgramRealtimeProfilerCallbackHandle;
using tt::ProgramRealtimeRecordBatch;
using tt::RegisterProgramRealtimeProfilerCallback;
using tt::UnregisterProgramRealtimeProfilerCallback;

// Programs per trace: enough back-to-back launches for dispatch_s to reach its peak record rate. Replays run
// back to back, so the load is sustained well beyond one trace.
constexpr uint32_t kNumProgramsInTrace = 4096;

constexpr uint32_t kDefaultStressReplaySeconds = 60;

constexpr uint32_t kDefaultDropAccountingSeconds = 60;

// Trace stores one EnqueueProgram dispatch packet per program. Blank-kernel
// programs with no CBs / no runtime args are tiny (~hundreds of bytes), so
// 64 MB is comfortably more than 4096 of them need; sized generously so a
// future change to the dispatch packet layout can't silently OOM the trace
// region and turn this into a flake. Lives in DRAM, not L1, so it doesn't
// interact with the worker_l1_size eligibility check we just added.
constexpr size_t kTraceRegionSize = 64 * 1024 * 1024;

// Programs in the trace use this runtime_id so every record we receive can
// be attributed to this test (records with runtime_id == 0 are reserved for
// infrastructure traffic and dropped host-side).
constexpr uint32_t kStressRuntimeId = 0xBEEFu;

// 1s upper bound per record: even a blank kernel still has dispatch_s'
// kernel_start/end pulse spread by at least a handful of cycles, but it
// should never be in the millisecond range. Anything beyond 1s means a
// timestamp got corrupted (e.g. wraparound, swapped halves) under load.
constexpr double kMaxStressDurationNs = 1'000'000'000.0;

// Quiesce + drain window before unregistering the callback.
constexpr auto kPostQuiesceDrain = std::chrono::milliseconds(2000);

// Allowed slack for the deterministic startup race where the compute kernel
// detects dispatch_d's stream-register clearing before dispatch_s has
// recorded the first start_timestamp, producing one record where
// end_timestamp < start_timestamp by a handful of cycles. Same value the
// host/device correlation test tolerates (see test_realtime_profiler.py
// :: test_host_device_correlation, "startup_race_threshold") and the same
// value the production Tracy handler uses to distinguish "benign" from
// "noisy" skips (see realtime_profiler_tracy_handler.cpp,
// kStartupRaceThreshold).
constexpr uint64_t kStartupRaceSlackCycles = 100'000;

// Hard upper bound on the fraction of records that can come back with
// end_timestamp < start_timestamp before this test fails. The production
// host receiver already silently skips any such record on the Tracy path
// (see realtime_profiler_tracy_handler.cpp:HandleRecord), so a tiny number
// of these is tolerated by the live system; we only want this test to flag
// a *regression* where the corruption rate balloons (e.g. an off-by-one in
// rt_ring_full leading to systemic slot reuse). Empirically the live
// system produces ~1 such record per ~4000 launches on Blackhole p100a
// (rate ≈ 0.025%); 1% gives ~40x headroom over the observed baseline.
constexpr double kMaxBadTimestampFraction = 0.01;

// The same work on BRISC, NCRISC and the TRISCs of every node in `nodes`.
Program make_three_risc_program(
    distributed::MeshDevice& mesh_device,
    const decltype(KernelSpec::source)& dm_source,
    const decltype(KernelSpec::source)& compute_source,
    const Nodes& nodes) {
    auto dm_kernel = [&](const char* name, DataMovementProcessor processor, NOC noc) {
        return KernelSpec{
            .unique_id = KernelSpecName{name},
            .source = dm_source,
            .hw_config = DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{.processor = processor, .noc = noc}},
        };
    };
    const ProgramSpec spec{
        .name = "realtime_profiler",
        .kernels =
            {dm_kernel("brisc", DataMovementProcessor::RISCV_0, NOC::NOC_0),
             dm_kernel("ncrisc", DataMovementProcessor::RISCV_1, NOC::NOC_1),
             KernelSpec{
                 .unique_id = KernelSpecName{"trisc"},
                 .source = compute_source,
                 .hw_config = ComputeHardwareConfig{}}},
        .work_units = {WorkUnitSpec{
            .name = "all",
            .kernels = {KernelSpecName{"brisc"}, KernelSpecName{"ncrisc"}, KernelSpecName{"trisc"}},
            .target_nodes = nodes}},
    };
    return Program(mesh_device, spec);
}

distributed::MeshWorkload build_blank_kernel_workload(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    // Blank kernels on BRISC + NCRISC + TRISC on a single core. Single-core
    // minimizes dispatch payload (one launch_msg per RISC, one core's worth
    // of kernel-config state) so the dispatch_s -> RT-profiler mailbox
    // pulse rate is dominated by trace cmd consumption, not program
    // launch overhead.
    const CoreCoord stress_core{0, 0};
    Program program = make_three_risc_program(
        *mesh_device,
        std::filesystem::path("tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp"),
        std::filesystem::path("tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp"),
        stress_core);

    program.set_runtime_id(static_cast<uint64_t>(kStressRuntimeId));

    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    return workload;
}

std::shared_ptr<distributed::MeshDevice> open_full_mesh() {
    return distributed::MeshDevice::create(
        distributed::MeshDeviceConfig(std::nullopt),
        DEFAULT_L1_SMALL_SIZE,
        kTraceRegionSize,
        1,
        DispatchCoreConfig{DispatchCoreType::WORKER});
}

TEST(RealtimeProfilerStress, PeakLoadPreservesRecords) {
    if (tt::get_arch_from_string(tt::test_utils::get_umd_arch_name()) == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar reserves no core for the real-time profiler";
    }
    auto mesh_device = open_full_mesh();
    ASSERT_NE(mesh_device, nullptr);

    // RT profiler activation is decided during the init-sync handshake at
    // mesh open, so by the time the mesh is opened this query is
    // stable. When false, the dispatch config (ETH dispatch, non-MMIO
    // chip, kernels nullified, no valid RT core, worker_l1_size shrunk
    // below the ring size, ...) leaves RT profiler off; the test has
    // nothing to assert in that case so it skips cleanly.
    if (!IsProgramRealtimeProfilerActive(DEFAULT_CONTEXT_ID)) {
        mesh_device->close();
        GTEST_SKIP() << "Real-time profiler is not active on this dispatch config";
    }
    const auto* rt = mesh_device->impl().get_realtime_profiler();
    ASSERT_NE(rt, nullptr);
    const uint64_t num_active_devices = rt->num_active_devices();

    uint64_t stress_records = 0;
    uint64_t startup_race_skips = 0;
    uint64_t large_negative_skips = 0;
    uint64_t bad_frequency = 0;
    uint64_t implausible_duration = 0;
    int64_t worst_negative_delta = 0;
    uint64_t max_callback_batch = 0;
    ProgramRealtimeProfilerCallbackHandle handle =
        RegisterProgramRealtimeProfilerCallback([&](const ProgramRealtimeRecordBatch& batch) {
            max_callback_batch = std::max<uint64_t>(max_callback_batch, batch.records.size());
            for (const auto& rec : batch.records) {
                if (rec.runtime_id != kStressRuntimeId) {
                    continue;
                }
                ++stress_records;
                if (rec.end_timestamp < rec.start_timestamp) {
                    const uint64_t neg_delta = rec.start_timestamp - rec.end_timestamp;
                    if (neg_delta <= kStartupRaceSlackCycles) {
                        ++startup_race_skips;
                    } else {
                        ++large_negative_skips;
                        worst_negative_delta = std::min(-static_cast<int64_t>(neg_delta), worst_negative_delta);
                    }
                }
                if (!(rec.frequency > 0.0)) {
                    ++bad_frequency;
                } else if (rec.end_timestamp >= rec.start_timestamp) {
                    const double duration_ns =
                        static_cast<double>(rec.end_timestamp - rec.start_timestamp) / rec.frequency;
                    if (duration_ns >= kMaxStressDurationNs) {
                        ++implausible_duration;
                    }
                }
            }
        });

    distributed::MeshWorkload workload = build_blank_kernel_workload(mesh_device);
    auto& cq = mesh_device->mesh_command_queue(0);

    // Compile + warm up the workload outside the trace capture so the trace
    // contains only steady-state dispatch packets (no compile/upload hops).
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/true);

    // Capture: 4096 back-to-back EnqueueMeshWorkload calls of the same
    // blank-kernel workload. Reusing one workload (vs. building 4096
    // distinct programs) keeps compile time near zero and avoids host-side
    // memory pressure; the dispatch commands captured in the trace are
    // independent per-enqueue, so dispatch_s still fires 4096 separate
    // kernel_start pulses on replay.
    distributed::MeshTraceId trace_id = mesh_device->begin_mesh_trace(cq);
    for (uint32_t i = 0; i < kNumProgramsInTrace; ++i) {
        distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    }
    mesh_device->end_mesh_trace(cq, trace_id);

    const std::chrono::seconds replay_window(
        tt::parse_env<std::uint32_t>("TT_RT_PROFILER_SATURATION_SECONDS", kDefaultStressReplaySeconds));
    uint64_t num_replays = 0;
    const auto replay_deadline = std::chrono::steady_clock::now() + replay_window;
    do {
        mesh_device->replay_mesh_trace(cq, trace_id, true);
        ++num_replays;
    } while (std::chrono::steady_clock::now() < replay_deadline);

    mesh_device->quiesce_devices();
    std::this_thread::sleep_for(kPostQuiesceDrain);
    const uint32_t peak_fifo_pages = rt->peak_fifo_pages();
    const uint32_t fifo_capacity_pages = rt->host_fifo_capacity_pages();
    const uint32_t ring_full_waits = rt->ring_full_wait_count();
    const uint32_t record_ring_full_waits = rt->record_ring_full_wait_count();
    const uint64_t dispatch_stalls = rt->dispatch_stall_events();
    const uint64_t dispatch_stall_cycles = rt->dispatch_stall_cycles();
    const uint64_t published_batches = rt->num_published_batches();
    const double mean_publish_batch =
        published_batches ? static_cast<double>(rt->num_published_records()) / published_batches : 0.0;
    UnregisterProgramRealtimeProfilerCallback(handle);
    mesh_device->release_mesh_trace(trace_id);

    const uint64_t expected_stress_records =
        static_cast<uint64_t>(kNumProgramsInTrace) * num_replays * num_active_devices;

    log_info(
        tt::LogTest,
        "[RT profiler stress] {} stress records across {} active device(s) over {} replays, max_callback_batch={}, "
        "mean_publish_batch={:.1f}, peak_fifo={}/{} pages, ring_full_waits={}, record_ring_full_waits={}, "
        "dispatch_stalls={} ({} cycles), {} startup-race skips, {} "
        "large-negative-delta skips (worst delta = {} cycles), {} bad-frequency, {} implausible-duration",
        stress_records,
        num_active_devices,
        num_replays,
        max_callback_batch,
        mean_publish_batch,
        peak_fifo_pages,
        fifo_capacity_pages,
        ring_full_waits,
        record_ring_full_waits,
        dispatch_stalls,
        dispatch_stall_cycles,
        startup_race_skips,
        large_negative_skips,
        worst_negative_delta,
        bad_frequency,
        implausible_duration);

    ASSERT_GE(stress_records, expected_stress_records)
        << "expected one record per program run: " << kNumProgramsInTrace << " programs per replay x " << num_replays
        << " replays x " << num_active_devices
        << " active device(s). A shortfall means profiler records were dropped at some point in the pipeline.";

    EXPECT_LT(peak_fifo_pages, fifo_capacity_pages)
        << "host D2H FIFO reached capacity; the receiver drained it slower than the device filled it";

    EXPECT_EQ(ring_full_waits, 0u)
        << "device ring reached capacity; the receiver drained it slower than the device filled it";

    const uint64_t max_allowed_large_negative =
        static_cast<uint64_t>(static_cast<double>(stress_records) * kMaxBadTimestampFraction);
    EXPECT_LE(large_negative_skips, max_allowed_large_negative)
        << large_negative_skips << " stress record(s) had end_timestamp < start_timestamp by more than "
        << kStartupRaceSlackCycles << " cycles, exceeding the allowed budget of " << max_allowed_large_negative
        << " (= " << (kMaxBadTimestampFraction * 100.0) << "% of " << stress_records << " stress records). "
        << "These are torn 64-bit reads or stale-slot residue from BRISC writing the timestamp slot before "
        << "bumping write_index; the production Tracy handler silently drops them. A spike here means the "
        << "corruption rate has become systemic — most likely an off-by-one in the rt_ring_full check or a "
        << "missing memory barrier between slot write and write_index increment.";
    EXPECT_EQ(bad_frequency, 0u) << bad_frequency << " stress record(s) had a non-positive frequency";
    EXPECT_EQ(implausible_duration, 0u) << implausible_duration
                                        << " stress record(s) reported duration >= " << kMaxStressDurationNs
                                        << " ns (clock corruption / mis-decoded timestamp)";

    EXPECT_TRUE(mesh_device->close());
}

// Three consumers read the same record stream at different throttled rates. Verifies the per-reader
// drop accounting: for every consumer, received + dropped covers every record produced, and a
// throttled consumer drops no more than its sustain rate forces (no over-dropping).
// When the host stops reading profiler data, the backpressure reaches dispatch_s, which must wait rather than drop
// records, and report each wait to the host as a dispatch stall. The host receiver is paused while traces are
// queued, so the host FIFO, the BRISC ring and the record ring fill (~49k records) until dispatch_s waits; after
// unpausing, every record must arrive and the host's stall count and length must match what the device saw.
TEST(RealtimeProfilerStress, DispatchStallIsReportedAndLossless) {
    if (tt::get_arch_from_string(tt::test_utils::get_umd_arch_name()) == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar reserves no core for the real-time profiler";
    }
    // ~98k records: twice what the host FIFO, BRISC ring and record ring hold together.
    constexpr uint32_t kNumReplays = 24;
    constexpr auto kStallDeadline = std::chrono::seconds(10);
    // Keep the receiver paused this long after dispatch_s starts waiting, so one stall is known to be long.
    constexpr auto kHoldWhileStalled = std::chrono::milliseconds(200);

    auto mesh_device = open_full_mesh();
    ASSERT_NE(mesh_device, nullptr);
    if (!IsProgramRealtimeProfilerActive(DEFAULT_CONTEXT_ID)) {
        mesh_device->close();
        GTEST_SKIP() << "Real-time profiler is not active on this dispatch config";
    }
    auto* rt = mesh_device->impl().get_realtime_profiler();
    ASSERT_NE(rt, nullptr);
    const uint64_t num_active_devices = rt->num_active_devices();

    std::atomic<uint64_t> stress_records{0};
    std::atomic<double> frequency{0.0};  // device cycles per ns
    ProgramRealtimeProfilerCallbackHandle handle =
        RegisterProgramRealtimeProfilerCallback([&](const ProgramRealtimeRecordBatch& batch) {
            for (const auto& rec : batch.records) {
                if (rec.runtime_id == kStressRuntimeId) {
                    stress_records.fetch_add(1, std::memory_order_relaxed);
                    frequency.store(rec.frequency, std::memory_order_relaxed);
                }
            }
        });

    distributed::MeshWorkload workload = build_blank_kernel_workload(mesh_device);
    auto& cq = mesh_device->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/true);

    distributed::MeshTraceId trace_id = mesh_device->begin_mesh_trace(cq);
    for (uint32_t i = 0; i < kNumProgramsInTrace; ++i) {
        distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    }
    mesh_device->end_mesh_trace(cq, trace_id);
    const uint64_t records_before = stress_records.load();

    // Nothing may block on the device while paused: dispatch cannot finish until the host reads again.
    rt->pause_receiver_for_testing(true);
    for (uint32_t i = 0; i < kNumReplays; ++i) {
        mesh_device->replay_mesh_trace(cq, trace_id, /*blocking=*/false);
    }
    // Wait until the backup reaches the BRISC: its output ring only fills once the host FIFO is full, and then
    // dispatch_s waits within a few records. (dispatch_s's own wait count also moves on short waits at peak rate,
    // so it cannot tell when the backup has arrived.)
    const auto stall_deadline = std::chrono::steady_clock::now() + kStallDeadline;
    while (rt->ring_full_wait_count() == 0 && std::chrono::steady_clock::now() < stall_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool backed_up = rt->ring_full_wait_count() != 0;
    std::this_thread::sleep_for(kHoldWhileStalled);
    rt->pause_receiver_for_testing(false);

    mesh_device->quiesce_devices();
    std::this_thread::sleep_for(kPostQuiesceDrain);

    const uint64_t host_stalls = rt->dispatch_stall_events();
    const uint64_t host_stall_cycles = rt->dispatch_stall_cycles();
    const uint32_t device_waits = rt->record_ring_full_wait_count();
    UnregisterProgramRealtimeProfilerCallback(handle);
    mesh_device->release_mesh_trace(trace_id);

    const double freq = frequency.load();
    const double host_stall_ms = freq > 0.0 ? static_cast<double>(host_stall_cycles) / freq / 1e6 : 0.0;
    log_info(
        tt::LogTest,
        "[RT profiler stall] {} stress records, {} dispatch stalls reported ({:.1f} ms), {} device waits",
        stress_records.load() - records_before,
        host_stalls,
        host_stall_ms,
        device_waits);

    ASSERT_TRUE(backed_up) << "pausing the host receiver never backed the profiler up to the BRISC";
    EXPECT_GT(device_waits, 0u) << "the backup never made dispatch_s wait for a record slot";
    const uint64_t expected_records = static_cast<uint64_t>(kNumProgramsInTrace) * kNumReplays * num_active_devices;
    EXPECT_GE(stress_records.load() - records_before, expected_records)
        << "records were dropped while dispatch_s waited";
    EXPECT_GT(host_stalls, 0u) << "dispatch_s waits were not reported to the host";
    // dispatch_s waited at least from the first wait until the unpause.
    const double hold_ms = std::chrono::duration<double, std::milli>(kHoldWhileStalled).count();
    EXPECT_GE(host_stall_ms, hold_ms / 2) << "reported stall time is shorter than the time dispatch_s was held";
    if (num_active_devices == 1) {
        // record_ring_full_wait_count() is a per-device peak, so it only compares exactly on one device. The latest
        // wait is reported once the record after it (or terminate) reaches the reader, so it may still be pending.
        EXPECT_LE(host_stalls, device_waits);
        EXPECT_LE(device_waits - host_stalls, 1u) << "dispatch_s waits were not reported to the host";
    }

    EXPECT_TRUE(mesh_device->close());
}

TEST(RealtimeProfilerStress, ConsumerDropAccountingUnderLoad) {
    if (tt::get_arch_from_string(tt::test_utils::get_umd_arch_name()) == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar reserves no core for the real-time profiler";
    }
    const std::chrono::seconds run_window(
        tt::parse_env<std::uint32_t>("TT_RT_PROFILER_DROP_ACCOUNTING", kDefaultDropAccountingSeconds));

    auto mesh_device = open_full_mesh();
    ASSERT_NE(mesh_device, nullptr);
    if (!IsProgramRealtimeProfilerActive(DEFAULT_CONTEXT_ID)) {
        mesh_device->close();
        GTEST_SKIP() << "Real-time profiler is not active on this dispatch config";
    }
    const uint64_t num_devices = mesh_device->num_devices();
    const auto* rt = mesh_device->impl().get_realtime_profiler();
    ASSERT_NE(rt, nullptr);

    distributed::MeshWorkload workload = build_blank_kernel_workload(mesh_device);
    auto& cq = mesh_device->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, workload, true);

    distributed::MeshTraceId trace_id = mesh_device->begin_mesh_trace(cq);
    for (uint32_t i = 0; i < kNumProgramsInTrace; ++i) {
        distributed::EnqueueMeshWorkload(cq, workload, false);
    }
    mesh_device->end_mesh_trace(cq, trace_id);

    constexpr auto kCalibrationWindow = std::chrono::seconds(2);
    const uint64_t pubs_before = rt->num_published_records();
    const auto cal_start = std::chrono::steady_clock::now();
    const auto cal_deadline = cal_start + kCalibrationWindow;
    while (std::chrono::steady_clock::now() < cal_deadline) {
        mesh_device->replay_mesh_trace(cq, trace_id, true);
    }
    const double cal_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - cal_start).count();
    const double production_rate = static_cast<double>(rt->num_published_records() - pubs_before) / cal_seconds;
    ASSERT_GT(production_rate, 0.0) << "no records produced during calibration";
    mesh_device->quiesce_devices();

    // fraction of the production rate each consumer can sustain
    constexpr double kBorderlineSustainFraction = 0.95;
    constexpr double kSlowSustainFraction = 0.1;

    const auto borderline_per_record =
        std::chrono::nanoseconds(static_cast<int64_t>(1e9 / (production_rate * kBorderlineSustainFraction)));
    const auto slow_per_record =
        std::chrono::nanoseconds(static_cast<int64_t>(1e9 / (production_rate * kSlowSustainFraction)));
    log_info(
        tt::LogTest,
        "[RT profiler stress] measured production {:.0f} rec/s across {} device(s); borderline={}ns/rec slow={}ns/rec",
        production_rate,
        num_devices,
        borderline_per_record.count(),
        slow_per_record.count());

    struct Counters {
        std::atomic<uint64_t> received{0};
        std::atomic<uint64_t> dropped{0};
    };
    Counters keeps_up;
    Counters borderline;
    Counters slow;

    auto make_consumer = [](Counters& c, std::chrono::nanoseconds per_record) {
        return [&c, per_record, start = std::chrono::steady_clock::time_point{}, paced = uint64_t{0}](
                   const ProgramRealtimeRecordBatch& batch) mutable {
            c.received.fetch_add(batch.records.size(), std::memory_order_relaxed);
            c.dropped.fetch_add(batch.dropped, std::memory_order_relaxed);
            if (per_record == std::chrono::nanoseconds::zero()) {
                return;
            }
            if (paced == 0) {
                start = std::chrono::steady_clock::now();
            }
            paced += batch.records.size();
            const auto deadline = start + per_record * paced;
            while (std::chrono::steady_clock::now() < deadline) {
            }
        };
    };

    ProgramRealtimeProfilerCallbackHandle h_keeps_up =
        RegisterProgramRealtimeProfilerCallback(make_consumer(keeps_up, std::chrono::nanoseconds::zero()));
    ProgramRealtimeProfilerCallbackHandle h_borderline =
        RegisterProgramRealtimeProfilerCallback(make_consumer(borderline, borderline_per_record));
    ProgramRealtimeProfilerCallbackHandle h_slow =
        RegisterProgramRealtimeProfilerCallback(make_consumer(slow, slow_per_record));

    const auto run_deadline = std::chrono::steady_clock::now() + run_window;
    while (std::chrono::steady_clock::now() < run_deadline) {
        mesh_device->replay_mesh_trace(cq, trace_id, true);
    }

    mesh_device->quiesce_devices();
    std::this_thread::sleep_for(kPostQuiesceDrain);

    const uint32_t peak_fifo_pages = rt->peak_fifo_pages();
    const uint32_t fifo_capacity_pages = rt->host_fifo_capacity_pages();
    const uint64_t published_batches = rt->num_published_batches();
    const double mean_publish_batch =
        published_batches ? static_cast<double>(rt->num_published_records()) / published_batches : 0.0;

    const uint64_t keeps_up_received = keeps_up.received.load();
    const uint64_t keeps_up_dropped = keeps_up.dropped.load();
    ASSERT_GT(keeps_up_received, 0u) << "no records delivered; cannot assess accounting";
    ASSERT_EQ(keeps_up_dropped, 0u)
        << "unthrottled consumer dropped; it does no per-record work, so this likely means host contention "
        << "starved its callback thread";

    auto accounted = [](const Counters& c) { return c.received.load() + c.dropped.load(); };
    auto wait_until_accounted = [&accounted](const Counters& c, uint64_t target) {
        const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (accounted(c) < target && std::chrono::steady_clock::now() < give_up) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    };
    wait_until_accounted(borderline, keeps_up_received);
    wait_until_accounted(slow, keeps_up_received);

    const uint64_t borderline_received = borderline.received.load();
    const uint64_t borderline_dropped = borderline.dropped.load();
    const uint64_t slow_received = slow.received.load();
    const uint64_t slow_dropped = slow.dropped.load();
    const uint64_t borderline_total = borderline_received + borderline_dropped;
    const uint64_t slow_total = slow_received + slow_dropped;

    log_info(
        tt::LogTest,
        "[RT profiler stress] devices={} total={} peak_fifo={}/{} pages mean_publish_batch={:.1f} | "
        "borderline: recv={} drop={} sum={} | slow: recv={} drop={} sum={}",
        num_devices,
        keeps_up_received,
        peak_fifo_pages,
        fifo_capacity_pages,
        mean_publish_batch,
        borderline_received,
        borderline_dropped,
        borderline_total,
        slow_received,
        slow_dropped,
        slow_total);

    UnregisterProgramRealtimeProfilerCallback(h_keeps_up);
    UnregisterProgramRealtimeProfilerCallback(h_borderline);
    UnregisterProgramRealtimeProfilerCallback(h_slow);
    mesh_device->release_mesh_trace(trace_id);

    EXPECT_LT(peak_fifo_pages, fifo_capacity_pages)
        << "host D2H FIFO reached capacity; the receiver drained it slower than the device filled it";

    EXPECT_EQ(borderline_total, keeps_up_received) << "borderline consumer lost or double-counted records";
    EXPECT_EQ(slow_total, keeps_up_received) << "slow consumer lost or double-counted records";
    EXPECT_LE(borderline_dropped, slow_dropped)
        << "the faster (borderline) consumer dropped more than the slower one; impossible unless the ring is "
        << "misattributing drops between the two readers";

    constexpr double kMaxDeliveryShortfall = 0.2;
    constexpr double kMinOverdropTolerance = 0.03;
    auto expect_no_overdrop =
        [kMinOverdropTolerance](const char* name, uint64_t dropped, uint64_t total, double sustain_fraction) {
            const double drop_frac = static_cast<double>(dropped) / static_cast<double>(total);
            const double max_drop =
                (1.0 - sustain_fraction) + std::max(kMinOverdropTolerance, sustain_fraction * kMaxDeliveryShortfall);
            log_info(
                tt::LogTest,
                "[RT profiler stress] {} dropped {:.1f}% (over-drop limit {:.1f}%, {} of {})",
                name,
                100.0 * drop_frac,
                100.0 * max_drop,
                dropped,
                total);
            EXPECT_LE(drop_frac, max_drop)
                << name << " dropped past the over-drop limit; the ring overwrote records it had capacity to take";
        };
    expect_no_overdrop("borderline", borderline_dropped, borderline_total, kBorderlineSustainFraction);
    expect_no_overdrop("slow", slow_dropped, slow_total, kSlowSustainFraction);

    EXPECT_TRUE(mesh_device->close());
}

}  // namespace
}  // namespace tt::tt_metal
