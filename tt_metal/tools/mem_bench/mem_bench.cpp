// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <benchmark/benchmark.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include "context.hpp"
#include "device_utils.hpp"
#include "perf/perf_contract_benchmark.hpp"
#include "host_utils.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/program/program_impl.hpp"
#include <llrt/tt_cluster.hpp>
#include <tt-umd/utils/mmio_timeout_config.hpp>
#include "tt-metalium/workload/program.hpp"
#include "tt_metal/impl/dispatch/util/size_literals.hpp"
#include "tt_metal/impl/dispatch/vector_aligned.hpp"
#include "work_thread.hpp"

using namespace tt;
using namespace tt::tt_metal;
using namespace tt::tt_metal::tools::mem_bench;

// Global variable to store user-specified device ID
std::optional<int> g_user_device_id;

// Read L1 counters (cycles, bytes rd, bytes wr) and increment test_results
void read_inc_data_from_cores(
    const Context& ctx, distributed::MeshDevice* device, const CoreRange& cores, TestResult& test_results) {
    auto dev_cycles = read_cores(device, cores, ctx.device_address.cycles);
    auto dev_bytes_read = read_cores(device, cores, ctx.device_address.rd_bytes);
    auto dev_bytes_written = read_cores(device, cores, ctx.device_address.wr_bytes);
    auto dev_clk = device->get_clock_rate_mhz() * 1e6;  // Hz

    double total_cycles = std::reduce(dev_cycles.begin(), dev_cycles.end(), 0ULL);

    test_results.total_cores_cycles += total_cycles;
    test_results.total_cores_time += total_cycles / dev_clk;
    // Reduce with 64 bits to prevent overflow as values read from device is 32 bits
    test_results.total_cores_bytes_rd += std::reduce(dev_bytes_read.begin(), dev_bytes_read.end(), 0ULL);
    test_results.total_cores_bytes_wr += std::reduce(dev_bytes_written.begin(), dev_bytes_written.end(), 0ULL);

    test_results.kernel_0_cycles += dev_cycles[0];
    test_results.kernel_0_time += dev_cycles[0] / dev_clk;
    test_results.kernel_0_bytes_rd += dev_bytes_read[0];
    test_results.kernel_0_bytes_wr += dev_bytes_written[0];
}

// Report device bandwidth to the benchmark state
// Average bw will be reported as "dev_bw" as well as the bw for the
// first core will also be reported by itself as "kernel_0_bw".
void report_device_bw(benchmark::State& state, const TestResult& test_results) {
    state.counters["dev_bw"] =
        (test_results.total_cores_bytes_rd + test_results.total_cores_bytes_wr) / test_results.total_cores_time;
    state.counters["dev_rd_bytes"] = test_results.total_cores_bytes_rd;
    state.counters["dev_wr_bytes"] = test_results.total_cores_bytes_wr;
    state.counters["dev_rd_bw"] = test_results.total_cores_bytes_rd / test_results.total_cores_time;
    state.counters["dev_wr_bw"] = test_results.total_cores_bytes_wr / test_results.total_cores_time;
    state.counters["dev_cycles"] = test_results.total_cores_cycles;

    state.counters["kernel_0_bw"] =
        (test_results.kernel_0_bytes_rd + test_results.kernel_0_bytes_wr) / test_results.kernel_0_time;
    state.counters["kernel_0_rd_bw"] = test_results.kernel_0_bytes_rd / test_results.kernel_0_time;
    state.counters["kernel_0_wr_bw"] = test_results.kernel_0_bytes_wr / test_results.kernel_0_time;
    state.counters["kernel_0_cycles"] = test_results.kernel_0_cycles;
}

// Benchmark various memcpy_to_device transfer sizes.
// Reports host bw.
TestResult mem_bench_page_sizing(benchmark::State& state) {
    auto device_ids = get_device_ids_for_single_device(g_user_device_id);
    const uint32_t device_id = device_ids.empty() ? 0 : device_ids[0];
    TestResult results;
    Context ctx{
        {},
        static_cast<uint32_t>(state.range(0)),  // Total size
        static_cast<uint32_t>(state.range(1)),  // Page size
        0,                                      // Threads
        0,                                      // Readers
        0,                                      // Writers
        true,                                   // Enable host copy
        0,                                      // Iterations is managed by the benchmark framework
    };

    auto src_data = generate_random_src_data(ctx.total_size);
    auto* hugepage = get_hugepage(device_id, 0);
    auto hugepage_size = get_hugepage_size(device_id);
    bool cached = state.range(2);

    for ([[maybe_unused]] auto _ : state) {
        const double iteration_time =
            cached ? copy_to_hugepage(hugepage, hugepage_size, src_data, ctx.total_size, ctx.page_size, true)
                   : copy_to_hugepage(hugepage, hugepage_size, src_data, ctx.total_size, ctx.page_size, false);
        results.host_bytes_processed += ctx.total_size;
        results.host_time_elapsed += iteration_time;

        state.SetIterationTime(iteration_time);
    }
    state.SetBytesProcessed(ctx.total_size * state.iterations());
    return results;
}

// Benchmark memcpy_to_device on multiple threads to try saturating host bandwidth.
// Reports host bw.
TestResult mem_bench_copy_multithread(benchmark::State& state) {
    static_assert((MEMCPY_ALIGNMENT & ((MEMCPY_ALIGNMENT)-1)) == 0);
    auto device_ids = get_device_ids_for_single_device(g_user_device_id);
    const uint32_t device_id = device_ids.empty() ? 0 : device_ids[0];
    TestResult results;
    Context ctx{
        {},
        static_cast<uint32_t>(state.range(0)),  // Total size
        static_cast<uint32_t>(state.range(1)),  // Page size
        static_cast<int>(state.range(2)),       // Threads
        0,                                      // Readers
        0,                                      // Writers
        true,                                   // Enable host copy
        0,                                      // Iterations is managed by the benchmark framework
    };
    auto src_data = generate_random_src_data(ctx.total_size);
    auto* hugepage = get_hugepage(device_id, 0);
    const auto hugepage_size = get_hugepage_size(device_id);
    const auto bytes_per_thread = ((ctx.total_size / ctx.threads) + (MEMCPY_ALIGNMENT)-1) & -(MEMCPY_ALIGNMENT);
    const auto last_thread_bytes = ctx.total_size - (bytes_per_thread * (ctx.threads - 1));

    for ([[maybe_unused]] auto _ : state) {
        auto iteration_time = execute_work_synced_start(
            ctx.threads,
            [&](int thread_idx) {
                uint64_t thread_dst = (uint64_t)hugepage + (thread_idx * bytes_per_thread);
                uint64_t thread_bytes = (thread_idx == ctx.threads - 1) ? last_thread_bytes : bytes_per_thread;
                std::span<uint32_t> thread_src{src_data};
                thread_src = thread_src.subspan(
                    (thread_idx * bytes_per_thread) / sizeof(uint32_t), thread_bytes / sizeof(uint32_t));
                copy_to_hugepage<false>(
                    (void*)thread_dst, hugepage_size, thread_src, thread_bytes, ctx.page_size, false);
            },
            []() {});

        results.host_bytes_processed += ctx.total_size;
        results.host_time_elapsed += iteration_time;

        state.SetIterationTime(iteration_time);
    }

    state.SetBytesProcessed(ctx.total_size * state.iterations());
    return results;
}

// Benchmark memcpy_to_device while the device is reading or writing the hugepage.
// Can be read or write not both. For both, use mem_bench_copy_with_read_and_write_kernel.
// Reports host bw and device bw.
TestResult mem_bench_copy_with_active_kernel(benchmark::State& state) {
    TestResult results;
    auto device_ids = get_device_ids_for_single_device(g_user_device_id);
    auto devices = distributed::MeshDevice::create_unit_meshes(device_ids);
    const uint32_t device_id = device_ids.empty() ? 0 : device_ids[0];
    distributed::MeshDevice* device = devices[device_id].get();
    Context ctx{
        devices,
        static_cast<uint32_t>(state.range(0)),  // Total size
        static_cast<uint32_t>(state.range(1)),  // Page size
        0,                                      // Threads
        static_cast<int>(state.range(2)),       // Readers
        static_cast<int>(state.range(3)),       // Writers
        static_cast<bool>(state.range(4)),      // Enable host copy
        0,                                      // Iterations is managed by the benchmark framework
    };
    if (ctx.number_reader_kernels && ctx.number_writer_kernels) {
        TT_THROW(
            "Cannot have both reader and writes in this test method. Use mem_bench_copy_with_read_and_write_kernel "
            "instead.");
    }

    auto src_data = generate_random_src_data(ctx.total_size);
    auto* hugepage = get_hugepage(device_id, 0);
    auto hugepage_size = get_hugepage_size(device_id);

    for ([[maybe_unused]] auto _ : state) {
        auto pgm = CreateProgram(*device);
        std::optional<CoreRange> configured_cores;
        if (ctx.number_reader_kernels) {
            configured_cores = configure_kernels(device, pgm, ctx, 0, ctx.number_reader_kernels, false, hugepage_size);
        } else {
            configured_cores = configure_kernels(device, pgm, ctx, 0, ctx.number_writer_kernels, true, hugepage_size);
        }
        double host_copy_time = 1;  // Set to 1 so it doesn't divide by 0 if host copy is disabled

        double wait_for_kernel_time = execute_work_synced_start(
            1,
            [device, &pgm](int /*thread_idx*/) { LaunchProgram(*device, std::move(pgm)); },
            [&]() {
                if (ctx.enable_host_copy_with_kernels) {
                    // Host copy while waiting for program
                    host_copy_time =
                        copy_to_hugepage(hugepage, hugepage_size, src_data, ctx.total_size, ctx.page_size, false);
                    results.host_bytes_processed += ctx.total_size;
                    results.host_time_elapsed += host_copy_time;
                }
            });

        results.host_wait_for_kernel_time_elapsed += wait_for_kernel_time;

        read_inc_data_from_cores(ctx, device, configured_cores.value(), results);

        state.SetIterationTime(host_copy_time);
    }
    if (ctx.enable_host_copy_with_kernels) {
        state.SetBytesProcessed(ctx.total_size * state.iterations());
    } else {
        state.SetBytesProcessed(0);
    }

    report_device_bw(state, results);
    tt::perf::add_case_context(state, "aiclk_mhz", device->get_clock_rate_mhz());
    return results;
}

// Host writing to a hugepage while the device pulls from another hugepage.
// Reports host bw and device bw.
TestResult mem_bench_copy_active_kernel_different_page(benchmark::State& state) {
    TestResult results;
    auto device_ids = get_device_ids_for_single_device(g_user_device_id);
    auto devices = distributed::MeshDevice::create_unit_meshes(device_ids);
    const uint32_t device_id = device_ids.empty() ? 0 : device_ids[0];
    distributed::MeshDevice* device = devices[device_id].get();
    Context ctx{
        devices,
        static_cast<uint32_t>(state.range(0)),  // Total size
        static_cast<uint32_t>(state.range(1)),  // Page size
        0,                                      // Threads
        static_cast<int>(state.range(2)),       // Readers
        0,                                      // Writers
        true,                                   // Enable host copy
        0,                                      // Iterations is managed by the benchmark framework
    };

    auto src_data = generate_random_src_data(ctx.total_size);
    auto device_hugepage_size = get_hugepage_size(device_id);

    // 2nd open device is not required
    auto* host_hugepage = get_hugepage(device_id + 1, 0);
    auto host_hugepage_size = get_hugepage_size(device_id + 1);

    for ([[maybe_unused]] auto _ : state) {
        auto pgm = CreateProgram(*device);
        auto configured_cores =
            configure_kernels(device, pgm, ctx, 0, ctx.number_reader_kernels, false, device_hugepage_size).value();
        double host_copy_time = 0;

        double wait_for_kernel_time = execute_work_synced_start(
            1,
            [device, &pgm](int /*thread_idx*/) { LaunchProgram(*device, std::move(pgm)); },
            [&]() {
                // Host copy while waiting for program
                host_copy_time =
                    copy_to_hugepage(host_hugepage, host_hugepage_size, src_data, ctx.total_size, ctx.page_size, false);
                results.host_bytes_processed += ctx.total_size;
                results.host_time_elapsed += host_copy_time;
            });

        results.host_wait_for_kernel_time_elapsed += wait_for_kernel_time;

        read_inc_data_from_cores(ctx, device, configured_cores, results);

        state.SetIterationTime(host_copy_time);
    }

    state.SetBytesProcessed(ctx.total_size * state.iterations());

    report_device_bw(state, results);
    return results;
}

// Common Multi MMIO device test. Each device runs either reader or writer kernels (not both).
// Fails the benchmark if any device moved no data, and reports the slowest device as min_dev_bw / min_dev_id.
TestResult mem_bench_multi_mmio_devices(
    benchmark::State& state, std::map<ChipId, std::shared_ptr<distributed::MeshDevice>>& devices, const Context& ctx) {
    TestResult results;
    std::map<int, double> device_bytes;  // device : bytes read + written over all iterations
    std::map<int, double> device_time;   // device : core time over all iterations

    // One thread to wait for program on each device

    for ([[maybe_unused]] auto _ : state) {
        std::map<int, Program> programs;                  // device : programs
        std::map<int, CoreRange> configured_core_ranges;  // device : cores
        for (const auto& [device_id, device] : devices) {
            Program& pgm = programs.emplace(device_id, CreateProgram(*device)).first->second;
            auto device_hugepage_size = get_hugepage_size(device_id);
            const bool is_writer = ctx.number_writer_kernels > 0;
            const uint32_t num_kernels = is_writer ? ctx.number_writer_kernels : ctx.number_reader_kernels;
            configured_core_ranges.insert(
                {device_id,
                 configure_kernels(device.get(), pgm, ctx, 0, num_kernels, is_writer, device_hugepage_size).value()});
        }

        std::vector<distributed::MeshWorkload> workloads;
        execute_work_synced_start(
            1,
            [devices, &programs, &workloads](int /*thread_idx*/) {
                for (auto& [device_id, pgm] : programs) {
                    workloads.push_back(LaunchProgramAsync(*devices.at(device_id), std::move(pgm)));
                }
            },
            []() {});

        // Wait all programs to complete
        for (const auto& device_entry : devices) {
            device_entry.second->mesh_command_queue(0).finish();
        }

        // Read counters from each core
        for (auto& [device_id, core_range] : configured_core_ranges) {
            const double bytes_before = results.total_cores_bytes_rd + results.total_cores_bytes_wr;
            const double time_before = results.total_cores_time;
            read_inc_data_from_cores(ctx, devices.at(device_id).get(), core_range, results);
            device_bytes[device_id] += results.total_cores_bytes_rd + results.total_cores_bytes_wr - bytes_before;
            device_time[device_id] += results.total_cores_time - time_before;
        }

        // This test does not report host bw
        state.SetIterationTime(1);
    }

    state.SetBytesProcessed(0);
    report_device_bw(state, results);
    state.counters["num_mmio_devices"] = devices.size();

    std::string idle_devices;
    double min_bw = -1;
    int min_device_id = -1;
    for (const auto& [device_id, bytes] : device_bytes) {
        if (bytes == 0) {
            idle_devices += (idle_devices.empty() ? "" : ",") + std::to_string(device_id);
            continue;
        }
        const double bw = bytes / device_time[device_id];
        if (min_bw < 0 || bw < min_bw) {
            min_bw = bw;
            min_device_id = device_id;
        }
    }
    state.counters["min_dev_bw"] = min_bw;
    state.counters["min_dev_id"] = min_device_id;
    if (!idle_devices.empty()) {
        state.SkipWithError("No data moved over PCIe on device(s): " + idle_devices);
    }

    return results;
}

// Multi MMIO devices reading on the same NUMA node.
TestResult mem_bench_multi_mmio_devices_reading_same_node(benchmark::State& state) {
    // Node 0
    auto device_ids = get_device_ids_for_multi_device_same_node(g_user_device_id);
    auto devices = distributed::MeshDevice::create_unit_meshes(device_ids);

    Context ctx{
        devices,
        static_cast<uint32_t>(state.range(0)),  // Total size
        static_cast<uint32_t>(state.range(1)),  // Page size
        0,                                      // Threads
        static_cast<int>(state.range(2)),       // Readers on each device
        0,                                      // Writers
        false,                                  // Enable host copy
        0,                                      // Iterations is managed by the benchmark framework
    };

    return mem_bench_multi_mmio_devices(state, devices, ctx);
}

// Multi MMIO devices reading on different NUMA nodes.
TestResult mem_bench_multi_mmio_devices_reading_different_node(benchmark::State& state) {
    auto device_ids = get_device_ids_for_multi_device_different_nodes(g_user_device_id);
    auto devices = distributed::MeshDevice::create_unit_meshes(device_ids);

    Context ctx{
        devices,
        static_cast<uint32_t>(state.range(0)),  // Total size
        static_cast<uint32_t>(state.range(1)),  // Page size
        0,                                      // Threads
        static_cast<int>(state.range(2)),       // Readers on each device
        0,                                      // Writers
        false,                                  // Enable host copy
        0,                                      // Iterations is managed by the benchmark framework
    };

    return mem_bench_multi_mmio_devices(state, devices, ctx);
}

// Every MMIO device (all NUMA nodes) reading or writing the host at the same time, e.g. to check every chip's
// PCIe link in one run. Honors --device-id.
TestResult mem_bench_all_mmio_devices(benchmark::State& state) {
    auto device_ids = g_user_device_id.has_value() ? get_device_ids_for_single_device(g_user_device_id)
                                                   : get_mmio_device_ids(get_number_of_mmio_devices(), -1);
    auto devices = distributed::MeshDevice::create_unit_meshes(device_ids);

    Context ctx{
        devices,
        static_cast<uint32_t>(state.range(0)),  // Total size
        static_cast<uint32_t>(state.range(1)),  // Page size
        0,                                      // Threads
        static_cast<int>(state.range(2)),       // Readers on each device
        static_cast<int>(state.range(3)),       // Writers on each device
        false,                                  // Enable host copy
        0,                                      // Iterations is managed by the benchmark framework
    };
    if (ctx.number_reader_kernels && ctx.number_writer_kernels) {
        TT_THROW("Cannot have both readers and writers in mem_bench_all_mmio_devices.");
    }

    return mem_bench_multi_mmio_devices(state, devices, ctx);
}

// Benchmark memcpy_to_device while device is reading (prefetching) and writing (dispatching data back to host)
// First half of hugepage will be written to by host
// Second half will be written to by device
TestResult mem_bench_copy_with_read_and_write_kernel(benchmark::State& state) {
    auto device_ids = get_device_ids_for_single_device(g_user_device_id);
    auto devices = distributed::MeshDevice::create_unit_meshes(device_ids);
    const uint32_t device_id = device_ids.empty() ? 0 : device_ids[0];
    distributed::MeshDevice* device = devices[device_id].get();
    Context ctx{
        devices,
        static_cast<uint32_t>(state.range(0)),  // Total size
        static_cast<uint32_t>(state.range(1)),  // Page size
        0,                                      // Threads
        static_cast<int>(state.range(2)),       // Readers
        static_cast<int>(state.range(3)),       // Writers
        static_cast<bool>(state.range(4)),      // Enable host copy
        0,                                      // Iterations is managed by the benchmark framework
    };

    auto src_data = generate_random_src_data(ctx.total_size);
    auto* hugepage = get_hugepage(device_id, 0);
    auto hugepage_size = get_hugepage_size(device_id);

    // Don't need to separate device results
    // Readers will have 0 bytes written
    // Writers will have 0 bytes read. Will not mix.
    TestResult results;

    for ([[maybe_unused]] auto _ : state) {
        auto pgm = CreateProgram(*device);
        auto configured_read_cores =
            configure_kernels(device, pgm, ctx, 0, ctx.number_reader_kernels, false, hugepage_size / 2).value();
        // Offset write cores to second half of PCIe
        // Use second row
        auto configured_write_cores =
            configure_kernels(
                device, pgm, ctx, 1, ctx.number_writer_kernels, true, hugepage_size / 2, hugepage_size / 2)
                .value();
        double host_copy_time = 0;

        double wait_for_kernel_time = execute_work_synced_start(
            1,
            [device, &pgm](int /*thread_idx*/) { LaunchProgram(*device, std::move(pgm)); },
            [&]() {
                // Host copy while waiting for program
                host_copy_time =
                    copy_to_hugepage(hugepage, hugepage_size / 2, src_data, ctx.total_size, ctx.page_size, false);
                results.host_bytes_processed += ctx.total_size;
                results.host_time_elapsed += host_copy_time;
            });

        results.host_wait_for_kernel_time_elapsed += wait_for_kernel_time;

        read_inc_data_from_cores(ctx, device, configured_read_cores, results);
        read_inc_data_from_cores(ctx, device, configured_write_cores, results);

        state.SetIterationTime(host_copy_time);
    }

    state.SetBytesProcessed(ctx.total_size * state.iterations());
    report_device_bw(state, results);
    return results;
}

// Host writes into every DRAM view through Cluster::write_dram_vec, one view after another. No device kernel runs.
// Each view is written from region_base to the end of the allocatable bank, so the reserved bottom is the only part
// left out. The soc descriptor lists only unharvested channels. On Blackhole one view is one channel.
struct HostWriteDramTarget {
    int device_id;
    int num_dram_views;
    DeviceAddr region_base;
    uint64_t chunks_per_bank;
    const uint8_t* src_bytes;
    tt::umd::SysmemBuffer* pinned_src;
};

struct HostWriteDramReadback {
    uint64_t mismatched_words{0};
    std::vector<std::string> view_lines;
    std::string failing_views;
    int first_mismatch_view{-1};
    DeviceAddr first_mismatch_addr{0};
    uint32_t first_expected{0};
    uint32_t first_observed{0};
};

// Every MMIO device (all NUMA nodes) gets its DRAM written by its own host thread, all at the same time. Honors
// --device-id.
// Writes use Relaxed ordering. With use_dma false, writes go through the MMIO TLB window
// page_size must be below the DMA threshold (64kb).
// For MMIO writes, page_size must be greater than or equal to the DMA threshold.
// "pinned" only applies to DMA. Each device gets its own copy of the source in a pinned buffer of that device,
// so UMD DMAs straight from it and skips its bounce buffer. The case is skipped, not failed, when the IOMMU is
// off or the pinned allocation throws, so the other cases still run.
// With readback false, the readback is skipped.
// "size" is the size of the random source buffer, not the amount written: the buffer is reused around the bank.
// Reports host bw summed over all devices. After the timed iterations, one thread for each device reads every view
// back and the test fails on any mismatch.
TestResult host_write_dram(benchmark::State& state, const bool use_dma, const bool readback) {
    TestResult results;
    auto device_ids = g_user_device_id.has_value() ? get_device_ids_for_single_device(g_user_device_id)
                                                   : get_mmio_device_ids(get_number_of_mmio_devices(), -1);
    TT_FATAL(!device_ids.empty(), "No device to write");
    auto devices = distributed::MeshDevice::create_unit_meshes(device_ids);
    const uint32_t source_size = state.range(0);
    const uint32_t chunk_size = state.range(1);
    TT_FATAL(source_size % chunk_size == 0, "size {} must be a multiple of page_size {}", source_size, chunk_size);
    const uint32_t dma_write_min_bytes =
        MetalContext::instance().hal().get_dma_write_min_bytes(tt::umd::IoOrdering::Relaxed);
    if (use_dma) {
        TT_FATAL(
            chunk_size >= dma_write_min_bytes,
            "page_size {} would go through MMIO (DMA threshold {}). This benchmark uses PCIe DMA only.",
            chunk_size,
            dma_write_min_bytes);
    } else {
        TT_FATAL(
            chunk_size < dma_write_min_bytes,
            "page_size {} would go through PCIe DMA (threshold {}). This benchmark uses MMIO only.",
            chunk_size,
            dma_write_min_bytes);
    }

    const bool pinned = use_dma && state.range(2) != 0;
    if (pinned && !MetalContext::instance().get_cluster().is_iommu_enabled()) {
        state.SkipWithError("pinned=1 needs the IOMMU, which is off");
        return results;
    }

    auto src_data = generate_random_src_data(source_size);
    const auto* src_bytes = reinterpret_cast<const uint8_t*>(src_data.data());
    const auto& cluster = MetalContext::instance().get_cluster();
    const uint64_t num_source_chunks = source_size / chunk_size;
    std::vector<std::unique_ptr<tt::umd::SysmemBuffer>> pinned_buffers;

    // tt-metal reserves the DRAM below the allocator base, so the writes stay in the allocatable range of each bank.
    std::vector<HostWriteDramTarget> targets;
    uint64_t bytes_per_iteration = 0;
    // One target per device: the plan its write thread and its readback thread follow. Pinned buffers are allocated
    // here.
    for (const int device_id : device_ids) {
        const auto& allocator = devices[device_id]->allocator();
        const DeviceAddr region_base = allocator->get_base_allocator_addr(HalMemType::DRAM);
        const DeviceAddr region_end = region_base + allocator->get_bank_size(BufferType::DRAM);
        const int num_dram_views = static_cast<int>(cluster.get_soc_desc(device_id).get_num_dram_views());
        const uint64_t chunks_per_bank = (region_end - region_base) / chunk_size;
        const uint8_t* target_src_bytes = src_bytes;
        tt::umd::SysmemBuffer* pinned_src = nullptr;
        if (pinned) {
            try {
                pinned_buffers.push_back(cluster.allocate_sysmem_buffer(device_id, source_size));
            } catch (const std::exception& e) {
                state.SkipWithError(
                    "pinned=1: pinned buffer allocation failed on device " + std::to_string(device_id) + ": " +
                    e.what());
                return results;
            }
            pinned_src = pinned_buffers.back().get();
            std::memcpy(pinned_src->get_va(), src_bytes, source_size);
            target_src_bytes = static_cast<const uint8_t*>(pinned_src->get_va());
            // Cluster::write_core uses the bounce buffer for a source IOVA below the end of the host channel windows.
            uint64_t host_channel_windows_end = 0;
            for (uint32_t channel = 0; channel < cluster.get_num_host_channels(device_id); channel++) {
                host_channel_windows_end += cluster.get_host_channel_size(device_id, channel);
            }
            TT_FATAL(
                pinned_src->get_iova(0) >= host_channel_windows_end,
                "Pinned source IOVA {:#x} is below the host channel windows end {:#x}: DMA would use the bounce buffer",
                pinned_src->get_iova(0),
                host_channel_windows_end);
        }
        targets.push_back({device_id, num_dram_views, region_base, chunks_per_bank, target_src_bytes, pinned_src});
        bytes_per_iteration += chunks_per_bank * chunk_size * num_dram_views;
    }

    // Source chunk for bank chunk c in view v: the lap c / num_source_chunks and the view v both shift the source
    // index. Every bank then holds different data, and an address one source-length away holds different data too,
    // so a write that lands in the wrong place shows up as a mismatch.
    auto source_chunk_index = [&](uint64_t chunk, int dram_view) {
        return ((chunk % num_source_chunks) + (chunk / num_source_chunks) + dram_view) % num_source_chunks;
    };

    auto write_device = [&](const HostWriteDramTarget& target, double& write_loop_seconds, double& barrier_seconds) {
        const double write_start = get_current_time_seconds();
        for (int dram_view = 0; dram_view < target.num_dram_views; ++dram_view) {
            for (uint64_t chunk = 0; chunk < target.chunks_per_bank; ++chunk) {
                cluster.write_dram_vec(
                    target.src_bytes + (source_chunk_index(chunk, dram_view) * chunk_size),
                    chunk_size,
                    target.device_id,
                    dram_view,
                    target.region_base + (chunk * chunk_size),
                    tt::umd::IoOrdering::Relaxed,
                    target.pinned_src);
            }
        }
        // Relaxed writes are not acknowledged. The barrier makes the time include the arrival of all data in DRAM.
        const double barrier_start = get_current_time_seconds();
        write_loop_seconds = barrier_start - write_start;
        cluster.dram_barrier(target.device_id);
        barrier_seconds = get_current_time_seconds() - barrier_start;
    };

    for ([[maybe_unused]] auto _ : state) {
        const double start_timestamp = get_current_time_seconds();
        std::vector<std::thread> threads;
        threads.reserve(targets.size());
        std::vector<double> write_loop_seconds(targets.size(), 0.0);
        std::vector<double> barrier_seconds(targets.size(), 0.0);
        // Iterate over each device.
        for (size_t i = 0; i < targets.size(); ++i) {
            threads.emplace_back(
                write_device, std::cref(targets[i]), std::ref(write_loop_seconds[i]), std::ref(barrier_seconds[i]));
        }
        for (auto& thread : threads) {
            thread.join();
        }
        const double elapsed_s = get_current_time_seconds() - start_timestamp;
        for (size_t i = 0; i < targets.size(); ++i) {
            std::cout << "Timing device " << targets[i].device_id << ": write loop " << write_loop_seconds[i]
                      << " s, dram_barrier " << barrier_seconds[i] << " s, total " << elapsed_s << " s" << std::endl;
        }

        results.host_bytes_processed += bytes_per_iteration;
        results.host_time_elapsed += elapsed_s;
        state.SetIterationTime(elapsed_s);
    }

    state.SetBytesProcessed(static_cast<int64_t>(bytes_per_iteration) * state.iterations());

    if (!readback) {
        return results;
    }

    const size_t words_per_chunk = chunk_size / sizeof(uint32_t);
    std::vector<HostWriteDramReadback> readbacks(targets.size());
    auto read_back_device = [&](const HostWriteDramTarget& target, HostWriteDramReadback& readback_result) {
        const auto& soc_desc = cluster.get_soc_desc(target.device_id);
        std::vector<uint32_t> readback(words_per_chunk);
        for (int dram_view = 0; dram_view < target.num_dram_views; ++dram_view) {
            uint64_t view_mismatched_words = 0;
            for (uint64_t chunk = 0; chunk < target.chunks_per_bank; ++chunk) {
                const DeviceAddr chunk_addr = target.region_base + (chunk * chunk_size);
                cluster.read_dram_vec(readback.data(), chunk_size, target.device_id, dram_view, chunk_addr);
                const uint32_t* expected_words =
                    src_data.data() + (source_chunk_index(chunk, dram_view) * words_per_chunk);
                for (size_t word = 0; word < words_per_chunk; ++word) {
                    if (readback[word] != expected_words[word]) {
                        if (readback_result.first_mismatch_view < 0) {
                            readback_result.first_mismatch_view = dram_view;
                            readback_result.first_mismatch_addr = chunk_addr + (word * sizeof(uint32_t));
                            readback_result.first_expected = expected_words[word];
                            readback_result.first_observed = readback[word];
                        }
                        ++view_mismatched_words;
                    }
                }
            }
            const size_t channel = soc_desc.get_channel_for_dram_view(dram_view);
            readback_result.view_lines.push_back(
                "Readback device " + std::to_string(target.device_id) + " view " + std::to_string(dram_view) +
                " (channel " + std::to_string(channel) + "): " + std::to_string(view_mismatched_words) + " of " +
                std::to_string(target.chunks_per_bank * words_per_chunk) + " words mismatched");
            if (view_mismatched_words != 0) {
                readback_result.failing_views += " view " + std::to_string(dram_view) + " (channel " +
                                                 std::to_string(channel) +
                                                 "): " + std::to_string(view_mismatched_words) + " words;";
            }
            readback_result.mismatched_words += view_mismatched_words;
        }
    };
    {
        std::vector<std::thread> threads;
        threads.reserve(targets.size());
        for (size_t i = 0; i < targets.size(); ++i) {
            threads.emplace_back(read_back_device, std::cref(targets[i]), std::ref(readbacks[i]));
        }
        for (auto& thread : threads) {
            thread.join();
        }
    }

    uint64_t mismatched_words = 0;
    uint64_t checked_words = 0;
    size_t first_failing_index = targets.size();
    for (size_t i = 0; i < targets.size(); ++i) {
        for (const auto& line : readbacks[i].view_lines) {
            std::cout << line << std::endl;
        }
        mismatched_words += readbacks[i].mismatched_words;
        checked_words += targets[i].chunks_per_bank * words_per_chunk * targets[i].num_dram_views;
        if (readbacks[i].mismatched_words != 0 && first_failing_index == targets.size()) {
            first_failing_index = i;
        }
    }
    if (mismatched_words != 0) {
        const auto& first = readbacks[first_failing_index];
        TT_FATAL(
            false,
            "Host DRAM write readback: {} of {} words mismatched across {} devices. First failing device {}:{} First "
            "in view {} at {:#x}: expected {:#010x}, observed {:#010x}",
            mismatched_words,
            checked_words,
            targets.size(),
            targets[first_failing_index].device_id,
            first.failing_views,
            first.first_mismatch_view,
            first.first_mismatch_addr,
            first.first_expected,
            first.first_observed);
    }

    return results;
}

TestResult mem_bench_host_write_dram(benchmark::State& state) { return host_write_dram(state, false, true); }

// "mmio_timeout" 0 sets the UMD per-op MMIO timeout budget to 0 for the run. That removes one of the two clock reads
// that umd::memcpy_to_device does for each 256-byte block. 1 keeps the UMD default.
TestResult mem_bench_host_mmio_write_dram(benchmark::State& state) {
    const auto default_timeout = tt::umd::MmioTimeoutConfig::get_op_timeout();
    if (state.range(2) == 0) {
        tt::umd::MmioTimeoutConfig::set_op_timeout(std::chrono::milliseconds(0));
    }
    auto results = host_write_dram(state, false, false);
    tt::umd::MmioTimeoutConfig::set_op_timeout(default_timeout);
    return results;
}

// "readback" 1 reads every view back after the timed iterations and fails on any mismatch.
TestResult mem_bench_host_dma_write_dram(benchmark::State& state) {
    return host_write_dram(state, true, state.range(3) != 0);
}

// Control for the host write tests. Same devices and one thread for each device as "Host Writing Device DRAM", but each
// thread copies "size" bytes into the hugepage of its device with copy_to_hugepage, and the time comes from
// execute_work_synced_start, as in mem_bench_copy_with_active_kernel. No write to device DRAM and no dram_barrier.
// Reports host bw summed over all devices. Honors --device-id.
TestResult mem_bench_host_copy_hugepage_devices(benchmark::State& state) {
    TestResult results;
    auto device_ids = g_user_device_id.has_value() ? get_device_ids_for_single_device(g_user_device_id)
                                                   : get_mmio_device_ids(get_number_of_mmio_devices(), -1);
    TT_FATAL(!device_ids.empty(), "No device to write");
    auto devices = distributed::MeshDevice::create_unit_meshes(device_ids);
    const uint32_t total_size = state.range(0);
    const uint32_t page_size = state.range(1);
    auto src_data = generate_random_src_data(total_size);
    std::vector<double> copy_seconds(device_ids.size(), 0.0);

    for ([[maybe_unused]] auto _ : state) {
        const double iteration_time = execute_work_synced_start(
            static_cast<int>(device_ids.size()),
            [&](int thread_idx) {
                const int device_id = device_ids[thread_idx];
                copy_seconds[thread_idx] = copy_to_hugepage(
                    get_hugepage(device_id, 0), get_hugepage_size(device_id), src_data, total_size, page_size, false);
            },
            []() {});
        const double bytes_per_iteration = static_cast<double>(total_size) * device_ids.size();
        const auto [min_copy, max_copy] = std::minmax_element(copy_seconds.begin(), copy_seconds.end());
        std::cout << "Timing " << device_ids.size() << " devices: synced wall " << iteration_time
                  << " s, per-thread copy_to_hugepage min " << *min_copy << " s, max " << *max_copy << " s"
                  << std::endl;

        results.host_bytes_processed += bytes_per_iteration;
        results.host_time_elapsed += iteration_time;
        state.SetIterationTime(iteration_time);
    }

    state.SetBytesProcessed(static_cast<int64_t>(total_size) * device_ids.size() * state.iterations());
    state.counters["num_devices"] = device_ids.size();
    return results;
}

void global_bench_args(benchmark::internal::Benchmark* b) { b->UseManualTime()->Iterations(5); }

void register_basic_benchmark_suite() {
    // Host copying to hugepage (no device activity)
    ::benchmark::RegisterBenchmark("Host Copy (Cached)", mem_bench_page_sizing)
        ->Apply(global_bench_args)
        ->ArgsProduct({
            {1_GB},
            {16, 8_KB, 16_KB, 32_KB},
            {true},
        });
    // N cores reading the hugepage on the host
    ::benchmark::RegisterBenchmark("Device Reading Host", mem_bench_copy_with_active_kernel)
        ->Apply(global_bench_args)
        ->ArgNames({"size", "page_size", "readers", "writers", "host_copy"})
        ->ArgsProduct({
            {1_GB},
            {32_KB},
            {1, 2, 3, 4},
            {0},
            {false},
        });
    // N cores writing the hugepage on the host
    ::benchmark::RegisterBenchmark("Device Writing Host", mem_bench_copy_with_active_kernel)
        ->Apply(global_bench_args)
        ->ArgNames({"size", "page_size", "readers", "writers", "host_copy"})
        ->ArgsProduct({
            {1_GB},
            {32_KB},
            {0},
            {1, 2, 3, 4},
            {false},
        });
}

void register_full_benchmark_suite() {
    ::benchmark::RegisterBenchmark("Host Copy Page Sizing", mem_bench_page_sizing)
        ->Apply(global_bench_args)
        ->ArgsProduct({
            {1_GB},
            {16, 8_KB, 16_KB, 32_KB},
            {false},
        });
    ::benchmark::RegisterBenchmark("Host Copy Saturation", mem_bench_copy_multithread)
        ->Apply(global_bench_args)
        ->ArgsProduct({
            {1_GB},
            {32_KB},
            {1, 2, 3, 4, 5, 6, 7, 8},
        });
    ::benchmark::RegisterBenchmark(
        "Host Copy with Active Kernel on Different Hugepages", mem_bench_copy_active_kernel_different_page)
        ->Apply(global_bench_args)
        ->ArgsProduct({
            {1_GB},
            {32_KB},
            {1, 2, 3, 4},
        });
    ::benchmark::RegisterBenchmark(
        "Host Copy with Active Kernel Reading and Writing", mem_bench_copy_with_read_and_write_kernel)
        ->Apply(global_bench_args)
        ->ArgsProduct({
            {1_GB},
            {32_KB},
            {1, 2},
            {1, 2},
            {true},
        });
    ::benchmark::RegisterBenchmark(
        "Multiple MMIO Devices Reading (Same NUMA node)", mem_bench_multi_mmio_devices_reading_same_node)
        ->Apply(global_bench_args)
        ->ArgsProduct({
            {1_GB},
            {32_KB},
            {1, 2},
        });
    ::benchmark::RegisterBenchmark(
        "Multiple MMIO Devices Reading (Different NUMA node)", mem_bench_multi_mmio_devices_reading_different_node)
        ->Apply(global_bench_args)
        ->ArgsProduct({
            {1_GB},
            {32_KB},
            {1, 2},
        });
    // Every MMIO device reading / writing the host at once (all NUMA nodes)
    ::benchmark::RegisterBenchmark("All MMIO Devices Reading Host", mem_bench_all_mmio_devices)
        ->Apply(global_bench_args)
        ->ArgNames({"size", "page_size", "readers", "writers"})
        ->ArgsProduct({
            {1_GB},
            {32_KB},
            {1},
            {0},
        });
    ::benchmark::RegisterBenchmark("All MMIO Devices Writing Host", mem_bench_all_mmio_devices)
        ->Apply(global_bench_args)
        ->ArgNames({"size", "page_size", "readers", "writers"})
        ->ArgsProduct({
            {1_GB},
            {32_KB},
            {0},
            {1},
        });
    // 32 KB chunks are below the 64 KiB DMA threshold, so they go through MMIO.
    ::benchmark::RegisterBenchmark("Host Writing Device DRAM", mem_bench_host_write_dram)
        ->Apply(global_bench_args)
        ->ArgNames({"size", "page_size"})
        ->ArgsProduct({
            {1_GB},
            {32_KB},
        });
    // Same MMIO writes as "Host Writing Device DRAM", over a range of chunk sizes. No readback.
    ::benchmark::RegisterBenchmark("Host MMIO Writing Device DRAM", mem_bench_host_mmio_write_dram)
        ->Apply(global_bench_args)
        ->ArgNames({"size", "page_size", "mmio_timeout"})
        ->ArgsProduct({
            {1_GB},
            {4_KB, 8_KB, 16_KB, 32_KB},
            {1, 0},
        });
    // Chunks at or above the 64 KiB DMA threshold go through PCIe DMA. The sweep has no readback. The one readback
    // case checks the data written from a pinned source.
    ::benchmark::RegisterBenchmark("Host DMA Writing Device DRAM", mem_bench_host_dma_write_dram)
        ->Apply(global_bench_args)
        ->ArgNames({"size", "page_size", "pinned", "readback"})
        ->ArgsProduct({
            {1_GB},
            {64_KB, 128_KB, 256_KB, 512_KB, 1_MB, 2_MB, 4_MB, 8_MB},
            {0, 1},
            {0},
        })
        ->Args({1_GB, 8_MB, 1, 1});
    // Control: host copy into the hugepage of each device. No device DRAM write.
    ::benchmark::RegisterBenchmark("Host Copy Hugepage Devices", mem_bench_host_copy_hugepage_devices)
        ->Apply(global_bench_args)
        ->ArgNames({"size", "page_size"})
        ->ArgsProduct({
            {1_GB},
            {32_KB, 1_MB},
        });
}

void print_help() {
    ::benchmark::PrintDefaultHelp();
    std::cout << "          [--help] Shows this help message\n";
    std::cout << "          [--full] Run all tests\n";
    std::cout << "          [--device-id=<id>] Use specific device ID instead of auto-selection\n";
    std::cout << "\nCounters\n";
    std::cout
        << "          bytes_per_second: Aggregate host write bandwidth, to the hugepage or to device DRAM. 0 if not "
           "measured.\n";
    std::cout << "          dev_bw: Average single device core PCIe r/w bandwidth. 0 if not measured.\n";
    std::cout << "          kernel_0: Single core PCIe r/w bandwidth. 0 if not measured.\n";
    std::cout << "          min_dev_bw, min_dev_id: Slowest device in the multi device tests.\n";
}

bool has_flag(const std::vector<std::string>& input_args, const std::string& flag) {
    for (const auto& arg : input_args) {
        if (arg == flag) {
            return true;
        }
    }

    return false;
}

std::optional<int> get_device_id_from_args(const std::vector<std::string>& input_args) {
    for (const auto& arg : input_args) {
        if (arg.starts_with("--device-id=")) {
            std::string device_id_str = arg.substr(12);  // Skip "--device-id="
            try {
                return std::stoi(device_id_str);
            } catch (const std::exception&) {
                std::cerr << "Invalid device ID: " << device_id_str << std::endl;
                return std::nullopt;
            }
        }
    }
    return std::nullopt;
}

int main(int argc, char* argv[]) {
    std::vector<std::string> input_args(argv, argv + argc);
    if (has_flag(input_args, "--help")) {
        print_help();
        return 0;
    }

    // Parse device ID if specified
    g_user_device_id = get_device_id_from_args(input_args);
    if (g_user_device_id.has_value()) {
        std::cout << "Using device ID: " << g_user_device_id.value() << std::endl;
    }

    // Force TT_METAL options
    setenv("TT_METAL_SLOW_DISPATCH_MODE", "true", true);
    setenv("TT_METAL_CLEAR_L1", "1", true);
    // May be overridden by the user
    setenv("TT_LOGGER_LEVEL", "FATAL", false);

    char arg0_default[] = "benchmark";
    char* args_default = arg0_default;
    if (!argv) {
        argc = 1;
        argv = &args_default;
    }

    // Run basic benchmarks
    register_basic_benchmark_suite();

    // Run all benchmarks
    if (has_flag(input_args, "--full")) {
        register_full_benchmark_suite();
    }

    // Only the device bandwidth suites report dev_bw; runtime perf CI filters to those.
    tt::perf::declare_metric("dev_bw", {"B/s", tt::perf::Better::Higher, tt::perf::Aggregate::Max});
    ::benchmark::Initialize(&argc, argv);
    ::benchmark::RunSpecifiedBenchmarks();
    ::benchmark::Shutdown();
    return 0;
}
