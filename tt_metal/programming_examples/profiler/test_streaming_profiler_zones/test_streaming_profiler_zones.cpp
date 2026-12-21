// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Streaming-profiler workload: kernels emit 10 differently-named DeviceZoneScopedN zones of increasing duration
// on all 5 RISCs of a small grid. Run with TT_METAL_STREAMING_PROFILER=1 (its own mode; do not combine it with
// the mutually exclusive TT_METAL_DEVICE_PROFILER); add TT_METAL_STREAMING_PROFILER_TRACY=1 to check against a
// connected tracy-capture. Grid and iterations via argv.
//
// --eth N also runs N iterations of 10 zones on both RISCs of an idle Ethernet core that the workload claims L1 on,
// the first one experimental::Device::get_available_idle_ethernet_cores lists. The profiler drains it like any other
// eth core, and the subscriber counts its zones apart. It needs slow dispatch (TT_METAL_SLOW_DISPATCH_MODE=1).
//
// --bench K prices one marker kind on the device instead: K = 0 spin only, 1 empty DeviceZoneScopedN,
// 2 DeviceRecordEvent, 3 DeviceTimestampedData, 4 / 5 DeviceZoneScopedNIf with an opaque runtime true / false.
// Each RISC times bursts against its wall clock and the host prints cycles per marker; the K = 0 run with the
// same --benchdelay is the loop's own cost to subtract. Measure on a 1x1 grid with a paced --benchdelay (20 is
// enough) and no "profiler stalls" or "FAILED TO START" in the log, or the number is the stall.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/streaming_profiler.hpp>
#include <tt-metalium/experimental/idle_ethernet_global_semaphore.hpp>
#include <internal/mesh_device.hpp>

using namespace tt;
using namespace tt::tt_metal;

int main(int argc, char** argv) {
    // --delay sets uniform nop-iterations per zone; 0 is a valid setting meaning max rate. Omitting it
    // selects a separate mode: graduated ~1..100 us wall-clock zone durations.
    uint32_t gx = 2, gy = 2, n_iters = 50, zone_cyc = 0;
    bool knee_mode = false;     // set by --delay, including --delay 0
    uint32_t emit_markers = 0;  // --markers 1: emit the point-marker trio (Flag/Data/Iter) per iteration
    bool bench = false;         // --bench K: the marker-cost microbench, K the marker kind
    uint32_t bench_kind = 0, bench_delay = 0;
    uint32_t eth_iters = 0;                    // --eth N: also N iterations on idle eth
    constexpr uint32_t kBenchAddr = 0x170000;  // L1 scratch the bench kernels leave {cycles, markers} per RISC in
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        uint32_t v = (uint32_t)std::strtoul(argv[i + 1], nullptr, 10);
        if (a == "--gx") {
            gx = v;
        } else if (a == "--gy") {
            gy = v;
        } else if (a == "--iters") {
            n_iters = v;
        } else if (a == "--delay") {
            zone_cyc = v;
            knee_mode = true;  // not `zone_cyc != 0`: --delay 0 is a real knee point (max rate)
        } else if (a == "--markers") {
            emit_markers = v;
        } else if (a == "--bench") {
            bench = true;
            bench_kind = v;
        } else if (a == "--benchdelay") {
            bench_delay = v;
        } else if (a == "--eth") {
            eth_iters = v;
        }
    }

    // A counting callback, so the capture is decoded and totalled even with no sink armed.
    struct Totals {
        std::atomic<uint64_t> zones{0}, points{0}, stalls{0}, dropped_bytes{0}, eth_zones{0};
    } totals;
    // The --eth core, logical x << 16 | y.
    std::atomic<uint32_t> eth_core{~0u};
    using experimental::streaming_profiler::Batch;
    using experimental::streaming_profiler::Event;
    using experimental::streaming_profiler::Processor;
    using experimental::streaming_profiler::TimestampedData;
    using experimental::streaming_profiler::Zone;
    auto callback = experimental::streaming_profiler::RegisterCallback(
        [&](const Batch<Zone, TimestampedData, Event>& batch) {
            // Counts only the Tensix grid's zones, which are the workload's. Whether an eth core's last firmware zone
            // ships depends on teardown timing.
            const auto is_eth = [](const Zone& zone) {
                return zone.core().processor == Processor::ERISC0 || zone.core().processor == Processor::ERISC1;
            };
            totals.zones +=
                std::ranges::count_if(batch.records<Zone>(), [&](const Zone& zone) { return !is_eth(zone); });
            const uint32_t workload_eth_core = eth_core.load();
            totals.eth_zones += std::ranges::count_if(batch.records<Zone>(), [&](const Zone& zone) {
                const CoreCoord logical = zone.core().logical;
                return is_eth(zone) && (logical.x << 16 | logical.y) == workload_eth_core;
            });
            totals.points += batch.records<Event>().size() + batch.records<TimestampedData>().size();
            totals.stalls += batch.stall_count();
            totals.dropped_bytes += batch.dropped_bytes();
        },
        "zones-example");

    int device_id = 0;
    // TT_METAL_STREAMING_PROFILER_FULL_MESH=RxC opens the whole mesh in one process: N devices, one profiler boot.
    std::shared_ptr<distributed::MeshDevice> mesh_device;
    if (const char* fm = std::getenv("TT_METAL_STREAMING_PROFILER_FULL_MESH"); fm != nullptr && *fm != '\0') {
        uint32_t rows = (uint32_t)std::strtoul(fm, nullptr, 10);
        const char* xp = std::strchr(fm, 'x');
        uint32_t cols = xp != nullptr ? (uint32_t)std::strtoul(xp + 1, nullptr, 10) : 1;
        mesh_device = distributed::MeshDevice::create(
            distributed::MeshDeviceConfig(distributed::MeshShape(rows, cols)),
            DEFAULT_L1_SMALL_SIZE,
            DEFAULT_TRACE_REGION_SIZE,
            /*num_command_queues=*/1);
    } else {
        mesh_device = distributed::MeshDevice::create_unit_mesh(
            device_id, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, /*num_command_queues=*/1);
    }
    const std::string kdir = "tt_metal/programming_examples/profiler/test_streaming_profiler_zones/kernels/";

    // --eth: claim the core's L1 like a socket.
    std::optional<GlobalSemaphore> eth_claim;
    ProgramDescriptor eth_kernels;
    if (eth_iters != 0) {
        const distributed::MeshCoordinate device0 =
            distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
        const std::vector<CoreCoord> available =
            experimental::Device::get_available_idle_ethernet_cores(*mesh_device, device0);
        if (mesh_device->num_devices() != 1 || available.empty()) {
            printf("[streaming profiler zones] --eth needs one device with an available idle Ethernet core\n");
            return 1;
        }
        const CoreCoord core = available.front();
        eth_core = core.x << 16 | core.y;
        eth_claim = experimental::CreateIdleEthernetGlobalSemaphore(
            *mesh_device, distributed::MeshCoordinateRange(device0), CoreRangeSet(core), 0);
        for (const auto& [processor, noc, tag] :
             {std::tuple{DataMovementProcessor::RISCV_0, NOC::NOC_0, "\"E0\""},
              std::tuple{DataMovementProcessor::RISCV_1, NOC::NOC_1, "\"E1\""}}) {
            eth_kernels.kernels.push_back(KernelDescriptor{
                .kernel_source = kdir + "zones_eth.cpp",
                .core_ranges = CoreRangeSet(core),
                .defines = {{"N_ITERS", std::to_string(eth_iters) + "u"}, {"ZTAG", tag}},
                .config = EthernetConfigDescriptor{.processor = processor, .noc = noc}});
        }
        printf(
            "[streaming profiler zones] --eth: idle Ethernet core %s of %zu available, 2 RISCs x 10 zones x %u iters\n",
            core.str().c_str(),
            available.size(),
            eth_iters);
    }
    Program program = eth_iters != 0 ? Program(*mesh_device, eth_kernels) : CreateProgram(*mesh_device);

    // --gx 0 / --gy 0, or an over-large value, means the full grid; a CoreRange past the grid would throw.
    CoreCoord grid = mesh_device->compute_with_storage_grid_size();
    if (gx == 0 || gx > grid.x) {
        gx = grid.x;
    }
    if (gy == 0 || gy > grid.y) {
        gy = grid.y;
    }
    CoreRange cores(CoreCoord{0, 0}, CoreCoord{gx - 1, gy - 1});
    const char* zone_mode = "0";
    if (bench) {
        zone_mode = "2";
    } else if (knee_mode) {
        zone_mode = "1";
    }
    std::map<std::string, std::string> defs{
        {"N_ITERS", std::to_string(n_iters) + "u"},
        {"ZONE_MODE", zone_mode},
        {"EMIT_MARKERS", emit_markers != 0 ? "1" : "0"},
        {"ZONE_CYC", std::to_string(zone_cyc) + "u"},
        {"BENCH_KIND", std::to_string(bench_kind)},
        {"BENCH_DELAY", std::to_string(bench_delay)},
        {"BENCH_ADDR", std::to_string(kBenchAddr) + "u"}};

    CreateKernel(
        program,
        kdir + "zones_dm.cpp",
        cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .defines = defs});
    CreateKernel(
        program,
        kdir + "zones_dm.cpp",
        cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .defines = defs});
    CreateKernel(program, kdir + "zones_compute.cpp", cores, ComputeConfig{.defines = defs});

    // Offered load: 2 markers per zone (start + end), 10 zones per iteration, 5 RISCs per core.
    const uint32_t lanes = gx * gy * 5;
    const uint64_t markers = (uint64_t)lanes * 10ull * 2ull * (uint64_t)n_iters;
    printf(
        "[streaming profiler zones] dispatching %ux%u cores x 5 RISCs x 10 named zones x %u iters\n"
        "[streaming profiler zones]   lanes=%u  total markers=%llu  --delay=%u (%s)\n",
        gx,
        gy,
        n_iters,
        lanes,
        (unsigned long long)markers,
        zone_cyc,
        knee_mode ? "uniform nop-spin: knee mode" : "graduated ~1..100us wall-clock");
    if (knee_mode) {
        // Measured on Blackhole: the volatile nop loop costs 10 cycles/iteration (slope 7.407 ns/unit at
        // 1.35 GHz) and a zone's fixed cost is 86.7 ns, fitted over delay 15/500/2000.
        const double zone_ns = 86.7 + zone_cyc * 10.0 / 1.35;
        printf(
            "[streaming profiler zones]   --delay=%u nop-iterations/zone ~= %.0f ns/zone, ~%.2f Mmarkers/s/lane "
            "unthrottled (10 cyc/iteration + ~87 ns/zone measured; same unit as --proddelay; 0 = max rate)\n",
            zone_cyc,
            zone_ns,
            2000.0 / zone_ns);
    }
    // Producer-side wall clock, independent of the receiver's decoded-marker zone window.
    const auto t_launch = std::chrono::steady_clock::now();
    {
        distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
        distributed::MeshWorkload workload;
        distributed::MeshCoordinateRange device_range(mesh_device->shape());
        workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
        distributed::Finish(cq);
    }
    printf(
        "[streaming profiler zones] workload done in %.1f ms; closing device.\n",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_launch).count());
    if (bench) {
        static const char* const kRisc[5] = {"BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2"};
        std::vector<uint32_t> slots(10, 0);
        detail::ReadFromDeviceL1(
            internal::get_device(
                *mesh_device, distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims())),
            CoreCoord{0, 0},
            kBenchAddr,
            static_cast<uint32_t>(slots.size() * sizeof(uint32_t)),
            slots);
        for (uint32_t slot = 0; slot < 5; slot++) {
            const uint32_t cycles = slots[2 * slot], markers = slots[2 * slot + 1];
            if (markers != 0) {
                printf(
                    "[zonebench] kind %u %-6s %u markers, %u cycles, %.2f cycles/marker (spin included)\n",
                    bench_kind,
                    kRisc[slot],
                    markers,
                    cycles,
                    static_cast<double>(cycles) / markers);
            }
        }
    }
    eth_claim.reset();
    mesh_device->close();
    callback.reset();
    printf(
        "[streaming profiler zones] subscriber saw %llu zones, %llu points, %llu stalls, %llu dropped bytes, %llu eth "
        "zones\n",
        (unsigned long long)totals.zones.load(),
        (unsigned long long)totals.points.load(),
        (unsigned long long)totals.stalls.load(),
        (unsigned long long)totals.dropped_bytes.load(),
        (unsigned long long)totals.eth_zones.load());
    return 0;
}
