// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar IDMA performance sweeps (test ids 913-917, 919-922). See README.md in this directory.
//
// Every point copies tiles L1 -> L1 on one Tensix, from DM threads of a single kernel, through
// either the IDMA engine (addrgen-driven, requests spread over the 8 IDMA VCs) or the NOC
// (loopback write to the core's own L1). The kernel times the copy with rdcycle and writes the
// cycle count to L1; the host verifies dst == src, prints one line per point and writes one CSV per
// gtest to $TT_METAL_HOME/generated/quasar_idma_perf/ for plot_idma_perf.py.

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "device_fixture.hpp"
#include "dm_common.hpp"
#include <distributed/mesh_device_impl.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

using namespace tt::test_utils;

namespace unit_tests::dm::quasar_idma_perf {

constexpr auto kSweepKernel = "tests/tt_metal/tt_metal/data_movement/quasar_idma_perf/kernels/idma_perf_sweep.cpp";

// Test ids (see python/test_mappings/test_information.yaml). 918 is the narrow-row test.
constexpr uint32_t IDMA_SWEEP_SINGLE_CORE_TEST_ID = 913;
constexpr uint32_t IDMA_SWEEP_ALL_CORES_TEST_ID = 914;
constexpr uint32_t IDMA_PACKET_SWEEP_SINGLE_CORE_TEST_ID = 915;
constexpr uint32_t IDMA_PACKET_SWEEP_ALL_CORES_TEST_ID = 916;
constexpr uint32_t IDMA_SERIALIZED_SINGLE_CORE_TEST_ID = 917;
constexpr uint32_t NOC_SERIALIZED_SINGLE_CORE_TEST_ID = 919;
constexpr uint32_t NOC_SWEEP_SINGLE_CORE_TEST_ID = 920;
constexpr uint32_t NOC_SWEEP_ALL_CORES_TEST_ID = 921;
constexpr uint32_t FIXED_PACKET_SWEEP_TEST_ID = 922;

// One MAX_BYTES_IN_PACKET for every tile size (test 922): the best single IDMA value from 915/916.
constexpr uint32_t kFixedPacketBytes = 2048;

// DM0/DM1 run the runtime; a user kernel gets the remaining six DM cores (DM2..DM7).
constexpr uint32_t kUserDmCores = 6;

// Tile sizes up to 4 KB, and the large-tile extension (8 KB .. 64 KB), run as separate gtests so
// every emulator session stays inside its wall-clock cap.
const std::vector<uint32_t> kTileSizes = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
const std::vector<uint32_t> kLargeTileSizes = {8192, 16384, 32768, 65536};

// Tiles per point, capped by a per-thread byte budget for the largest tiles.
constexpr uint32_t kNumTiles = 100;
constexpr uint32_t kMaxBytesPerThread = 192 * 1024;
// Large tiles: src (and dst) budget shared by all threads; a single thread gets all of it so it
// still has several 64 KB tiles in flight.
constexpr uint32_t kLargeTileBudget = 6 * 192 * 1024;
// Packet sweeps have up to 8x more points per tile size; a smaller budget keeps them inside the cap.
constexpr uint32_t kPacketSweepMaxBytesPerThread = 96 * 1024;
constexpr uint32_t kLargePacketSweepBudget = 6 * 96 * 1024;
// Smallest MAX_BYTES_IN_PACKET swept: the 16 B IDMA port width. Large tiles start at 1 KB: below
// that every packet size is packetizer-limited (~P/5 B/cycle, see the <= 4 KB results).
constexpr uint32_t kMinPacketBytes = 16;
constexpr uint32_t kLargeTileMinPacketBytes = 1024;

// Result words written by the kernel (uint32 each); must match idma_perf_sweep.cpp.
// The three per-thread arrays hold kMaxThreads words each.
constexpr uint32_t kMaxThreads = 8;
static_assert(kUserDmCores <= kMaxThreads);
enum ResultWord : uint32_t {
    NUM_TILES = 0,
    TILE_SIZE = 1,
    NUM_THREADS = 2,
    PACKET_BYTES = 3,
    VC_INC_PER_PACKET = 4,
    WAIT_PER_TILE = 5,
    USE_NOC = 6,
    TILES_LANDED_BASE = 8,
    T_START_BASE = TILES_LANDED_BASE + kMaxThreads,  // low 32 bits of rdcycle before the first issue
    T_END_BASE = T_START_BASE + kMaxThreads,         // low 32 bits of rdcycle after the completion wait
    NUM_RESULT_WORDS = T_END_BASE + kMaxThreads,
};

struct PointConfig {
    uint32_t num_threads = 1;
    uint32_t tile_size = 0;
    uint32_t packet_bytes = 0;       // 0 = hardware default MAX_BYTES_IN_PACKET
    bool vc_inc_per_packet = false;  // IDMA request VC advances per packet instead of per transaction
    bool wait_per_tile = false;      // one transaction in flight
    bool use_noc = false;            // NOC loopback write instead of the IDMA
    uint32_t max_bytes_per_thread = kMaxBytesPerThread;
    uint32_t test_id = 0;  // stamped into the profiler data; set by run_points
};

struct PointResult {
    PointConfig cfg;
    uint32_t num_tiles = 0;
    uint32_t cycles = 0;      // earliest thread start to latest thread end
    uint32_t start_skew = 0;  // latest thread start minus earliest
    bool data_ok = false;
    bool landed_ok = false;  // every thread saw all its tiles in dst once completion drained
    uint64_t total_bytes() const { return uint64_t(cfg.num_threads) * num_tiles * cfg.tile_size; }
    double bytes_per_cycle() const { return cycles ? double(total_bytes()) / cycles : 0.0; }
    bool ok() const { return data_ok && landed_ok && cycles > 0; }
};

uint32_t tiles_for(uint32_t tile_size, uint32_t max_bytes_per_thread) {
    return std::min(kNumTiles, max_bytes_per_thread / tile_size);
}

// Replicated L1 buffers; returned so the caller keeps the allocations alive for the run.
struct SrcDstBuffers {
    std::shared_ptr<distributed::MeshBuffer> src;
    std::shared_ptr<distributed::MeshBuffer> dst;
    std::shared_ptr<distributed::MeshBuffer> result;
};

SrcDstBuffers make_buffers(distributed::MeshDevice& mesh_device, uint32_t total_bytes) {
    auto make = [&](uint32_t bytes) {
        distributed::DeviceLocalBufferConfig local = {.page_size = bytes, .buffer_type = BufferType::L1};
        distributed::ReplicatedBufferConfig cfg = {.size = bytes};
        return distributed::MeshBuffer::create(cfg, local, &mesh_device);
    };
    return {.src = make(total_bytes), .dst = make(total_bytes), .result = make(NUM_RESULT_WORDS * sizeof(uint32_t))};
}

PointResult run_point(distributed::MeshDevice& mesh_device, const PointConfig& cfg) {
    constexpr CoreCoord core = {0, 0};
    const NodeCoord node{0, 0};

    PointResult res;
    res.cfg = cfg;
    res.num_tiles = tiles_for(cfg.tile_size, cfg.max_bytes_per_thread);
    const uint32_t region_bytes = res.num_tiles * cfg.tile_size;  // per-thread src (and dst) region
    const uint32_t total_bytes = region_bytes * cfg.num_threads;
    // NOC coordinates of the worker itself, for the loopback write in NOC mode.
    const CoreCoord noc_core = mesh_device.impl().get_device(0)->worker_core_from_logical_core(core);

    auto buffers = make_buffers(mesh_device, total_bytes);
    const uint32_t src_base = buffers.src->address();
    const uint32_t dst_base = buffers.dst->address();
    const uint32_t result_base = buffers.result->address();

    // Distinct word per address, seeded per point, so neither a thread landing in the wrong region
    // nor data left in dst by the previous point can pass the check (dst is not cleared).
    const uint32_t seed = 0xC0000000u ^ (cfg.tile_size * 0x9E3779B1u) ^ (cfg.packet_bytes * 0x85EBCA6Bu) ^
                          (cfg.num_threads << 8) ^ (cfg.wait_per_tile ? 0x5A5A0000u : 0u) ^
                          (cfg.use_noc ? 0x00A50000u : 0u);
    std::vector<uint32_t> src_data(total_bytes / sizeof(uint32_t));
    for (uint32_t i = 0; i < src_data.size(); i++) {
        src_data[i] = seed ^ (i * 2654435761u);
    }
    slow_dispatch::WriteToL1(mesh_device, core, src_base, src_data);
    std::vector<uint32_t> result_init(NUM_RESULT_WORDS, 0xFFFFFFFFu);
    slow_dispatch::WriteToL1(mesh_device, core, result_base, result_init);

    const KernelSpecName DM_KERNEL{"idma_perf_sweep"};
    KernelSpec dm_kernel_spec{
        .unique_id = DM_KERNEL,
        .source = kSweepKernel,
        .num_threads = cfg.num_threads,
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"src_addr",
                     "dst_addr",
                     "result_addr",
                     "tile_size",
                     "num_tiles",
                     "region_bytes",
                     "packet_bytes",
                     "vc_inc_per_packet",
                     "wait_per_tile",
                     "use_noc",
                     "noc_x",
                     "noc_y",
                     "test_id"},
            },
        .hw_config = DataMovementHardwareConfig{},
    };
    WorkUnitSpec main_wu{.name = "main", .kernels = {DM_KERNEL}, .target_nodes = node};
    ProgramSpec spec{.name = "idma_perf_sweep", .kernels = {dm_kernel_spec}, .work_units = {main_wu}};
    Program program(mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = DM_KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            node,
            {{"src_addr", src_base},
             {"dst_addr", dst_base},
             {"result_addr", result_base},
             {"tile_size", cfg.tile_size},
             {"num_tiles", res.num_tiles},
             {"region_bytes", region_bytes},
             {"packet_bytes", cfg.packet_bytes},
             {"vc_inc_per_packet", cfg.vc_inc_per_packet ? 1u : 0u},
             {"wait_per_tile", cfg.wait_per_tile ? 1u : 0u},
             {"use_noc", cfg.use_noc ? 1u : 0u},
             {"noc_x", static_cast<uint32_t>(noc_core.x)},
             {"noc_y", static_cast<uint32_t>(noc_core.y)},
             {"test_id", cfg.test_id}}),
    }};
    program.set_program_run_args(params);

    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range(mesh_device.shape());
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/true);

    std::vector<uint32_t> result;
    slow_dispatch::ReadFromL1(mesh_device, core, result_base, NUM_RESULT_WORDS * sizeof(uint32_t), result);
    const bool header_ok = result[NUM_TILES] == res.num_tiles && result[TILE_SIZE] == cfg.tile_size &&
                           result[NUM_THREADS] == cfg.num_threads && result[PACKET_BYTES] == cfg.packet_bytes &&
                           result[VC_INC_PER_PACKET] == (cfg.vc_inc_per_packet ? 1u : 0u) &&
                           result[WAIT_PER_TILE] == (cfg.wait_per_tile ? 1u : 0u) &&
                           result[USE_NOC] == (cfg.use_noc ? 1u : 0u);
    if (!header_ok) {
        log_error(
            tt::LogTest,
            "IDMA perf result header mismatch: tiles={} size={} threads={} packet={} vc_per_packet={} wait={} noc={}",
            result[NUM_TILES],
            result[TILE_SIZE],
            result[NUM_THREADS],
            result[PACKET_BYTES],
            result[VC_INC_PER_PACKET],
            result[WAIT_PER_TILE],
            result[USE_NOC]);
        return res;
    }
    // Earliest start to latest end over the threads, relative to thread 0's start (modulo 2^32: every window is far
    // shorter). start_skew is how far apart the threads began; a few hundred cycles at most, as they leave the same
    // barrier.
    int64_t first_start = 0;
    int64_t last_start = 0;
    int64_t last_end = 0;
    for (uint32_t t = 0; t < cfg.num_threads; t++) {
        const auto start = static_cast<int64_t>(static_cast<int32_t>(result[T_START_BASE + t] - result[T_START_BASE]));
        const auto end = static_cast<int64_t>(static_cast<int32_t>(result[T_END_BASE + t] - result[T_START_BASE]));
        first_start = std::min(first_start, start);
        last_start = std::max(last_start, start);
        last_end = std::max(last_end, end);
    }
    res.cycles = last_end > first_start ? static_cast<uint32_t>(last_end - first_start) : 0;
    res.start_skew = static_cast<uint32_t>(last_start - first_start);

    res.landed_ok = true;
    for (uint32_t t = 0; t < cfg.num_threads; t++) {
        if (result[TILES_LANDED_BASE + t] != res.num_tiles) {
            log_warning(
                tt::LogTest,
                "IDMA perf (threads={} tile={}): thread {} saw {}/{} tiles in dst after completion",
                cfg.num_threads,
                cfg.tile_size,
                t,
                result[TILES_LANDED_BASE + t],
                res.num_tiles);
            res.landed_ok = false;
        }
    }

    std::vector<uint32_t> dst_data;
    slow_dispatch::ReadFromL1(mesh_device, core, dst_base, total_bytes, dst_data);
    res.data_ok = (dst_data == src_data);
    for (uint32_t i = 0, reported = 0; !res.data_ok && i < src_data.size() && reported < 8; i++) {
        if (dst_data[i] != src_data[i]) {
            log_error(
                tt::LogTest,
                "IDMA perf mismatch (threads={} tile={}) word {} (thread {}): expected 0x{:08x}, got 0x{:08x}",
                cfg.num_threads,
                cfg.tile_size,
                i,
                (i * sizeof(uint32_t)) / region_bytes,
                src_data[i],
                dst_data[i]);
            reported++;
        }
    }
    return res;
}

void log_point(uint32_t test_id, const PointResult& r) {
    log_info(
        tt::LogTest,
        "{} perf test_id={} threads={} tile={:5} B packet={:5} B{} tiles={:3} bytes={:8} cycles={:8} "
        "(start skew {:4}) -> {:7.2f} B/cycle {}",
        r.cfg.use_noc ? "NOC" : "IDMA",
        test_id,
        r.cfg.num_threads,
        r.cfg.tile_size,
        r.cfg.packet_bytes,
        r.cfg.wait_per_tile ? " serialized" : "",
        r.num_tiles,
        r.total_bytes(),
        r.cycles,
        r.start_skew,
        r.bytes_per_cycle(),
        r.ok() ? "OK" : (r.data_ok ? "NOT LANDED AT COMPLETION" : "DATA MISMATCH"));
}

// Writes the points to $TT_METAL_HOME/generated/quasar_idma_perf/<csv_name> for plot_idma_perf.py.
void write_csv(uint32_t test_id, const std::vector<PointResult>& results, const std::string& csv_name) {
    const char* home = std::getenv("TT_METAL_HOME");
    const std::filesystem::path out_dir = std::filesystem::path(home ? home : ".") / "generated" / "quasar_idma_perf";
    std::filesystem::create_directories(out_dir);
    const auto csv_path = out_dir / csv_name;
    std::ofstream csv(csv_path, std::ios::trunc);
    csv << "test_id,num_threads,tile_size,packet_bytes,vc_inc_per_packet,wait_per_tile,use_noc,num_tiles,total_bytes,"
           "cycles,bytes_per_cycle,data_ok,landed_ok,start_skew\n";
    for (const auto& r : results) {
        csv << test_id << ',' << r.cfg.num_threads << ',' << r.cfg.tile_size << ',' << r.cfg.packet_bytes << ','
            << int(r.cfg.vc_inc_per_packet) << ',' << int(r.cfg.wait_per_tile) << ',' << int(r.cfg.use_noc) << ','
            << r.num_tiles << ',' << r.total_bytes() << ',' << r.cycles << ',' << r.bytes_per_cycle() << ','
            << int(r.data_ok) << ',' << int(r.landed_ok) << ',' << r.start_skew << '\n';
    }
    log_info(tt::LogTest, "IDMA perf results written to {}", csv_path.string());
}

bool run_points(
    distributed::MeshDevice& mesh_device,
    uint32_t test_id,
    const std::vector<PointConfig>& points,
    const std::string& csv_name) {
    std::vector<PointResult> results;
    results.reserve(points.size());
    bool pass = true;
    for (PointConfig cfg : points) {
        cfg.test_id = test_id;
        PointResult r = run_point(mesh_device, cfg);
        pass &= r.ok();
        log_point(test_id, r);
        results.push_back(r);
    }
    write_csv(test_id, results, csv_name);
    return pass;
}

// Pipelined tile-size sweep: default packet size, IDMA request VC advancing per transaction
// (913/914), or NOC loopback writes with the 8 KB default packet size (920/921).
std::vector<PointConfig> sweep_points(
    uint32_t num_threads, const std::vector<uint32_t>& tile_sizes, uint32_t max_bytes_per_thread, bool use_noc) {
    std::vector<PointConfig> points;
    points.reserve(tile_sizes.size());
    for (uint32_t tile_size : tile_sizes) {
        points.push_back(
            {.num_threads = num_threads,
             .tile_size = tile_size,
             .use_noc = use_noc,
             .max_bytes_per_thread = max_bytes_per_thread});
    }
    return points;
}

// Pipelined sweep with one MAX_BYTES_IN_PACKET for every tile size (922), IDMA and NOC, 1 and 6 DM cores. Tiles up to
// the packet size go out unsplit; larger tiles are split into packet_bytes packets (IDMA: VC advancing per packet).
// Same per-thread budgets as 913/914/920/921, so the default-packet runs of those tests are the direct reference.
std::vector<PointConfig> fixed_packet_points(
    const std::vector<uint32_t>& tile_sizes, uint32_t budget_per_core_count_one, bool large, uint32_t packet_bytes) {
    std::vector<PointConfig> points;
    points.reserve(4 * tile_sizes.size());  // {IDMA, NOC} x {1, 6 cores}
    for (bool use_noc : {false, true}) {
        for (uint32_t num_threads : {1u, kUserDmCores}) {
            const uint32_t max_bytes = large ? budget_per_core_count_one / num_threads : budget_per_core_count_one;
            for (uint32_t tile_size : tile_sizes) {
                points.push_back(
                    {.num_threads = num_threads,
                     .tile_size = tile_size,
                     .packet_bytes = packet_bytes,
                     .vc_inc_per_packet = !use_noc,
                     .use_noc = use_noc,
                     .max_bytes_per_thread = max_bytes});
            }
        }
    }
    return points;
}

// Pipelined packet-size sweep (915/916): per tile size, MAX_BYTES_IN_PACKET over powers of two from
// min_packet_bytes up to the tile size, request VC advancing per packet. packet == tile is no split.
std::vector<PointConfig> packet_sweep_points(
    uint32_t num_threads,
    const std::vector<uint32_t>& tile_sizes,
    uint32_t min_packet_bytes,
    uint32_t max_bytes_per_thread) {
    std::vector<PointConfig> points;
    for (uint32_t tile_size : tile_sizes) {
        for (uint32_t packet = min_packet_bytes; packet <= tile_size; packet *= 2) {
            points.push_back(
                {.num_threads = num_threads,
                 .tile_size = tile_size,
                 .packet_bytes = packet,
                 .vc_inc_per_packet = true,
                 .max_bytes_per_thread = max_bytes_per_thread});
        }
    }
    return points;
}

// Serialized single-core sweep (917 IDMA, 919 NOC): one transaction in flight, so cycles / tiles is
// the latency of one transaction. Per tile size: the default packet size, plus every
// MAX_BYTES_IN_PACKET from min_packet_bytes up to the tile size (IDMA: VC advancing per packet).
std::vector<PointConfig> serialized_points(
    const std::vector<uint32_t>& tile_sizes, uint32_t min_packet_bytes, uint32_t max_bytes_per_thread, bool use_noc) {
    std::vector<PointConfig> points;
    for (uint32_t tile_size : tile_sizes) {
        points.push_back(
            {.tile_size = tile_size,
             .wait_per_tile = true,
             .use_noc = use_noc,
             .max_bytes_per_thread = max_bytes_per_thread});
        for (uint32_t packet = min_packet_bytes; packet <= tile_size; packet *= 2) {
            points.push_back(
                {.tile_size = tile_size,
                 .packet_bytes = packet,
                 .vc_inc_per_packet = !use_noc,
                 .wait_per_tile = true,
                 .use_noc = use_noc,
                 .max_bytes_per_thread = max_bytes_per_thread});
        }
    }
    return points;
}

}  // namespace unit_tests::dm::quasar_idma_perf

class QuasarIdmaPerf : public QuasarMeshDeviceSingleCardFixture {};

using namespace unit_tests::dm::quasar_idma_perf;

// ---- 913 / 914: pipelined IDMA, bandwidth vs tile size ---------------------------------------------
TEST_F(QuasarIdmaPerf, IDMA_Sweep_SingleCore) {
    EXPECT_TRUE(run_points(
        device(),
        IDMA_SWEEP_SINGLE_CORE_TEST_ID,
        sweep_points(1, kTileSizes, kMaxBytesPerThread, false),
        "idma_sweep_single_core.csv"));
}

TEST_F(QuasarIdmaPerf, IDMA_Sweep_AllCores) {
    EXPECT_TRUE(run_points(
        device(),
        IDMA_SWEEP_ALL_CORES_TEST_ID,
        sweep_points(kUserDmCores, kTileSizes, kMaxBytesPerThread, false),
        "idma_sweep_all_cores.csv"));
}

TEST_F(QuasarIdmaPerf, IDMA_Sweep_SingleCore_LargeTiles) {
    EXPECT_TRUE(run_points(
        device(),
        IDMA_SWEEP_SINGLE_CORE_TEST_ID,
        sweep_points(1, kLargeTileSizes, kLargeTileBudget, false),
        "idma_sweep_single_core_large.csv"));
}

TEST_F(QuasarIdmaPerf, IDMA_Sweep_AllCores_LargeTiles) {
    EXPECT_TRUE(run_points(
        device(),
        IDMA_SWEEP_ALL_CORES_TEST_ID,
        sweep_points(kUserDmCores, kLargeTileSizes, kLargeTileBudget / kUserDmCores, false),
        "idma_sweep_all_cores_large.csv"));
}

// ---- 915 / 916: pipelined IDMA, MAX_BYTES_IN_PACKET sweep ------------------------------------------
TEST_F(QuasarIdmaPerf, IDMA_PacketSweep_SingleCore) {
    EXPECT_TRUE(run_points(
        device(),
        IDMA_PACKET_SWEEP_SINGLE_CORE_TEST_ID,
        packet_sweep_points(1, kTileSizes, kMinPacketBytes, kPacketSweepMaxBytesPerThread),
        "idma_packet_sweep_single_core.csv"));
}

TEST_F(QuasarIdmaPerf, IDMA_PacketSweep_AllCores) {
    EXPECT_TRUE(run_points(
        device(),
        IDMA_PACKET_SWEEP_ALL_CORES_TEST_ID,
        packet_sweep_points(kUserDmCores, kTileSizes, kMinPacketBytes, kPacketSweepMaxBytesPerThread),
        "idma_packet_sweep_all_cores.csv"));
}

TEST_F(QuasarIdmaPerf, IDMA_PacketSweep_SingleCore_LargeTiles) {
    EXPECT_TRUE(run_points(
        device(),
        IDMA_PACKET_SWEEP_SINGLE_CORE_TEST_ID,
        packet_sweep_points(1, kLargeTileSizes, kLargeTileMinPacketBytes, kLargePacketSweepBudget),
        "idma_packet_sweep_single_core_large.csv"));
}

TEST_F(QuasarIdmaPerf, IDMA_PacketSweep_AllCores_LargeTiles) {
    EXPECT_TRUE(run_points(
        device(),
        IDMA_PACKET_SWEEP_ALL_CORES_TEST_ID,
        packet_sweep_points(
            kUserDmCores, kLargeTileSizes, kLargeTileMinPacketBytes, kLargePacketSweepBudget / kUserDmCores),
        "idma_packet_sweep_all_cores_large.csv"));
}

// ---- 917 / 919: one transaction in flight, IDMA vs NOC ---------------------------------------------
TEST_F(QuasarIdmaPerf, IDMA_Serialized_SingleCore) {
    EXPECT_TRUE(run_points(
        device(),
        IDMA_SERIALIZED_SINGLE_CORE_TEST_ID,
        serialized_points(kTileSizes, kMinPacketBytes, kMaxBytesPerThread, false),
        "idma_serialized_single_core.csv"));
}

TEST_F(QuasarIdmaPerf, IDMA_Serialized_SingleCore_LargeTiles) {
    EXPECT_TRUE(run_points(
        device(),
        IDMA_SERIALIZED_SINGLE_CORE_TEST_ID,
        serialized_points(kLargeTileSizes, kLargeTileMinPacketBytes, kLargePacketSweepBudget, false),
        "idma_serialized_single_core_large.csv"));
}

TEST_F(QuasarIdmaPerf, NOC_Serialized_SingleCore) {
    EXPECT_TRUE(run_points(
        device(),
        NOC_SERIALIZED_SINGLE_CORE_TEST_ID,
        serialized_points(kTileSizes, kMinPacketBytes, kMaxBytesPerThread, true),
        "noc_serialized_single_core.csv"));
}

TEST_F(QuasarIdmaPerf, NOC_Serialized_SingleCore_LargeTiles) {
    EXPECT_TRUE(run_points(
        device(),
        NOC_SERIALIZED_SINGLE_CORE_TEST_ID,
        serialized_points(kLargeTileSizes, kLargeTileMinPacketBytes, kLargePacketSweepBudget, true),
        "noc_serialized_single_core_large.csv"));
}

// ---- 920 / 921: pipelined NOC loopback, the reference for 913 / 914 --------------------------------
TEST_F(QuasarIdmaPerf, NOC_Sweep_SingleCore) {
    EXPECT_TRUE(run_points(
        device(),
        NOC_SWEEP_SINGLE_CORE_TEST_ID,
        sweep_points(1, kTileSizes, kMaxBytesPerThread, true),
        "noc_sweep_single_core.csv"));
}

TEST_F(QuasarIdmaPerf, NOC_Sweep_AllCores) {
    EXPECT_TRUE(run_points(
        device(),
        NOC_SWEEP_ALL_CORES_TEST_ID,
        sweep_points(kUserDmCores, kTileSizes, kMaxBytesPerThread, true),
        "noc_sweep_all_cores.csv"));
}

TEST_F(QuasarIdmaPerf, NOC_Sweep_SingleCore_LargeTiles) {
    EXPECT_TRUE(run_points(
        device(),
        NOC_SWEEP_SINGLE_CORE_TEST_ID,
        sweep_points(1, kLargeTileSizes, kLargeTileBudget, true),
        "noc_sweep_single_core_large.csv"));
}

TEST_F(QuasarIdmaPerf, NOC_Sweep_AllCores_LargeTiles) {
    EXPECT_TRUE(run_points(
        device(),
        NOC_SWEEP_ALL_CORES_TEST_ID,
        sweep_points(kUserDmCores, kLargeTileSizes, kLargeTileBudget / kUserDmCores, true),
        "noc_sweep_all_cores_large.csv"));
}

// ---- 922: one MAX_BYTES_IN_PACKET (2 KB) for every tile size, IDMA vs NOC, 1 and 6 DM cores -----------------
TEST_F(QuasarIdmaPerf, Fixed2KPacket_Sweep) {
    EXPECT_TRUE(run_points(
        device(),
        FIXED_PACKET_SWEEP_TEST_ID,
        fixed_packet_points(kTileSizes, kMaxBytesPerThread, false, kFixedPacketBytes),
        "fixed_2k_packet_sweep.csv"));
}

TEST_F(QuasarIdmaPerf, Fixed2KPacket_Sweep_LargeTiles) {
    EXPECT_TRUE(run_points(
        device(),
        FIXED_PACKET_SWEEP_TEST_ID,
        fixed_packet_points(kLargeTileSizes, kLargeTileBudget, true, kFixedPacketBytes),
        "fixed_2k_packet_sweep_large.csv"));
}

}  // namespace tt::tt_metal
