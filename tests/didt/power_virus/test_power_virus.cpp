// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole power virus: runs constant load in four domains, each enabled and
// throttled on its own, until a duration elapses or Ctrl-C.
//
//   TRISC  – MVMUL loop from pre-filled L1 (the MaxUtil compute kernel)
//   DRAM   – BRISC on every worker reads round-robin across all DRAM banks
//   NOC    – NCRISC posted L1-to-L1 writes along long row/column ring routes
//   ETH    – active ERISC0 bidirectional traffic on every link between opened chips
//
// Each Tensix core has a small L1 control block (kernels/pv_common.hpp). The
// host launches the programs without waiting, sleeps, then writes STOP to every
// core and waits for the programs to finish. Every generator writes a
// [elapsed, count] record that the host turns into utilization and bandwidth.
//
// On each Tensix core BRISC and NCRISC use opposite NOCs: in dedicated NOC mode
// they share command buffer 0 and the transaction counters of a NOC.
//
// Knobs are environment variables, documented in tests/didt/power_virus/README.md.

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fmt/core.h>
#include <gtest/gtest.h>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/program.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt_metal/test_utils/stimulus.hpp>
#include <distributed/mesh_device_impl.hpp>
#include "multi_device_fixture.hpp"
#include "tt_metal/tt_metal/eth/eth_test_common.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/program/slow_dispatch.hpp"
#include "llrt/tt_cluster.hpp"

#include "kernels/pv_common.hpp"
#include "noc_virus_routes.hpp"

namespace tt::tt_metal {

namespace unit_tests::didt::power_virus {

using std::shared_ptr;

constexpr const char* kKernelDir = "tests/didt/power_virus/kernels/";
constexpr uint32_t kNumTiles = 8;
constexpr uint32_t kTileBytes = 32 * 32 * 2;  // float16_b
constexpr uint32_t kUsefulFpuCyclesPerTile = 8 * 16;
constexpr uint32_t kDramPagesPerBank = 16;
constexpr uint32_t kDramDefaultXferBytes = 8192;
constexpr uint32_t kDramMaxXferBytes = 16384;
constexpr uint32_t kNocMaxXferBytes = 65536;
constexpr uint32_t kEthMaxXferBytes = 8192;
constexpr uint32_t kEthDefaultSlots = 8;
constexpr uint32_t kEthTimingPageBytes = 64;
constexpr uint32_t kDefaultPeriodUnits = 256;       // ~97 µs at 1.35 GHz
constexpr uint32_t kDefaultDutyPeriodUnits = 4096;  // ~1.6 ms at 1.35 GHz
constexpr double kNominalAiclkHz = 1.35e9;
constexpr double kDramBankGBps = 64.0;             // Blackhole GDDR6 per bank
constexpr double kEthLinkGBps400G = 48.0;          // per direction, measured on p150b (400G)
constexpr double kEthLinkGBps200G = 24.1;          // per direction, Blackhole Galaxy / UBB (200G)
constexpr uint32_t kOutputSentinel = 0xFFFFFFFFu;  // PACK must overwrite every output word
constexpr uint32_t kMaxIdleUnits = 1u << 20;
constexpr uint32_t kTriscDetSliceWords = 64;       // matches kDetSliceWords in pv_compute.cpp
constexpr uint32_t kTriscDetGoldenLoops = 2 * (kNumTiles * (kTileBytes / sizeof(uint32_t)) / kTriscDetSliceWords);

// ---------------------------------------------------------------------------
// Knobs
// ---------------------------------------------------------------------------

std::optional<int64_t> parse_int(const char* text) {
    const std::string_view value(text);
    int64_t parsed = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size()) {
        return std::nullopt;
    }
    return parsed;
}

/// Reads an integer env var in [lo, hi]; nullopt (with a warning if set but invalid) otherwise.
std::optional<uint32_t> env_u32(const std::string& name, uint32_t lo, uint32_t hi) {
    const char* env = std::getenv(name.c_str());
    if (env == nullptr) {
        return std::nullopt;
    }
    const auto val = parse_int(env);
    if (val.has_value() && *val >= lo && *val <= hi) {
        return static_cast<uint32_t>(*val);
    }
    log_warning(LogTest, "{}='{}' is not an integer in [{}, {}] – ignored", name, env, lo, hi);
    return std::nullopt;
}

bool is_pow2(uint32_t v) { return v != 0 && (v & (v - 1)) == 0; }

/// Reads a floating-point env var in [lo, hi]; nullopt (with a warning if set but invalid) otherwise.
std::optional<double> env_double(const std::string& name, double lo, double hi) {
    const char* env = std::getenv(name.c_str());
    if (env == nullptr) {
        return std::nullopt;
    }
    char* end = nullptr;
    const double val = std::strtod(env, &end);
    if (end != env && *end == '\0' && std::isfinite(val) && val >= lo && val <= hi) {
        return val;
    }
    log_warning(LogTest, "{}='{}' is not a number in [{}, {}] – ignored", name, env, lo, hi);
    return std::nullopt;
}

bool env_bool(const char* name, bool default_val) {
    const char* s = std::getenv(name);
    if (s == nullptr) {
        return default_val;
    }
    const std::string v(s);
    return !v.empty() && v != "0" && v != "false";
}

/// Chip-wide hot/quiet duty cycle on top of every generator's own throttle.
struct Duty {
    uint32_t pct = 100;
    uint32_t period_units = 0;  // 0 = off
    uint32_t active_units = 0;
    double fraction() const { return period_units ? static_cast<double>(active_units) / period_units : 1.0; }
    std::string describe() const {
        if (period_units == 0) {
            return "off";
        }
        const uint32_t quiet = period_units - active_units;
        return fmt::format(
            "{:.2f}% ({}/{} × 512 ticks hot, {} × 512 quiet)",
            100.0 * fraction(),
            active_units,
            period_units,
            quiet);
    }
};

/// One generator's resolved knobs. Kernels take [mode, a, b] (pv_common.hpp).
struct Throttle {
    bool on = false;
    uint32_t pct = 0;
    uint32_t xfer_bytes = 0;  // 0 for TRISC
    uint32_t mode = pv::kModeFull;
    uint32_t a = 0;
    uint32_t b = 0;

    /// Expected fraction of the generator's full rate, before the duty cycle;
    /// 0 when it is not predictable (burst mode).
    double expected_fraction() const {
        switch (mode) {
            case pv::kModeFull: return 1.0;
            case pv::kModeSmooth: return pct / 100.0;
            case pv::kModePhase: return static_cast<double>(b) / a;
            default: return 0.0;
        }
    }

    std::string describe() const {
        if (!on) {
            return "off";
        }
        std::string s = xfer_bytes != 0 ? fmt::format("{} B transfers, ", xfer_bytes) : "";
        switch (mode) {
            case pv::kModeSmooth:
                return s + (xfer_bytes == 0
                                ? fmt::format("{}% smooth (~{:.1f}% FPU util, {} NOPs per tile)", pct, 92.0 * pct / 100.0, a)
                                : fmt::format("{}% smooth", pct));
            case pv::kModePhase: return s + fmt::format("{}% phase-locked ({}/{} × 512 ticks)", pct, b, a);
            case pv::kModeBurst: return s + fmt::format("burst {} then idle {} × 512 ticks", a, b);
            default: return s + (xfer_bytes == 0 ? "100% (~92% FPU util)" : "100%");
        }
    }
};

/// FPU NOPs per tile for a fraction of full utilization, interpolated from the
/// MaxUtil calibration on Blackhole (wait cycles per tile → measured FPU
/// utilization, where 92% is the unthrottled loop). nullopt below ~11%, where
/// the NOP count no longer fits in the unrolled MATH loop.
std::optional<uint32_t> trisc_nops_for_pct(uint32_t pct) {
    static constexpr std::array<std::pair<double, double>, 10> kTable = {{
        {10, 1100},
        {20, 500},
        {30, 280},
        {40, 180},
        {50, 120},
        {60, 75},
        {70, 47},
        {80, 23},
        {90, 6},
        {92, 0},
    }};
    const double util = 92.0 * pct / 100.0;
    if (util < kTable.front().first) {
        return std::nullopt;
    }
    for (size_t i = 0; i + 1 < kTable.size(); ++i) {
        const auto [u0, c0] = kTable[i];
        const auto [u1, c1] = kTable[i + 1];
        if (util <= u1) {
            return static_cast<uint32_t>(std::lround(c0 + (c1 - c0) * (util - u0) / (u1 - u0)));
        }
    }
    return 0;
}

uint32_t read_period(const std::string& name, uint32_t default_units) {
    if (auto p = env_u32(name, 2, 1u << 20)) {
        if (is_pow2(*p)) {
            return *p;
        }
        log_warning(LogTest, "{}={} is not a power of two – using {}", name, *p, default_units);
    }
    return default_units;
}

/// <prefix> = utilization % (0 = off). Below 100 the load is smooth by default;
/// <prefix>_MODE=phase switches to the phase-locked mode (<prefix>_PERIOD_512).
/// <prefix>_BURST / _IDLE_512 select burst/idle mode. max_xfer == 0 means the
/// generator has no transfer size (TRISC).
Throttle read_throttle(
    const std::string& prefix, uint32_t default_pct, uint32_t default_xfer, uint32_t min_xfer, uint32_t max_xfer) {
    Throttle t;
    t.pct = env_u32(prefix, 0, 100).value_or(default_pct);
    if (max_xfer != 0) {
        t.xfer_bytes = default_xfer;
        if (auto v = env_u32(prefix + "_XFER_BYTES", 0, max_xfer)) {
            if (*v == 0 || (is_pow2(*v) && *v >= min_xfer)) {
                t.xfer_bytes = *v;
            } else {
                log_warning(
                    LogTest,
                    "{}_XFER_BYTES={} must be 0 or a power of two in [{}, {}] – ignored",
                    prefix,
                    *v,
                    min_xfer,
                    max_xfer);
            }
        }
        if (t.xfer_bytes == 0) {
            t.pct = 0;
        }
    }
    t.on = t.pct != 0;
    if (!t.on) {
        return t;
    }

    const auto burst = env_u32(prefix + "_BURST", 1, 1u << 24);
    if (burst.has_value()) {
        t.mode = pv::kModeBurst;
        t.a = *burst;
        t.b = env_u32(prefix + "_IDLE_512", 0, kMaxIdleUnits).value_or(0);
        if (t.pct != 100) {
            log_warning(LogTest, "{}={} is ignored because {}_BURST is set", prefix, t.pct, prefix);
        }
        return t;
    }
    if (t.pct == 100) {
        return t;
    }

    std::string mode = "smooth";
    if (const char* m = std::getenv((prefix + "_MODE").c_str())) {
        mode = m;
        if (mode != "smooth" && mode != "phase") {
            log_warning(LogTest, "{}_MODE='{}' is not smooth or phase – using smooth", prefix, mode);
            mode = "smooth";
        }
    }
    if (mode == "smooth" && max_xfer == 0 && !trisc_nops_for_pct(t.pct).has_value()) {
        log_warning(LogTest, "{}={} is below the smooth TRISC range (~11%) – using phase-locked mode", prefix, t.pct);
        mode = "phase";
    }
    if (mode == "phase") {
        t.mode = pv::kModePhase;
        t.a = read_period(prefix + "_PERIOD_512", kDefaultPeriodUnits);
        t.b = std::max<uint32_t>(1, (t.a * t.pct + 50) / 100);
    } else if (max_xfer == 0) {
        t.mode = pv::kModeSmooth;
        t.a = *trisc_nops_for_pct(t.pct);
        t.b = 1;
    } else {
        t.mode = pv::kModeSmooth;
        t.a = 100 - t.pct;
        t.b = t.pct;
    }
    return t;
}

/// Defaults a test entry point applies when the matching env var is unset.
struct PvDefaults {
    uint32_t duration_s = 10;
    uint32_t trisc = 100;
    uint32_t dram = 0;
    uint32_t noc = 0;
    uint32_t eth = 0;
    bool super_sync = false;
};

struct PvConfig {
    uint32_t duration_s = 10;  // 0 = until Ctrl-C
    bool super_sync = false;
    bool determinism = true;
    bool verbose = false;
    Throttle trisc;
    Throttle dram;
    Throttle noc;
    Throttle eth;
    Duty duty;
    std::optional<double> eth_link_gbps_override;
    uint32_t eth_startup_delay_ticks = 0;
};

PvConfig read_config(const PvDefaults& defaults) {
    PvConfig cfg;
    cfg.duration_s = env_u32("PV_DURATION_S", 0, 1u << 30).value_or(defaults.duration_s);
    cfg.super_sync = env_bool("PV_SUPER_SYNC", defaults.super_sync);
    cfg.determinism = env_bool("PV_DETERMINISM", true);
    cfg.verbose = env_bool("PV_VERBOSE", false);
    cfg.trisc = read_throttle("PV_TRISC", defaults.trisc, 0, 0, 0);
    cfg.dram = read_throttle("PV_DRAM", defaults.dram, kDramDefaultXferBytes, 64, kDramMaxXferBytes);
    cfg.noc = read_throttle("PV_NOC", defaults.noc, kNocMaxXferBytes, 64, kNocMaxXferBytes);
    cfg.eth = read_throttle("PV_ETH", defaults.eth, kEthMaxXferBytes, 64, kEthMaxXferBytes);
    cfg.eth_link_gbps_override = env_double("PV_ETH_LINK_GBPS", 1.0, 200.0);
    cfg.eth_startup_delay_ticks = env_u32("PV_ETH_STARTUP_DELAY_TICKS", 0, UINT32_MAX).value_or(0);

    const auto duty_quiet = env_u32("PV_DUTY_QUIET_512", 1, (1u << 20) - 1);
    cfg.duty.pct = env_u32("PV_DUTY_CYCLE_PCT", 1, 100).value_or(100);
    if (duty_quiet.has_value()) {
        cfg.duty.period_units = read_period("PV_DUTY_PERIOD_512", kDefaultDutyPeriodUnits);
        if (*duty_quiet >= cfg.duty.period_units) {
            log_warning(
                LogTest,
                "PV_DUTY_QUIET_512={} must be < PV_DUTY_PERIOD_512={} – clamping to {}",
                *duty_quiet,
                cfg.duty.period_units,
                cfg.duty.period_units - 1);
            cfg.duty.active_units = 1;
        } else {
            cfg.duty.active_units = cfg.duty.period_units - *duty_quiet;
        }
        if (cfg.duty.pct != 100) {
            log_warning(LogTest, "PV_DUTY_CYCLE_PCT={} is ignored because PV_DUTY_QUIET_512 is set", cfg.duty.pct);
        }
    } else if (cfg.duty.pct < 100) {
        cfg.duty.period_units = read_period("PV_DUTY_PERIOD_512", kDefaultDutyPeriodUnits);
        cfg.duty.active_units = std::max<uint32_t>(1, (cfg.duty.period_units * cfg.duty.pct + 50) / 100);
    }
    if (cfg.super_sync && !cfg.trisc.on && !cfg.dram.on && !cfg.noc.on) {
        cfg.super_sync = false;
    }
    return cfg;
}

/// Nominal per-direction full-rate Ethernet link bandwidth for a chip.
/// Overridden by PV_ETH_LINK_GBPS; otherwise 24.1 GB/s on Blackhole Galaxy
/// (200G links) and 48.0 GB/s on p150/p300 (400G links).
double resolve_eth_link_gbps(ChipId chip, const PvConfig& cfg) {
    if (cfg.eth_link_gbps_override.has_value()) {
        return *cfg.eth_link_gbps_override;
    }
    const auto& cluster = MetalContext::instance().get_cluster();
    const auto board = cluster.get_board_type(chip);
    if (board == BoardType::UBB_BLACKHOLE || cluster.get_cluster_type() == ClusterType::BLACKHOLE_GALAXY) {
        return kEthLinkGBps200G;
    }
    return kEthLinkGBps400G;
}

// ---------------------------------------------------------------------------
// Per-device setup
// ---------------------------------------------------------------------------

struct NocRoute {
    uint32_t noc;
    CoreCoord dst;  // logical
};

struct EthLink {
    CoreCoord core;  // logical ETH core
    ChipId peer_chip;
    CoreCoord peer_core;
    uint32_t role;  // 0 or 1; opposite on the peer
};

struct DeviceRun {
    shared_ptr<distributed::MeshDevice> mesh_device;
    IDevice* device = nullptr;
    CoreRange grid{{0, 0}, {0, 0}};

    // Tensix L1 layout
    uint32_t ctrl = 0;
    uint32_t in0_a = 0;
    uint32_t in0_b = 0;
    uint32_t in1 = 0;
    uint32_t out = 0;
    uint32_t golden_a = 0;
    uint32_t golden_b = 0;
    uint32_t dram_staging = 0;
    uint32_t noc_src_buffer = 0;
    uint32_t noc_dst_buffer = 0;

    uint32_t num_banks = 0;
    shared_ptr<Buffer> dram_buffer;
    std::map<CoreCoord, NocRoute> routes;  // source core -> route
    std::set<CoreCoord> noc_dst_cores;     // destination cores receiving NOC writes
    std::vector<uint32_t> noc_pattern;     // expected NOC payload words

    std::vector<EthLink> links;
    double eth_link_gbps = kEthLinkGBps400G;
    uint32_t eth_l1_base = 0;
    uint32_t eth_num_slots = kEthDefaultSlots;
    shared_ptr<Buffer> eth_timing_buffer;

    Program program;
};

std::vector<uint32_t> random_bf16_tiles(uint32_t num_tiles, int seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, 1.0f);
    std::vector<bfloat16> values(num_tiles * 32 * 32);
    std::generate(values.begin(), values.end(), [&]() { return bfloat16(dis(gen)); });
    return tt::test_utils::pack_vector<uint32_t, bfloat16>(values);
}

/// xorshift pattern for the NOC buffer, so transfers toggle data (never equals pv::kSentinel).
std::vector<uint32_t> xorshift_words(uint32_t num_words, uint32_t seed) {
    std::vector<uint32_t> words(num_words);
    uint32_t rng = seed;
    for (auto& w : words) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        w = (rng == pv::kSentinel) ? (rng ^ 1u) : rng;
    }
    return words;
}

void layout_l1(DeviceRun& run, const PvConfig& cfg) {
    const auto& hal = MetalContext::instance().hal();
    const uint32_t base = hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    const uint32_t size = hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    auto align = [](uint32_t a) { return (a + 63) & ~63u; };
    uint32_t addr = align(base);
    run.ctrl = addr;
    addr += pv::kControlBytes;
    const uint32_t tile_buf = kNumTiles * kTileBytes;
    run.in0_a = align(addr);
    run.in0_b = run.in0_a + tile_buf;
    run.in1 = run.in0_b + tile_buf;
    run.out = run.in1 + tile_buf;
    run.golden_a = run.out + tile_buf;
    run.golden_b = run.golden_a + tile_buf;
    run.dram_staging = align(run.golden_b + tile_buf);
    run.noc_src_buffer = align(run.dram_staging + kDramMaxXferBytes);
    const uint32_t noc_bytes = std::max<uint32_t>(cfg.noc.xfer_bytes, 64);
    run.noc_dst_buffer = cfg.determinism ? align(run.noc_src_buffer + noc_bytes) : run.noc_src_buffer;
    const uint32_t end = run.noc_dst_buffer + noc_bytes;
    TT_FATAL(end <= base + size, "Power-virus L1 layout ({} B) exceeds unreserved L1 ({} B)", end - base, size);
}

/// Writes the control block, the MVMUL inputs and the NOC buffer to every worker.
void init_tensix_l1(DeviceRun& run, const PvConfig& cfg) {
    std::vector<uint32_t> ctrl(pv::kControlBytes / sizeof(uint32_t), 0);
    ctrl[pv::kGo / 4] = cfg.super_sync ? 0 : 1;
    ctrl[pv::kFinal / 4] = pv::kFinalUnset;

    std::vector<uint32_t> trisc_l1;
    if (cfg.trisc.on) {
        trisc_l1 = random_bf16_tiles(kNumTiles, 42);
        const auto in0_b = random_bf16_tiles(kNumTiles, 44);
        const auto in1 = random_bf16_tiles(kNumTiles, 43);
        trisc_l1.insert(trisc_l1.end(), in0_b.begin(), in0_b.end());
        trisc_l1.insert(trisc_l1.end(), in1.begin(), in1.end());
        // out, golden_a and golden_b are contiguous; all start as kOutputSentinel.
        trisc_l1.insert(trisc_l1.end(), 3 * kNumTiles * kTileBytes / sizeof(uint32_t), kOutputSentinel);
    }
    std::vector<uint32_t> dram_sentinel =
        (cfg.dram.on && cfg.determinism)
            ? std::vector<uint32_t>(cfg.dram.xfer_bytes / sizeof(uint32_t), pv::kSentinel)
            : std::vector<uint32_t>{};
    if (cfg.noc.on) {
        run.noc_pattern = xorshift_words(cfg.noc.xfer_bytes / sizeof(uint32_t), 0xaaaaaaaau);
    }
    std::vector<uint32_t> noc_sentinel =
        (cfg.noc.on && cfg.determinism)
            ? std::vector<uint32_t>(cfg.noc.xfer_bytes / sizeof(uint32_t), pv::kSentinel)
            : std::vector<uint32_t>{};

    for (const auto& core : run.grid) {
        detail::WriteToDeviceL1(run.device, core, run.ctrl, ctrl);
        if (cfg.trisc.on) {
            detail::WriteToDeviceL1(run.device, core, run.in0_a, trisc_l1);
        }
        if (!dram_sentinel.empty()) {
            detail::WriteToDeviceL1(run.device, core, run.dram_staging, dram_sentinel);
        }
        if (cfg.noc.on) {
            detail::WriteToDeviceL1(run.device, core, run.noc_src_buffer, run.noc_pattern);
            if (!noc_sentinel.empty()) {
                detail::WriteToDeviceL1(run.device, core, run.noc_dst_buffer, noc_sentinel);
            }
        }
    }
}

void setup_dram(DeviceRun& run, const PvConfig& cfg) {
    if (!cfg.dram.on) {
        return;
    }
    run.num_banks = run.device->allocator()->get_num_banks(BufferType::DRAM);
    const uint32_t xfer = cfg.dram.xfer_bytes;
    const uint32_t xfer_words = xfer / sizeof(uint32_t);
    run.dram_buffer = BufferImpl::create(run.device, run.num_banks * kDramPagesPerBank * xfer, xfer, BufferType::DRAM);
    std::vector<uint32_t> pattern(run.dram_buffer->size() / sizeof(uint32_t));
    for (size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = pv::dram_expected_word(static_cast<uint32_t>(i % xfer_words));
    }
    detail::WriteToBuffer(run.dram_buffer, pattern);
}

/// Maps the NOC routes (physical NOC0 coordinates) onto this device's
/// worker grid. Routes whose destination is outside the grid are dropped.
void setup_noc_routes(DeviceRun& run, const PvConfig& cfg) {
    if (!cfg.noc.on) {
        return;
    }
    const auto& soc = MetalContext::instance().get_cluster().get_soc_desc(run.device->id());
    std::map<std::pair<uint32_t, uint32_t>, CoreCoord> noc0_to_logical;
    std::map<CoreCoord, std::pair<uint32_t, uint32_t>> logical_to_noc0;
    uint32_t live = 0;
    for (const auto& core : run.grid) {
        const auto n = soc.translate_coord_to(
            {core.x, core.y, tt::CoreType::TENSIX, tt::CoordSystem::LOGICAL}, tt::CoordSystem::NOC0);
        noc0_to_logical[{n.x, n.y}] = core;
        logical_to_noc0[core] = {n.x, n.y};
        live |= 1u << n.x;
    }
    uint32_t per_noc[2] = {0, 0};
    for (const auto& core : run.grid) {
        const auto [x, y] = logical_to_noc0.at(core);
        noc_virus::Route r{};
        if (!noc_virus::find_route(live, x, y, &r)) {
            continue;
        }
        const auto dst = noc0_to_logical.find({r.dst_x, r.dst_y});
        if (dst == noc0_to_logical.end()) {
            continue;
        }
        run.routes[core] = {r.noc, dst->second};
        run.noc_dst_cores.insert(dst->second);
        per_noc[r.noc]++;
    }
    log_info(
        LogTest,
        "Device {}: NOC virus – {} routes ({} on NOC0, {} on NOC1), {}",
        run.device->id(),
        run.routes.size(),
        per_noc[0],
        per_noc[1],
        cfg.noc.describe());
}

/// Finds every link that is up and whose peer chip is also being run.
void setup_eth_links(DeviceRun& run, const PvConfig& cfg, const std::set<ChipId>& dispatched_chips) {
    if (!cfg.eth.on) {
        return;
    }
    auto& cluster = MetalContext::instance().get_cluster();
    const ChipId chip = run.device->id();
    uint32_t links_up = 0;
    for (const auto& core : run.device->get_active_ethernet_cores(/*skip_reserved_tunnel_cores=*/true)) {
        if (!cluster.is_ethernet_link_up(chip, core)) {
            continue;
        }
        ++links_up;
        // Skip links that leave this cluster (e.g. Galaxy exit links).
        const auto chan = cluster.get_soc_desc(chip).logical_eth_core_to_chan_map.at(core);
        const auto& internal = cluster.get_ethernet_connections();
        if (!internal.contains(chip) || !internal.at(chip).contains(chan)) {
            continue;
        }
        const auto [peer_chip, peer_core] = run.device->get_connected_ethernet_core(core);
        if (!dispatched_chips.contains(peer_chip)) {
            continue;
        }
        const bool lower =
            chip < peer_chip ||
            (chip == peer_chip && (core.x < peer_core.x || (core.x == peer_core.x && core.y < peer_core.y)));
        run.links.push_back({core, peer_chip, peer_core, lower ? 0u : 1u});
    }
    if (run.links.empty()) {
        log_info(
            LogTest,
            "Device {}: ETH link traffic skipped – {} link(s) up, none to a chip in this run{}",
            chip,
            links_up,
            dispatched_chips.size() == 1 ? " (use PowerVirus_AllDevices)" : "");
        return;
    }

    run.eth_link_gbps = resolve_eth_link_gbps(chip, cfg);

    const auto& hal = MetalContext::instance().hal();
    run.eth_l1_base = hal.get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::UNRESERVED);
    const uint32_t eth_l1_size = hal.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::UNRESERVED);
    auto l1_bytes = [&](uint32_t slots) { return pv::kEthHeaderBytes + 2 * slots * (cfg.eth.xfer_bytes + 16); };
    while (run.eth_num_slots > 2 && l1_bytes(run.eth_num_slots) > eth_l1_size) {
        run.eth_num_slots /= 2;
    }
    TT_FATAL(
        l1_bytes(run.eth_num_slots) <= eth_l1_size,
        "ETH link buffers ({} B) do not fit in {} B of ETH L1; reduce PV_ETH_XFER_BYTES",
        l1_bytes(run.eth_num_slots),
        eth_l1_size);

    run.eth_timing_buffer =
        BufferImpl::create(run.device, run.links.size() * kEthTimingPageBytes, kEthTimingPageBytes, BufferType::DRAM);
    std::vector<uint32_t> zeros(run.eth_timing_buffer->size() / sizeof(uint32_t), 0);
    detail::WriteToBuffer(run.eth_timing_buffer, zeros);
    for (const auto& link : run.links) {
        std::vector<uint32_t> stop{0};
        detail::WriteToDeviceL1(run.device, link.core, run.eth_l1_base + pv::kEthStop, stop, CoreType::ETH);
    }
    log_info(
        LogTest,
        "Device {}: ETH links – {} of {} up, {} slots, link rate {:.1f} GB/s, {}",
        chip,
        run.links.size(),
        links_up,
        run.eth_num_slots,
        run.eth_link_gbps,
        cfg.eth.describe());
}

// ---------------------------------------------------------------------------
// Program
// ---------------------------------------------------------------------------

std::vector<uint32_t> throttle_args(const Throttle& t, const Duty& duty) {
    return {t.mode, t.a, t.b, duty.period_units, duty.active_units};
}

/// Smooth mode for a generator that shares a resource or cannot time its own
/// work: rate mode, one transfer every N ticks. full_gbps is the generator's
/// full rate per core or link; ticks are counted at the nominal AICLK.
std::vector<uint32_t> rate_throttle_args(const Throttle& t, const Duty& duty, double full_gbps) {
    if (t.mode != pv::kModeSmooth) {
        return throttle_args(t, duty);
    }
    const double bytes_per_tick = full_gbps * 1e9 / kNominalAiclkHz * t.pct / 100.0;
    const auto ticks = static_cast<uint32_t>(std::max(1.0, std::round(t.xfer_bytes / bytes_per_tick)));
    return {pv::kModeRate, ticks, 0, duty.period_units, duty.active_units};
}

void build_program(DeviceRun& run, const PvConfig& cfg) {
    IDevice* device = run.device;
    run.program = CreateProgram();
    Program& program = run.program;
    const CoreRangeSet all_cores(run.grid);

    if (cfg.trisc.on) {
        std::vector<uint32_t> args = {
            run.in0_a,
            run.in0_b,
            run.in1,
            run.out,
            run.golden_a,
            run.golden_b,
            kNumTiles,
            run.ctrl,
            cfg.super_sync ? 1u : 0u,
        };
        const auto t = throttle_args(cfg.trisc, cfg.duty);
        args.insert(args.end(), t.begin(), t.end());
        args.push_back(cfg.determinism ? 1u : 0u);
        CreateKernel(
            program,
            std::string(kKernelDir) + "pv_compute.cpp",
            all_cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = false,
                .compile_args = std::move(args),
            });
    }

    // NOC per core: NCRISC follows its route; BRISC takes the other NOC. Cores
    // without a route split BRISC across NOCs in a checkerboard. When
    // determinism checking is on, destination-only cores also run NCRISC on the
    // NOC opposite BRISC to verify incoming writes.
    std::set<CoreRange> brisc_cores[2];
    std::set<CoreRange> ncrisc_cores[2];
    std::map<CoreCoord, uint32_t> brisc_noc;
    for (const auto& core : run.grid) {
        const auto route = run.routes.find(core);
        uint32_t b = (core.x + core.y) & 1;
        if (route != run.routes.end()) {
            ncrisc_cores[route->second.noc].insert(CoreRange(core, core));
            b = 1 - route->second.noc;
        } else if (cfg.noc.on && cfg.determinism && run.noc_dst_cores.contains(core)) {
            ncrisc_cores[1 - b].insert(CoreRange(core, core));
        }
        brisc_noc[core] = b;
        brisc_cores[b].insert(CoreRange(core, core));
    }

    // BRISC: super-sync barrier and/or DRAM reads.
    if (cfg.super_sync || cfg.dram.on) {
        uint32_t sender_sem = 0;
        uint32_t receiver_sem = 0;
        if (cfg.super_sync) {
            sender_sem = CreateSemaphore(program, all_cores, INVALID);
            receiver_sem = CreateSemaphore(program, all_cores, INVALID);
        }
        std::vector<uint32_t> args = {
            run.ctrl,
            cfg.super_sync ? 1u : 0u,
            cfg.trisc.on ? 1u : 0u,
            sender_sem,
            receiver_sem,
            cfg.dram.on ? 1u : 0u,
            std::max<uint32_t>(run.num_banks, 1),
            kDramPagesPerBank,
            std::max<uint32_t>(cfg.dram.xfer_bytes, 64),
        };
        // DRAM bandwidth is shared, so smooth mode paces each core at its share.
        const double per_core_gbps = kDramBankGBps * std::max<uint32_t>(run.num_banks, 1) / run.grid.size();
        const auto t = rate_throttle_args(cfg.dram, cfg.duty, per_core_gbps);
        args.insert(args.end(), t.begin(), t.end());
        args.push_back(cfg.determinism ? 1u : 0u);

        const CoreCoord sender = run.grid.start_coord;
        const CoreCoord sender_v = device->worker_core_from_logical_core(sender);
        const CoreCoord tl = device->worker_core_from_logical_core(run.grid.start_coord);
        const CoreCoord br = device->worker_core_from_logical_core(run.grid.end_coord);
        // Multicast rectangles are given end-first on NOC1.
        const bool sender_noc1 = brisc_noc.at(sender) == 1;
        const CoreCoord mc_start = sender_noc1 ? br : tl;
        const CoreCoord mc_end = sender_noc1 ? tl : br;
        const uint32_t num_dests = run.grid.size() - 1;

        uint32_t core_idx = 0;
        for (uint32_t noc = 0; noc < 2; ++noc) {
            if (brisc_cores[noc].empty()) {
                continue;
            }
            auto kernel = CreateKernel(
                program,
                std::string(kKernelDir) + "pv_brisc.cpp",
                CoreRangeSet(brisc_cores[noc]),
                DataMovementConfig{
                    .processor = DataMovementProcessor::RISCV_0,
                    .noc = noc == 0 ? NOC::NOC_0 : NOC::NOC_1,
                    .compile_args = args,
                });
            for (const auto& range : brisc_cores[noc]) {
                const CoreCoord core = range.start_coord;
                const CoreCoord v = device->worker_core_from_logical_core(core);
                SetRuntimeArgs(
                    program,
                    kernel,
                    core,
                    {core == sender ? 1u : 0u,
                     static_cast<uint32_t>(sender_v.x),
                     static_cast<uint32_t>(sender_v.y),
                     static_cast<uint32_t>(mc_start.x),
                     static_cast<uint32_t>(mc_start.y),
                     static_cast<uint32_t>(mc_end.x),
                     static_cast<uint32_t>(mc_end.y),
                     num_dests,
                     static_cast<uint32_t>(v.x),
                     static_cast<uint32_t>(v.y),
                     run.dram_buffer ? run.dram_buffer->address() : 0u,
                     run.dram_staging,
                     core_idx++});
            }
        }
    }

    // NCRISC: NOC virus on cores with a route (plus destination-only checkers).
    if (cfg.noc.on) {
        std::vector<uint32_t> args = {run.ctrl, cfg.super_sync ? 1u : 0u, cfg.noc.xfer_bytes};
        const auto t = throttle_args(cfg.noc, cfg.duty);
        args.insert(args.end(), t.begin(), t.end());
        args.push_back(cfg.determinism ? 1u : 0u);
        for (uint32_t noc = 0; noc < 2; ++noc) {
            if (ncrisc_cores[noc].empty()) {
                continue;
            }
            auto kernel = CreateKernel(
                program,
                std::string(kKernelDir) + "pv_noc.cpp",
                CoreRangeSet(ncrisc_cores[noc]),
                DataMovementConfig{
                    .processor = DataMovementProcessor::RISCV_1,
                    .noc = noc == 0 ? NOC::NOC_0 : NOC::NOC_1,
                    .compile_args = args,
                });
            for (const auto& range : ncrisc_cores[noc]) {
                const CoreCoord core = range.start_coord;
                const auto route_it = run.routes.find(core);
                const bool is_src = route_it != run.routes.end();
                const bool is_dst = run.noc_dst_cores.contains(core);
                const CoreCoord dst =
                    is_src ? device->worker_core_from_logical_core(route_it->second.dst) : CoreCoord{0, 0};
                SetRuntimeArgs(
                    program,
                    kernel,
                    core,
                    {run.noc_src_buffer,
                     run.noc_dst_buffer,
                     static_cast<uint32_t>(dst.x),
                     static_cast<uint32_t>(dst.y),
                     is_src ? 1u : 0u,
                     is_dst ? 1u : 0u});
            }
        }
    }

    // ERISC0: link traffic.
    if (!run.links.empty()) {
        std::set<CoreRange> link_cores;
        for (const auto& link : run.links) {
            link_cores.insert(CoreRange(link.core, link.core));
        }
        std::vector<uint32_t> args = {run.eth_num_slots, cfg.eth.xfer_bytes, cfg.eth_startup_delay_ticks};
        const auto t = rate_throttle_args(cfg.eth, cfg.duty, run.eth_link_gbps);
        args.insert(args.end(), t.begin(), t.end());
        args.push_back(cfg.determinism ? 1u : 0u);
        EthernetConfig eth_cfg{
            .eth_mode = Eth::SENDER,
            .noc = NOC::NOC_0,
            .processor = DataMovementProcessor::RISCV_0,
            .compile_args = std::move(args),
        };
        eth_test_common::set_arch_specific_eth_config(eth_cfg);
        auto kernel =
            CreateKernel(program, std::string(kKernelDir) + "pv_eth_link.cpp", CoreRangeSet(link_cores), eth_cfg);
        const uint32_t num_banks = device->allocator()->get_num_banks(BufferType::DRAM);
        for (uint32_t i = 0; i < run.links.size(); ++i) {
            // Timing record i is page i of the interleaved timing buffer.
            SetRuntimeArgs(
                program,
                kernel,
                run.links[i].core,
                {run.eth_l1_base,
                 run.links[i].role,
                 i % num_banks,
                 run.eth_timing_buffer->address() + (i / num_banks) * kEthTimingPageBytes});
        }
    }
}

// ---------------------------------------------------------------------------
// Run and report
// ---------------------------------------------------------------------------

std::atomic<bool> g_interrupted{false};

extern "C" void on_sigint(int) { g_interrupted.store(true); }

struct Record {
    uint64_t elapsed = 0;
    uint64_t count = 0;
};

Record read_record(IDevice* device, const CoreCoord& core, uint32_t addr) {
    std::vector<uint32_t> rec;
    detail::ReadFromDeviceL1(device, core, addr, 16, rec, CoreType::WORKER);
    if (rec.size() != 4) {
        return {};
    }
    return {(static_cast<uint64_t>(rec[1]) << 32) | rec[0], (static_cast<uint64_t>(rec[3]) << 32) | rec[2]};
}

// Validation floors, as a fraction of the expected rate. Loose on purpose:
// they catch a generator that is broken or far off, not small calibration drift.
constexpr double kFloorFraction = 0.6;
constexpr double kNocRouteGBps = 35.0;    // per route, conservative for AICLK down to 800 MHz
constexpr double kFpuFullPct = 92.0;      // unthrottled MVMUL loop (matches trisc_nops_for_pct)
constexpr double kFpuTolerancePct = 4.0;  // avg FPU utilization vs expected, percentage points

struct MoverResult {
    bool all_cores_moved = true;
    double total_gbps = 0;
    double per_core_gbps = 0;
    uint64_t max_elapsed = 0;
};

/// Logs one data-movement generator's aggregate.
MoverResult report_movers(
    const DeviceRun& run,
    const char* name,
    uint32_t record_offset,
    uint32_t xfer_bytes,
    const std::vector<CoreCoord>& cores,
    double seconds) {
    uint64_t bytes = 0;
    uint64_t max_elapsed = 0;
    uint32_t idle_cores = 0;
    for (const auto& core : cores) {
        const Record r = read_record(run.device, core, run.ctrl + record_offset);
        if (r.count == 0) {
            ++idle_cores;
        }
        bytes += r.count * xfer_bytes;
        max_elapsed = std::max(max_elapsed, r.elapsed);
    }
    MoverResult result;
    result.all_cores_moved = idle_cores == 0;
    result.total_gbps = bytes / seconds / 1e9;
    result.per_core_gbps = cores.empty() ? 0.0 : result.total_gbps / cores.size();
    result.max_elapsed = max_elapsed;
    log_info(
        LogTest,
        "Device {}: {} – {:.1f} GB/s over {} cores ({:.2f} GB/s per core), {:.2f} GB in {:.1f} s",
        run.device->id(),
        name,
        result.total_gbps,
        cores.size(),
        result.per_core_gbps,
        bytes / 1e9,
        seconds);
    if (idle_cores != 0) {
        log_warning(LogTest, "Device {}: {} – {} core(s) reported no transfers", run.device->id(), name, idle_cores);
    }
    return result;
}

/// Checks a measured rate against a floor; logs and returns false when below it.
bool check_floor(const DeviceRun& run, const char* what, double measured, double floor) {
    if (measured >= floor) {
        return true;
    }
    log_error(
        LogTest, "Device {}: {} {:.1f} is below the expected floor {:.1f}", run.device->id(), what, measured, floor);
    return false;
}

struct ErrRecord {
    uint32_t mismatches = 0;
    uint64_t checks = 0;
    uint32_t first_iter = 0;
    uint32_t first_word = 0;
    uint32_t first_expected = 0;
    uint32_t first_actual = 0;
};

ErrRecord decode_err_record(const uint32_t* rec, size_t words) {
    if (words < 6) {
        return {};
    }
    const uint64_t checks_hi = words >= 7 ? static_cast<uint64_t>(rec[6]) : 0;
    return {rec[0], (checks_hi << 32) | rec[1], rec[2], rec[3], rec[4], rec[5]};
}

ErrRecord read_err_record(IDevice* device, const CoreCoord& core, uint32_t addr) {
    std::vector<uint32_t> rec;
    detail::ReadFromDeviceL1(device, core, addr, 32, rec, CoreType::WORKER);
    return decode_err_record(rec.data(), rec.size());
}

bool check_bf16_output_liveness(const std::vector<uint32_t>& buf) {
    size_t written = 0;
    size_t non_finite = 0;
    bool any_nonzero = false;
    for (uint32_t word : buf) {
        if (word == kOutputSentinel) {
            continue;
        }
        ++written;
        for (uint32_t half : {word & 0xFFFFu, word >> 16}) {
            any_nonzero |= (half & 0x7FFFu) != 0;
            non_finite += (half & 0x7F80u) == 0x7F80u;
        }
    }
    return written != 0 && non_finite == 0 && any_nonzero;
}

struct WordDiff {
    size_t count = 0;
    size_t first_word = 0;
    uint32_t first_expected = 0;
    uint32_t first_actual = 0;
};

WordDiff compare_words(const std::vector<uint32_t>& expected, const std::vector<uint32_t>& actual) {
    WordDiff d;
    const size_t n = std::min(expected.size(), actual.size());
    for (size_t i = 0; i < n; ++i) {
        if (expected[i] != actual[i]) {
            if (d.count == 0) {
                d.first_word = i;
                d.first_expected = expected[i];
                d.first_actual = actual[i];
            }
            ++d.count;
        }
    }
    d.count += expected.size() > actual.size() ? expected.size() - actual.size() : actual.size() - expected.size();
    return d;
}

/// Tracks distinct (golden_a, golden_b) pairs across all cores on all devices
/// to detect cross-core and cross-chip mismatches against majority consensus.
struct TriscConsensus {
    struct CoreLoc {
        ChipId chip = 0;
        CoreCoord logical{0, 0};
        CoreCoord virt{0, 0};
    };
    struct Group {
        std::vector<uint32_t> golden_a;
        std::vector<uint32_t> golden_b;
        std::vector<CoreLoc> cores;
    };
    std::vector<Group> groups;
    uint64_t total_checks = 0;
    uint64_t total_cores = 0;

    void add(const CoreLoc& loc, std::vector<uint32_t>&& ga, std::vector<uint32_t>&& gb) {
        ++total_cores;
        for (auto& g : groups) {
            if (g.golden_a == ga && g.golden_b == gb) {
                g.cores.push_back(loc);
                return;
            }
        }
        groups.push_back({std::move(ga), std::move(gb), {loc}});
    }

    bool verify(size_t num_devices) const {
        if (groups.empty()) {
            return true;
        }
        if (groups.size() == 1) {
            log_info(
                LogTest,
                "TRISC determinism: PASSED – all {} core(s) across {} device(s) bit-exact ({} in-kernel slice checks)",
                total_cores,
                num_devices,
                total_checks);
            return true;
        }
        const auto best = std::max_element(
            groups.begin(), groups.end(), [](const Group& a, const Group& b) { return a.cores.size() < b.cores.size(); });
        log_error(
            LogTest,
            "TRISC determinism: FAILED – {} distinct golden outputs across {} core(s) (consensus has {} core(s))",
            groups.size(),
            total_cores,
            best->cores.size());
        for (auto it = groups.begin(); it != groups.end(); ++it) {
            if (it == best) {
                continue;
            }
            const WordDiff da = compare_words(best->golden_a, it->golden_a);
            const WordDiff db = compare_words(best->golden_b, it->golden_b);
            for (const auto& loc : it->cores) {
                log_error(
                    LogTest,
                    "Device {} core ({},{}) [virtual ({},{})]: TRISC golden differs from consensus "
                    "(A: {} word(s), first@{}: exp=0x{:08x} act=0x{:08x}; B: {} word(s), first@{}: exp=0x{:08x} act=0x{:08x})",
                    loc.chip,
                    loc.logical.x,
                    loc.logical.y,
                    loc.virt.x,
                    loc.virt.y,
                    da.count,
                    da.first_word,
                    da.first_expected,
                    da.first_actual,
                    db.count,
                    db.first_word,
                    db.first_expected,
                    db.first_actual);
            }
        }
        return false;
    }
};

/// Checks PACK output on every core: liveness (written, finite, non-zero) plus,
/// when determinism is on, continuous in-kernel mismatch counts, end-of-run
/// out == golden parity match, distinct A/B outputs and consensus registration.
bool validate_compute_output(
    const DeviceRun& run,
    const PvConfig& cfg,
    const std::vector<CoreCoord>& cores,
    const std::vector<uint64_t>& core_loops,
    TriscConsensus& consensus) {
    bool ok = true;
    uint32_t liveness_bad = 0;
    uint32_t kernel_bad = 0;
    uint32_t final_bad = 0;
    uint64_t device_checks = 0;
    constexpr uint32_t kBufBytes = kNumTiles * kTileBytes;

    for (size_t idx = 0; idx < cores.size(); ++idx) {
        const CoreCoord& core = cores[idx];
        const uint64_t loops = core_loops[idx];
        std::vector<uint32_t> out;
        detail::ReadFromDeviceL1(run.device, core, run.out, kBufBytes, out, CoreType::WORKER);
        if (!check_bf16_output_liveness(out)) {
            ++liveness_bad;
        }
        if (!cfg.determinism) {
            continue;
        }

        const ErrRecord err = read_err_record(run.device, core, run.ctrl + pv::kFpuErrRecord);
        device_checks += err.checks;
        if (err.mismatches != 0) {
            ++kernel_bad;
            const CoreCoord v = run.device->worker_core_from_logical_core(core);
            log_error(
                LogTest,
                "Device {} core ({},{}) [virtual ({},{})]: TRISC in-kernel nondeterminism – "
                "{} mismatch(es) in {} checks (first at loop {}, word {}: exp=0x{:08x}, act=0x{:08x})",
                run.device->id(),
                core.x,
                core.y,
                v.x,
                v.y,
                err.mismatches,
                err.checks,
                err.first_iter,
                err.first_word,
                err.first_expected,
                err.first_actual);
        }
        if (loops >= kTriscDetGoldenLoops) {
            if (err.checks == 0) {
                ++kernel_bad;
                log_error(
                    LogTest,
                    "Device {} core ({},{}): TRISC determinism ran 0 in-kernel checks despite {} loops",
                    run.device->id(),
                    core.x,
                    core.y,
                    loops);
            }
            std::vector<uint32_t> ga;
            std::vector<uint32_t> gb;
            detail::ReadFromDeviceL1(run.device, core, run.golden_a, kBufBytes, ga, CoreType::WORKER);
            detail::ReadFromDeviceL1(run.device, core, run.golden_b, kBufBytes, gb, CoreType::WORKER);
            if (!check_bf16_output_liveness(ga) || !check_bf16_output_liveness(gb)) {
                ++liveness_bad;
            }
            if (ga == gb) {
                ++final_bad;
                log_error(
                    LogTest,
                    "Device {} core ({},{}): TRISC golden_a == golden_b (alternating inputs produced identical output)",
                    run.device->id(),
                    core.x,
                    core.y);
            }
            const auto& expected_final = ((loops - 1) & 1u) ? gb : ga;
            const WordDiff d = compare_words(expected_final, out);
            if (d.count != 0) {
                ++final_bad;
                const CoreCoord v = run.device->worker_core_from_logical_core(core);
                log_error(
                    LogTest,
                    "Device {} core ({},{}) [virtual ({},{})]: TRISC final output differs from golden_{} – "
                    "{} word(s) (first@{}: exp=0x{:08x}, act=0x{:08x})",
                    run.device->id(),
                    core.x,
                    core.y,
                    v.x,
                    v.y,
                    ((loops - 1) & 1u) ? "b" : "a",
                    d.count,
                    d.first_word,
                    d.first_expected,
                    d.first_actual);
            }
            const CoreCoord v = run.device->worker_core_from_logical_core(core);
            consensus.add({run.device->id(), core, v}, std::move(ga), std::move(gb));
        }
    }
    consensus.total_checks += device_checks;
    if (liveness_bad != 0) {
        log_error(LogTest, "Device {}: TRISC – {} core(s) have missing or invalid output", run.device->id(), liveness_bad);
        ok = false;
    }
    if (kernel_bad != 0 || final_bad != 0) {
        ok = false;
    }
    return ok;
}

bool validate_dram_determinism(const DeviceRun& run, const PvConfig& cfg, const std::vector<CoreCoord>& cores) {
    bool ok = true;
    uint32_t bad_cores = 0;
    uint64_t total_checks = 0;
    const uint32_t xfer_bytes = cfg.dram.xfer_bytes;
    const uint32_t xfer_words = xfer_bytes / sizeof(uint32_t);
    std::vector<uint32_t> expected(xfer_words);
    for (uint32_t w = 0; w < xfer_words; ++w) {
        expected[w] = pv::dram_expected_word(w);
    }

    for (const auto& core : cores) {
        const ErrRecord err = read_err_record(run.device, core, run.ctrl + pv::kDramErrRecord);
        total_checks += err.checks;
        bool core_ok = true;
        if (err.mismatches != 0) {
            core_ok = false;
            const CoreCoord v = run.device->worker_core_from_logical_core(core);
            log_error(
                LogTest,
                "Device {} core ({},{}) [virtual ({},{})]: DRAM in-kernel data mismatch – "
                "{} mismatch(es) in {} checks (first at xfer {}, word {}: exp=0x{:08x}, act=0x{:08x})",
                run.device->id(),
                core.x,
                core.y,
                v.x,
                v.y,
                err.mismatches,
                err.checks,
                err.first_iter,
                err.first_word,
                err.first_expected,
                err.first_actual);
        }
        if (err.checks == 0) {
            core_ok = false;
            log_error(
                LogTest, "Device {} core ({},{}): DRAM determinism ran 0 in-kernel checks", run.device->id(), core.x, core.y);
        }
        std::vector<uint32_t> staging;
        detail::ReadFromDeviceL1(run.device, core, run.dram_staging, xfer_bytes, staging, CoreType::WORKER);
        const WordDiff d = compare_words(expected, staging);
        if (d.count != 0) {
            core_ok = false;
            const CoreCoord v = run.device->worker_core_from_logical_core(core);
            log_error(
                LogTest,
                "Device {} core ({},{}) [virtual ({},{})]: DRAM final L1 staging mismatch – "
                "{} word(s) (first@{}: exp=0x{:08x}, act=0x{:08x})",
                run.device->id(),
                core.x,
                core.y,
                v.x,
                v.y,
                d.count,
                d.first_word,
                d.first_expected,
                d.first_actual);
        }
        if (!core_ok) {
            ++bad_cores;
        }
    }

    // Also verify the source DRAM buffer itself remained intact.
    std::vector<uint32_t> dram_readback;
    detail::ReadFromBuffer(run.dram_buffer, dram_readback);
    size_t dram_diffs = 0;
    size_t dram_first = 0;
    uint32_t dram_exp = 0, dram_act = 0;
    for (size_t i = 0; i < dram_readback.size(); ++i) {
        const uint32_t exp = expected[i % xfer_words];
        if (dram_readback[i] != exp) {
            if (dram_diffs == 0) {
                dram_first = i;
                dram_exp = exp;
                dram_act = dram_readback[i];
            }
            ++dram_diffs;
        }
    }
    if (dram_diffs != 0) {
        ok = false;
        log_error(
            LogTest,
            "Device {}: DRAM source buffer corrupted – {} word(s) (first@{}: exp=0x{:08x}, act=0x{:08x})",
            run.device->id(),
            dram_diffs,
            dram_first,
            dram_exp,
            dram_act);
    }

    ok &= (bad_cores == 0);
    if (ok) {
        log_info(
            LogTest,
            "Device {}: DRAM determinism – PASSED ({} cores, {} in-kernel slice checks)",
            run.device->id(),
            cores.size(),
            total_checks);
    }
    return ok;
}

bool validate_noc_determinism(const DeviceRun& run, const PvConfig& cfg) {
    bool ok = true;
    uint32_t bad_cores = 0;
    uint64_t total_checks = 0;
    const uint32_t xfer_bytes = cfg.noc.xfer_bytes;

    for (const auto& core : run.noc_dst_cores) {
        const ErrRecord err = read_err_record(run.device, core, run.ctrl + pv::kNocErrRecord);
        total_checks += err.checks;
        bool core_ok = true;
        if (err.mismatches != 0) {
            core_ok = false;
            const CoreCoord v = run.device->worker_core_from_logical_core(core);
            log_error(
                LogTest,
                "Device {} core ({},{}) [virtual ({},{})]: NOC in-kernel data mismatch – "
                "{} mismatch(es) in {} checks (first at check {}, word {}: exp=0x{:08x}, act=0x{:08x})",
                run.device->id(),
                core.x,
                core.y,
                v.x,
                v.y,
                err.mismatches,
                err.checks,
                err.first_iter,
                err.first_word,
                err.first_expected,
                err.first_actual);
        }
        if (err.checks == 0) {
            core_ok = false;
            log_error(
                LogTest, "Device {} core ({},{}): NOC determinism ran 0 in-kernel checks", run.device->id(), core.x, core.y);
        }
        std::vector<uint32_t> rx_buf;
        detail::ReadFromDeviceL1(run.device, core, run.noc_dst_buffer, xfer_bytes, rx_buf, CoreType::WORKER);
        const WordDiff d = compare_words(run.noc_pattern, rx_buf);
        if (d.count != 0) {
            core_ok = false;
            const CoreCoord v = run.device->worker_core_from_logical_core(core);
            log_error(
                LogTest,
                "Device {} core ({},{}) [virtual ({},{})]: NOC final dst buffer mismatch – "
                "{} word(s) (first@{}: exp=0x{:08x}, act=0x{:08x})",
                run.device->id(),
                core.x,
                core.y,
                v.x,
                v.y,
                d.count,
                d.first_word,
                d.first_expected,
                d.first_actual);
        }
        if (!core_ok) {
            ++bad_cores;
        }
    }

    ok &= (bad_cores == 0) && !run.noc_dst_cores.empty();
    if (ok) {
        log_info(
            LogTest,
            "Device {}: NOC determinism – PASSED ({} dst cores, {} in-kernel slice checks)",
            run.device->id(),
            run.noc_dst_cores.size(),
            total_checks);
    }
    return ok;
}

struct ClusterSummary {
    double aiclk_min_mhz = 1e9, aiclk_max_mhz = 0, aiclk_sum_mhz = 0;
    uint32_t aiclk_devs = 0;

    double trisc_min_pct = 1e9, trisc_max_pct = 0, trisc_sum_pct = 0;
    uint32_t trisc_devs = 0;
    bool trisc_det_ok = true;

    double dram_min_gbps = 1e9, dram_max_gbps = 0, dram_sum_gbps = 0;
    uint32_t dram_devs = 0;
    bool dram_det_ok = true;

    double noc_min_gbps = 1e9, noc_max_gbps = 0, noc_sum_gbps = 0;
    uint32_t noc_devs = 0;
    bool noc_det_ok = true;

    double eth_link_min_gbps = 1e9, eth_link_max_gbps = 0, eth_total_gbps = 0;
    uint32_t eth_links = 0;
    bool eth_det_ok = true;

    void record_aiclk(double mhz) {
        if (mhz <= 0) {
            return;
        }
        aiclk_min_mhz = std::min(aiclk_min_mhz, mhz);
        aiclk_max_mhz = std::max(aiclk_max_mhz, mhz);
        aiclk_sum_mhz += mhz;
        ++aiclk_devs;
    }

    void log(const PvConfig& cfg, size_t num_devices, double seconds, bool all_ok) const {
        std::string out = fmt::format(
            "Power virus summary ({} device(s), {:.1f} s, result={}):",
            num_devices,
            seconds,
            all_ok ? "PASSED" : "FAILED");
        if (aiclk_devs != 0) {
            out += fmt::format(
                "\n  AICLK: avg {:.0f} MHz (min {:.0f}, max {:.0f})",
                aiclk_sum_mhz / aiclk_devs,
                aiclk_min_mhz,
                aiclk_max_mhz);
        }
        if (trisc_devs != 0) {
            out += fmt::format(
                "\n  TRISC: avg {:.1f}% FPU util (min {:.1f}%, max {:.1f}%)",
                trisc_sum_pct / trisc_devs,
                trisc_min_pct,
                trisc_max_pct);
        }
        if (dram_devs != 0) {
            out += fmt::format(
                "\n  DRAM:  avg {:.1f} GB/s/chip (min {:.1f}, max {:.1f}), total {:.1f} GB/s",
                dram_sum_gbps / dram_devs,
                dram_min_gbps,
                dram_max_gbps,
                dram_sum_gbps);
        }
        if (noc_devs != 0) {
            out += fmt::format(
                "\n  NOC:   avg {:.1f} GB/s/chip (min {:.1f}, max {:.1f}), total {:.1f} GB/s",
                noc_sum_gbps / noc_devs,
                noc_min_gbps,
                noc_max_gbps,
                noc_sum_gbps);
        }
        if (eth_links != 0) {
            out += fmt::format(
                "\n  ETH:   avg {:.1f} GB/s/link TX (min {:.1f}, max {:.1f}), total {:.1f} GB/s over {} links",
                eth_total_gbps / eth_links,
                eth_link_min_gbps,
                eth_link_max_gbps,
                eth_total_gbps,
                eth_links);
        }
        if (!cfg.determinism) {
            out += "\n  Determinism: disabled (PV_DETERMINISM=0)";
        } else {
            std::string det;
            auto append_det = [&](const char* name, bool active, bool passed) {
                if (!active) {
                    return;
                }
                if (!det.empty()) {
                    det += ", ";
                }
                det += fmt::format("{}={}", name, passed ? "PASS" : "FAIL");
            };
            append_det("TRISC", cfg.trisc.on, trisc_det_ok);
            append_det("DRAM", cfg.dram.on, dram_det_ok);
            append_det("NOC", cfg.noc.on, noc_det_ok);
            append_det("ETH", eth_links != 0, eth_det_ok);
            out += fmt::format("\n  Determinism: {}", det.empty() ? "none" : det);
        }
        log_info(LogTest, "{}", out);
    }
};

/// Reports every generator and checks it. Tensix utilization and bandwidth are
/// only checked against expectations when the generator runs without the other
/// Tensix generators, since they share L1, the NOC and the power budget.
/// Ethernet rate-mode floors scale by each link's measured AICLK.
bool report(
    const DeviceRun& run,
    const PvConfig& cfg,
    double seconds,
    bool log_per_link,
    TriscConsensus& trisc_consensus,
    ClusterSummary& summary) {
    bool ok = true;
    std::vector<CoreCoord> all_cores;
    for (const auto& core : run.grid) {
        all_cores.push_back(core);
    }
    const double duty = cfg.duty.fraction();
    uint64_t dev_max_elapsed = 0;

    if (cfg.trisc.on) {
        double min_pct = 1e9, max_pct = 0, sum_pct = 0;
        uint64_t max_elapsed = 0;
        uint32_t idle_cores = 0;
        std::vector<uint64_t> core_loops(all_cores.size(), 0);
        for (size_t i = 0; i < all_cores.size(); ++i) {
            const Record r = read_record(run.device, all_cores[i], run.ctrl + pv::kFpuRecord);
            core_loops[i] = r.count;
            if (r.count == 0 || r.elapsed == 0) {
                ++idle_cores;
                continue;
            }
            const double pct = 100.0 * r.count * kNumTiles * kUsefulFpuCyclesPerTile / r.elapsed;
            min_pct = std::min(min_pct, pct);
            max_pct = std::max(max_pct, pct);
            sum_pct += pct;
            max_elapsed = std::max(max_elapsed, r.elapsed);
        }
        dev_max_elapsed = std::max(dev_max_elapsed, max_elapsed);
        const uint32_t n = all_cores.size() - idle_cores;
        const double avg_pct = n ? sum_pct / n : 0.0;
        if (n != 0) {
            summary.trisc_min_pct = std::min(summary.trisc_min_pct, avg_pct);
            summary.trisc_max_pct = std::max(summary.trisc_max_pct, avg_pct);
            summary.trisc_sum_pct += avg_pct;
            ++summary.trisc_devs;
        }
        log_info(
            LogTest,
            "Device {}: TRISC – FPU utilization avg {:.1f}% (min {:.1f}%, max {:.1f}%) over {} cores; "
            "average AICLK ≈ {:.0f} MHz",
            run.device->id(),
            avg_pct,
            n ? min_pct : 0.0,
            max_pct,
            n,
            max_elapsed / seconds / 1e6);
        if (idle_cores != 0) {
            log_error(LogTest, "Device {}: TRISC – {} core(s) reported no loops", run.device->id(), idle_cores);
            ok = false;
        }
        const bool trisc_out_ok = validate_compute_output(run, cfg, all_cores, core_loops, trisc_consensus);
        ok &= trisc_out_ok;
        summary.trisc_det_ok &= trisc_out_ok;
        const double expected = kFpuFullPct * cfg.trisc.expected_fraction() * duty;
        if (expected > 0 && !cfg.dram.on && !cfg.noc.on) {
            if (std::abs(avg_pct - expected) > kFpuTolerancePct) {
                log_error(
                    LogTest,
                    "Device {}: TRISC – FPU utilization {:.1f}% is more than {:.0f} points from the expected {:.1f}%",
                    run.device->id(),
                    avg_pct,
                    kFpuTolerancePct,
                    expected);
                ok = false;
            }
        }
    }
    if (cfg.dram.on) {
        const auto r = report_movers(run, "DRAM reads", pv::kDramRecord, cfg.dram.xfer_bytes, all_cores, seconds);
        dev_max_elapsed = std::max(dev_max_elapsed, r.max_elapsed);
        summary.dram_min_gbps = std::min(summary.dram_min_gbps, r.total_gbps);
        summary.dram_max_gbps = std::max(summary.dram_max_gbps, r.total_gbps);
        summary.dram_sum_gbps += r.total_gbps;
        ++summary.dram_devs;
        ok &= r.all_cores_moved;
        if (cfg.determinism) {
            const bool dram_det_ok = validate_dram_determinism(run, cfg, all_cores);
            ok &= dram_det_ok;
            summary.dram_det_ok &= dram_det_ok;
        }
        const double expected = kDramBankGBps * run.num_banks * cfg.dram.expected_fraction() * duty;
        if (expected > 0 && !cfg.trisc.on && !cfg.noc.on && cfg.dram.xfer_bytes == kDramDefaultXferBytes) {
            ok &= check_floor(run, "DRAM GB/s", r.total_gbps, kFloorFraction * expected);
        }
    }
    if (cfg.noc.on) {
        std::vector<CoreCoord> sources;
        for (const auto& [core, route] : run.routes) {
            sources.push_back(core);
        }
        const auto r = report_movers(run, "NOC writes", pv::kNocRecord, cfg.noc.xfer_bytes, sources, seconds);
        dev_max_elapsed = std::max(dev_max_elapsed, r.max_elapsed);
        summary.noc_min_gbps = std::min(summary.noc_min_gbps, r.total_gbps);
        summary.noc_max_gbps = std::max(summary.noc_max_gbps, r.total_gbps);
        summary.noc_sum_gbps += r.total_gbps;
        ++summary.noc_devs;
        ok &= r.all_cores_moved && !sources.empty();
        if (cfg.determinism) {
            const bool noc_det_ok = validate_noc_determinism(run, cfg);
            ok &= noc_det_ok;
            summary.noc_det_ok &= noc_det_ok;
        }
        const double expected = kNocRouteGBps * cfg.noc.expected_fraction() * duty;
        if (expected > 0 && !cfg.trisc.on && !cfg.dram.on && cfg.noc.xfer_bytes == kNocMaxXferBytes) {
            ok &= check_floor(run, "NOC GB/s per route", r.per_core_gbps, kFloorFraction * expected);
        }
    }
    if (!run.links.empty()) {
        std::vector<uint32_t> readback;
        detail::ReadFromBuffer(run.eth_timing_buffer, readback);
        constexpr size_t words_per_page = kEthTimingPageBytes / sizeof(uint32_t);
        const bool check_eth_floor = cfg.eth.xfer_bytes == kEthMaxXferBytes;
        const bool eth_rate_paced = cfg.eth.mode == pv::kModeSmooth;
        const double base_expected = run.eth_link_gbps * cfg.eth.expected_fraction() * duty;
        double total = 0;
        double min_link = 1e9, max_link = 0;
        uint64_t eth_max_elapsed = 0;
        uint64_t eth_checks = 0;
        uint32_t eth_det_bad = 0;
        for (size_t i = 0; i < run.links.size(); ++i) {
            const auto& link = run.links[i];
            const size_t off = i * words_per_page;
            const uint64_t elapsed =
                readback.size() >= off + 6 ? (static_cast<uint64_t>(readback[off + 1]) << 32) | readback[off + 0] : 0;
            const uint64_t sent =
                readback.size() >= off + 6 ? (static_cast<uint64_t>(readback[off + 3]) << 32) | readback[off + 2] : 0;
            const uint64_t received =
                readback.size() >= off + 6 ? (static_cast<uint64_t>(readback[off + 5]) << 32) | readback[off + 4] : 0;
            eth_max_elapsed = std::max(eth_max_elapsed, elapsed);
            const bool complete = sent != 0 && received != 0;
            ok &= complete;
            const double gbps = static_cast<double>(sent) * cfg.eth.xfer_bytes / seconds / 1e9;
            total += gbps;
            min_link = std::min(min_link, gbps);
            max_link = std::max(max_link, gbps);
            summary.eth_link_min_gbps = std::min(summary.eth_link_min_gbps, gbps);
            summary.eth_link_max_gbps = std::max(summary.eth_link_max_gbps, gbps);
            summary.eth_total_gbps += gbps;
            ++summary.eth_links;

            const double link_aiclk_hz = (elapsed > 0 && seconds > 0) ? (elapsed / seconds) : kNominalAiclkHz;
            // Smooth ETH paces in AICLK ticks, so scale the expected rate by
            // the link's measured clock when AICLK throttles below nominal.
            const double clock_scale = eth_rate_paced ? std::min(1.0, link_aiclk_hz / kNominalAiclkHz) : 1.0;
            const double link_floor =
                (check_eth_floor && base_expected > 0) ? (kFloorFraction * base_expected * clock_scale) : 0.0;
            bool link_ok = complete;
            if (link_floor > 0) {
                link_ok &= check_floor(run, "ETH link TX GB/s", gbps, link_floor);
            }
            if (log_per_link || !link_ok) {
                log_info(
                    LogTest,
                    "Device {} ETH ({},{}) ↔ chip {} ({},{}): TX {:.1f} GB/s ({} sent, {} received, ~{:.0f} MHz){}",
                    run.device->id(),
                    link.core.x,
                    link.core.y,
                    link.peer_chip,
                    link.peer_core.x,
                    link.peer_core.y,
                    gbps,
                    sent,
                    received,
                    link_aiclk_hz / 1e6,
                    complete ? "" : "  INCOMPLETE");
            }
            ok &= link_ok;
            if (cfg.determinism) {
                const ErrRecord err =
                    readback.size() >= off + 13 ? decode_err_record(&readback[off + 6], 7) : ErrRecord{};
                eth_checks += err.checks;
                if (err.mismatches != 0) {
                    ++eth_det_bad;
                    log_error(
                        LogTest,
                        "Device {} ETH ({},{}) ↔ chip {} ({},{}): payload mismatch – "
                        "{} mismatch(es) in {} checks (first at rx #{}, word {}: exp=0x{:08x}, act=0x{:08x})",
                        run.device->id(),
                        link.core.x,
                        link.core.y,
                        link.peer_chip,
                        link.peer_core.x,
                        link.peer_core.y,
                        err.mismatches,
                        err.checks,
                        err.first_iter,
                        err.first_word,
                        err.first_expected,
                        err.first_actual);
                } else if (received != 0 && err.checks == 0) {
                    ++eth_det_bad;
                    log_error(
                        LogTest,
                        "Device {} ETH ({},{}): determinism ran 0 checks despite {} received packets",
                        run.device->id(),
                        link.core.x,
                        link.core.y,
                        received);
                }
            }
        }
        dev_max_elapsed = std::max(dev_max_elapsed, eth_max_elapsed);
        log_info(
            LogTest,
            "Device {}: ETH – {:.1f} GB/s TX over {} links (min {:.1f}, avg {:.1f}, max {:.1f} GB/s; RX is symmetric)",
            run.device->id(),
            total,
            run.links.size(),
            min_link,
            total / run.links.size(),
            max_link);
        if (cfg.determinism) {
            if (eth_det_bad != 0) {
                ok = false;
                summary.eth_det_ok = false;
            } else {
                log_info(
                    LogTest,
                    "Device {}: ETH determinism – PASSED ({} links, {} checks)",
                    run.device->id(),
                    run.links.size(),
                    eth_checks);
            }
        }
    }
    if (dev_max_elapsed > 0 && seconds > 0) {
        summary.record_aiclk(dev_max_elapsed / seconds / 1e6);
    }
    return ok;
}

bool run_power_virus(
    const std::vector<shared_ptr<distributed::MeshDevice>>& mesh_devices, const PvDefaults& defaults = {}) {
    const PvConfig cfg = read_config(defaults);
    const std::string super_sync_desc =
        cfg.super_sync ? "true (start-only barrier; use PV_DUTY_CYCLE_PCT / PV_DUTY_QUIET_512 for periodic steps)"
                       : "false";
    log_info(
        LogTest,
        "Power virus: duration={}, super_sync={}, duty cycle={}, determinism={}\n"
        "  TRISC: {}\n  DRAM:  {}\n  NOC:   {}\n  ETH:   {}",
        cfg.duration_s == 0 ? std::string("until Ctrl-C") : fmt::format("{} s", cfg.duration_s),
        super_sync_desc,
        cfg.duty.describe(),
        cfg.determinism,
        cfg.trisc.describe(),
        cfg.dram.describe(),
        cfg.noc.describe(),
        cfg.eth.describe());

    std::set<ChipId> dispatched_chips;
    for (const auto& mesh_device : mesh_devices) {
        dispatched_chips.insert(mesh_device->impl().get_devices().at(0)->id());
    }

    std::vector<DeviceRun> runs(mesh_devices.size());
    for (size_t i = 0; i < mesh_devices.size(); ++i) {
        DeviceRun& run = runs[i];
        run.mesh_device = mesh_devices[i];
        run.device = mesh_devices[i]->impl().get_devices().at(0);
        const auto grid = run.device->compute_with_storage_grid_size();
        run.grid = CoreRange({0, 0}, {grid.x - 1, grid.y - 1});
        layout_l1(run, cfg);
        init_tensix_l1(run, cfg);
        setup_dram(run, cfg);
        setup_noc_routes(run, cfg);
        setup_eth_links(run, cfg, dispatched_chips);
        build_program(run, cfg);
        log_info(LogTest, "Device {}: ready, {} Tensix cores", run.device->id(), run.grid.size());
    }

    // Launch everything without waiting; links handshake once both ends run.
    for (auto& run : runs) {
        slow_dispatch::LaunchProgramAsync(*run.device, run.program, /*force_slow_dispatch=*/false);
    }
    const auto t_start = std::chrono::steady_clock::now();
    log_info(
        LogTest, "Power virus running on {} device(s){}", runs.size(), cfg.duration_s == 0 ? " – Ctrl-C to stop" : "");

    g_interrupted.store(false);
    auto previous_handler = std::signal(SIGINT, on_sigint);
    auto last_report = t_start;
    while (!g_interrupted.load()) {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - t_start).count();
        if (cfg.duration_s != 0 && elapsed >= cfg.duration_s) {
            break;
        }
        if (now - last_report >= std::chrono::seconds(10)) {
            last_report = now;
            log_info(LogTest, "Power virus: {:.0f} s", elapsed);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    // A second Ctrl-C while stopping falls back to the previous handler.
    std::signal(SIGINT, previous_handler);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    log_info(LogTest, "Stopping after {:.1f} s{}", seconds, g_interrupted.load() ? " (interrupted)" : "");

    std::vector<uint32_t> stop{1};
    for (auto& run : runs) {
        for (const auto& core : run.grid) {
            detail::WriteToDeviceL1(run.device, core, run.ctrl + pv::kStop, stop);
        }
        for (const auto& link : run.links) {
            detail::WriteToDeviceL1(run.device, link.core, run.eth_l1_base + pv::kEthStop, stop, CoreType::ETH);
        }
    }
    for (auto& run : runs) {
        slow_dispatch::WaitProgramDone(*run.device, run.program);
    }
    log_info(LogTest, "All generators stopped");

    bool ok = true;
    const bool log_per_link = cfg.verbose || runs.size() <= 8;
    TriscConsensus trisc_consensus;
    ClusterSummary summary;
    for (const auto& run : runs) {
        ok &= report(run, cfg, seconds, log_per_link, trisc_consensus, summary);
    }
    if (cfg.trisc.on && cfg.determinism) {
        const bool consensus_ok = trisc_consensus.verify(runs.size());
        ok &= consensus_ok;
        summary.trisc_det_ok &= consensus_ok;
    }
    summary.log(cfg, runs.size(), seconds, ok);
    return ok;
}

}  // namespace unit_tests::didt::power_virus

// ---------------------------------------------------------------------------
// GTest entry points
// ---------------------------------------------------------------------------

namespace {
bool skip_reason(const MeshDispatchFixture& fixture, std::string& reason) {
    if (MetalContext::instance().hal().get_arch() != ARCH::BLACKHOLE) {
        reason = "The power virus targets Blackhole";
        return true;
    }
    if (!fixture.IsSlowDispatch()) {
        reason = "The power virus needs slow dispatch: set TT_METAL_SLOW_DISPATCH_MODE=1";
        return true;
    }
    return false;
}
}  // namespace

// Short CI check on device 0: TRISC, DRAM and NOC at 100% with super-sync for
// 2 s. Env vars still override every default.
TEST_F(MeshDispatchFixture, PowerVirus_Smoke) {
    std::string reason;
    if (skip_reason(*this, reason)) {
        GTEST_SKIP() << reason;
    }
    unit_tests::didt::power_virus::PvDefaults defaults;
    defaults.duration_s = 2;
    defaults.dram = 100;
    defaults.noc = 100;
    defaults.super_sync = true;
    EXPECT_TRUE(unit_tests::didt::power_virus::run_power_virus({devices_.at(0)}, defaults));
}

TEST_F(MeshDispatchFixture, PowerVirus_SingleDevice) {
    std::string reason;
    if (skip_reason(*this, reason)) {
        GTEST_SKIP() << reason;
    }
    EXPECT_TRUE(unit_tests::didt::power_virus::run_power_virus({devices_.at(0)}));
}

TEST_F(MeshDispatchFixture, PowerVirus_AllDevices) {
    std::string reason;
    if (skip_reason(*this, reason)) {
        GTEST_SKIP() << reason;
    }
    EXPECT_TRUE(unit_tests::didt::power_virus::run_power_virus(devices_));
}

}  // namespace tt::tt_metal
