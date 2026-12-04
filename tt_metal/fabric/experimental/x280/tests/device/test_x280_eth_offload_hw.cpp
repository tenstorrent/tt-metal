// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Raw Ethernet with the per-frame work offloaded to the Ethernet tile's ERISC1, so the X280 only
// posts stores on its per-frame path (src/eth_offload_bench.c, tests/device/kernels/eth_offload_*.cpp).
//
//   Tx: X280 (chip 0) -> LIM slot ring -> ERISC pulls over the NoC, rings TXQ2 -> chip 1 RXQ2 counter.
//   Rx: chip 1 ERISC generator -> chip 0 RXQ2 ring -> ERISC forwards into LIM -> X280 parses frames.
//
// Opt-in with X280_ALLOW_ETH_RAW_TX=1: it moves the chip-global L2CPU clock, and both ends of the
// link must already be in raw mode (tools/scaleout/eth_raw: `ethraw tx-setup` and `ethraw rx-setup`
// on each end). Restore TT-link afterwards with an ASIC reset of both chips of the board.
//
// Environment:
//   EOB_PLL_MHZ    L2CPU clock (default 1750)
//   EOB_SIZES      frame payload sizes in bytes (default "64,256,1024,1500,4096")
//   EOB_FRAMES     frames per run (default 200000)
//   EOB_TX_COPY    Tx payload source: 0 none (stamp a sequence number), 1 LIM, 2 cached memory (default "0,1,2")
//   EOB_RX_COPY    Rx: 1 copies each frame out of the ring into LIM (default "0,1")
//   EOB_TX_SLOTS   Tx ring depth (default 16)
//   EOB_TX_BATCH   Tx frames per producer-index publish (default "1,4")
//   EOB_TX_READS   Tx frames per ERISC NoC read batch (default 8)
//   EOB_RX_BATCH   Rx frames per read-pointer publish (default 8)
//   EOB_RX_MFPS    Rx generator pacing in Mframes/s, 0 = back to back (default "0")
//   EOB_RX_CHUNK   Rx largest forwarded chunk in bytes (default 16384)
//   EOB_TX_ETH / EOB_RX_ETH   offloading tile on chip 0 / generator tile on chip 1, translated
//                  "x:y" (default "29:25" / "22:25", the on-board p300c link E11 <-> E2)

#include "x280/device/x280_runtime.hpp"

#include "eth_offload_abi.h"
#include "x280.h"
#include "x280_test_images.hpp"

#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "llrt/hal.hpp"

#include <gtest/gtest.h>
#include <llrt/tt_cluster.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace x280;
using namespace std::chrono_literals;
namespace ttm = tt::tt_metal;
namespace distributed = tt::tt_metal::distributed;

constexpr uint32_t kTxHdrId = 9;
constexpr uint64_t kRxq2PktEndCnt = 0xFFB96000ull + 0x28;
constexpr uint32_t kRxRingBytes = 0x10000;
constexpr uint32_t kCtrlBytes = EOB_L1_DATA - EOB_L1_TX_PRODUCED;

std::string env_or(const char* name, const char* fallback) {
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? v : fallback;
}

uint32_t env_u32(const char* name, uint32_t fallback) {
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? static_cast<uint32_t>(std::stoul(v, nullptr, 0)) : fallback;
}

std::vector<uint32_t> parse_list(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        out.push_back(static_cast<uint32_t>(std::stoul(item, nullptr, 0)));
    }
    return out;
}

ttm::CoreCoord parse_coord(const std::string& s) {
    const auto colon = s.find(':');
    return {std::stoul(s.substr(0, colon)), std::stoul(s.substr(colon + 1))};
}

template <typename T>
std::vector<uint8_t> bytes_of(const T& value) {
    std::vector<uint8_t> out(sizeof(T));
    std::memcpy(out.data(), &value, sizeof(T));
    return out;
}

std::string kernel_path(const char* name) {
    return (std::filesystem::path(__FILE__).parent_path() / "kernels" / name).string();
}

// One chip's end of the link: its unit mesh, and the offloading Ethernet core by logical and translated coordinate.
struct EthEnd {
    std::shared_ptr<distributed::MeshDevice> mesh;
    ttm::IDevice* device = nullptr;
    ttm::CoreCoord logical;
    ttm::CoreCoord virt;

    tt_cxy_pair cxy() const { return tt_cxy_pair(device->id(), virt.x, virt.y); }
};

class X280EthOffload : public ::testing::Test {
protected:
    void SetUp() override {
        if (env_or("X280_ALLOW_ETH_RAW_TX", "0") != "1") {
            GTEST_SKIP() << "moves the L2CPU clock and needs raw-mode Ethernet; set X280_ALLOW_ETH_RAW_TX=1";
        }
        auto meshes = distributed::MeshDevice::create_unit_meshes({0, 1});
        ASSERT_EQ(meshes.size(), 2u);
        auto opened =
            X280Runtime::open(meshes.at(0), RuntimeOpenConfig{.priming_policy = LimEccPrimingPolicy::RequirePrepared});
        if (!opened.runtime) {
            GTEST_SKIP() << "prepared X280 runtime unavailable: " << x280::test::unprepared(opened);
        }
        runtime_ = std::make_unique<X280Runtime>(std::move(*opened.runtime));
        const auto ids = runtime_->tile_ids();
        ASSERT_FALSE(ids.empty());
        tile_id_ = ids.front();
        x280::test::boot_resident_idle(*runtime_, tile_id_);
        if (IsSkipped() || HasFatalFailure()) {
            return;
        }
        tile_ = &runtime_->tile(tile_id_);
        runtime_->set_pll(tile_id_.chip_id, env_u32("EOB_PLL_MHZ", 1750));
        const auto state = tile_->inspect();
        ASSERT_TRUE(state.observation_valid) << state.invalid_reason;
        pll_mhz_ = state.pll_mhz.value_or(0);
        const auto lim = tile_->available_lim();
        ASSERT_LE(lim.begin, EOB_LIM_CFG);
        ASSERT_GE(lim.end, EOB_LIM_RING + EOB_LIM_RING_MAX);

        const auto& hal = ttm::MetalContext::instance().hal();
        const uint64_t unreserved = hal.get_dev_addr(ttm::HalProgrammableCoreType::ACTIVE_ETH, ttm::HalL1MemAddrType::UNRESERVED);
        const uint64_t unreserved_size =
            hal.get_dev_size(ttm::HalProgrammableCoreType::ACTIVE_ETH, ttm::HalL1MemAddrType::UNRESERVED);
        ASSERT_LE(unreserved, EOB_L1_TX_PRODUCED) << "control block overlaps Metal's reserved ERISC L1";
        ASSERT_GE(unreserved + unreserved_size, EOB_L1_DATA + EOB_L1_DATA_MAX) << "data region overlaps reserved ERISC L1";

        ASSERT_NO_FATAL_FAILURE(find_end(meshes.at(0), parse_coord(env_or("EOB_TX_ETH", "29:25")), near_));
        ASSERT_NO_FATAL_FAILURE(find_end(meshes.at(1), parse_coord(env_or("EOB_RX_ETH", "22:25")), far_));
        const auto x = runtime_->virtual_core_from_tile(tile_id_, ttm::NOC::NOC_1);
        x_noc1_ = {x.x(), x.y()};

        std::vector<uint8_t> payload(8192);
        for (size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<uint8_t>(i * 7 + 3);
        }
        tile_->write_available_lim(EOB_LIM_PAYLOAD, payload);
    }

    void TearDown() override {
        tile_ = nullptr;
        runtime_.reset();
        near_ = {};
        far_ = {};
    }

    static void find_end(const std::shared_ptr<distributed::MeshDevice>& mesh, ttm::CoreCoord virt, EthEnd& out) {
        out.mesh = mesh;
        out.device = mesh->get_devices().at(0);
        for (const auto& logical : out.device->get_active_ethernet_cores()) {
            if (out.device->ethernet_core_from_logical_core(logical) == virt) {
                out.logical = logical;
                out.virt = virt;
                return;
            }
        }
        FAIL() << "no active Ethernet core at translated " << virt.str() << " on chip " << out.device->id();
    }

    static tt::Cluster& cluster() { return ttm::MetalContext::instance().get_cluster(); }

    static void write_l1(const EthEnd& end, uint32_t addr, const std::vector<uint8_t>& bytes) {
        cluster().write_core(bytes.data(), static_cast<uint32_t>(bytes.size()), end.cxy(), addr);
    }

    static uint32_t read_u32(const EthEnd& end, uint32_t addr) {
        uint32_t value = 0;
        cluster().read_core(&value, sizeof(value), end.cxy(), addr);
        return value;
    }

    static uint32_t read_reg(const EthEnd& end, uint64_t addr) {
        uint32_t value = 0;
        cluster().read_reg(&value, end.cxy(), addr);
        return value;
    }

    // The ERISC wall clock counts AICLK cycles.
    static double aiclk_hz(const EthEnd& end) { return cluster().get_device_aiclk(end.device->id()) * 1e6; }

    static eob_erisc_result_t read_erisc_result(const EthEnd& end) {
        eob_erisc_result_t r{};
        cluster().read_core(&r, sizeof(r), end.cxy(), EOB_L1_RESULT);
        return r;
    }

    static void launch(const EthEnd& end, const char* kernel, const std::vector<uint32_t>& args) {
        ttm::Program program = ttm::CreateProgram();
        const auto k = ttm::CreateKernel(
            program,
            kernel_path(kernel),
            end.logical,
            ttm::EthernetConfig{
                .eth_mode = ttm::Eth::SENDER, .noc = ttm::NOC::NOC_1, .processor = ttm::DataMovementProcessor::RISCV_1});
        ttm::SetRuntimeArgs(program, k, end.logical, args);
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(end.mesh->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(end.mesh->mesh_command_queue(), workload, false);
    }

    static bool wait_ready(const EthEnd& end) {
        const auto deadline = std::chrono::steady_clock::now() + 120s;
        while (std::chrono::steady_clock::now() < deadline) {
            if (read_u32(end, EOB_L1_READY) == EOB_READY_MAGIC) {
                return true;
            }
            std::this_thread::sleep_for(1ms);
        }
        return false;
    }

    static void stop(const EthEnd& end) {
        std::vector<uint8_t> word(16, 0);
        const uint32_t magic = EOB_STOP_MAGIC;
        std::memcpy(word.data(), &magic, sizeof(magic));
        write_l1(end, EOB_L1_STOP, word);
    }

    void reset_state(const EthEnd& end) {
        write_l1(end, EOB_L1_TX_PRODUCED, std::vector<uint8_t>(kCtrlBytes, 0));
        tile_->write_available_lim(EOB_LIM_CFG, std::vector<uint8_t>(EOB_LIM_PAYLOAD - EOB_LIM_CFG, 0));
    }

    struct X280Run {
        std::optional<SessionId> session;
    };

    X280Run start_x280(eob_config_t cfg) {
        cfg.ready = 0;
        cfg.eth_x = static_cast<uint32_t>(near_.virt.x);
        cfg.eth_y = static_cast<uint32_t>(near_.virt.y);
        tile_->write_available_lim(EOB_LIM_CFG, bytes_of(cfg));
        ActiveRunRequest request;
        request.image_path = x280::test::test_image("X280_ETH_OFFLOAD_FW_IMAGE", "firmware-eth-offload-bench.bin");
        request.run_value = ++run_value_;
        request.cleanup_timeout = 10s;
        const auto enqueued = runtime_->enqueue(*tile_, request);
        if (!enqueued.session) {
            ADD_FAILURE() << describe(enqueued);
            return {};
        }
        cfg.ready = EOB_READY_MAGIC;
        tile_->write_available_lim(EOB_LIM_CFG, bytes_of(cfg));
        return {enqueued.session};
    }

    eob_x280_result_t finish_x280(const X280Run& run) {
        eob_x280_result_t r{};
        if (!run.session) {
            return r;
        }
        auto& session = runtime_->session(*run.session);
        const auto waited = session.wait_until_result_ready(60s);
        EXPECT_EQ(waited.outcome, WaitOutcome::ResultReady) << describe(waited);
        const auto bytes = tile_->read_available_lim(EOB_LIM_RESULT, sizeof(r));
        std::memcpy(&r, bytes.data(), sizeof(r));
        const auto cleaned = runtime_->cleanup(*run.session, 10s);
        EXPECT_TRUE(cleaned.cleaned_up()) << describe(cleaned);
        return r;
    }

    std::unique_ptr<X280Runtime> runtime_;
    TileId tile_id_{};
    X280Tile* tile_ = nullptr;
    uint32_t pll_mhz_ = 0;
    EthEnd near_;
    EthEnd far_;
    ttm::CoreCoord x_noc1_;
    uint64_t run_value_ = 0xe0b0000000000000ull;
};

double mfps(uint64_t frames, double seconds) { return seconds > 0 ? static_cast<double>(frames) / seconds / 1e6 : 0; }

}  // namespace

TEST_F(X280EthOffload, Tx) {
    const auto sizes = parse_list(env_or("EOB_SIZES", "64,256,1024,1500,4096"));
    const auto copies = parse_list(env_or("EOB_TX_COPY", "0,1,2"));
    const auto batches = parse_list(env_or("EOB_TX_BATCH", "1,4"));
    const uint32_t frames = env_u32("EOB_FRAMES", 200000);
    const uint32_t slots = env_u32("EOB_TX_SLOTS", 16);
    const uint32_t reads = env_u32("EOB_TX_READS", 8);

    std::printf(
        "\nTX offload, L2CPU %u MHz, %u frames, %u slots, ERISC reads up to %u frames per batch\n",
        pll_mhz_,
        frames,
        slots,
        reads);
    std::printf(
        "%-6s %-4s %-5s %10s %10s %8s %9s %9s %10s %9s %10s %s\n",
        "bytes",
        "copy",
        "batch",
        "x280Mfps",
        "eriscMfps",
        "Gbit/s",
        "x280cyc/f",
        "rd/batch",
        "busy/f",
        "stall/f",
        "rx_counted",
        "err");
    for (const uint32_t size : sizes) {
        const uint32_t slot_bytes = (size + 63u) & ~63u;
        ASSERT_LE(slots * slot_bytes, std::min<uint32_t>(EOB_L1_DATA_MAX, EOB_LIM_RING_MAX));
        for (const uint32_t copy : copies) {
            for (const uint32_t batch : batches) {
                reset_state(near_);
                const uint32_t rx_before = read_reg(far_, kRxq2PktEndCnt);
                launch(
                    near_,
                    "eth_offload_tx.cpp",
                    {frames, size, slots, slot_bytes, reads, static_cast<uint32_t>(x_noc1_.x),
                     static_cast<uint32_t>(x_noc1_.y), kTxHdrId});
                ASSERT_TRUE(wait_ready(near_)) << "TX kernel never started";

                eob_config_t cfg{};
                cfg.mode = EOB_MODE_TX;
                cfg.frame_bytes = size;
                cfg.frames = frames;
                cfg.slots = slots;
                cfg.slot_bytes = slot_bytes;
                cfg.batch = batch;
                cfg.copy = copy;
                const auto x = finish_x280(start_x280(cfg));
                if (x.done != EOB_DONE_MAGIC || x.error != EOB_ERR_NONE) {
                    stop(near_);
                }
                distributed::Finish(near_.mesh->mesh_command_queue());
                const auto e = read_erisc_result(near_);
                std::this_thread::sleep_for(20ms);
                const uint32_t rx_counted = read_reg(far_, kRxq2PktEndCnt) - rx_before;

                const double x_secs = static_cast<double>(x.mtime_ticks) / X280_MTIME_HZ;
                const double e_secs = static_cast<double>(e.t_last - e.t_first) / aiclk_hz(near_);
                const double e_rate = mfps(e.frames, e_secs);
                std::printf(
                    "%-6u %-4u %-5u %10.3f %10.3f %8.2f %9.0f %9.2f %10.2f %9.2f %10u x%u/e%u%s\n",
                    size,
                    copy,
                    batch,
                    mfps(x.frames, x_secs),
                    e_rate,
                    e_rate * size * 8 / 1e3,
                    x.frames ? static_cast<double>(x.cycles) / x.frames : 0,
                    e.batches ? static_cast<double>(e.frames) / e.batches : 0,
                    e.frames ? static_cast<double>(e.busy_polls) / e.frames : 0,
                    x.frames ? static_cast<double>(x.stalls) / x.frames : 0,
                    rx_counted,
                    x.error,
                    e.error,
                    (x.done == EOB_DONE_MAGIC && e.done == EOB_DONE_MAGIC) ? "" : " (no done)");
                std::fflush(stdout);
                EXPECT_EQ(x.done, EOB_DONE_MAGIC);
                EXPECT_EQ(x.error, EOB_ERR_NONE);
                EXPECT_EQ(e.done, EOB_DONE_MAGIC);
                EXPECT_EQ(e.frames, frames);
                EXPECT_EQ(rx_counted, frames);
            }
        }
    }
}

TEST_F(X280EthOffload, Rx) {
    const auto sizes = parse_list(env_or("EOB_SIZES", "64,256,1024,1500,4096"));
    const auto copies = parse_list(env_or("EOB_RX_COPY", "0,1"));
    const auto rates = parse_list(env_or("EOB_RX_MFPS", "0"));
    const uint32_t frames = env_u32("EOB_FRAMES", 200000);
    const uint32_t batch = env_u32("EOB_RX_BATCH", 8);
    const uint32_t chunk = env_u32("EOB_RX_CHUNK", 16384);
    ASSERT_LE(chunk, kRxRingBytes / 2) << "the forwarder must see the consumer cross the ring's halfway point";

    std::printf(
        "\nRX offload, L2CPU %u MHz, %u frames, %u B ring, X280 publishes every %u frames, chunks up to %u B\n",
        pll_mhz_,
        frames,
        kRxRingBytes,
        batch,
        chunk);
    std::printf(
        "%-6s %-4s %-7s %9s %10s %10s %8s %8s %8s %8s %9s %9s %s\n",
        "bytes",
        "copy",
        "tgtMfps",
        "genMfps",
        "x280Mfps",
        "received",
        "gaps",
        "drops",
        "Gbit/s",
        "fr/chunk",
        "x280cyc/f",
        "full/fr",
        "err");
    for (const uint32_t size : sizes) {
        ASSERT_LE(2 * ((size + 63u) & ~63u), EOB_L1_DATA_MAX);
        for (const uint32_t copy : copies) {
            for (const uint32_t rate : rates) {
                const uint32_t gap = rate ? static_cast<uint32_t>(aiclk_hz(far_) / (rate * 1e6)) : 0;
                reset_state(near_);
                reset_state(far_);
                const uint32_t pkts_before = read_reg(near_, kRxq2PktEndCnt);
                launch(
                    near_,
                    "eth_offload_rx.cpp",
                    {kRxRingBytes, chunk, static_cast<uint32_t>(x_noc1_.x), static_cast<uint32_t>(x_noc1_.y)});
                ASSERT_TRUE(wait_ready(near_)) << "RX forwarder never started";

                eob_config_t cfg{};
                cfg.mode = EOB_MODE_RX;
                cfg.frame_bytes = size;
                cfg.frames = frames;
                cfg.batch = batch;
                cfg.copy = copy;
                cfg.ring_bytes = kRxRingBytes;
                cfg.idle_ticks = X280_MTIME_HZ / 20;
                const auto run = start_x280(cfg);
                std::this_thread::sleep_for(50ms);

                launch(far_, "eth_offload_gen.cpp", {frames, size, gap, kTxHdrId});
                distributed::Finish(far_.mesh->mesh_command_queue());
                const auto g = read_erisc_result(far_);

                const auto x = finish_x280(run);
                if (x.done != EOB_DONE_MAGIC || x.error != EOB_ERR_NONE) {
                    const auto live = read_erisc_result(near_);
                    const auto lim = tile_->read_available_lim(EOB_LIM_RESULT, sizeof(eob_x280_result_t));
                    eob_x280_result_t xl{};
                    std::memcpy(&xl, lim.data(), sizeof(xl));
                    std::printf(
                        "       stuck: x280 r %u w %u; forwarder e_front 0x%x e_next 0x%x x_next %u x_rptr %u; "
                        "rxq ctrl %u buf_ptr 0x%x size_words 0x%x\n",
                        xl.rx_rptr,
                        xl.rx_wptr,
                        live.frames,
                        live.busy_polls,
                        live.reserved[0],
                        live.reserved[1],
                        read_reg(near_, 0xFFB96000u),
                        read_reg(near_, 0xFFB96008u),
                        read_reg(near_, 0xFFB96010u));
                }
                stop(near_);
                distributed::Finish(near_.mesh->mesh_command_queue());
                const auto f = read_erisc_result(near_);
                const uint32_t pkts = read_reg(near_, kRxq2PktEndCnt) - pkts_before;

                const double g_rate = mfps(g.frames, static_cast<double>(g.t_last - g.t_first) / aiclk_hz(far_));
                const double x_rate = mfps(x.frames, static_cast<double>(x.mtime_ticks) / X280_MTIME_HZ);
                std::printf(
                    "%-6u %-4u %-7u %9.3f %10.3f %10u %8u %8u %8.2f %8.1f %9.0f %9.3f x%u/f%u%s\n",
                    size,
                    copy,
                    rate,
                    g_rate,
                    x_rate,
                    x.frames,
                    x.gaps,
                    f.drops,
                    x_rate * size * 8 / 1e3,
                    f.batches ? static_cast<double>(x.frames) / f.batches : 0,
                    x.frames ? static_cast<double>(x.cycles) / x.frames : 0,
                    x.frames ? static_cast<double>(f.stalls) / x.frames : 0,
                    x.error,
                    f.error,
                    (x.done == EOB_DONE_MAGIC && f.done == EOB_DONE_MAGIC && g.done == EOB_DONE_MAGIC)
                        ? ""
                        : " (no done)");
                std::printf(
                    "       rxq2 counted %u, forwarded %llu B in %u chunks (largest %u B), misordered %u\n",
                    pkts,
                    static_cast<unsigned long long>(f.bytes),
                    f.batches,
                    f.max_batch,
                    x.misorder);
                if (x.error == EOB_ERR_CORRUPT) {
                    const uint32_t at = (x.rx_rptr & (kRxRingBytes - 1)) & ~15u;
                    const uint32_t from = at >= 64 ? at - 64 : 0;
                    const auto lim = tile_->read_available_lim(EOB_LIM_RING + from, 128);
                    std::vector<uint8_t> l1(128);
                    cluster().read_core(l1.data(), 128, near_.cxy(), EOB_L1_DATA + from);
                    std::printf(
                        "       corrupt: rptr %u (0x%x) wptr %u info 0x%08x prev frame at %u (if err 5); ring offset "
                        "0x%x:\n",
                        x.rx_rptr,
                        x.rx_rptr & (kRxRingBytes - 1),
                        x.rx_wptr,
                        x.last_seq,
                        x.gaps,
                        from);
                    for (uint32_t row = 0; row < 128; row += 16) {
                        std::printf("       %05x lim ", from + row);
                        for (uint32_t b = 0; b < 16; ++b) {
                            std::printf("%02x", lim[row + b]);
                        }
                        std::printf("  l1 ");
                        for (uint32_t b = 0; b < 16; ++b) {
                            std::printf("%02x", l1[row + b]);
                        }
                        std::printf("\n");
                    }
                }
                std::fflush(stdout);
                EXPECT_EQ(x.done, EOB_DONE_MAGIC);
                EXPECT_EQ(x.error, EOB_ERR_NONE);
                EXPECT_EQ(g.done, EOB_DONE_MAGIC);
                EXPECT_EQ(f.done, EOB_DONE_MAGIC);
                EXPECT_EQ(x.misorder, 0u);
                if (f.error == EOB_ERR_OVERFLOW) {
                    EXPECT_GT(f.drops, 0u);
                    EXPECT_LT(x.frames, frames);
                } else {
                    EXPECT_EQ(f.error, EOB_ERR_NONE);
                    EXPECT_EQ(f.drops, 0u);
                    EXPECT_EQ(x.frames, frames);
                    EXPECT_EQ(x.gaps, 0u);
                }
            }
        }
    }
}
