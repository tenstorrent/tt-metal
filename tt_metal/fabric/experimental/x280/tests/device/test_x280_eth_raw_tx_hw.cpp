// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// X280 harts drive raw Ethernet TX queue #2 over the NoC (src/eth_raw_tx_bench.c) and report
// frames per second per hart. Opt-in with X280_ALLOW_ETH_RAW_TX=1: it moves the chip-global L2CPU
// clock, and the Ethernet tiles must already be in raw mode on both ends of each link (the TX side
// with keepalives off and TX header entry 9 programmed, the RX side routing everything to RXQ2).
// Restore TT-link afterwards with an ASIC reset of both chips of the board.
//
// Environment:
//   ETB_PLL_MHZ     L2CPU clock (default 1750)
//   ETB_HARTS       hart masks to sweep, e.g. "1,3" (default "1")
//   ETB_MODES       modes to sweep (default "0,1,2")
//   ETB_SIZES       frame payload sizes in bytes (default "64,256,1024,1500,4096")
//   ETB_FRAMES      frames per hart per run (default 200000)
//   ETB_TX          per-hart TX Ethernet tile, translated "x:y" list (default "29:25,28:25,22:25,24:25")
//   ETB_RX          per-hart RX Ethernet tile on chip ETB_RX_CHIP, translated "x:y" (default "22:25,23:25")
//   ETB_RX_CHIP     Metal chip id holding the RX tiles (default 1)

#include "x280/device/x280_runtime.hpp"

#include "x280.h"
#include "x280_test_images.hpp"

#include "impl/context/metal_context.hpp"

#include <gtest/gtest.h>
#include <llrt/tt_cluster.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace x280;
using namespace std::chrono_literals;
namespace distributed = tt::tt_metal::distributed;

constexpr uint64_t kCfgBase = X280_LIM_BASE + 0x00170000ull;
constexpr uint64_t kResultBase = kCfgBase + 0x100ull;
constexpr uint64_t kPayloadBase = kCfgBase + 0x1000ull;
constexpr uint32_t kMaxFrame = 4096;
constexpr uint32_t kReadyMagic = 0x7e7a0001u;
constexpr uint32_t kDoneMagic = 0x7e7ad0e5u;
constexpr uint32_t kTxBufAddr = 0x40000u;
constexpr uint32_t kTxHdrId = 9;
constexpr uint64_t kRxq2Base = 0xFFB96000ull;
constexpr uint64_t kRxqPktEndCnt = 0x28;

struct Config {
    uint32_t ready;
    uint32_t hart_mask;
    uint32_t mode;
    uint32_t frame_bytes;
    uint32_t frames;
    uint32_t tx_buf_addr;
    uint32_t txhdr_id;
    uint32_t reserved;
    uint32_t eth_x[4];
    uint32_t eth_y[4];
};
struct Result {
    uint32_t done;
    uint32_t error;
    uint64_t frames;
    uint64_t mtime_ticks;
    uint64_t polls;
    uint64_t cycles;
    uint64_t transfer_cnt_start;
    uint64_t transfer_cnt_end;
    uint64_t reserved;
};
static_assert(sizeof(Config) == 64 && sizeof(Result) == 64);

std::string env_or(const char* name, const char* fallback) {
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? v : fallback;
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

std::vector<std::pair<uint32_t, uint32_t>> parse_coords(const std::string& s) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const auto colon = item.find(':');
        out.emplace_back(std::stoul(item.substr(0, colon)), std::stoul(item.substr(colon + 1)));
    }
    return out;
}

template <typename T>
std::vector<uint8_t> line_of(const T& value) {
    std::vector<uint8_t> bytes(64, 0);
    std::memcpy(bytes.data(), &value, sizeof(T));
    return bytes;
}

class X280EthRawTx : public ::testing::Test {
protected:
    void SetUp() override {
        if (env_or("X280_ALLOW_ETH_RAW_TX", "0") != "1") {
            GTEST_SKIP() << "moves the L2CPU clock and needs raw-mode Ethernet; set X280_ALLOW_ETH_RAW_TX=1";
        }
        mesh_ = distributed::MeshDevice::create_unit_mesh(0);
        auto opened =
            X280Runtime::open(mesh_, RuntimeOpenConfig{.priming_policy = LimEccPrimingPolicy::RequirePrepared});
        if (!opened.runtime) {
            GTEST_SKIP() << "prepared X280 runtime unavailable: " << x280::test::unprepared(opened);
        }
        runtime_ = std::make_unique<X280Runtime>(std::move(*opened.runtime));
        const auto ids = runtime_->tile_ids();
        ASSERT_FALSE(ids.empty());
        x280::test::boot_resident_idle(*runtime_, ids.front());
        if (IsSkipped() || HasFatalFailure()) {
            return;
        }
        tile_ = &runtime_->tile(ids.front());
        const uint32_t mhz = static_cast<uint32_t>(std::stoul(env_or("ETB_PLL_MHZ", "1750")));
        runtime_->set_pll(ids.front().chip_id, mhz);
        const auto state = tile_->inspect();
        ASSERT_TRUE(state.observation_valid) << state.invalid_reason;
        pll_mhz_ = state.pll_mhz.value_or(0);
        const auto lim = tile_->available_lim();
        ASSERT_LE(lim.begin, kCfgBase);
        ASSERT_GE(lim.end, kPayloadBase + 4ull * 2ull * kMaxFrame);
    }

    void TearDown() override {
        tile_ = nullptr;
        runtime_.reset();
        mesh_.reset();
    }

    uint32_t rx_reg(uint32_t x, uint32_t y, uint64_t offset) const {
        uint32_t value = 0;
        const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
        cluster.read_reg(&value, tt_cxy_pair(rx_chip_, x, y), kRxq2Base + offset);
        return value;
    }

    void write_payloads() {
        std::vector<uint8_t> payload(4ull * 2ull * kMaxFrame);
        for (size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<uint8_t>(i * 7 + 3);
        }
        tile_->write_available_lim(kPayloadBase, payload);
    }

    std::array<Result, 4> run_once(const Config& base, uint64_t run_value) {
        Config cfg = base;
        cfg.ready = 0;
        tile_->write_available_lim(kCfgBase, line_of(cfg));
        tile_->write_available_lim(kResultBase, std::vector<uint8_t>(4 * sizeof(Result), 0));

        ActiveRunRequest request;
        request.image_path = x280::test::test_image("X280_ETH_RAW_TX_FW_IMAGE", "firmware-eth-raw-tx-bench.bin");
        request.run_value = run_value;
        request.cleanup_timeout = 10s;
        const auto enqueued = runtime_->enqueue(*tile_, request);
        if (!enqueued.session) {
            ADD_FAILURE() << describe(enqueued);
            return {};
        }
        cfg.ready = kReadyMagic;
        tile_->write_available_lim(kCfgBase, line_of(cfg));

        auto& session = runtime_->session(enqueued.session);
        const auto waited = session.wait_until_result_ready(60s);
        EXPECT_EQ(waited.outcome, WaitOutcome::ResultReady) << describe(waited);

        std::array<Result, 4> results{};
        const auto bytes = tile_->read_available_lim(kResultBase, sizeof(results));
        std::memcpy(results.data(), bytes.data(), sizeof(results));
        const auto cleaned = runtime_->cleanup(enqueued.session, 10s);
        EXPECT_TRUE(cleaned.cleaned_up()) << describe(cleaned);
        return results;
    }

    std::shared_ptr<distributed::MeshDevice> mesh_;
    std::unique_ptr<X280Runtime> runtime_;
    X280Tile* tile_ = nullptr;
    uint32_t pll_mhz_ = 0;
    int rx_chip_ = 1;
};

}  // namespace

TEST_F(X280EthRawTx, FramesPerSecondPerHart) {
    rx_chip_ = static_cast<int>(std::stoul(env_or("ETB_RX_CHIP", "1")));
    const auto masks = parse_list(env_or("ETB_HARTS", "1"));
    const auto modes = parse_list(env_or("ETB_MODES", "0,1,2"));
    const auto sizes = parse_list(env_or("ETB_SIZES", "64,256,1024,1500,4096"));
    const uint32_t frames = static_cast<uint32_t>(std::stoul(env_or("ETB_FRAMES", "200000")));
    const auto tx = parse_coords(env_or("ETB_TX", "29:25,28:25,22:25,24:25"));
    const auto rx = parse_coords(env_or("ETB_RX", "22:25,23:25"));
    ASSERT_EQ(tx.size(), 4u);
    write_payloads();

    std::printf("\nL2CPU clock %u MHz, %u frames per hart per run\n", pll_mhz_, frames);
    std::printf(
        "%-5s %-4s %-6s %-5s %10s %9s %8s %9s %10s %10s %s\n",
        "harts",
        "mode",
        "bytes",
        "hart",
        "Mframes/s",
        "Gbit/s",
        "ns/frame",
        "polls/fr",
        "tx_counted",
        "rx_counted",
        "err");
    uint64_t run_value = 0xe7a0000000000000ull;
    for (const uint32_t mask : masks) {
        for (const uint32_t mode : modes) {
            for (const uint32_t size : sizes) {
                Config cfg{};
                cfg.hart_mask = mask;
                cfg.mode = mode;
                cfg.frame_bytes = size;
                cfg.frames = frames;
                cfg.tx_buf_addr = kTxBufAddr;
                cfg.txhdr_id = kTxHdrId;
                for (size_t h = 0; h < 4; ++h) {
                    cfg.eth_x[h] = tx[h].first;
                    cfg.eth_y[h] = tx[h].second;
                }
                std::array<uint32_t, 4> rx_before{};
                for (size_t h = 0; h < rx.size() && h < 4; ++h) {
                    if (mask & (1u << h)) {
                        rx_before[h] = rx_reg(rx[h].first, rx[h].second, kRxqPktEndCnt);
                    }
                }
                const auto results = run_once(cfg, ++run_value);
                std::this_thread::sleep_for(20ms);
                double total_fps = 0;
                for (uint32_t h = 0; h < 4; ++h) {
                    if (!(mask & (1u << h))) {
                        continue;
                    }
                    const Result& r = results[h];
                    const double secs = static_cast<double>(r.mtime_ticks) / 50e6;
                    const double fps = secs > 0 ? static_cast<double>(r.frames) / secs : 0;
                    total_fps += fps;
                    const uint64_t tx_counted = (r.transfer_cnt_end - r.transfer_cnt_start) & 0xffffffffull;
                    long long rx_counted = -1;
                    if (h < rx.size()) {
                        rx_counted = static_cast<uint32_t>(rx_reg(rx[h].first, rx[h].second, kRxqPktEndCnt) - rx_before[h]);
                    }
                    std::printf(
                        "0x%-3x %-4u %-6u %-5u %10.3f %9.2f %8.1f %9.2f %10llu %10lld %u%s\n",
                        mask,
                        mode,
                        size,
                        h,
                        fps / 1e6,
                        fps * size * 8 / 1e9,
                        fps > 0 ? 1e9 / fps : 0,
                        r.frames ? static_cast<double>(r.polls) / static_cast<double>(r.frames) : 0,
                        static_cast<unsigned long long>(tx_counted),
                        rx_counted,
                        r.error,
                        r.done == kDoneMagic ? "" : " (no done)");
                    EXPECT_EQ(r.done, kDoneMagic);
                    EXPECT_EQ(r.error, 0u);
                }
                if (__builtin_popcount(mask) > 1) {
                    std::printf("0x%-3x %-4u %-6u %-5s %10.3f %9.2f\n", mask, mode, size, "all", total_fps / 1e6,
                                total_fps * size * 8 / 1e9);
                }
                std::fflush(stdout);
            }
        }
    }
}
