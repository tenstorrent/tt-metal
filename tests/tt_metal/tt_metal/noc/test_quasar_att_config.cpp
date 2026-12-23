// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of the Quasar ATT window math and the transcribed product
// map configurations. Every window field is asserted against its source dump:
// the QSR1 values against the grendelemulation qmk_att_dump.md mask table, the
// aether values against firmware/datamover/perf_testing_lib/aether_utils.h.
// The ttsim map's tiles are checked against tt_metal/soc_descriptors/quasar_32_arch.yaml.
// No device is opened.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <set>
#include <tuple>
#include <vector>

#include <tt-umd/soc_arch_descriptor.hpp>

#include "internal/tt-2xx/quasar/noc/att/att.h"
#include "internal/tt-2xx/quasar/noc/att/configs/grendel_qsr1_att_config.h"
#include "internal/tt-2xx/quasar/noc/att/configs/horizon_2x3_att_config.h"
#include "internal/tt-2xx/quasar/noc/att/configs/quasar_aether_2x3_att_config.h"
#include "internal/tt-2xx/quasar/noc/att/configs/quasar_aether_2x3_uncapped_att_config.h"
#include "internal/tt-2xx/quasar/noc/att/configs/quasar_ttsim_8x4_att_config.h"
#include "llrt/rtoptions.hpp"

namespace {

using noc_att::Window;

// A window claims [compare, compare + 2^mask_bits).
constexpr bool windows_disjoint(const Window& a, const Window& b) {
    const std::uint64_t a_end = a.compare + noc_att::low_mask(a.mask_bits) + 1;
    const std::uint64_t b_end = b.compare + noc_att::low_mask(b.mask_bits) + 1;
    return a_end <= b.compare || b_end <= a.compare;
}

template <typename T, std::size_t N>
bool all_unique(const T (&values)[N]) {
    std::set<T> seen(std::begin(values), std::end(values));
    return seen.size() == N;
}

// The soc descriptor ttsim's Quasar model runs with, read from the repository. No device is opened.
tt::umd::SocArchDescriptor quasar_32_arch_descriptor() {
    const tt::llrt::RunTimeOptions options;
    const std::filesystem::path path =
        std::filesystem::path(options.get_root_dir()) / "tt_metal" / "soc_descriptors" / "quasar_32_arch.yaml";
    return tt::umd::SocArchDescriptor(path.string());
}

// A descriptor tile as an ATT endpoint word: (y << 6) | x.
std::uint32_t descriptor_endpoint_word(const tt_xy_pair& tile) {
    return static_cast<std::uint32_t>((tile.y << 6) | tile.x);
}

// ---------------------------------------------------------------------------
// Window math (att.h) against hand-computed values
// ---------------------------------------------------------------------------

TEST(QuasarAttWindowMath, MakeAddressComposesBaseSelectorAndOffset) {
    constexpr Window w{0x10000000000ull, 30, 24, 6, 128, true};
    static_assert(w.make_address(0, 0) == 0x10000000000ull);
    static_assert(w.make_address(31, 0x1234) == 0x1001F001234ull);
    static_assert(w.selector(0x1001F001234ull) == 31);
    static_assert(w.local_address(0x1001F001234ull) == 0x1234);
    static_assert(w.endpoint_index(0x1001F001234ull) == 128 + 31);
}

TEST(QuasarAttWindowMath, LimitsFollowSelectorPlacement) {
    constexpr Window with_selector{0x10000000000ull, 30, 24, 6, 128, true};
    // The local address ends where the selector starts.
    static_assert(with_selector.local_address_limit() == (1ull << 24));
    static_assert(with_selector.selector_limit() == 64);

    constexpr Window no_selector{0x100000ull, 20, 0, 0, 256, false};
    // A selector-free window dedicates all ignored comparison bits to the local address.
    static_assert(no_selector.local_address_limit() == (1ull << 20));
    static_assert(no_selector.selector_limit() == 1);
    static_assert(no_selector.selector(0x1ABCDEull) == 0);
}

TEST(QuasarAttWindowMath, TransferSupportedChecksTheCompleteTransfer) {
    constexpr Window w{0x10000000000ull, 30, 24, 6, 128, true};
    constexpr std::uint64_t limit = 1ull << 24;
    static_assert(w.transfer_supported(0, 1));
    static_assert(w.transfer_supported(limit - 4, 4));
    static_assert(!w.transfer_supported(limit - 4, 5));  // crosses the window
    static_assert(!w.transfer_supported(limit, 1));      // starts outside
    static_assert(!w.transfer_supported(0, 0));          // zero-size
}

TEST(QuasarAttWindowMath, MatchesComparesAboveTheWildcardBits) {
    constexpr Window w{0x1800000000ull, 33, 27, 6, 256, true};
    static_assert(w.matches(0x1800000000ull));
    static_assert(w.matches(0x1800000000ull + noc_att::low_mask(33)));
    static_assert(!w.matches(0x1800000000ull + (1ull << 33)));
    static_assert(!w.matches(0x0));
}

// ---------------------------------------------------------------------------
// QSR1 boot map: every field against the QMK dump
// ---------------------------------------------------------------------------

TEST(QuasarAttQsr1Config, WorkerWindowMatchesDumpSlot4) {
    constexpr const Window& w = grendel_qsr1_att_config::WORKER_WINDOW;
    EXPECT_EQ(w.compare, 0x10000000000ull);
    EXPECT_EQ(w.mask_bits, 30);
    EXPECT_EQ(w.endpoint_shift, 24);
    EXPECT_EQ(w.endpoint_size, 6);
    EXPECT_EQ(w.endpoint_table_offset, 128);
    EXPECT_TRUE(w.translate_address);
    // 16 MiB per NEO.
    EXPECT_EQ(w.local_address_limit(), 16ull * 1024 * 1024);
}

TEST(QuasarAttQsr1Config, DramWindowMatchesDumpSlot5) {
    constexpr const Window& w = grendel_qsr1_att_config::DRAM_WINDOW;
    EXPECT_EQ(w.compare, 0x1000000000000ull);
    EXPECT_EQ(w.mask_bits, 38);
    EXPECT_EQ(w.endpoint_shift, 33);
    EXPECT_EQ(w.endpoint_size, 5);
    EXPECT_EQ(w.endpoint_table_offset, 96);
    EXPECT_FALSE(w.translate_address);
}

TEST(QuasarAttQsr1Config, LoopbackScratchWindowMatchesDumpSlot13) {
    constexpr const Window& w = grendel_qsr1_att_config::LOOPBACK_SCRATCH_WINDOW;
    EXPECT_EQ(w.compare, 0x100000ull);
    EXPECT_EQ(w.mask_bits, 20);
    EXPECT_EQ(w.endpoint_shift, 0);
    EXPECT_EQ(w.endpoint_size, 0);
    EXPECT_EQ(w.endpoint_table_offset, 256);
    EXPECT_FALSE(w.translate_address);
    // The 1 MiB pass-through aperture [0x100000, 0x200000).
    EXPECT_EQ(w.local_address_limit(), 0x100000ull);
}

TEST(QuasarAttQsr1Config, TileWindowMatchesDumpSlot14) {
    constexpr const Window& w = grendel_qsr1_att_config::TILE_WINDOW;
    EXPECT_EQ(w.compare, 0x1800000000ull);
    EXPECT_EQ(w.mask_bits, 33);
    EXPECT_EQ(w.endpoint_shift, 27);
    EXPECT_EQ(w.endpoint_size, 6);
    EXPECT_EQ(w.endpoint_table_offset, 256);
    EXPECT_TRUE(w.translate_address);
    // 128 MiB per tile.
    EXPECT_EQ(w.local_address_limit(), 128ull * 1024 * 1024);
}

TEST(QuasarAttQsr1Config, LocalWindowIsTheTileWindowAtSelectorZero) {
    static_assert(grendel_qsr1_att_config::LOCAL_WINDOW_BASE == 0x1800000000ull);
    static_assert(
        grendel_qsr1_att_config::LOCAL_WINDOW.make_address(0, 0) == grendel_qsr1_att_config::LOCAL_WINDOW_BASE);
    // The base has no bits inside the local-address or selector fields, so
    // base | local_address is exactly make_address(selector 0, local_address).
    constexpr const Window& w = grendel_qsr1_att_config::LOCAL_WINDOW;
    static_assert((grendel_qsr1_att_config::LOCAL_WINDOW_BASE & noc_att::low_mask(w.endpoint_shift)) == 0);
    static_assert(w.selector(grendel_qsr1_att_config::LOCAL_WINDOW_BASE) == 0);
}

TEST(QuasarAttQsr1Config, SelectorTablesAreCompleteAndUnique) {
    constexpr std::size_t worker_count =
        grendel_qsr1_att_config::ATT_WORKER_GRID_X * grendel_qsr1_att_config::ATT_WORKER_GRID_Y;
    static_assert(sizeof(grendel_qsr1_att_config::ATT_WORKER_SELECTORS) / sizeof(std::uint8_t) == worker_count);
    static_assert(sizeof(grendel_qsr1_att_config::ATT_WORKER_ENDPOINT_WORDS) / sizeof(std::uint16_t) == worker_count);
    // 60 populated full-tile endpoints (256..315).
    static_assert(sizeof(grendel_qsr1_att_config::ATT_FULL_TILE_ENDPOINT_WORDS) / sizeof(std::uint16_t) == 60);

    EXPECT_TRUE(all_unique(grendel_qsr1_att_config::ATT_WORKER_SELECTORS));
    EXPECT_TRUE(all_unique(grendel_qsr1_att_config::ATT_WORKER_ENDPOINT_WORDS));
    EXPECT_TRUE(all_unique(grendel_qsr1_att_config::ATT_FULL_TILE_ENDPOINT_WORDS));

    for (std::uint8_t selector : grendel_qsr1_att_config::ATT_WORKER_SELECTORS) {
        EXPECT_TRUE(grendel_qsr1_att_config::WORKER_WINDOW.selector_supported(selector));
    }
    // The worker endpoints are the first 32 rows of the full-tile table: the
    // same physical tiles reachable through either window.
    for (std::size_t i = 0; i < worker_count; ++i) {
        EXPECT_EQ(
            grendel_qsr1_att_config::ATT_WORKER_ENDPOINT_WORDS[i],
            grendel_qsr1_att_config::ATT_FULL_TILE_ENDPOINT_WORDS[i]);
    }
}

TEST(QuasarAttQsr1Config, WindowsAreDisjoint) {
    constexpr const Window* windows[] = {
        &grendel_qsr1_att_config::LOOPBACK_SCRATCH_WINDOW,
        &grendel_qsr1_att_config::WORKER_WINDOW,
        &grendel_qsr1_att_config::DRAM_WINDOW,
        &grendel_qsr1_att_config::TILE_WINDOW,
    };
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = i + 1; j < 4; ++j) {
            EXPECT_TRUE(windows_disjoint(*windows[i], *windows[j])) << "windows " << i << " and " << j << " overlap";
        }
    }
}

// ---------------------------------------------------------------------------
// Aether 2x3 bring-up map: every field against aether_utils.h
// ---------------------------------------------------------------------------

TEST(QuasarAttAetherConfig, LocalWindowHasQsr1Slot14Geometry) {
    constexpr const Window& w = quasar_aether_2x3_att_config::LOCAL_WINDOW;
    EXPECT_EQ(w.compare, 0x1800000000ull);
    EXPECT_EQ(w.mask_bits, 33);
    EXPECT_EQ(w.endpoint_shift, 26);
    EXPECT_EQ(w.endpoint_size, 6);
    EXPECT_EQ(w.endpoint_table_offset, 0);
    EXPECT_TRUE(w.translate_address);
    // base | local matches the window at selector 0 (the patched self entry)
    // with the local address intact; a RAW L1 address matches no window.
    static_assert(quasar_aether_2x3_att_config::LOCAL_WINDOW.matches(0x1800040000ull));
    static_assert(quasar_aether_2x3_att_config::LOCAL_WINDOW.selector(0x1800040000ull) == 0);
    static_assert(quasar_aether_2x3_att_config::LOCAL_WINDOW.local_address(0x1800040000ull) == 0x40000);
    static_assert(!quasar_aether_2x3_att_config::LOCAL_WINDOW.matches(0x40000ull));
}

TEST(QuasarAttAetherConfig, RemoteWindowMatchesSlot1Narrowed) {
    constexpr const Window& w = quasar_aether_2x3_att_config::REMOTE_WINDOW;
    EXPECT_EQ(w.compare, 0x1000000000ull);
    EXPECT_EQ(w.mask_bits, 32);
    EXPECT_EQ(w.endpoint_shift, 26);
    // 64 MiB per endpoint: the DRAM a 2x3 emulator channel backs.
    EXPECT_EQ(w.local_address_limit(), 64ull * 1024 * 1024);
    EXPECT_EQ(w.endpoint_size, 6);
    EXPECT_EQ(w.endpoint_table_offset, 1);
    EXPECT_TRUE(w.translate_address);
}

TEST(QuasarAttAetherConfig, LocalWindowBaseIsTheQsr1Base) {
    static_assert(quasar_aether_2x3_att_config::LOCAL_WINDOW_BASE == 0x1800000000ull);
    static_assert(quasar_aether_2x3_att_config::LOCAL_WINDOW.make_address(0, 0x123456ull) == 0x1800123456ull);
}

TEST(QuasarAttAetherConfig, SelectorTablesMatchAetherUtils) {
    EXPECT_TRUE(all_unique(quasar_aether_2x3_att_config::ATT_TILE_SELECTORS));
    EXPECT_TRUE(all_unique(quasar_aether_2x3_att_config::ATT_FULL_TILE_ENDPOINT_WORDS));
    static_assert(
        sizeof(quasar_aether_2x3_att_config::ATT_TILE_SELECTORS) / sizeof(std::uint8_t) ==
        quasar_aether_2x3_att_config::ATT_TILE_GRID_X * quasar_aether_2x3_att_config::ATT_TILE_GRID_Y);

    // aether_utils.h: workers (0,1),(1,1) at selectors 0,1; DRAM (0,0),(1,0) at 2,3.
    EXPECT_EQ(quasar_aether_2x3_att_config::ATT_WORKER_SELECTORS[0], 0);
    EXPECT_EQ(quasar_aether_2x3_att_config::ATT_WORKER_SELECTORS[1], 1);
    EXPECT_EQ(quasar_aether_2x3_att_config::ATT_LOGICAL_DRAM_SELECTORS[0], 2);
    EXPECT_EQ(quasar_aether_2x3_att_config::ATT_LOGICAL_DRAM_SELECTORS[1], 3);
    // Endpoint words encode (y << 6) | x.
    EXPECT_EQ(quasar_aether_2x3_att_config::ATT_WORKER_ENDPOINT_WORDS[0], (1 << 6) | 0);
    EXPECT_EQ(quasar_aether_2x3_att_config::ATT_WORKER_ENDPOINT_WORDS[1], (1 << 6) | 1);
}

TEST(QuasarAttAetherConfig, WindowsAreDisjoint) {
    EXPECT_TRUE(
        windows_disjoint(quasar_aether_2x3_att_config::LOCAL_WINDOW, quasar_aether_2x3_att_config::REMOTE_WINDOW));
}

// ---------------------------------------------------------------------------
// Aether 2x3 uncapped variant: the base map plus a 2 GiB DRAM window
// ---------------------------------------------------------------------------

TEST(QuasarAttAetherUncappedConfig, DramWindowCarriesTheFullDramTile) {
    constexpr const Window& w = quasar_aether_2x3_uncapped_att_config::DRAM_WINDOW;
    EXPECT_EQ(w.compare, 0x1400000000ull);
    EXPECT_EQ(w.mask_bits, 32);
    EXPECT_EQ(w.endpoint_shift, 31);
    EXPECT_EQ(w.endpoint_size, 1);
    EXPECT_EQ(w.endpoint_table_offset, 7);
    EXPECT_TRUE(w.translate_address);
    // Two banks of 2 GiB: the full DRAM tile of 2x3 emulator models.
    EXPECT_EQ(w.local_address_limit(), 2ull << 30);
    EXPECT_EQ(w.selector_limit(), 2u);
    static_assert(quasar_aether_2x3_uncapped_att_config::DRAM_WINDOW.make_address(1, 0x7FFFFFFCull) == 0x14FFFFFFFCull);
    static_assert(quasar_aether_2x3_uncapped_att_config::DRAM_WINDOW.selector(0x14FFFFFFFCull) == 1);
    static_assert(quasar_aether_2x3_uncapped_att_config::DRAM_WINDOW.local_address(0x14FFFFFFFCull) == 0x7FFFFFFCull);
    static_assert(quasar_aether_2x3_uncapped_att_config::DRAM_WINDOW.endpoint_index(0x14FFFFFFFCull) == 8);
    static_assert((0x1400000000ull & noc_att::low_mask(32)) == 0);
}

TEST(QuasarAttAetherUncappedConfig, WindowsAreDisjoint) {
    constexpr const Window& local = quasar_aether_2x3_uncapped_att_config::LOCAL_WINDOW;
    constexpr const Window& remote = quasar_aether_2x3_uncapped_att_config::REMOTE_WINDOW;
    constexpr const Window& dram = quasar_aether_2x3_uncapped_att_config::DRAM_WINDOW;
    EXPECT_TRUE(windows_disjoint(local, remote));
    EXPECT_TRUE(windows_disjoint(local, dram));
    EXPECT_TRUE(windows_disjoint(remote, dram));
    EXPECT_GE(dram.endpoint_table_offset, remote.endpoint_table_offset + 6);
}

TEST(QuasarAttAetherUncappedConfig, OnlyTheDramRoleDiffersFromTheBaseMap) {
    constexpr const noc_att::MapData& base = quasar_aether_2x3_att_config::MAP;
    constexpr const noc_att::MapData& map = quasar_aether_2x3_uncapped_att_config::MAP;
    static_assert(noc_att::local_window_base(map) == noc_att::local_window_base(base));
    using noc_att::WindowClass;
    for (WindowClass role :
         {WindowClass::LoopbackScratch, WindowClass::Worker, WindowClass::FullTile, WindowClass::Local}) {
        EXPECT_TRUE(noc_att::same_window(noc_att::map_window(map, role), noc_att::map_window(base, role)))
            << "window class " << static_cast<int>(role);
    }
    EXPECT_TRUE(noc_att::same_window(
        noc_att::map_window(map, WindowClass::Dram), quasar_aether_2x3_uncapped_att_config::DRAM_WINDOW));
    EXPECT_EQ(map.local_window_class, base.local_window_class);
    EXPECT_EQ(map.worker_origin_x, base.worker_origin_x);
    EXPECT_EQ(map.worker_origin_y, base.worker_origin_y);
    EXPECT_EQ(map.worker_grid_x, base.worker_grid_x);
    EXPECT_EQ(map.worker_grid_y, base.worker_grid_y);
    EXPECT_EQ(map.node_id_offset_x, base.node_id_offset_x);
    EXPECT_EQ(map.node_id_offset_y, base.node_id_offset_y);
    EXPECT_EQ(map.worker_selectors.data, base.worker_selectors.data);
    EXPECT_EQ(map.worker_endpoint_words.data, base.worker_endpoint_words.data);
    EXPECT_EQ(map.full_tile_endpoint_words.data, base.full_tile_endpoint_words.data);
    EXPECT_EQ(map.dispatch_entries.data, base.dispatch_entries.data);
    ASSERT_EQ(map.dram_selectors.size(), 2u);
    EXPECT_EQ(map.dram_selectors[0], 0);
    EXPECT_EQ(map.dram_selectors[1], 1);
    ASSERT_EQ(map.dram_endpoint_words.size(), 2u);
    EXPECT_EQ(map.dram_endpoint_words[0], 0x00);
    EXPECT_EQ(map.dram_endpoint_words[1], 0x01);
}

// ---------------------------------------------------------------------------
// Horizon 2x3 map: quasar_aether_2x3's geometry, Horizon's tiles
// ---------------------------------------------------------------------------

TEST(QuasarAttHorizonConfig, WindowsHaveTheAether2x3Geometry) {
    constexpr const Window& local = horizon_2x3_att_config::LOCAL_WINDOW;
    constexpr const Window& aether_local = quasar_aether_2x3_att_config::LOCAL_WINDOW;
    EXPECT_EQ(local.compare, aether_local.compare);
    EXPECT_EQ(local.mask_bits, aether_local.mask_bits);
    EXPECT_EQ(local.endpoint_shift, aether_local.endpoint_shift);
    EXPECT_EQ(local.endpoint_size, aether_local.endpoint_size);
    EXPECT_EQ(local.endpoint_table_offset, aether_local.endpoint_table_offset);
    EXPECT_TRUE(local.translate_address);

    constexpr const Window& remote = horizon_2x3_att_config::REMOTE_WINDOW;
    constexpr const Window& aether_remote = quasar_aether_2x3_att_config::REMOTE_WINDOW;
    EXPECT_EQ(remote.compare, aether_remote.compare);
    EXPECT_EQ(remote.mask_bits, aether_remote.mask_bits);
    EXPECT_EQ(remote.endpoint_shift, aether_remote.endpoint_shift);
    EXPECT_EQ(remote.endpoint_size, aether_remote.endpoint_size);
    EXPECT_EQ(remote.endpoint_table_offset, aether_remote.endpoint_table_offset);
    EXPECT_TRUE(remote.translate_address);

    EXPECT_TRUE(windows_disjoint(local, remote));
}

TEST(QuasarAttHorizonConfig, RawAddressMatchesNoWindow) {
    static_assert(horizon_2x3_att_config::LOCAL_WINDOW_BASE == 0x1800000000ull);
    static_assert(horizon_2x3_att_config::LOCAL_WINDOW.selector(0x18000523c0ull) == 0);
    static_assert(horizon_2x3_att_config::LOCAL_WINDOW.local_address(0x18000523c0ull) == 0x523c0ull);
    static_assert(!horizon_2x3_att_config::LOCAL_WINDOW.matches(0x523c0ull));
    static_assert(!horizon_2x3_att_config::REMOTE_WINDOW.matches(0x523c0ull));
}

TEST(QuasarAttHorizonConfig, SelectorTablesCoverTheGrid) {
    EXPECT_TRUE(all_unique(horizon_2x3_att_config::ATT_FULL_TILE_ENDPOINT_WORDS));
    // Endpoint words encode (y << 6) | x, by selector.
    for (std::uint8_t selector = 0; selector < 6; ++selector) {
        const std::uint16_t x = selector % 2, y = selector / 2;
        EXPECT_EQ(horizon_2x3_att_config::ATT_FULL_TILE_ENDPOINT_WORDS[selector], (y << 6) | x);
    }
    EXPECT_EQ(horizon_2x3_att_config::ATT_WORKER_SELECTORS[0], 0);
    EXPECT_EQ(horizon_2x3_att_config::ATT_WORKER_SELECTORS[1], 1);
    // DRAM banks 0 and 1 are behind the NOC2AXI tiles (0,2) and (1,2).
    EXPECT_EQ(horizon_2x3_att_config::ATT_LOGICAL_DRAM_SELECTORS[0], 4);
    EXPECT_EQ(horizon_2x3_att_config::ATT_LOGICAL_DRAM_SELECTORS[1], 5);
}

TEST(QuasarAttHorizonConfig, AddressesCarryTheSelectorAtBit26) {
    constexpr std::uint64_t remote = 0x1000000000ull;
    EXPECT_EQ(*noc_att::Address::worker(0, 0, 0x1000).encode<horizon_2x3_att_config::MAP>(), remote | 0x1000);
    EXPECT_EQ(*noc_att::Address::worker(1, 0, 0x1000).encode<horizon_2x3_att_config::MAP>(), remote | (1ull << 26) | 0x1000);
    EXPECT_EQ(*noc_att::Address::dispatch(1, 1, 0x20).encode<horizon_2x3_att_config::MAP>(), remote | (3ull << 26) | 0x20);
    EXPECT_EQ(
        *noc_att::Address::dram(0, 0x16fe880).encode<horizon_2x3_att_config::MAP>(), remote | (4ull << 26) | 0x16fe880);
    EXPECT_EQ(*noc_att::Address::dram(1, 0x100).encode<horizon_2x3_att_config::MAP>(), remote | (5ull << 26) | 0x100);
    EXPECT_EQ(*noc_att::Address::local(0x523c0).encode<horizon_2x3_att_config::MAP>(), 0x18000523c0ull);
    EXPECT_FALSE(noc_att::Address::worker(0, 1, 0).encode<horizon_2x3_att_config::MAP>().has_value());
    EXPECT_FALSE(noc_att::Address::dram(2, 0).encode<horizon_2x3_att_config::MAP>().has_value());
    // A worker's own coordinate resolves to its selector (my_x/my_y from NOC_NODE_ID).
    EXPECT_EQ(noc_att::resolve_current(horizon_2x3_att_config::MAP, 1, 0).selector, 1u);
    EXPECT_EQ(noc_att::resolve_current(horizon_2x3_att_config::MAP, 1, 2).selector, 5u);
}

// ---------------------------------------------------------------------------
// ttsim 8x4 map: grendel_qsr1 in the soc descriptor's frame, with ttsim's DRAM
// ---------------------------------------------------------------------------

TEST(QuasarAttTtsim8x4Config, WindowsAreQsr1sExceptThatDramTranslates) {
    using noc_att::map_window;
    using noc_att::WindowClass;
    constexpr const noc_att::MapData& map = quasar_ttsim_8x4_att_config::MAP;
    constexpr const noc_att::MapData& qsr1 = grendel_qsr1_att_config::MAP;
    for (WindowClass window_class :
         {WindowClass::LoopbackScratch,
          WindowClass::Worker,
          WindowClass::Dram,
          WindowClass::FullTile,
          WindowClass::Local}) {
        SCOPED_TRACE(static_cast<int>(window_class));
        const Window& window = map_window(map, window_class);
        const Window& qsr1_window = map_window(qsr1, window_class);
        EXPECT_TRUE(noc_att::same_window(window, qsr1_window));
        if (window_class == WindowClass::Dram) {
            // A ttsim DRAM tile takes a bare offset; QSR1's Mimir node takes the whole address.
            EXPECT_TRUE(window.translate_address);
            EXPECT_FALSE(qsr1_window.translate_address);
        } else {
            EXPECT_EQ(window.translate_address, qsr1_window.translate_address);
        }
    }
    EXPECT_EQ(map.local_window_class, qsr1.local_window_class);
    EXPECT_EQ(noc_att::local_window_base(map), noc_att::local_window_base(qsr1));
}

TEST(QuasarAttTtsim8x4Config, EndpointWordsAreQsr1sInTheDescriptorsFrame) {
    constexpr const noc_att::MapData& map = quasar_ttsim_8x4_att_config::MAP;
    constexpr const noc_att::MapData& qsr1 = grendel_qsr1_att_config::MAP;
    EXPECT_EQ(map.node_id_offset_x, 0u);
    EXPECT_EQ(map.node_id_offset_y, 0u);
    const auto in_package_frame = [&](std::uint32_t word) {
        return (((word >> 6) + qsr1.node_id_offset_y) << 6) | ((word & 0x3f) + qsr1.node_id_offset_x);
    };
    ASSERT_EQ(map.worker_endpoint_words.size(), qsr1.worker_endpoint_words.size());
    for (std::uint32_t selector = 0; selector < map.worker_endpoint_words.size(); ++selector) {
        EXPECT_EQ(in_package_frame(map.worker_endpoint_words[selector]), qsr1.worker_endpoint_words[selector])
            << "worker selector " << selector;
    }
    ASSERT_EQ(map.full_tile_endpoint_words.size(), qsr1.full_tile_endpoint_words.size());
    for (std::uint32_t selector = 0; selector < map.full_tile_endpoint_words.size(); ++selector) {
        EXPECT_EQ(in_package_frame(map.full_tile_endpoint_words[selector]), qsr1.full_tile_endpoint_words[selector])
            << "full-tile selector " << selector;
    }
    ASSERT_EQ(map.worker_selectors.size(), qsr1.worker_selectors.size());
    for (std::uint32_t index = 0; index < map.worker_selectors.size(); ++index) {
        EXPECT_EQ(map.worker_selectors[index], qsr1.worker_selectors[index]) << "worker " << index;
    }
}

// The map's tiles are quasar_32_arch.yaml's, read from the file and independent of grendel_qsr1's tables, so the
// map and the descriptor cannot drift apart unnoticed.
TEST(QuasarAttTtsim8x4Config, TilesAreTheSocDescriptors) {
    using noc_att::Address;
    using noc_att::WindowClass;
    constexpr const noc_att::MapData& map = quasar_ttsim_8x4_att_config::MAP;
    const tt::umd::SocArchDescriptor descriptor = quasar_32_arch_descriptor();

    // functional_workers in row-major order are worker selectors 0, 1, ..., and lead the full-tile table.
    std::vector<tt_xy_pair> workers = descriptor.get_tensix_cores();
    std::sort(workers.begin(), workers.end(), [](const tt_xy_pair& a, const tt_xy_pair& b) {
        return std::tie(a.y, a.x) < std::tie(b.y, b.x);
    });
    ASSERT_EQ(map.worker_endpoint_words.size(), workers.size());
    ASSERT_GE(map.full_tile_endpoint_words.size(), workers.size());
    for (std::uint32_t selector = 0; selector < workers.size(); ++selector) {
        const std::uint32_t word = descriptor_endpoint_word(workers[selector]);
        EXPECT_EQ(map.worker_endpoint_words[selector], word) << "selector " << selector;
        EXPECT_EQ(map.full_tile_endpoint_words[selector], word) << "selector " << selector;
    }

    // dispatch: each engine is reached through the full-tile window, at the row that holds its tile.
    const std::vector<tt_xy_pair>& engines = descriptor.get_dispatch_cores();
    ASSERT_FALSE(engines.empty());
    for (const tt_xy_pair& engine : engines) {
        SCOPED_TRACE(engine.str());
        const noc_att::ResolvedTile tile = noc_att::resolve(map, Address::dispatch(engine.x, engine.y, 0));
        ASSERT_TRUE(tile.valid);
        EXPECT_EQ(tile.window, WindowClass::FullTile);
        ASSERT_LT(tile.selector, map.full_tile_endpoint_words.size());
        EXPECT_EQ(map.full_tile_endpoint_words[tile.selector], descriptor_endpoint_word(engine));
    }
    // The rest of the full-tile table is the engines and QSR1 perimeter tiles the descriptor does not have.
    std::uint32_t engine_rows = 0;
    for (std::uint32_t selector = workers.size(); selector < map.full_tile_endpoint_words.size(); ++selector) {
        const std::uint32_t word = map.full_tile_endpoint_words[selector];
        const tt_xy_pair tile(word & 0x3f, word >> 6);
        if (descriptor.get_cores().contains(tile)) {
            EXPECT_TRUE(std::find(engines.begin(), engines.end(), tile) != engines.end())
                << "full-tile selector " << selector << " is " << tile.str() << ", which is not a dispatch engine";
            ++engine_rows;
        }
    }
    EXPECT_EQ(engine_rows, engines.size());

    // dram: channel c is DRAM selector c; its subchannel s (lane) is the row at selector c + 16 * s.
    const std::vector<std::vector<tt_xy_pair>>& dram = descriptor.get_dram_cores();
    ASSERT_EQ(map.dram_selectors.size(), dram.size());
    ASSERT_EQ(map.dram_endpoint_words.size(), 32u);
    for (std::uint32_t channel = 0; channel < dram.size(); ++channel) {
        ASSERT_EQ(dram[channel].size(), 2u) << "channel " << channel;
        EXPECT_EQ(map.dram_selectors[channel], channel);
        for (std::uint32_t lane = 0; lane < dram[channel].size(); ++lane) {
            EXPECT_EQ(map.dram_endpoint_words[channel + 16 * lane], descriptor_endpoint_word(dram[channel][lane]))
                << "channel " << channel << " lane " << lane;
        }
    }
}

TEST(QuasarAttTtsim8x4Config, OperandsAreQsr1sAndTilesResolveInTheDescriptorsFrame) {
    constexpr const noc_att::MapData& map = quasar_ttsim_8x4_att_config::MAP;
    using noc_att::Address;
    using noc_att::WindowClass;
    // Every worker, every dispatch entry and the local operand: the number grendel_qsr1 gives.
    for (std::uint32_t y = 2; y <= 5; ++y) {
        for (std::uint32_t x = 2; x <= 9; ++x) {
            const auto operand = Address::worker(x, y, 0x1000).encode<quasar_ttsim_8x4_att_config::MAP>();
            ASSERT_TRUE(operand.has_value()) << x << "-" << y;
            EXPECT_EQ(operand, Address::worker(x, y, 0x1000).encode<grendel_qsr1_att_config::MAP>()) << x << "-" << y;
        }
    }
    for (const noc_att::MapData::DispatchEntry& entry : grendel_qsr1_att_config::DISPATCH_ENTRIES) {
        const auto operand = Address::dispatch(entry.x, entry.y, 0x20).encode<quasar_ttsim_8x4_att_config::MAP>();
        ASSERT_TRUE(operand.has_value()) << entry.x << "-" << entry.y;
        EXPECT_EQ(operand, Address::dispatch(entry.x, entry.y, 0x20).encode<grendel_qsr1_att_config::MAP>())
            << entry.x << "-" << entry.y;
    }
    EXPECT_EQ(
        Address::local(0x523c0).encode<quasar_ttsim_8x4_att_config::MAP>(),
        Address::local(0x523c0).encode<grendel_qsr1_att_config::MAP>());

    // The numbers themselves.
    constexpr std::uint64_t worker = 0x10000000000ull;
    constexpr std::uint64_t tile = 0x1800000000ull;
    constexpr std::uint64_t dram = 0x1000000000000ull;
    EXPECT_EQ(*Address::worker(2, 2, 0x1000).encode<quasar_ttsim_8x4_att_config::MAP>(), worker | 0x1000);
    EXPECT_EQ(
        *Address::worker(9, 5, 0x1000).encode<quasar_ttsim_8x4_att_config::MAP>(), worker | (31ull << 24) | 0x1000);
    EXPECT_EQ(*Address::dispatch(10, 1, 0x20).encode<quasar_ttsim_8x4_att_config::MAP>(), tile | (57ull << 27) | 0x20);
    EXPECT_EQ(*Address::dispatch(1, 6, 0x20).encode<quasar_ttsim_8x4_att_config::MAP>(), tile | (58ull << 27) | 0x20);
    // The interim Tensix dispatch tiles (TT_METAL_TENSIX_DISPATCH_CORES=1) are workers, at their worker selectors.
    EXPECT_EQ(*Address::dispatch(9, 5, 0x20).encode<quasar_ttsim_8x4_att_config::MAP>(), worker | (31ull << 24) | 0x20);
    EXPECT_EQ(*Address::dispatch(9, 2, 0x20).encode<quasar_ttsim_8x4_att_config::MAP>(), worker | (7ull << 24) | 0x20);
    EXPECT_FALSE(Address::dispatch(2, 2, 0x20).encode<quasar_ttsim_8x4_att_config::MAP>().has_value());
    EXPECT_EQ(*Address::local(0x523c0).encode<quasar_ttsim_8x4_att_config::MAP>(), tile | 0x523c0);
    // DRAM channels 0..3 are at grendel_qsr1's operands too; there is no channel 4.
    EXPECT_EQ(*Address::dram(0, 0x16fe880).encode<quasar_ttsim_8x4_att_config::MAP>(), dram | 0x16fe880);
    EXPECT_EQ(*Address::dram(1, 0x100).encode<quasar_ttsim_8x4_att_config::MAP>(), dram | (1ull << 33) | 0x100);
    EXPECT_EQ(*Address::dram(3, 0x100).encode<quasar_ttsim_8x4_att_config::MAP>(), dram | (3ull << 33) | 0x100);
    EXPECT_FALSE(Address::dram(4, 0).encode<quasar_ttsim_8x4_att_config::MAP>().has_value());
    // Out of the map: a tile outside the worker grid, a transfer past a worker's 16 MiB.
    EXPECT_FALSE(Address::worker(1, 2, 0).encode<quasar_ttsim_8x4_att_config::MAP>().has_value());
    EXPECT_FALSE(Address::worker(10, 5, 0).encode<quasar_ttsim_8x4_att_config::MAP>().has_value());
    EXPECT_FALSE(Address::worker(2, 2, (1ull << 24) - 4).encode<quasar_ttsim_8x4_att_config::MAP>(8).has_value());

    // A tile finds itself from NOC_NODE_ID with no offset: (4,4) is worker 4-4 here, worker 2-2 under grendel_qsr1.
    // Selector 0 is also what a failed lookup returns, so the window is checked with it.
    EXPECT_EQ(noc_att::resolve_current(map, 2, 2).selector, 0u);
    EXPECT_EQ(noc_att::resolve_current(map, 2, 2).window, WindowClass::Worker);
    EXPECT_EQ(noc_att::resolve_current(map, 4, 4).selector, 18u);
    EXPECT_EQ(noc_att::resolve_current(grendel_qsr1_att_config::MAP, 4, 4).selector, 0u);
    EXPECT_EQ(noc_att::resolve_current(grendel_qsr1_att_config::MAP, 4, 4).window, WindowClass::Worker);
    EXPECT_EQ(noc_att::resolve_current(map, 9, 5).selector, 31u);
    EXPECT_EQ(noc_att::resolve_current(map, 9, 5).window, WindowClass::Worker);
    EXPECT_EQ(noc_att::resolve_current(map, 10, 6).selector, 56u);
    EXPECT_EQ(noc_att::resolve_current(map, 10, 6).window, WindowClass::FullTile);
    EXPECT_EQ(noc_att::resolve_current(map, 4, 7).selector, 0u);
    EXPECT_EQ(noc_att::resolve_current(map, 4, 7).window, WindowClass::Dram);
    EXPECT_EQ(noc_att::resolve_current(map, 8, 7).selector, 1u);
    EXPECT_EQ(noc_att::resolve_current(map, 8, 7).window, WindowClass::Dram);
    EXPECT_EQ(noc_att::resolve_current(map, 2, 0).selector, 19u);
    EXPECT_EQ(noc_att::resolve_current(map, 2, 0).window, WindowClass::Dram);
    EXPECT_FALSE(noc_att::resolve_current(map, 0, 0).valid);
}

}  // namespace
