// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Layer 1: the host link. Open, hold, check the descriptor, then one word; on qsr.s1, two SMU registers.

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-umd/simulation/rtl_sim_communicator.hpp>
#include <tt-umd/tt_device/rtl_simulation_tt_device.hpp>

#include "bringup_layout.h"
#include "harness/bringup_env.hpp"
#include "harness/bringup_io.hpp"
#include "harness/bringup_report.hpp"
#include "harness/bringup_reset.hpp"
#include "layers.hpp"

namespace quasar_bringup {

namespace {

using XY = std::pair<size_t, size_t>;
using tt::CoordSystem;
using tt::CoreType;

// The descriptor layout L1_1 expects for each image it knows.
struct ExpectedLayout {
    size_t grid_x = 0;
    size_t grid_y = 0;
    XY n0;
    std::set<XY> tensix;
    std::set<XY> dram;
    std::set<XY> de;
    std::set<XY> router_only;
};

std::set<XY> xy_set(const std::vector<CoreCoord>& cores) {
    std::set<XY> out;
    for (const CoreCoord& core : cores) {
        out.emplace(core.x, core.y);
    }
    return out;
}

std::string xy_list(const std::vector<CoreCoord>& cores) {
    std::string out;
    for (const CoreCoord& core : cores) {
        out += (out.empty() ? "" : " ") + xy(core);
    }
    return out.empty() ? "none" : out;
}

std::string xy_list(const std::set<XY>& cores) {
    std::string out;
    for (const auto& [x, y] : cores) {
        out += fmt::format("{}({},{})", out.empty() ? "" : " ", x, y);
    }
    return out.empty() ? "none" : out;
}

// ttsim v1.19.0 soc_descriptor.yaml, quasar-1x3_emu.yaml, quasar-2x3_emu.yaml and quasar-2x3_DISPATCH_emu.yaml.
std::optional<ExpectedLayout> expected_layout(const SimTarget& target) {
    if (target.backend == Backend::TTSIM) {
        ExpectedLayout layout{.grid_x = 11, .grid_y = 8, .n0 = {2, 2}};
        for (size_t y = 2; y <= 5; y++) {
            for (size_t x = 2; x <= 9; x++) {
                layout.tensix.emplace(x, y);
            }
        }
        layout.dram = {{2, 7}, {4, 0}};
        layout.de = {{10, 1}, {10, 6}, {1, 6}};
        layout.router_only = {{0, 2}};
        return layout;
    }
    if (target.name == "emu-quasar-1x3") {
        return ExpectedLayout{
            .grid_x = 1, .grid_y = 3, .n0 = {0, 1}, .tensix = {{0, 1}}, .dram = {{0, 0}}, .router_only = {{0, 2}}};
    }
    if (target.name == "emu-quasar-2x3") {
        return ExpectedLayout{
            .grid_x = 2, .grid_y = 3, .n0 = {0, 1}, .tensix = {{0, 1}, {1, 1}}, .dram = {{0, 0}, {1, 0}}};
    }
    if (target.name == "emu-quasar-2x3_DISPATCH") {
        return ExpectedLayout{
            .grid_x = 2,
            .grid_y = 3,
            .n0 = {0, 1},
            .tensix = {{0, 1}, {1, 1}},
            .dram = {{0, 0}, {1, 0}},
            .de = {{0, 2}}};
    }
    return std::nullopt;
}

void expect_cores(std::string_view what, const std::vector<CoreCoord>& actual, const std::set<XY>& expected) {
    EXPECT_EQ(xy_set(actual), expected) << what << ": descriptor has " << xy_list(actual) << ", expected "
                                        << xy_list(expected);
}

}  // namespace

void l1_1_open_and_hold(Harness& h) {
    const tt::umd::SocDescriptor& soc = h.soc();
    const SimTarget& target = sim_target();
    const auto grid = soc.get_grid_size();
    const std::vector<CoreCoord> router_only = soc.get_cores(CoreType::ROUTER_ONLY, CoordSystem::NOC0);
    const std::vector<CoreCoord> harvested = soc.get_harvested_cores(CoreType::TENSIX, CoordSystem::NOC0);
    log_line("back-end {} ({})", backend_name(h.backend()), target.name);
    log_line("grid {}x{}", grid.x, grid.y);
    log_line("tensix ({}): {}", h.tensix().size(), xy_list(h.tensix()));
    log_line("N0 = {}", xy(h.n0()));
    log_line("dram: {}", xy_list(h.dram()));
    log_line("dispatch (DE): {}", xy_list(h.de()));
    log_line("router_only: {}", xy_list(router_only));
    log_line("harvested tensix: {}", xy_list(harvested));

    EXPECT_TRUE(harvested.empty()) << "harvested Tensix nodes: " << xy_list(harvested);
    if (const auto layout = expected_layout(target)) {
        EXPECT_EQ(grid.x, layout->grid_x);
        EXPECT_EQ(grid.y, layout->grid_y);
        EXPECT_EQ(XY(h.n0().x, h.n0().y), layout->n0) << "N0 is " << xy(h.n0());
        expect_cores("tensix", h.tensix(), layout->tensix);
        expect_cores("dram", h.dram(), layout->dram);
        expect_cores("dispatch", h.de(), layout->de);
        expect_cores("router_only", router_only, layout->router_only);
    } else {
        log_line("no expected layout for {}; printed only", target.name);
    }

    if (h.is_ttsim()) {
        const OpenState& open = h.open_state();
        log_line(
            "ttsim N0 tile reset: initial {:#018x}, after hold {:#018x}",
            open.tile_reset_initial.value_or(0),
            open.tile_reset_after_hold.value_or(0));
        for (size_t engine = 0; engine < open.soft_reset0_after_write.size(); engine++) {
            log_line(
                "ttsim N0 engine {} SOFT_RESET_0 after writing 0x7800: {:#x}",
                engine,
                open.soft_reset0_after_write[engine]);
            EXPECT_EQ(open.soft_reset0_after_write[engine], static_cast<uint32_t>(BRINGUP_SOFT_RESET_0_TRISC_MASK))
                << "engine " << engine;
        }
        const tt::umd::RiscType held = held_cores(h.cluster(), h.n0());
        log_line("ttsim N0 get_risc_reset_state: {} (held DMs: {})", held, held_dms_string(held));
        for (uint32_t dm = 0; dm < 8; dm++) {
            EXPECT_TRUE(dm_held(held, dm)) << "DM" << dm << " is not held on N0";
        }
    }
    record_letter("node", h.n0(), ::testing::Test::HasFailure() ? 'F' : 'P');
}

void l1_2_first_word(Harness& h) {
    const CoreCoord& node = h.n0();
    const uint32_t value = 0xC0DE0000U | (static_cast<uint32_t>(node.x) << 8) | static_cast<uint32_t>(node.y);
    log_line("writing {:#010x} at L1 {:#x} of {}", value, BRINGUP_FREE, xy(node));
    write32(h.cluster(), node, BRINGUP_FREE, value);
    const uint32_t back = read32(h.cluster(), node, BRINGUP_FREE);
    log_line("read back {:#010x}", back);
    EXPECT_EQ(back, value);
    record_letter("word", node, back == value ? 'P' : 'F');
}

namespace {

// qsr.s1: the host's AXI port reaches the SMU's own SMN registers at this base, as grendel's smn.py does.
constexpr uint64_t SMN_GLOBAL_BASE = 0x10000000000000ULL;

struct SmuRegister {
    const char* name;
    uint64_t offset;
    uint64_t reset_value;  // from grendel's model register library, quasar_smu_reg.py
};

constexpr SmuRegister SMU_REGISTERS[] = {
    {"SMN_SLV_TILE_FREQ_SEL", 0x030179C0, 0x109},
    {"SMN_SLV_PARSER_TIMEOUT", 0x030178C8, 0xFFFFFFFF},
};

}  // namespace

// qsr.s1 only (the scope table skips it elsewhere): the host reads two SMU registers at their SMN addresses, which do
// not go over the NoC, and checks their reset values. A read that does not decode ends the grendel session.
void l1_3_smu_read(Harness& h) {
    const CoreCoord smu(1, 1, CoreType::ROUTER_ONLY, CoordSystem::NOC0);
    const std::vector<CoreCoord> router_only = h.soc().get_cores(CoreType::ROUTER_ONLY, CoordSystem::NOC0);
    ASSERT_TRUE(xy_set(router_only).contains({smu.x, smu.y}))
        << "the SMU " << xy(smu) << " is not in the descriptor's router_only list: " << xy_list(router_only);
    auto* device = dynamic_cast<tt::umd::RtlSimulationTTDevice*>(h.cluster().get_tt_device(0));
    ASSERT_NE(device, nullptr) << "chip 0 is not an RTL simulation device, so it has no raw-address read";

    bool pass = true;
    for (const SmuRegister& reg : SMU_REGISTERS) {
        // One 64-bit SMN register word, the width smn.py uses for the SMN master registers at this base.
        const uint64_t addr = SMN_GLOBAL_BASE | reg.offset;
        log_line("reading SMU {} {} at {:#x}; a hang here means the read did not decode", xy(smu), reg.name, addr);
        uint64_t value = 0;
        device->get_communicator()->global_read_words(addr, &value, sizeof(value));
        log_line("SMU {} = {:#018x} (reset value {:#x})", reg.name, value, reg.reset_value);
        EXPECT_EQ(value, reg.reset_value) << reg.name;
        pass = pass && value == reg.reset_value;
    }
    record_letter("smu_read", smu, pass ? 'P' : 'F');
}

}  // namespace quasar_bringup
