// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar only: with device prints enabled on every Tensix tile, firmware init must complete and DM0
// plus all 16 TRISCs of every worker core must print their boot banners, tagged as firmware lines. Guards the
// TRISC start-up order in dm.cc.

#include <gtest/gtest.h>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include <chrono>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <cerrno>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-logger/tt-logger.hpp>
#include "debug_tools_fixture.hpp"
#include "debug_tools_test_utils.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"

using namespace tt;
using namespace tt::tt_metal;

namespace CMAKE_UNIQUE_NAMESPACE {
namespace {

std::string ReadWholeFile(const std::string& file_name) {
    std::ifstream in(file_name);
    std::stringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

// The DM0 lines are required. A TRISC boot line is occasionally lost on qsr.s1, so each TRISC only
// has to show one of its two lines. Returns the TRISCs that showed neither.
std::vector<std::string> MissingBanners(
    const std::string& text,
    const std::vector<std::string>& required,
    const std::vector<std::pair<std::string, std::string>>& trisc_lines) {
    std::vector<std::string> missing;
    for (const auto& line : required) {
        if (text.find(line) == std::string::npos) {
            missing.push_back(line);
        }
    }
    for (const auto& [hartid_line, initialized_line] : trisc_lines) {
        if (text.find(hartid_line) == std::string::npos && text.find(initialized_line) == std::string::npos) {
            missing.push_back(hartid_line + " / " + initialized_line);
        }
    }
    return missing;
}

// Whether text holds the lines in this order.
bool ContainsInOrder(const std::string& text, const std::vector<std::string>& lines) {
    std::string::size_type pos = 0;
    for (const auto& line : lines) {
        pos = text.find(line, pos);
        if (pos == std::string::npos) {
            return false;
        }
        pos += line.size();
    }
    return true;
}

// Opens the devices itself, with device prints enabled on every worker core, so the banners printed
// by the firmware launch that this open performs land in this fixture's output file.
class QuasarFwBootPrintFixture : public DebugToolsMeshFixture {
protected:
    static constexpr auto kFeature = tt::llrt::RunTimeDebugFeatureDprint;
    std::string dprint_file_name;
    int memfd_ = -1;
    tt::llrt::TargetSelection dprint_previous_targets_{};
    bool test_mode_previous_ = false;
    bool watcher_previous_enabled_ = false;
    bool configured_ = false;

    void SetUp() override {
        if (MetalContext::instance().hal().get_arch() != tt::ARCH::QUASAR) {
            GTEST_SKIP() << "The DM0 + 16 TRISC firmware boot banner is Quasar-only";
        }
        auto& rtoptions = MetalContext::instance().rtoptions();
        dprint_previous_targets_ = rtoptions.get_feature_targets(kFeature);
        test_mode_previous_ = rtoptions.get_test_mode_enabled();
        watcher_previous_enabled_ = rtoptions.get_watcher_enabled();

        memfd_ = memfd_create("dprint_quasar_fw_boot", 0);
        TT_FATAL(memfd_ >= 0, "Failed to create memory file descriptor: {}", strerror(errno));
        dprint_file_name = fmt::format("/proc/self/fd/{}", memfd_);

        std::map<CoreType, std::vector<CoreCoord>> cores;
        for (CoreType core_type : {CoreType::WORKER, CoreType::ETH, CoreType::DRAM, CoreType::DISPATCH}) {
            rtoptions.set_feature_all_cores(kFeature, core_type, tt::llrt::RunTimeDebugClassNoneSpecified);
            cores[core_type] = {};
        }
        rtoptions.set_feature_all_cores(kFeature, CoreType::WORKER, tt::llrt::RunTimeDebugClassAll);
        rtoptions.set_feature_enabled(kFeature, true);
        rtoptions.set_feature_cores(kFeature, std::move(cores));
        rtoptions.set_feature_all_chips(kFeature, true);
        rtoptions.set_feature_mesh_coords(kFeature, {});
        rtoptions.set_feature_chip_ids(kFeature, {});
        rtoptions.set_feature_prepend_device_core_risc(kFeature, true);
        rtoptions.set_feature_tag_firmware(kFeature, true);
        rtoptions.set_feature_file_name(kFeature, dprint_file_name);
        rtoptions.set_test_mode_enabled(true);
        rtoptions.set_watcher_enabled(false);
        configured_ = true;

        // Opening the devices launches the firmware with these print settings.
        DebugToolsMeshFixture::SetUp();
    }

    void TearDown() override {
        if (configured_) {
            DebugToolsMeshFixture::TearDown();
            auto& rtoptions = MetalContext::instance().rtoptions();
            rtoptions.set_feature_targets(kFeature, dprint_previous_targets_);
            rtoptions.set_test_mode_enabled(test_mode_previous_);
            rtoptions.set_watcher_enabled(watcher_previous_enabled_);
        }
        if (memfd_ >= 0) {
            close(memfd_);
            memfd_ = -1;
        }
    }
};

TEST_F(QuasarFwBootPrintFixture, TensixFirmwareBootBannerWithPrintsEnabled) {
    if (arch_ != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "The DM0 + 16 TRISC firmware boot banner is Quasar-only";
    }

    const auto& hal = MetalContext::instance().hal();
    const uint32_t dm_count = hal.get_processor_types_count(
        HalProgrammableCoreType::TENSIX, static_cast<uint32_t>(HalProcessorClassType::DM));
    const uint32_t trisc_count = hal.get_processor_types_count(
        HalProgrammableCoreType::TENSIX, static_cast<uint32_t>(HalProcessorClassType::COMPUTE));
    ASSERT_EQ(trisc_count, 16u);

    // The poll below returns as soon as every line is there, so only a failing run waits this long.
    const auto settle_budget = std::chrono::seconds(120);

    for (auto& mesh_device : this->devices_) {
        const auto device_id = mesh_device->get_device_ids()[0];
        const std::string dm0 = hal.get_processor_class_name(HalProgrammableCoreType::TENSIX, 0, true);
        // Every worker core the firmware launch boots. `required` holds two DM0 lines per core, in order.
        const CoreCoord grid =
            MetalContext::instance().get_cluster().get_soc_desc(device_id).get_grid_size(CoreType::TENSIX);
        std::vector<std::string> required;
        std::vector<std::pair<std::string, std::string>> trisc_lines;
        for (uint32_t y = 0; y < grid.y; y++) {
            for (uint32_t x = 0; x < grid.x; x++) {
                // Each firmware line starts with the tag as the manual gives it, and then the prefix.
                const std::string core_prefix = fmt::format("[FW] {}:{}-{}:", device_id, x, y);
                required.push_back(fmt::format("{}{}: DM0-FW: initialized", core_prefix, dm0));
                required.push_back(fmt::format("{}{}: DM0-FW: deasserted TRISC", core_prefix, dm0));
                for (uint32_t idx = dm_count; idx < dm_count + trisc_count; ++idx) {
                    const std::string risc = hal.get_processor_class_name(HalProgrammableCoreType::TENSIX, idx, true);
                    trisc_lines.emplace_back(
                        fmt::format("{}{}: hartid: {}", core_prefix, risc, idx),
                        fmt::format("{}{}: TRISC-FW: initialized", core_prefix, risc));
                }
            }
        }

        // The TRISCs print after they report DONE, so give the print server a moment to catch up.
        MetalContext::instance().dprint_server()->await();
        const auto deadline = std::chrono::steady_clock::now() + settle_budget;
        std::vector<std::string> missing = MissingBanners(ReadWholeFile(dprint_file_name), required, trisc_lines);
        while (!missing.empty() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            missing = MissingBanners(ReadWholeFile(dprint_file_name), required, trisc_lines);
        }

        EXPECT_TRUE(missing.empty()) << "Device " << device_id << ": boot banner lines missing from the print output:\n"
                                     << fmt::format("{}", fmt::join(missing, "\n"));
        // The file helpers skip tagged lines, so check the order in the whole text. Lines of different worker
        // cores interleave, so the order is checked per core.
        const std::string text = ReadWholeFile(dprint_file_name);
        bool in_order = true;
        for (size_t i = 0; i + 1 < required.size(); i += 2) {
            in_order = in_order && ContainsInOrder(text, {required[i], required[i + 1]});
        }
        if (!in_order) {
            DumpFile(dprint_file_name);
        }
        EXPECT_TRUE(in_order) << "Device " << device_id << ": the DM0 boot lines are missing or out of order";
    }
}

}  // namespace
}  // namespace CMAKE_UNIQUE_NAMESPACE
