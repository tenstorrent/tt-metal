// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// get_noc_die_rows on the Quasar SoC descriptors in the repository, with and without harvested Tensix rows.
// No device is opened.

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

#include <tt-umd/soc_arch_descriptor.hpp>
#include <tt-umd/soc_descriptor.hpp>

#include "jit_build/jit_device_config.hpp"
#include "llrt/rtoptions.hpp"

namespace tt::tt_metal {
namespace {

tt::umd::SocDescriptor quasar_soc_descriptor(const std::string& yaml, size_t tensix_harvesting_mask) {
    const tt::llrt::RunTimeOptions options;
    const std::filesystem::path path =
        std::filesystem::path(options.get_root_dir()) / "tt_metal" / "soc_descriptors" / yaml;
    tt::ChipInfo chip_info;
    chip_info.harvesting_masks.tensix_harvesting_mask = tensix_harvesting_mask;
    return tt::umd::SocDescriptor(std::make_shared<const tt::umd::SocArchDescriptor>(path.string()), chip_info);
}

void expect_die_rows(const NocDieRows& rows, uint32_t first_worker_row, uint32_t worker_rows, uint32_t row_pitch) {
    EXPECT_EQ(rows.first_worker_row, first_worker_row);
    EXPECT_EQ(rows.worker_rows, worker_rows);
    EXPECT_EQ(rows.row_pitch, row_pitch);
}

TEST(NocDieRows, SingleDieQuasarHasNoDies) {
    expect_die_rows(get_noc_die_rows(quasar_soc_descriptor("quasar_32_arch.yaml", 0)), 0, 0, 0);
}

TEST(NocDieRows, SingleDieQuasarWithHarvestedMiddleRowHasNoDies) {
    expect_die_rows(get_noc_die_rows(quasar_soc_descriptor("quasar_32_arch.yaml", 0b10)), 0, 0, 0);
}

TEST(NocDieRows, Qsr3a2HasThreeDiesOfFourRows) {
    expect_die_rows(get_noc_die_rows(quasar_soc_descriptor("quasar_qsr3a2_arch.yaml", 0)), 2, 4, 6);
}

TEST(NocDieRows, Qsr3a2WithHarvestedRowsKeepsDieRows) {
    // One row inside die 1 and the first row of die 2.
    const tt::umd::SocDescriptor soc_desc = quasar_soc_descriptor("quasar_qsr3a2_arch.yaml", (1u << 5) | (1u << 8));
    ASSERT_EQ(soc_desc.get_harvested_cores(CoreType::TENSIX).size(), 16u);
    expect_die_rows(get_noc_die_rows(soc_desc), 2, 4, 6);
}

}  // namespace
}  // namespace tt::tt_metal
