// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only verification that the temporary bring-up ATT register images are
// bit-for-bit consistent with the transcribed map configurations: every
// kernel-visible mask-table entry in the generated QSR1 image is decoded
// through the hardware control-word layout and compared field-by-field with
// the config windows, the endpoint-table writes are compared row-for-row with
// the transcribed endpoint tables, and the compact aether program is checked
// the same way. This mechanizes the by-hand image verification so a
// regenerated image or edited config cannot silently disagree. No device is
// opened.

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <optional>

#include "internal/tt-2xx/quasar/noc/att/temporary_programming/grendel_qsr1_att_data.h"
#include "internal/tt-2xx/quasar/noc/att/temporary_programming/quasar_aether_2x3_att_data.h"
#include "internal/tt-2xx/quasar/noc/att/temporary_programming/quasar_aether_2x3_uncapped_att_data.h"
#include "internal/tt-2xx/quasar/noc/att/temporary_programming/quasar_ttsim_8x4_att_data.h"

namespace {

using noc_att::Window;

// The value a register holds after the full replay: the last write wins, and
// the delivery overrides replay after the main image.
std::optional<std::uint32_t> replayed_value(std::uint32_t address) {
    std::optional<std::uint32_t> value;
    const noc_att::ProgramImage& image = grendel_qsr1_att_program::PROGRAM_IMAGE;
    for (std::uint32_t i = 0; i < image.write_count; ++i) {
        if (image.writes[i].address == address) {
            value = image.writes[i].data;
        }
    }
    for (std::uint32_t i = 0; i < image.override_count; ++i) {
        if (image.overrides[i].address == address) {
            value = image.overrides[i].data;
        }
    }
    return value;
}

void expect_mask_slot_matches_window(
    std::uint32_t slot, const Window& window, std::uint64_t expected_bar, const char* name) {
    SCOPED_TRACE(name);

    const auto control = replayed_value(
        noc_att::mask_register_address(slot, NOC_ADDRESS_TRANSLATION_TABLE_A_MASK_TABLE_ENTRY_REG_OFFSET));
    ASSERT_TRUE(control.has_value());
    NOC_ADDRESS_TRANSLATION_TABLE_MASK_TABLE_ENTRY_reg_u decoded;
    decoded.val = *control;
    EXPECT_EQ(decoded.f.mask, window.mask_bits);
    EXPECT_EQ(decoded.f.ep_id_idx, window.endpoint_shift);
    EXPECT_EQ(decoded.f.ep_id_size, window.endpoint_size);
    EXPECT_EQ(decoded.f.table_offset, window.endpoint_table_offset);
    EXPECT_EQ(decoded.f.translate_addr, window.translate_address ? 1u : 0u);
    // The union decode and the encode helper must agree on the layout.
    EXPECT_EQ(*control, noc_att::mask_entry_control_word(window));

    const auto compare_lo = replayed_value(
        noc_att::mask_register_address(slot, NOC_ADDRESS_TRANSLATION_TABLE_A_MASK_TABLE_EP_LO_REG_OFFSET));
    const auto compare_hi = replayed_value(
        noc_att::mask_register_address(slot, NOC_ADDRESS_TRANSLATION_TABLE_A_MASK_TABLE_EP_HI_REG_OFFSET));
    ASSERT_TRUE(compare_lo.has_value());
    ASSERT_TRUE(compare_hi.has_value());
    EXPECT_EQ((std::uint64_t{*compare_hi} << 32) | *compare_lo, window.compare);

    const auto bar_lo = replayed_value(
        noc_att::mask_register_address(slot, NOC_ADDRESS_TRANSLATION_TABLE_A_MASK_TABLE_BAR_LO_REG_OFFSET));
    const auto bar_hi = replayed_value(
        noc_att::mask_register_address(slot, NOC_ADDRESS_TRANSLATION_TABLE_A_MASK_TABLE_BAR_HI_REG_OFFSET));
    ASSERT_TRUE(bar_lo.has_value());
    ASSERT_TRUE(bar_hi.has_value());
    EXPECT_EQ((std::uint64_t{*bar_hi} << 32) | *bar_lo, expected_bar);
}

// The endpoint rows a compact program writes, row -> word. No row may be written twice.
std::map<std::uint32_t, std::uint32_t> programmed_rows(const noc_att::Program& program) {
    std::map<std::uint32_t, std::uint32_t> rows;
    for (std::uint32_t i = 0; i < program.endpoint_run_count; ++i) {
        const noc_att::EndpointRun& run = program.endpoint_runs[i];
        for (std::uint32_t row = 0; row < run.count; ++row) {
            EXPECT_TRUE(rows.emplace(run.first_index + row, run.words[row]).second)
                << "row " << run.first_index + row << " programmed twice";
        }
    }
    return rows;
}

// ---------------------------------------------------------------------------
// QSR1 generated image vs the transcribed configuration
// ---------------------------------------------------------------------------

TEST(QuasarAttImageQsr1, MaskSlotsMatchTheConfigWindows) {
    expect_mask_slot_matches_window(4, grendel_qsr1_att_config::WORKER_WINDOW, 0, "worker slot 4");
    // The GDDR window rebases through Mimir at BAR 0x8_0000_0000 (dump slot 5).
    expect_mask_slot_matches_window(5, grendel_qsr1_att_config::DRAM_WINDOW, 0x800000000ull, "dram slot 5");
    expect_mask_slot_matches_window(
        13, grendel_qsr1_att_config::LOOPBACK_SCRATCH_WINDOW, 0, "loopback-scratch slot 13");
    expect_mask_slot_matches_window(14, grendel_qsr1_att_config::TILE_WINDOW, 0, "tile slot 14");
}

TEST(QuasarAttImageQsr1, WorkerEndpointRowsMatchTheConfigTable) {
    for (std::uint32_t i = 0; i < 32; ++i) {
        const std::uint32_t endpoint_index = grendel_qsr1_att_config::WORKER_WINDOW.endpoint_table_offset + i;
        const auto value = replayed_value(noc_att::endpoint_register_address(endpoint_index));
        ASSERT_TRUE(value.has_value()) << "no write for worker endpoint " << endpoint_index;
        EXPECT_EQ(*value, grendel_qsr1_att_config::ATT_WORKER_ENDPOINT_WORDS[i]) << "worker selector " << i;
    }
}

TEST(QuasarAttImageQsr1, FullTileEndpointRowsMatchTheConfigTable) {
    for (std::uint32_t i = 0; i < 60; ++i) {
        const std::uint32_t endpoint_index = grendel_qsr1_att_config::TILE_WINDOW.endpoint_table_offset + i;
        const auto value = replayed_value(noc_att::endpoint_register_address(endpoint_index));
        ASSERT_TRUE(value.has_value()) << "no write for full-tile endpoint " << endpoint_index;
        EXPECT_EQ(*value, grendel_qsr1_att_config::ATT_FULL_TILE_ENDPOINT_WORDS[i]) << "tile selector " << i;
    }
}

TEST(QuasarAttImageQsr1, ReplayContractHolds) {
    const noc_att::ProgramImage& image = grendel_qsr1_att_program::PROGRAM_IMAGE;

    // The replay withholds enable-table writes and enables once at the end;
    // that is only sound if the image never intends the register disabled.
    for (std::uint32_t i = 0; i < image.write_count; ++i) {
        if (image.writes[i].address == image.enable_tables_address) {
            EXPECT_EQ(image.writes[i].data, 1u);
        }
    }

    // The per-initiator self patch targets the boot-patched ep256 row.
    EXPECT_EQ(
        image.local_endpoint_address,
        noc_att::endpoint_register_address(grendel_qsr1_att_config::TILE_WINDOW.endpoint_table_offset));
    EXPECT_EQ(image.debug_misc_address, +NOC_ADDRESS_TRANSLATION_TABLE_A_DEBUG_MISC_REG_ADDR);

    // Every write stays inside this NIU's translation-table register block.
    constexpr std::uint32_t block_begin = NOC_ADDRESS_TRANSLATION_TABLE_A_REG_MAP_BASE_ADDR;
    constexpr std::uint32_t block_end = noc_att::endpoint_register_address(1024);
    for (std::uint32_t i = 0; i < image.write_count; ++i) {
        EXPECT_GE(image.writes[i].address, block_begin);
        EXPECT_LT(image.writes[i].address, block_end);
    }
    for (std::uint32_t i = 0; i < image.override_count; ++i) {
        EXPECT_GE(image.overrides[i].address, block_begin);
        EXPECT_LT(image.overrides[i].address, block_end);
    }
}

// ---------------------------------------------------------------------------
// Aether compact program vs the transcribed configuration
// ---------------------------------------------------------------------------

TEST(QuasarAttImageAether, MaskEntriesMatchTheConfigWindows) {
    const noc_att::Program& program = quasar_aether_2x3_att_program::PROGRAM_IMAGE;
    ASSERT_EQ(program.mask_count, 2u);

    EXPECT_EQ(program.masks[0].slot, 0);
    EXPECT_EQ(
        noc_att::mask_entry_control_word(program.masks[0].window),
        noc_att::mask_entry_control_word(quasar_aether_2x3_att_config::LOCAL_WINDOW));
    EXPECT_EQ(program.masks[0].window.compare, quasar_aether_2x3_att_config::LOCAL_WINDOW.compare);
    EXPECT_EQ(program.masks[0].bar, 0u);

    EXPECT_EQ(program.masks[1].slot, 1);
    EXPECT_EQ(
        noc_att::mask_entry_control_word(program.masks[1].window),
        noc_att::mask_entry_control_word(quasar_aether_2x3_att_config::REMOTE_WINDOW));
    EXPECT_EQ(program.masks[1].window.compare, quasar_aether_2x3_att_config::REMOTE_WINDOW.compare);
    EXPECT_EQ(program.masks[1].bar, 0u);
}

TEST(QuasarAttImageAether, EndpointRowsMatchTheConfigTable) {
    const noc_att::Program& program = quasar_aether_2x3_att_program::PROGRAM_IMAGE;
    const std::uint16_t remote_offset = quasar_aether_2x3_att_config::REMOTE_WINDOW.endpoint_table_offset;
    constexpr std::uint32_t full_tile_count =
        sizeof(quasar_aether_2x3_att_config::ATT_FULL_TILE_ENDPOINT_WORDS) / sizeof(std::uint16_t);

    const std::map<std::uint32_t, std::uint32_t> rows = programmed_rows(program);
    ASSERT_EQ(rows.size(), full_tile_count);
    for (const auto& [row, word] : rows) {
        ASSERT_GE(row, remote_offset);
        const std::uint32_t selector = row - remote_offset;
        ASSERT_LT(selector, full_tile_count);
        EXPECT_EQ(word, quasar_aether_2x3_att_config::ATT_FULL_TILE_ENDPOINT_WORDS[selector])
            << "remote selector " << selector;
    }

    // The tiles themselves, independent of the configuration's table. Endpoint words encode (y << 6) | x.
    EXPECT_EQ(rows.at(1), (1u << 6) | 0u);  // selector 0: left Tensix
    EXPECT_EQ(rows.at(2), (1u << 6) | 1u);  // selector 1: right Tensix
    EXPECT_EQ(rows.at(3), (0u << 6) | 0u);  // selector 2: left DRAM
    EXPECT_EQ(rows.at(4), (0u << 6) | 1u);  // selector 3: right DRAM
    EXPECT_EQ(rows.at(5), (2u << 6) | 0u);  // selector 4: dispatch in 2x3_DISPATCH RTL
    EXPECT_EQ(rows.at(6), (2u << 6) | 1u);  // selector 5: NOC2AXI in 2x3_DISPATCH RTL

    // Selector zero of the translating local window resolves through the per-initiator entry 0.
    EXPECT_EQ(program.local_endpoint_index, 0u);
    EXPECT_EQ(program.local_endpoint_index, quasar_aether_2x3_att_config::LOCAL_WINDOW.endpoint_table_offset);
}

// ---------------------------------------------------------------------------
// Aether uncapped compact program vs the base program and the uncapped configuration
// ---------------------------------------------------------------------------

TEST(QuasarAttImageAetherUncapped, MaskEntriesAreTheBaseProgramsPlusTheDramWindow) {
    const noc_att::Program& program = quasar_aether_2x3_uncapped_att_program::PROGRAM_IMAGE;
    const noc_att::Program& base = quasar_aether_2x3_att_program::PROGRAM_IMAGE;
    ASSERT_EQ(program.mask_count, 3u);
    for (std::uint32_t i = 0; i < base.mask_count; ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(program.masks[i].slot, base.masks[i].slot);
        EXPECT_EQ(
            noc_att::mask_entry_control_word(program.masks[i].window),
            noc_att::mask_entry_control_word(base.masks[i].window));
        EXPECT_EQ(program.masks[i].window.compare, base.masks[i].window.compare);
        EXPECT_EQ(program.masks[i].bar, base.masks[i].bar);
    }

    const Window& dram = quasar_aether_2x3_uncapped_att_config::DRAM_WINDOW;
    EXPECT_EQ(program.masks[2].slot, 2);
    EXPECT_EQ(noc_att::mask_entry_control_word(program.masks[2].window), noc_att::mask_entry_control_word(dram));
    EXPECT_EQ(program.masks[2].window.compare, dram.compare);
    EXPECT_EQ(program.masks[2].bar, 0u);
    NOC_ADDRESS_TRANSLATION_TABLE_MASK_TABLE_ENTRY_reg_u decoded;
    decoded.val = noc_att::mask_entry_control_word(program.masks[2].window);
    EXPECT_EQ(decoded.f.mask, dram.mask_bits);
    EXPECT_EQ(decoded.f.ep_id_idx, dram.endpoint_shift);
    EXPECT_EQ(decoded.f.ep_id_size, dram.endpoint_size);
    EXPECT_EQ(decoded.f.table_offset, dram.endpoint_table_offset);
    EXPECT_EQ(decoded.f.translate_addr, 1u);

    EXPECT_EQ(program.local_endpoint_index, quasar_aether_2x3_uncapped_att_config::LOCAL_WINDOW.endpoint_table_offset);
}

TEST(QuasarAttImageAetherUncapped, EndpointRowsMatchTheConfigTables) {
    const noc_att::Program& program = quasar_aether_2x3_uncapped_att_program::PROGRAM_IMAGE;
    const std::uint16_t remote_offset = quasar_aether_2x3_uncapped_att_config::REMOTE_WINDOW.endpoint_table_offset;
    const std::uint16_t dram_offset = quasar_aether_2x3_uncapped_att_config::DRAM_WINDOW.endpoint_table_offset;
    constexpr std::uint32_t full_tile_count =
        sizeof(quasar_aether_2x3_att_config::ATT_FULL_TILE_ENDPOINT_WORDS) / sizeof(std::uint16_t);
    constexpr std::uint32_t dram_count =
        sizeof(quasar_aether_2x3_uncapped_att_config::ATT_DRAM_ENDPOINT_WORDS) / sizeof(std::uint16_t);

    const std::map<std::uint32_t, std::uint32_t> rows = programmed_rows(program);
    ASSERT_EQ(rows.size(), full_tile_count + dram_count);
    std::uint32_t seen_full_tile = 0, seen_dram = 0;
    for (const auto& [row, word] : rows) {
        ASSERT_GE(row, remote_offset);
        if (row < dram_offset) {
            const std::uint32_t selector = row - remote_offset;
            ASSERT_LT(selector, full_tile_count);
            EXPECT_EQ(word, quasar_aether_2x3_att_config::ATT_FULL_TILE_ENDPOINT_WORDS[selector])
                << "remote selector " << selector;
            ++seen_full_tile;
        } else {
            const std::uint32_t selector = row - dram_offset;
            ASSERT_LT(selector, dram_count);
            EXPECT_EQ(word, quasar_aether_2x3_uncapped_att_config::ATT_DRAM_ENDPOINT_WORDS[selector])
                << "dram selector " << selector;
            ++seen_dram;
        }
    }
    EXPECT_EQ(seen_full_tile, full_tile_count);
    EXPECT_EQ(seen_dram, dram_count);

    // The remote rows are the base program's.
    for (const auto& [row, word] : programmed_rows(quasar_aether_2x3_att_program::PROGRAM_IMAGE)) {
        EXPECT_EQ(rows.at(row), word) << "row " << row;
    }
    // The DRAM tiles themselves, independent of the configuration's table.
    EXPECT_EQ(rows.at(7), (0u << 6) | 0u);  // DRAM selector 0: bank 0
    EXPECT_EQ(rows.at(8), (0u << 6) | 1u);  // DRAM selector 1: bank 1
}

// ---------------------------------------------------------------------------
// ttsim 8x4 compact program vs the QSR1 generated image and its configuration
// ---------------------------------------------------------------------------

TEST(QuasarAttImageTtsim8x4, MaskEntriesAreTheQsr1ImagesExceptThatDramTranslates) {
    const noc_att::Program& program = quasar_ttsim_8x4_att_program::PROGRAM_IMAGE;
    const Window* const windows[] = {
        &quasar_ttsim_8x4_att_config::WORKER_WINDOW,
        &quasar_ttsim_8x4_att_config::DRAM_WINDOW,
        &quasar_ttsim_8x4_att_config::LOOPBACK_SCRATCH_WINDOW,
        &quasar_ttsim_8x4_att_config::TILE_WINDOW,
    };
    constexpr std::uint32_t slots[] = {4, 5, 13, 14};
    ASSERT_EQ(program.mask_count, 4u);
    for (std::uint32_t i = 0; i < program.mask_count; ++i) {
        const noc_att::MaskEntry& entry = program.masks[i];
        SCOPED_TRACE(static_cast<int>(entry.slot));
        EXPECT_EQ(entry.slot, slots[i]);
        EXPECT_EQ(noc_att::mask_entry_control_word(entry.window), noc_att::mask_entry_control_word(*windows[i]));
        EXPECT_EQ(entry.window.compare, windows[i]->compare);
        EXPECT_EQ(entry.bar, 0u);

        // Against the registers the QSR1 image leaves in the same slot.
        const auto image_control = replayed_value(
            noc_att::mask_register_address(entry.slot, NOC_ADDRESS_TRANSLATION_TABLE_A_MASK_TABLE_ENTRY_REG_OFFSET));
        const auto image_compare_lo = replayed_value(
            noc_att::mask_register_address(entry.slot, NOC_ADDRESS_TRANSLATION_TABLE_A_MASK_TABLE_EP_LO_REG_OFFSET));
        const auto image_compare_hi = replayed_value(
            noc_att::mask_register_address(entry.slot, NOC_ADDRESS_TRANSLATION_TABLE_A_MASK_TABLE_EP_HI_REG_OFFSET));
        ASSERT_TRUE(image_control.has_value());
        ASSERT_TRUE(image_compare_lo.has_value());
        ASSERT_TRUE(image_compare_hi.has_value());
        EXPECT_EQ(entry.window.compare, (std::uint64_t{*image_compare_hi} << 32) | *image_compare_lo);
        NOC_ADDRESS_TRANSLATION_TABLE_MASK_TABLE_ENTRY_reg_u expected;
        expected.val = *image_control;
        if (entry.slot == 5) {
            // The image passes the DRAM address through; a ttsim DRAM tile takes the bare offset.
            EXPECT_EQ(expected.f.translate_addr, 0u);
            expected.f.translate_addr = 1;
        }
        EXPECT_EQ(noc_att::mask_entry_control_word(entry.window), expected.val);
    }
    // The self row is the image's, ep256.
    EXPECT_EQ(
        noc_att::endpoint_register_address(program.local_endpoint_index),
        grendel_qsr1_att_program::PROGRAM_IMAGE.local_endpoint_address);
}

// Worker rows 128..159 and full-tile rows 256..315 are the image's rows with its (2,2) frame offset taken off;
// DRAM rows 96..127 are the 4 Mimirs' lanes: A at 96..99, B at 112..115.
TEST(QuasarAttImageTtsim8x4, EndpointRowsAreTheQsr1ImagesInTheDescriptorsFrame) {
    const noc_att::Program& program = quasar_ttsim_8x4_att_program::PROGRAM_IMAGE;
    ASSERT_EQ(program.endpoint_run_count, 3u);
    const std::map<std::uint32_t, std::uint32_t> rows = programmed_rows(program);
    ASSERT_EQ(rows.size(), 32u + 32u + 60u);
    std::uint32_t worker_rows = 0;
    std::uint32_t tile_rows = 0;
    for (const auto& [row, word] : rows) {
        SCOPED_TRACE(row);
        if (row >= 96 && row < 128) {
            EXPECT_EQ(word, quasar_ttsim_8x4_att_config::ATT_DRAM_ENDPOINT_WORDS[row - 96]);
            continue;
        }
        const bool worker_row = row >= 128 && row < 160;
        const bool tile_row = row >= 256 && row < 316;
        ASSERT_TRUE(worker_row || tile_row);
        worker_rows += worker_row;
        tile_rows += tile_row;
        EXPECT_EQ(
            word,
            worker_row ? quasar_ttsim_8x4_att_config::ATT_WORKER_ENDPOINT_WORDS[row - 128]
                       : quasar_ttsim_8x4_att_config::ATT_FULL_TILE_ENDPOINT_WORDS[row - 256]);
        const auto image_word = replayed_value(noc_att::endpoint_register_address(row));
        ASSERT_TRUE(image_word.has_value());
        EXPECT_EQ(*image_word & 0x3f, (word & 0x3f) + grendel_qsr1_att_config::ATT_NODE_ID_OFFSET_X);
        EXPECT_EQ(*image_word >> 6, (word >> 6) + grendel_qsr1_att_config::ATT_NODE_ID_OFFSET_Y);
    }
    EXPECT_EQ(worker_rows, 32u);
    EXPECT_EQ(tile_rows, 60u);

    // Spot checks against quasar_32_arch.yaml, independent of the configuration's tables.
    EXPECT_EQ(rows.at(128), (2u << 6) | 2u);        // worker 2-2
    EXPECT_EQ(rows.at(159), (5u << 6) | 9u);        // worker 9-5
    EXPECT_EQ(rows.at(256 + 57), (1u << 6) | 10u);  // dispatch 10-1
    EXPECT_EQ(rows.at(256 + 58), (6u << 6) | 1u);   // dispatch 1-6
    EXPECT_EQ(rows.at(96), (7u << 6) | 4u);         // dram 0 lane A 4-7
    EXPECT_EQ(rows.at(99), (0u << 6) | 3u);         // dram 3 lane A 3-0
    EXPECT_EQ(rows.at(112), (7u << 6) | 5u);        // dram 0 lane B 5-7
    EXPECT_EQ(rows.at(115), (0u << 6) | 2u);        // dram 3 lane B 2-0
}

}  // namespace
