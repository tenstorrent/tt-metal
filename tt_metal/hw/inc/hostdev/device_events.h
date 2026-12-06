// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Blackhole device events: ARC appends them to an event ring in its CSM and rings an MSI doorbell; KMD copies them to
// the host, where UMD reads them. Each event has a 16-bit type and a 16-bit source. Shared by host and firmware.
//
// These values are a contract with tt-system-firmware lib/tenstorrent/bh_arc/device_events.h (EVENT_TYPE_*,
// EVENT_SOURCE_*) and device_events.c (TILE_RECORD_MAGIC, PMM_*). Change them only together with those files.

// A type's range says who assigns it, so producers cannot collide:
//   0x0000-0x0FFF  ARC firmware
//   0x1000-0x1FFF  tt-metal, for events its firmware or kernels raise on any core
//   0x2000-0x7FFF  spare
//   0x8000-0xFFFF  KMD
// ARC forwards a tile record's type unchanged and rejects only types above 0x7FFF, so only the asserts below keep a
// tt-metal type out of ARC's range.
constexpr uint16_t tt_metal_event_type_min = 0x1000;
constexpr uint16_t tt_metal_event_type_max = 0x1FFF;

// Event types tt-metal assigns. Give each new type a range assert.
enum DeviceEventType : uint16_t {
    DEVICE_EVENT_L1_ECC_HALT = 0x1000,
};
static_assert(
    DEVICE_EVENT_L1_ECC_HALT >= tt_metal_event_type_min && DEVICE_EVENT_L1_ECC_HALT <= tt_metal_event_type_max);

// The source ARC gives a tile's event: the tile kind in [15:12], the tile's translated x | y << 6 below it.
constexpr uint32_t device_event_source_kind_shift = 12;
constexpr uint32_t device_event_source_y_shift = 6;
constexpr uint32_t device_event_source_coord_mask = 0x3F;
constexpr uint16_t device_event_source_kind_tile = 0x1;
constexpr uint16_t device_event_source_tile(uint32_t x, uint32_t y) {
    return static_cast<uint16_t>(
        device_event_source_kind_tile << device_event_source_kind_shift | x | y << device_event_source_y_shift);
}

// A tile event record in the tile's L1, which ARC reads as six words: the magic, the type in the low half of word 1,
// the cause, and three data words. ARC forwards a record with this magic and then clears the magic.
constexpr uint32_t tile_event_record_magic = 0x54455654;  // "TEVT"
// The PMM message carries the record address shifted right by 9.
constexpr uint32_t tile_event_record_alignment = 512;

// ARC's PMM (power management messaging) block. With NOC translation on, ARC has these coordinates on both NOCs. A
// message selects its sender's mailbox word by the NOC0 x/y it carries; the word keeps the message's low 16 bits. ARC
// drops a message whose x/y is outside the grid. All RISCs of a tile share its word, so a tile has one record in
// flight: a second message replaces the first until ARC takes it.
constexpr uint32_t arc_noc_x = 8;
constexpr uint32_t arc_noc_y = 0;
constexpr uint32_t arc_pmm_message_addr = 0x80400000;
constexpr uint32_t arc_pmm_mailbox_addr = 0x80400800;  // word for (x, y) at + 4 * (arc_pmm_grid_x * y + x)
constexpr uint32_t arc_pmm_grid_x = 17;
constexpr uint32_t arc_pmm_grid_y = 12;
constexpr uint32_t arc_pmm_mailbox_mask = 0xFFFF;
// A message holds the x in [31:26], the y in [25:20], the flags in [15:12] and the record address shifted right by 9
// in its data bits [7:0]. The PMM counts bits [11:8] as BUSY, so the address must not reach them.
constexpr uint32_t arc_pmm_message_x_shift = 26;
constexpr uint32_t arc_pmm_message_y_shift = 20;
constexpr uint32_t arc_pmm_message_coord_mask = 0x3F;
constexpr uint32_t arc_pmm_flag0 = 1u << 12;
constexpr uint32_t arc_pmm_message_data_mask = 0xFF;

static_assert((tile_event_record_alignment & (tile_event_record_alignment - 1)) == 0);

// Whether a record at record_addr can be announced: aligned, and below 128 KB so its address fits the data bits.
constexpr bool arc_pmm_record_addr_fits(uint32_t record_addr) {
    return (record_addr & (tile_event_record_alignment - 1)) == 0 &&
           record_addr / tile_event_record_alignment <= arc_pmm_message_data_mask;
}

// The message clearing (x, y)'s mailbox word. x and y must fit in 6 bits.
constexpr uint32_t arc_pmm_clear_message(uint32_t x, uint32_t y) {
    return x << arc_pmm_message_x_shift | y << arc_pmm_message_y_shift;
}

// The message announcing a tile event record at record_addr, which must pass arc_pmm_record_addr_fits.
constexpr uint32_t arc_pmm_record_message(uint32_t x, uint32_t y, uint32_t record_addr) {
    return arc_pmm_clear_message(x, y) | arc_pmm_flag0 | record_addr / tile_event_record_alignment;
}
