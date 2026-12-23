// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include "dataflow_buffer_config.h"
#include "core_config.h"  // MaxDMProcessorsPerCoreType, ReservedDMProcessorsPerCoreType
#include "internal/debug/assert_common.h"
#ifndef COMPILE_FOR_TRISC
#include "internal/tt-2xx/quasar/overlay/remapper_api.hpp"
#endif

// Forward declarations
struct LocalDFBInterface;
struct TxnDFBDescriptor;

// Global DFB interface array. Compute TRISCs keep only the active DFBs, in a compact array reached
// through g_dfb_logical_to_compact; DM harts index by logical id.
#if defined(COMPILE_FOR_TRISC)
extern thread_local LocalDFBInterface g_dfb_interface[dfb::MAX_ACTIVE_DFBS_TRISC];
extern thread_local uint8_t g_dfb_logical_to_compact[dfb::NUM_DFBS];
#else
extern thread_local LocalDFBInterface g_dfb_interface[dfb::NUM_DFBS];
#endif

// Cached L1 byte address of the DFB config region, or 0 when the launch has no DFBs; set by
// setup_local_dfb_interfaces so DataflowBuffer::DataflowBuffer() can call dfb_ensure_ready without a
// separate parameter.
extern thread_local uintptr_t g_dfb_config_base_addr;
#ifndef COMPILE_FOR_TRISC
extern volatile TxnDFBDescriptor g_txn_dfb_descriptor[32];
extern overlay::RemapperAPI g_remapper_configurator;
#endif

#if defined(COMPILE_FOR_TRISC)
// Compute-thread slot. ring_size is uint32 L1-aligned units so a DFB can span full Quasar L1
// (~4 MB). wr_entry_idx is the producer's cursor and rd_entry_idx the consumer's; a thread only
// moves the cursor of a role it holds, and trisc3 can hold both on one DFB. A cursor's byte offset
// is not stored but derived (it advances in lockstep with stride_size / stride_size_tiles).
struct DFBTCSlot {
    uint32_t base_addr;
    uint32_t ring_size;
    uint16_t wr_entry_idx;
    uint16_t rd_entry_idx;
    uint16_t base_entry_idx;
    dfb::PackedTileCounter packed_tile_counter;
    uint8_t _padding;  // explicit tail padding (natural alignment already pads 15 → 16B)
};
#else
struct DFBTCSlot {
    uint32_t ptr;
    uint32_t base_addr;
    uint32_t limit;
    dfb::PackedTileCounter packed_tile_counter;
    uint8_t _align[3];  // pad 13 → 16B so every slot in tc_slots[] is 4B-aligned
};

#endif

#if defined(COMPILE_FOR_TRISC)
static_assert(sizeof(DFBTCSlot) == 16, "DFBTCSlot (TRISC) size is incorrect");
static_assert(alignof(DFBTCSlot) == 4, "DFBTCSlot (TRISC) must be 4-byte aligned");
// Compute TRISCs draw their tile-counter slots from one shared pool per thread, so an interface entry
// holds only the index of its contiguous slice (slot_base) and keeps the iface.tc_slots[i] API.
extern thread_local DFBTCSlot g_dfb_tc_slots[dfb::MAX_TRISC_TC_SLOTS];
struct DFBTCSlotSpan {
    uint8_t slot_base;
    inline __attribute__((always_inline)) DFBTCSlot& operator[](uint32_t index) {
        return g_dfb_tc_slots[slot_base + index];
    }
    inline __attribute__((always_inline)) const DFBTCSlot& operator[](uint32_t index) const {
        return g_dfb_tc_slots[slot_base + index];
    }
};
static_assert(sizeof(DFBTCSlotSpan) == 1, "DFBTCSlotSpan size is incorrect");
#endif

#if defined(COMPILE_FOR_TRISC)
struct LocalDFBInterface {
    uint16_t entry_size;
    uint16_t stride_size;
    uint16_t num_entries;
    uint16_t wr_entry_ptr;
    uint8_t stride_size_tiles;
    uint8_t num_tcs_to_rr;
    uint8_t tc_idx;
    uint8_t tensix_trisc_mask;
    uint16_t block_size;  // entries in one block; 1 unless the ring is BLOCKED
    uint8_t split_tc;     // one op (a whole block) is split across all of this hart's TCs
    uint8_t block_banks;  // number of DRAM banks (1 = page order)
    uint16_t jump;        // cursor jump in entries, taken on each TC rotation
    DFBTCSlotSpan tc_slots;
    uint8_t _padding;  // explicit tail padding (natural alignment already pads 19 → 20B)
};
static_assert(sizeof(LocalDFBInterface) == 20, "LocalDFBInterface (TRISC) size is incorrect");
static_assert(alignof(LocalDFBInterface) == 2, "LocalDFBInterface (TRISC) must be 2-byte aligned");
#else
struct LocalDFBInterface {
    uint32_t entry_size;
    uint32_t stride_size;

    uint8_t num_tcs_to_rr;
    uint8_t tc_idx;

    uint8_t txn_ids[dfb::NUM_TXN_IDS];
    uint16_t num_entries_per_txn_id;
    uint16_t num_entries_per_txn_id_per_tc;
    uint8_t num_txn_ids;
    uint8_t broadcast_tc;  // DM-DM ALL producer: post to all TCs instead of round-robin
                           // bytes [8,20) are written as three u32 stores (dfb_write_dm_iface_scalars_from_hdr)

    uint16_t num_entries;
    uint16_t block_size;  // entries in one block; 1 unless the ring is BLOCKED
    uint16_t split_tc;    // one op (a whole block) belongs to every one of this hart's TCs,
                          // so each TC gets its share of the credits instead of one TC
                          // everything: Blocked->Strided producers, Strided->Blocked consumers
    uint8_t first_entry_in_block;  // where in its block this hart's first slot is
    uint8_t block_banks;           // number of DRAM banks (1 = page order), or dfb::BLOCK_BANKS_ENTRY_TRANSFERS
    uint32_t jump;        // cursor jump in bytes, taken on each TC rotation

    DFBTCSlot tc_slots[dfb::MAX_NUM_TILE_COUNTERS_TO_RR];
};

static_assert(sizeof(DFBTCSlot) == 16, "DFBTCSlot size is incorrect");
static_assert(sizeof(LocalDFBInterface) == 128, "LocalDFBInterface size is incorrect");
static_assert(
    offsetof(LocalDFBInterface, num_entries_per_txn_id) == 14 &&
        offsetof(LocalDFBInterface, num_entries_per_txn_id_per_tc) == 16 &&
        offsetof(LocalDFBInterface, num_txn_ids) == 18 && offsetof(LocalDFBInterface, broadcast_tc) == 19 &&
        offsetof(LocalDFBInterface, num_entries) == 20,
    "LocalDFBInterface scalar span [8,20) must match dfb_write_dm_iface_scalars_from_hdr");

namespace dfb {
constexpr uint8_t NUM_KERNEL_DM_HARTS = MaxDMProcessorsPerCoreType - ReservedDMProcessorsPerCoreType;
static_assert(NUM_KERNEL_DM_HARTS == MAX_PRODUCERS_PER_DFB, "kernel DMs and DFB producer slots must agree");
}  // namespace dfb

// Implicit-sync progress of this DM on one DFB. A DM hart is either a producer or a consumer of a given DFB,
// never both (DM self-loops are rejected), so one struct covers whichever side it is.
// Firmware hands it to DM0 when the kernel returns and zeroes it for the next launch (dfb_dm_kernel_exit).
struct DFBImplicitProgress {
    uint16_t loop;      // completed txn-id batches, mod 2^16 like the tile counters
    uint16_t pos;       // entries issued into the current batch, < num_entries_per_txn_id
    uint8_t txn_idx;    // index into txn_ids[] of the current batch
    uint8_t share_pos;  // STRIDED side: entries of the current op issued so far, < the side's op size
    // Non-zero once this DM credited the side with explicit push_back / pop_front. Those post straight to the
    // counters, so DM0 must not top this DM up from loop and pos. A DM can't use both kinds on one side.
    uint8_t explicit_credits;
    // Non-zero once this DM completed an implicit-sync batch on the side; loop alone can wrap back to 0.
    uint8_t implicit_batch;
};
static_assert(sizeof(DFBImplicitProgress) == 8, "DFBImplicitProgress size is incorrect");
extern thread_local DFBImplicitProgress g_dfb_progress[dfb::NUM_DFBS];

// Kernel-exit handoff from each kernel DM to DM0.
// A record holds a DM's loop and pos (loop | pos << 16) on one implicit-sync DFB side, indexed by the
// side's lowest txn id, or DFB_EXIT_RECORD_EXPLICIT if the DM credited that side explicitly. The op size
// is not in the record: every op on a side is the size the host stored in the txn descriptor
// (dfb_dm0_finish_info_t::op_entries), which DM0 already reads. A DM signals that its records are written
// through its run state (RUN_SYNC_MSG_DFB_DRAINING). The run state alone is not enough: DM0 can read a
// DM's DONE from before it started this launch. So a slot holds
// DFB_EXIT_RECORD_NONE until its DM writes it, and DM0 puts DFB_EXIT_RECORD_NONE back once it has used
// the record, or at the end of the launch for a side it never flushed.
extern uint32_t g_dfb_exit_record[dfb::NUM_KERNEL_DM_HARTS][NUM_DFB_POOL_TXN_IDS];
// Never a record: pos is below num_entries_per_txn_id, which is at most 65535.
constexpr uint32_t DFB_EXIT_RECORD_NONE = 0xFFFFFFFFu;
// The DM credited the side explicitly, so DM0 tops none of its counters up. Never a loop | pos record either
// (pos 0xFFFF). A reserved value, not a flag bit: pos can use all 16 bits when a side has one txn id.
constexpr uint32_t DFB_EXIT_RECORD_EXPLICIT = 0xFFFF0000u;

#endif

// Whether the ring's blocks are out of page order (bank-major with more pages than DRAM banks).
inline __attribute__((always_inline)) bool dfb_block_is_permuted(const LocalDFBInterface& intf) {
#if defined(DFB_PAGE_ORDER_ONLY) && defined(COMPILE_FOR_TRISC)
    // The host found no BLOCKED DFB on this compute kernel's cores, so no ring here is bank-major.
    (void)intf;
    return false;
#else
    return intf.block_banks > 1 && intf.block_size > intf.block_banks;
#endif
}

// Stops the kernel if the ring's blocks are out of page order, but the caller expects page order.
inline __attribute__((always_inline)) void dfb_require_page_order(const LocalDFBInterface& intf) {
    const bool page_order = !dfb_block_is_permuted(intf);
    ASSERT(page_order, DebugAssertDfbBankMajorRing);
    if (!page_order) {
        __builtin_trap();
    }
}

// Where the ring really keeps page-order entry entry_idx.
inline __attribute__((always_inline)) uint32_t dfb_ring_entry(const LocalDFBInterface& intf, uint32_t entry_idx) {
    return dfb_block_is_permuted(intf) ? dfb::bank_major_entry(intf.block_size, intf.block_banks, entry_idx)
                                       : entry_idx;
}

#if defined(COMPILE_FOR_TRISC)
// Byte-offset (L1 units) of a cursor (wr_entry_idx or rd_entry_idx) from slot.base_addr.
// A cursor and its byte offset advance in lockstep:
//   entry += n * stride_size_tiles;  offset += n * stride_size;
// so offset is recoverable without storing it (saves 4B/slot in compute-TRISC TLS).
inline __attribute__((always_inline)) uint32_t
dfb_slot_cursor_offset_units(const LocalDFBInterface& intf, const DFBTCSlot& slot, uint32_t entry_idx) {
    const uint32_t delta_entries = entry_idx - static_cast<uint32_t>(slot.base_entry_idx);
    return (delta_entries / static_cast<uint32_t>(intf.stride_size_tiles)) * static_cast<uint32_t>(intf.stride_size);
}

// Base address of ring entry 0 in L1.
inline __attribute__((always_inline)) uint32_t dfb_ring_base_addr(const LocalDFBInterface& intf) {
#ifdef DFB_PAGE_ORDER_ONLY
    return intf.tc_slots[0].base_addr;
#else
    return intf.tc_slots[0].base_addr -
           static_cast<uint32_t>(intf.tc_slots[0].base_entry_idx) * static_cast<uint32_t>(intf.entry_size);
#endif
}

// Address in L1 of the tile number tile_index, counting from the read or write cursor.
inline __attribute__((always_inline)) uint32_t
dfb_window_tile_addr_units(const LocalDFBInterface& intf, uint32_t cursor_entry_idx, uint32_t tile_index) {
#ifdef DFB_PAGE_ORDER_ONLY
    const DFBTCSlot& slot = intf.tc_slots[intf.tc_idx];
    return slot.base_addr + dfb_slot_cursor_offset_units(intf, slot, cursor_entry_idx) +
           static_cast<uint32_t>(intf.stride_size) * tile_index;
#else
    const uint32_t entry_idx = cursor_entry_idx + tile_index * intf.stride_size_tiles;
    return dfb_ring_base_addr(intf) + dfb_ring_entry(intf, entry_idx) * static_cast<uint32_t>(intf.entry_size);
#endif
}
#endif

inline LocalDFBInterface& get_local_dfb_interface(uint32_t logical_dfb_id) {
#if defined(COMPILE_FOR_TRISC)
    return g_dfb_interface[g_dfb_logical_to_compact[logical_dfb_id]];
#else
    return g_dfb_interface[logical_dfb_id];
#endif
}

// Holds metadata for transaction ID based ISR handling.
// It is used by the ISR to understand which tile counters need to update which credits (post/ack).
// Padded to 32 bytes so g_txn_dfb_descriptor[trid] compiles to base + (trid << 5) instead of a multiply-by-20.
struct TxnDFBDescriptor {
    uint8_t num_counters;
    dfb::PackedTileCounter tile_counters[dfb::MAX_TILE_COUNTERS_PER_SIDE];
    union {
        uint16_t tiles_to_post;
        uint16_t tiles_to_ack;
    };                             // 2B-aligned, at byte 20
    dfb_dm0_finish_info_t finish;  // read only by DM0's kernel-exit flush, not by the ISR
    uint8_t _pad[6];               // pad 26 → 32 bytes
};
static_assert(sizeof(TxnDFBDescriptor) == 32, "TxnDFBDescriptor size is incorrect");
static_assert(offsetof(TxnDFBDescriptor, tiles_to_post) == 20, "TxnDFBDescriptor tiles_to_post must be 2B-aligned");
static_assert(
    sizeof(TxnDFBDescriptor) == sizeof(dfb_dm0_txn_descriptor_image_t),
    "TxnDFBDescriptor must match dfb_dm0_txn_descriptor_image_t for ISR blob memcpy");
static_assert(
    offsetof(TxnDFBDescriptor, num_counters) == offsetof(dfb_dm0_txn_descriptor_image_t, num_counters),
    "TxnDFBDescriptor field layout must match dfb_dm0_txn_descriptor_image_t");
static_assert(
    offsetof(TxnDFBDescriptor, tile_counters) == offsetof(dfb_dm0_txn_descriptor_image_t, tile_counters),
    "TxnDFBDescriptor field layout must match dfb_dm0_txn_descriptor_image_t");
static_assert(
    offsetof(TxnDFBDescriptor, tiles_to_post) == offsetof(dfb_dm0_txn_descriptor_image_t, tiles_to_post_or_ack),
    "TxnDFBDescriptor tiles_to_post must match dfb_dm0_txn_descriptor_image_t tiles_to_post_or_ack");
static_assert(
    offsetof(TxnDFBDescriptor, finish) == offsetof(dfb_dm0_txn_descriptor_image_t, finish),
    "TxnDFBDescriptor finish must match dfb_dm0_txn_descriptor_image_t finish");
