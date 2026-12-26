// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "api/dataflow/dfb_access.h"

// Transaction-id space is [0, HW_TXN_ID_MAX]. Id 0 is NOC_OVERLAY_TRID_STATIC (untagged). A tile's DMs share one
// outstanding-transaction count per id, so the ids are split between their owners on every tile.
// Quasar-only pool split:
//   user / kernel : [0, USER_TXN_ID_MAX]
//   firmware      : [FIRMWARE_TXN_ID_BASE, DFB_TXN_ID_BASE) (the Tensor prefetcher DM that worker firmware keeps)
//   DFB / runtime : [DFB_TXN_ID_BASE, HW_TXN_ID_MAX]  (allocated top-down)
constexpr uint8_t HW_TXN_ID_MAX = 31;
constexpr uint8_t USER_TXN_ID_MAX = 5;
constexpr uint8_t FIRMWARE_TXN_ID_BASE = USER_TXN_ID_MAX + 1;  // 6
constexpr uint8_t NUM_FIRMWARE_TXN_IDS = 2;
constexpr uint8_t DFB_TXN_ID_BASE = FIRMWARE_TXN_ID_BASE + NUM_FIRMWARE_TXN_IDS;  // 8
constexpr uint8_t NUM_DFB_POOL_TXN_IDS = HW_TXN_ID_MAX - DFB_TXN_ID_BASE + 1;     // 24
static_assert(USER_TXN_ID_MAX >= 1);
static_assert(DFB_TXN_ID_BASE > USER_TXN_ID_MAX);

namespace dfb {

constexpr uint8_t NUM_DFBS = 32;
// Compute TRISCs (pack and unpack) store only the active logical DFBs in a compact local array and
// draw tile-counter slots from a shared pool, so common one-TC DFBs do not each reserve the six-slot
// worst case. The host checks both limits per Neo.
constexpr uint8_t MAX_ACTIVE_DFBS_TRISC = 24;
constexpr uint8_t MAX_TRISC_TC_SLOTS = 32;
static_assert(MAX_TRISC_TC_SLOTS >= MAX_ACTIVE_DFBS_TRISC);

constexpr uint8_t NUM_TENSIX = 4;
constexpr uint8_t NUM_TILE_COUNTERS_PER_TENSIX = 32;
constexpr uint8_t NUM_TENSIX_TILE_COUNTERS_FOR_DM = 16;
// First TC ID in the default Tensix-only pool (not accessible by DM); used for intra/inter-tensix DFBs.
// Note: The Remapper can be programmed to expose these TCs to DMs.
constexpr uint8_t TC_TENSIX_POOL_START = NUM_TENSIX_TILE_COUNTERS_FOR_DM;  // = 16
// Size of the Tensix-only pool [TC_TENSIX_POOL_START, NUM_TILE_COUNTERS_PER_TENSIX), per Neo. This is a
// counter budget, not a DFB budget: how many TCs a DFB draws depends on its access pattern and endpoint
// count, so only the intra-tensix cost below is fixed.
constexpr uint8_t NUM_TENSIX_ONLY_TILE_COUNTERS = NUM_TILE_COUNTERS_PER_TENSIX - TC_TENSIX_POOL_START;  // = 16
// Intra-tensix HW workaround: a T6 update to a Tensix-only TC aliases into overlay TCs 0-15 unless the
// remapper routes that TC somewhere. Each intra-tensix DFB therefore burns two Tensix-only TCs on its
// Neo — the ClientL TC that packer and unpacker both drive, plus a sacrificial ClientR shadow that
// absorbs the HW update copy. ClientL and ClientR need not be adjacent; remapper maps any pair.
constexpr uint8_t TILE_COUNTERS_PER_INTRA_TENSIX_DFB = 2;

constexpr uint8_t NUM_REMAPPER_PAIRINGS = 64;
// Only pairs [0, 16) can express a 1-to-many (grouped fan-out) mapping; [16, 64) are 1-to-1 only.
// Allocate by fan-out so single-consumer mappings don't consume the scarce fan-out pairs.
// Packer (intra-tensix) and DM1 1-to-1 share [16, 64): before finalizing a core, host reserves an
// exact contiguous block per Neo from pair 63 downward; DM1 allocates from pair 16 upward. This
// keeps packer pairs above DM1's high-watermark clear while leaving unused capacity available.
constexpr uint8_t NUM_REMAPPER_ONE_TO_MANY_PAIRINGS = 16;
constexpr uint8_t REMAPPER_ONE_TO_ONE_PAIR_START = NUM_REMAPPER_ONE_TO_MANY_PAIRINGS;
// Max txn ids assigned to one DFB producer or consumer side
constexpr uint8_t NUM_TXN_IDS = 4;
static_assert(NUM_DFB_POOL_TXN_IDS >= NUM_TXN_IDS);
// Max TCs a single risc RR-walks for one DFB; also the per-DFB producer signal-slot
// stride. Quasar reserves DM0 (ISR) and DM1 (remapper), so at most DM2–7 (=6) can
// participate as producers/consumers — keep these limits identical.
constexpr uint8_t MAX_NUM_TILE_COUNTERS_TO_RR = 6;
constexpr uint8_t MAX_PRODUCERS_PER_DFB = MAX_NUM_TILE_COUNTERS_TO_RR;
// DM0 blob constants
constexpr uint8_t MAX_DM0_REMAPPER_SLOTS = 8;  // max DM producer RISCs
constexpr uint8_t MAX_CLIENT_RS = 4;           // max consumers per remapper slot (4 Tensix or 4 DM clientR IDs)
// Must match TxnDFBDescriptor::tile_counters[18] (32-byte ISR blob slot).
// Worst consumer case: 4 ALL DMs × 4 producer TCs = 16; worst producer case: 6 DM producers × 1 TC.
constexpr uint8_t MAX_TCS_PER_TXN = 18;
// Alias used by TxnDFBDescriptor / main-line overflow guards. Keep identical to MAX_TCS_PER_TXN.
constexpr uint8_t MAX_TILE_COUNTERS_PER_SIDE = MAX_TCS_PER_TXN;

constexpr uint16_t TENSIX_RISC_OFFSET = 8;  // First 8 represent DMs
// Hartids 0-7 = DM0-7, 8-11 = Neo0-3 (TRISC init uses 8 + neo_id).
constexpr uint8_t NUM_PARTICIPATING_HARTIDS = 12;

using PackedTileCounter = uint8_t;  // bits 5-6: tensix_id (2 bits), bits 0-4: counter_id (5 bits)

// PackedTileCounter bit layout constants
constexpr uint8_t PACKED_TC_COUNTER_ID_BITS = 5;  // Number of bits for counter_id
constexpr uint8_t PACKED_TC_COUNTER_ID_MASK =
    (1 << PACKED_TC_COUNTER_ID_BITS) - 1;                                 // 0x1F - mask for 5-bit counter_id (0-31)
constexpr uint8_t PACKED_TC_TENSIX_ID_SHIFT = PACKED_TC_COUNTER_ID_BITS;  // 5 - shift to access tensix_id
constexpr uint8_t PACKED_TC_TENSIX_ID_BITS = 2;                           // Number of bits for tensix_id
constexpr uint8_t PACKED_TC_TENSIX_ID_MASK =
    (1 << PACKED_TC_TENSIX_ID_BITS) - 1;  // 0x03 - mask for 2-bit tensix_id (0-3)

// NOLINTBEGIN(readability-redundant-inline-specifier)
inline __attribute__((always_inline)) constexpr uint8_t get_tensix_id(PackedTileCounter p) {
    return (p >> PACKED_TC_TENSIX_ID_SHIFT) & PACKED_TC_TENSIX_ID_MASK;
}

inline __attribute__((always_inline)) constexpr uint8_t get_counter_id(PackedTileCounter p) {
    return p & PACKED_TC_COUNTER_ID_MASK;
}
// NOLINTEND(readability-redundant-inline-specifier)

}  // namespace dfb

/*
    DFB config region layout (Quasar / tt-2xx):

    [dfb_config_base]:
      dfb_global_header_t (96B) — fixed-size; DM1/DM0 blob offsets stored inside.

    [dfb_config_base + dm1_remapper_blob_offset]:
      DM1 remapper blob — core-wide flat layout, read by DM1:
        [dfb_dm1_remapper_core_header_t(4B) + dfb_dm1_remapper_slot_t × num_slots]

    [dfb_config_base + dm0_isr_blob_offset]:
      DM0 ISR blob — core-wide, read by DM0:
        [dfb_dm0_isr_blob_core_header_t(8B): precomputed producer/consumer txn IE masks]
        [txn_threshold_pool: dfb_dm0_isr_txn_threshold_t, one slot per used txn id (see
                             dm0_isr_txn_slot_index), ascending id order]
        [txn_desc_pool: dfb_dm0_txn_descriptor_image_t, same dense slot order, contiguous after txn_hw_pool]
        ...

    [dfb_config_base + ghdr->hart_blob_offset[h]]:
      Per-hart sequential init blob (one per participating hartid):
        dfb_hart_init_entry_t[num_entries]  — one per DFB this hart participates in
        (4B-padded end)
      Entry count is NOT stored in the blob; device derives it from participation_mask[h].
      hart_blob_offset[h] points at the first init entry (4B-aligned).
      Non-participating harts have a minimal 4-byte {0,0,0,0} blob.

    [dfb_config_base + dfb_signal_region_off]:
      uint8_t  dfb_signal[NUM_DFBS * MAX_PRODUCERS_PER_DFB]  — 192B; producer i of DFB d writes
                                                                       byte 1 to slot [d*MAX_PRODUCERS_PER_DFB+i].
      uint32_t dfb_expected_signal[NUM_DFBS]                        — 128B; host-computed bitmask of which
                                                                       producer bits are active per DFB.
      Producers use a plain volatile store + fence (no AMO). Consumers iterate over bits in
      dfb_expected_signal[d] and poll each producer's byte slot in dfb_signal.

    DM1 reads linearly through only remapper slot data (unchanged).
    DM0 reads linearly through only ISR txn data (unchanged).
    DM2-7 + TRISC each walk their own sequential init blob — no pointer-table indirection.

    Memory (worst case 4Sx4A, 5 riscs, 4 rmp slots, 8 DFBs):
      96 + (4+4*16) + (8+20)*8 + per_hart_blobs(~3.2KB) + signal_region(256B) ≈ 3.7KB
*/

// Fixed header at the start of the DFB config region.
struct dfb_global_header_t {
    uint32_t dm1_remapper_blob_offset;  // → DM1 remapper blob
    uint32_t dm0_isr_blob_offset;       // → DM0 ISR blob (core header + txn pools)
    uint32_t dfb_signal_region_off;     // → signal region: per-producer byte slots then dfb_expected_signal[NUM_DFBS]
    uint8_t num_dfbs;
    uint8_t dm0_isr_ready;  // cleared by host; set by DM0 when ISR is armed
    uint8_t has_dm0_isr;    // 1 if any DFB uses implicit sync (replaces per_dfb_layout_offset > dm0 check)
    uint8_t _pad;
    // participation_mask[h] bit i set → hartid h participates in DFB i.
    // Device init uses popcount(participation_mask[h]) as this hart's init/wait entry count.
    uint32_t participation_mask[dfb::NUM_PARTICIPATING_HARTIDS];  // 48B
    // Byte offset from config_base to each hartid's init blob (first init entry).
    // Non-participating harts point to an emitted minimal {0,0,0,0} blob.
    uint16_t hart_blob_offset[dfb::NUM_PARTICIPATING_HARTIDS];  // 24B
    uint8_t _pad2[8];                                           // pad to 96B
};

// DM1/DM0 blobs begin immediately after the header; no prefix tables.
inline uint32_t dfb_config_header_size() { return sizeof(dfb_global_header_t); }

// Number of init/wait entries in a hart blob (= popcount of participation_mask[h]).
inline uint8_t dfb_hart_participation_count(uint32_t participation_mask) {
#if defined(COMPILE_FOR_TRISC)
    uint8_t n = 0;
    for (; participation_mask != 0; participation_mask &= participation_mask - 1) {
        n++;
    }
    return n;
#else
    return static_cast<uint8_t>(__builtin_popcount(participation_mask));
#endif
}

// Flag bits for dfb_hart_init_entry_t::flags
constexpr uint8_t DFB_HART_FLAG_IS_PRODUCER = (1u << 7);
// DM1 owns this producer's remapper pair; the producer must wait for it before touching its TCs.
constexpr uint8_t DFB_HART_FLAG_REMAPPER_WAIT_DM1 = (1u << 6);
constexpr uint8_t DFB_HART_FLAG_BROADCAST_TC = (1u << 5);
// This Neo's packer programs its own remapper pair (intra-tensix alias). DM1 cannot do it: the
// Tensix-only TC pool is invisible to DM, and one Neo cannot see another Neo's TCs.
// Mutually exclusive with DFB_HART_FLAG_REMAPPER_WAIT_DM1.
constexpr uint8_t DFB_HART_FLAG_REMAPPER_SELF_PROG = (1u << 4);
// bits 3:0 = tensix_trisc_mask: which TRISC consumes and which TRISC produces this DFB.
constexpr uint8_t DFB_TRISC_ROLE_CONSUMER_T0 = (1u << 0);
constexpr uint8_t DFB_TRISC_ROLE_CONSUMER_T3 = (1u << 1);
constexpr uint8_t DFB_TRISC_ROLE_PRODUCER_T2 = (1u << 2);
constexpr uint8_t DFB_TRISC_ROLE_PRODUCER_T3 = (1u << 3);
constexpr uint8_t DFB_HART_FLAG_TRISC_MASK = 0x0Fu;

// trisc3 compiles DFB ops only for a kernel that drives one side of a DFB from the SFPU thread; the
// host defines DFB_SFPU_PIPELINE for exactly those. Otherwise trisc3 carried both roles for ops
// whose tensix_trisc_mask test is false at runtime on every DFB, and that mask is no compile-time
// constant, so nothing could drop them: issue #69923.
//
// FW_BUILD stays as it was. Firmware is built once per TRISC, without any kernel's defines, and
// trisc.cc's g_dfb_interface / g_dfb_logical_to_compact / g_dfb_tc_slots plus
// setup_local_dfb_interfaces sit behind DFB_TRISC_HAS_INTERFACE -- an opted-in kernel links against
// them, so gating the firmware on a kernel define would leave those symbols undefined.
#if defined(UCK_CHLKC_ISOLATE_SFPU) && (defined(FW_BUILD) || defined(DFB_SFPU_PIPELINE))
#define DFB_TRISC_SFPU_PIPELINE 1
#else
#define DFB_TRISC_SFPU_PIPELINE 0
#endif

// Which DFB ops this TRISC image compiles: unpack consumes, pack produces, math neither, trisc3
// both but only for an SFPU-pipeline kernel.
#if defined(COMPILE_FOR_TRISC) && (defined(UCK_CHLKC_PACK) || DFB_TRISC_SFPU_PIPELINE)
#define DFB_TRISC_CAN_PRODUCE 1
#else
#define DFB_TRISC_CAN_PRODUCE 0
#endif
#if defined(COMPILE_FOR_TRISC) && (defined(UCK_CHLKC_UNPACK) || DFB_TRISC_SFPU_PIPELINE)
#define DFB_TRISC_CAN_CONSUME 1
#else
#define DFB_TRISC_CAN_CONSUME 0
#endif
#define DFB_TRISC_HAS_INTERFACE (DFB_TRISC_CAN_PRODUCE || DFB_TRISC_CAN_CONSUME)

// The tensix_trisc_mask bits for the TRISC image. Zero on a trisc3 that owns no DFB end.
#if defined(UCK_CHLKC_UNPACK)
constexpr uint8_t DFB_TRISC_MY_CONSUMER_ROLE = DFB_TRISC_ROLE_CONSUMER_T0;
constexpr uint8_t DFB_TRISC_MY_PRODUCER_ROLE = 0;
#elif defined(UCK_CHLKC_PACK)
constexpr uint8_t DFB_TRISC_MY_CONSUMER_ROLE = 0;
constexpr uint8_t DFB_TRISC_MY_PRODUCER_ROLE = DFB_TRISC_ROLE_PRODUCER_T2;
#elif DFB_TRISC_SFPU_PIPELINE
constexpr uint8_t DFB_TRISC_MY_CONSUMER_ROLE = DFB_TRISC_ROLE_CONSUMER_T3;
constexpr uint8_t DFB_TRISC_MY_PRODUCER_ROLE = DFB_TRISC_ROLE_PRODUCER_T3;
#else
constexpr uint8_t DFB_TRISC_MY_CONSUMER_ROLE = 0;
constexpr uint8_t DFB_TRISC_MY_PRODUCER_ROLE = 0;
#endif

// A bank-major block keeps its pages grouped by DRAM bank, run r holds pages r, r+N, r+2N, ... of the block.
// These map a page-order entry to where the block stores it; the identity when the block has no more pages than banks.
namespace dfb {

// This value is sent to tell a DM core to use one read/write per entry (per page)).
constexpr uint8_t BLOCK_BANKS_ENTRY_TRANSFERS = 0;

// Number of NoC transactions a block of `block_size` entries needs, one per bank it touches.
constexpr uint32_t bank_major_num_runs(uint32_t block_size, uint32_t num_banks) {
    return block_size < num_banks ? block_size : num_banks;
}

// First entry of run r inside the block.
constexpr uint32_t bank_major_run_offset(uint32_t block_size, uint32_t num_banks, uint32_t r) {
    const uint32_t q = block_size / num_banks;
    const uint32_t rem = block_size % num_banks;
    return r * q + (r < rem ? r : rem);
}

// Entries in run r.
constexpr uint32_t bank_major_run_length(uint32_t block_size, uint32_t num_banks, uint32_t r) {
    const uint32_t q = block_size / num_banks;
    const uint32_t rem = block_size % num_banks;
    return q + (r < rem ? 1u : 0u);
}

// Entry (inside the block) that holds page-order entry j of the block.
constexpr uint32_t bank_major_entry_in_block(uint32_t block_size, uint32_t num_banks, uint32_t j) {
    const uint32_t r = j % num_banks;
    const uint32_t m = j / num_banks;
    return bank_major_run_offset(block_size, num_banks, r) + m;
}

// The cursors count ring entries in page order; this is where a bank-major ring really keeps entry `entry`.
constexpr uint32_t bank_major_entry(uint32_t block_size, uint32_t num_banks, uint32_t entry) {
    const uint32_t block_start = entry - (entry % block_size);
    return block_start + bank_major_entry_in_block(block_size, num_banks, entry - block_start);
}

}  // namespace dfb

// Layout: dfb_blob_tc_pair_t[num_tcs] immediately after the 36B header, followed by
// uint8_t packed_tile_counter[num_tcs] padded to the next 4B boundary.
// This keeps base_addr and limit for the same slot adjacent (8B apart, same cache line).
// Total TC section = num_tcs*9B rounded up to 4B.
struct dfb_blob_tc_pair_t {
    uint32_t base_addr;  // TRISC: tile units (host >> cb_addr_shift); DM: raw byte addresses
    uint32_t limit;      // TRISC: tile units (host >> cb_addr_shift); DM: raw byte addresses
};
static_assert(sizeof(dfb_blob_tc_pair_t) == 8, "dfb_blob_tc_pair_t must be 8B");

// Per-(hart, DFB) init entry in this hart's sequential blob.
// Fixed 36B header, followed by dfb_blob_tc_pair_t[num_tcs] (8B each), then
// uint8_t packed_tile_counter[num_tcs] padded to 4B.
// Total entry size = 36 + ceil9(num_tcs) where ceil9(n) = (n*9 + 3) & ~3.
struct dfb_hart_init_entry_t {
    uint8_t logical_dfb_id;
    uint8_t num_tcs;
    uint8_t flags;        // DFB_HART_FLAG_* bits above; bits3:0 = tensix_trisc_mask
    uint8_t split_tc;     // byte 3: 1 = each op (a whole block) is split across all tile counters
                          // (a share of the credits to each)
    uint32_t entry_size;  // raw bytes; device applies >> cb_addr_shift
    // Host precomputes the ready-to-copy stride_size per hart type:
    //   DM harts:    stride_size_precomp = entry_size_raw * stride_in_entries  (raw bytes)
    //   TRISC harts: stride_size_precomp = (entry_size_raw >> cb_addr_shift) * stride_in_entries  (tile units)
    uint32_t stride_size_precomp;
    uint8_t stride_size_tiles;              // TRISC: stride in entries; DM: unused (see dm scalar pack below)
    uint8_t num_txn_ids;                    // TRISC layout byte 13; DM pack uses byte 22 (see below)
    uint8_t _reserved[3];                   // bytes 14-16. Compute TRISCs use no txn counts; a DM's, which are 16 bits,
                                            // travel in the DM scalar pack below.
    uint8_t producer_signal_bit;            // TRISC layout byte 17; DM pack byte 13 (transport)
    uint8_t txn_ids[dfb::NUM_TXN_IDS];      // TRISC layout bytes 18-21; DM pack bytes 14-17
    uint8_t remapper_pair_index;            // TRISC layout byte 22; DM pack remapper at byte 12
    uint8_t intra_shadow_tc_id;             // TRISC byte 23: intra-tensix ClientR shadow TC id, 0xFF if unused.
                                            // Intra-tensix never targets a DM hart, so a DM entry
                                            // does not use this byte.
    uint16_t num_entries;                   // bytes 24-25; ring entry count (main update_size path)
    uint16_t capacity;                      // bytes 26-27; producer: TC capacity; consumer: 0
    uint16_t block_size;                    // bytes 28-29; how many tiles exist in one block. 1 unless the ring is
                                            // BLOCKED, otherwise block size.
    uint16_t entries_to_jump;               // bytes 30-31; how many tiles the counter's cursor jumps on each
                                            // rotation of tile counters.
    uint8_t first_entry_in_block;           // byte 32; where in its block this hart's first slot is
    uint8_t block_banks;                    // byte 33; number of DRAM banks (1 = page order), or
                                            // dfb::BLOCK_BANKS_ENTRY_TRANSFERS
    uint8_t _pad[2];                        // bytes 34-35
} __attribute__((packed));
static_assert(sizeof(dfb_hart_init_entry_t) == 36, "dfb_hart_init_entry_t must be 36B");
static_assert(offsetof(dfb_hart_init_entry_t, capacity) == 26, "capacity must occupy former pad bytes 26-27");
static_assert(offsetof(dfb_hart_init_entry_t, num_entries) == 24, "num_entries must stay at bytes 24-25");

// DM only: bytes [12,24) of the init entry header hold the txn-id scalars. The device unpacks w3-w5 in
// dfb_unpack_entry_header_dm and stores them into LocalDFBInterface bytes [8,20)
// (dfb_write_dm_iface_scalars_from_hdr). num_tcs is not in the pack: it travels in header byte 1.
//   byte 12     remapper_pair_index
//   byte 13     producer_signal_bit (device sets tc_idx=0 after the scalar write)
//   bytes 14-17 txn_ids[4]
//   bytes 18-19 num_entries_per_txn_id           (u16, little endian)
//   bytes 20-21 num_entries_per_txn_id_per_tc    (u16, little endian)
//   byte 22     num_txn_ids
//   byte 23     broadcast_tc
constexpr uint32_t DFB_INIT_ENTRY_DM_SCALAR_PACK_BYTE_OFF = 12u;
constexpr uint32_t DFB_INIT_ENTRY_DM_SCALAR_PACK_BYTES = 12u;
constexpr uint32_t DFB_INIT_ENTRY_DM_PRODUCER_SIGNAL_BYTE_OFF = 13u;

inline void dfb_write_dm_scalar_pack_to_blob(
    uint8_t* entry_bytes,
    uint8_t remapper_pair_index,
    uint8_t producer_signal_bit,
    const uint8_t txn_ids[dfb::NUM_TXN_IDS],
    uint16_t num_entries_per_txn_id,
    uint16_t num_entries_per_txn_id_per_tc,
    uint8_t num_txn_ids,
    uint8_t broadcast_tc) {
    uint8_t* const p = entry_bytes + DFB_INIT_ENTRY_DM_SCALAR_PACK_BYTE_OFF;
    p[0] = remapper_pair_index;
    p[1] = producer_signal_bit;
    p[2] = txn_ids[0];
    p[3] = txn_ids[1];
    p[4] = txn_ids[2];
    p[5] = txn_ids[3];
    p[6] = static_cast<uint8_t>(num_entries_per_txn_id);
    p[7] = static_cast<uint8_t>(num_entries_per_txn_id >> 8);
    p[8] = static_cast<uint8_t>(num_entries_per_txn_id_per_tc);
    p[9] = static_cast<uint8_t>(num_entries_per_txn_id_per_tc >> 8);
    p[10] = num_txn_ids;
    p[11] = broadcast_tc;
}

inline uint8_t dfb_read_init_entry_producer_signal_bit(const uint8_t* entry_bytes, bool is_dm_hart) {
    if (is_dm_hart) {
        return entry_bytes[DFB_INIT_ENTRY_DM_PRODUCER_SIGNAL_BYTE_OFF];
    }
    return reinterpret_cast<const dfb_hart_init_entry_t*>(entry_bytes)->producer_signal_bit;
}

// Returns total serialized bytes for one dfb_hart_init_entry_t with num_tcs TC slots.
// num_tcs pairs (8B each) + num_tcs ptc bytes, rounded up to 4B.
// = sizeof(header) + ((num_tcs * 9 + 3) & ~3).
constexpr uint32_t dfb_hart_init_entry_byte_size(uint32_t num_tcs) {
    const uint32_t tc_bytes = num_tcs * 9u;
    return static_cast<uint32_t>(sizeof(dfb_hart_init_entry_t)) + ((tc_bytes + 3u) & ~3u);
}

// The counts are 16 bits, like the tile counters and the hardware's tiles-to-process threshold registers.
// A pad keeps those counts at an even offset. The struct is packed, so without it they start at byte 5
// and a host formatter that binds const uint16_t& (the implicit-sync log in finalize_single_dfb_config)
// is a misaligned reference. UBSan builds halt on that. aligned(2) keeps a host member off an odd address.
// The device does not read this struct: DM scalars go out through dfb_write_dm_scalar_pack_to_blob.
struct dfb_txn_id_descriptor_t {
    uint8_t txn_ids[dfb::NUM_TXN_IDS];
    uint8_t num_txn_ids;
    uint8_t _pad;
    uint16_t num_entries_to_process_threshold;  // transactions each txn ID tracks before posting/acking
    uint16_t num_entries_per_txn_id;
    uint16_t num_entries_per_txn_id_per_tc;
} __attribute__((packed, aligned(2)));
static_assert(sizeof(dfb_txn_id_descriptor_t) == 12, "dfb_txn_id_descriptor_t must be 12 bytes");
static_assert(alignof(dfb_txn_id_descriptor_t) == 2, "dfb_txn_id_descriptor_t must be 2-byte aligned");
static_assert(
    offsetof(dfb_txn_id_descriptor_t, num_entries_to_process_threshold) == 6,
    "implicit-sync counts must start at an even offset");

// Every field is naturally aligned at its current offset:
// entry_size/stride_in_entries (u32) at 0/4, capacity/num_entries (u16) at 8/10,
// risc_mask_bits (u16 bitfield) at 12, producer/consumer txn descriptors (packed, align 2) at 14/26,
// num_producers at 38, one reserved byte at 39 (struct size 40).
struct dfb_initializer_t {
    uint32_t entry_size;
    uint32_t stride_in_entries;
    uint16_t capacity;
    uint16_t num_entries;
    struct {
        uint16_t dm_mask : 8;            // bits 0-7: DM RISC mask
        uint16_t tensix_mask : 4;        // bits 8-11: Neo RISC mask
        uint16_t tensix_trisc_mask : 4;  // bits 12-15: which TRISC(s) on the Neo run DFB ops (see dataflow_buffer.inl)
    } risc_mask_bits;
    // Participant mask (DM/Neo hartids, per_risc layout, popcount): dm_mask | (tensix_mask << 8).
    // tensix_trisc_mask is separate — TRISC-side only, not OR'd into that mask.
    // For DM-to-DM DFBs, producer and consumer would have different set of transaction ids
    dfb_txn_id_descriptor_t producer_txn_descriptor;
    dfb_txn_id_descriptor_t consumer_txn_descriptor;
    uint8_t num_producers;
    uint8_t _pad[1];  // reserved (was [3]; two bytes now pad the txn descriptors so their counts are aligned)
};
static_assert(sizeof(dfb_initializer_t) == 40, "dfb_initializer_t size changed — check field alignment");
static_assert(
    offsetof(dfb_initializer_t, producer_txn_descriptor) % 2 == 0 &&
        offsetof(dfb_initializer_t, consumer_txn_descriptor) % 2 == 0,
    "txn descriptors must not start on an odd address");

// Core-wide header for the DM1 remapper blob.
// Followed by dfb_dm1_remapper_slot_t[num_slots] aggregated in ascending DFB id order.
struct dfb_dm1_remapper_core_header_t {  // 4 bytes
    uint16_t num_slots;
    uint8_t _pad[2];
} __attribute__((packed));

// Core-wide header at dm0_isr_blob_offset (before txn threshold + descriptor pools).
// Host ORs txn ids across all DFBs on this core; DM0 loads once for CMDBUF IE programming.
struct dfb_dm0_isr_blob_core_header_t {
    uint32_t producer_txn_id_mask;
    uint32_t consumer_txn_id_mask;
};

// CMDBUF threshold for one txn id (role/path implied by producer/consumer masks in core_hdr).
// 4B stride so the DM0 ISR blob + following hart blobs stay 4B-aligned.
struct dfb_dm0_isr_txn_threshold_t {
    uint16_t threshold;
    uint8_t _pad[2];
};

// What DM0 needs to finish one implicit-sync DFB side at kernel exit (dfb_dm0_flush_side). Every txn id of
// the side carries the same copy.
constexpr uint8_t DFB_DM0_FINISH_FLAG_SPLIT = 0x1;      // each op is split across all of an issuer's counters
constexpr uint8_t DFB_DM0_FINISH_FLAG_BROADCAST = 0x2;  // each op is posted to all of an issuer's counters
struct dfb_dm0_finish_info_t {
    uint8_t issuer_hart_mask;  // DM harts that issue on this side; their counters are listed in this order
    uint8_t flags;             // DFB_DM0_FINISH_FLAG_*
    uint8_t num_txn_ids;       // the side's txn ids, one ascending block starting at the lowest
    uint8_t op_entries;        // entries per op on this side; same for every issuer. DM0 splits a partial batch by it
};
static_assert(sizeof(dfb_dm0_finish_info_t) == 4, "dfb_dm0_finish_info_t must be 4 bytes");

// 32-byte image matching TxnDFBDescriptor layout in dataflow_buffer_interface.h.
struct dfb_dm0_txn_descriptor_image_t {
    uint8_t num_counters;
    uint8_t tile_counters[18];
    uint16_t tiles_to_post_or_ack;  // union post/ack share offset in TxnDFBDescriptor; 2B-aligned at byte 20
    dfb_dm0_finish_info_t finish;
    uint8_t _pad[6];  // pad 26 → 32 bytes
};

// One entry per producer RISC that uses the remapper.
// 12 bytes: pair_index + pre-computed clientR/clientL register values.
//
// clientR_val / clientL_val are pre-computed on the host using the same bitfield layout
// as tClientR_Config_Reg_u / tClientL_Config_Reg_u in remapper_common.hpp:
//
//   clientR_val  [31:0]:
//     slot r occupies bits [r*8+7 : r*8]:  id_r[2:0] at bit r*8, cnt_sel_r[4:0] at bit r*8+3
//     for each consumer r: clientR_val |= (id_R & 0x7) << (r*8) | (tc_R & 0x1F) << (r*8 + 3)
//
//   clientL_val  [31:0]:
//     [2:0]  = producer_client_type (id_L)
//     [7:3]  = tc_id (cnt_sel_L)
//     [11:8] = (1 << num_clientRs) - 1  (valid mask)
//     [12]   = 1  (clientl_is_producer, always 1 for DFB producers)
//     [13]   = 1  (clientr_group, always 1 for DFB fan-out)
//     [14]   = 0  (distribute, always 0)
//
// Device side: setup_dfb_remapper() writes clientR_val/clientL_val directly to remapper HW
// registers (no staging through g_remapper_configurator arrays).
struct dfb_dm1_remapper_slot_t {
    uint8_t pair_index;    // remapper pair index for this producer
    uint8_t _pad[3];       // pad to 8 bytes
    uint32_t clientR_val;  // pre-computed ClientR config register value
    uint32_t clientL_val;  // pre-computed ClientL config register value
} __attribute__((packed));
static_assert(sizeof(dfb_dm1_remapper_slot_t) == 12, "dfb_dm1_remapper_slot_t must be 12 bytes");

static_assert(sizeof(dfb_dm0_isr_blob_core_header_t) == 8, "dfb_dm0_isr_blob_core_header_t must be 8 bytes");
static_assert(sizeof(dfb_dm0_txn_descriptor_image_t) == 32, "dfb_dm0_txn_descriptor_image_t must be 32 bytes");
static_assert(sizeof(dfb_dm0_isr_txn_threshold_t) == 4, "dfb_dm0_isr_txn_threshold_t must be 4 bytes");

// Both pools hold one slot per txn id actually in use, in ascending id order, so their size
// depends on how many ids a core uses and not on where those ids sit in [0, HW_TXN_ID_MAX].
// DFB ids are allocated from the top of the pool, so indexing by raw txn id would make even a
// single-DFB core emit (and invalidate) a full 32-slot table.
inline uint32_t dm0_isr_txn_slot_count(uint32_t producer_txn_id_mask, uint32_t consumer_txn_id_mask) {
    return static_cast<uint32_t>(__builtin_popcount(producer_txn_id_mask | consumer_txn_id_mask));
}

// Dense slot for txn_id: how many used ids precede it. txn_id must be set in all_mask.
inline uint32_t dm0_isr_txn_slot_index(uint32_t all_mask, uint32_t txn_id) {
    return static_cast<uint32_t>(__builtin_popcount(all_mask & ((1u << txn_id) - 1u)));
}

inline uint32_t dm0_isr_txn_hw_pool_byte_size(uint32_t producer_txn_id_mask, uint32_t consumer_txn_id_mask) {
    return dm0_isr_txn_slot_count(producer_txn_id_mask, consumer_txn_id_mask) * sizeof(dfb_dm0_isr_txn_threshold_t);
}

inline uint32_t dm0_isr_txn_desc_pool_byte_size(uint32_t producer_txn_id_mask, uint32_t consumer_txn_id_mask) {
    return dm0_isr_txn_slot_count(producer_txn_id_mask, consumer_txn_id_mask) * sizeof(dfb_dm0_txn_descriptor_image_t);
}

inline uint32_t dm0_isr_blob_byte_size(uint32_t producer_txn_id_mask, uint32_t consumer_txn_id_mask) {
    return sizeof(dfb_dm0_isr_blob_core_header_t) +
           dm0_isr_txn_hw_pool_byte_size(producer_txn_id_mask, consumer_txn_id_mask) +
           dm0_isr_txn_desc_pool_byte_size(producer_txn_id_mask, consumer_txn_id_mask);
}

static_assert(sizeof(dfb_global_header_t) == 96, "dfb_global_header_t size changed — check field alignment");
static_assert(sizeof(dfb_dm1_remapper_core_header_t) == 4, "dfb_dm1_remapper_core_header_t must be 4 bytes");
static_assert(sizeof(dfb_initializer_t) == 40, "dfb_initializer_t size is incorrect");
static_assert(sizeof(dfb_hart_init_entry_t) == 36, "dfb_hart_init_entry_t must be 36B");

namespace dfb {

// ---------------------------------------------------------------------------
// DFB init timing scratch (written by device during setup_*; host reads after benchmarks).
// Layout: 16 fixed slots × 16 uint32 words (64 B each), 1024 B total in cached L1
// (tail of the 4 MiB region so host watcher reads succeed and DFB config is not clobbered).
//
// Slot order:
//   0-7:  DM0-DM7
//   8-15: Neo0 unpack, Neo0 pack, Neo1 unpack, Neo1 pack, Neo2 unpack, Neo2 pack,
//         Neo3 unpack, Neo3 pack
//
// Per-role metrics (A..J = METRIC_A..METRIC_J):
//   DM0_ISR: A=pre_loop_sw B=subpassB_desc C=hw_reg_write_cycles D=subpassB_l1_read
//            E=subpassB_rocc_issue F=first_ie_rmw G=second_ie_rmw H=isr_enable
//            I=unused J=subpassB_hw
//   DM1_RMP: A=blob_l1_read_sw B=blob_loop_ovhd C=pairs_reg_hw D=enable_remapper_hw
//            E=first_pair_clientR_hw F=first_pair_clientL_hw G=last_pair_hw
//            H=hw_reg_write_cycles I=hw_reg_writes J=pairs_slots_written
//   DM_LOCAL/TRISC: A=merged_sw B=remapper_spin C=tc_hw D=hw_reg_writes E=tc_reset_hw
//                   F=tc_capacity_hw G=pre_loop H=entry_hdr I=tc_slots J=sig_write
// ---------------------------------------------------------------------------
constexpr uint8_t DFB_INIT_TIMING_NUM_SLOTS = 16;
constexpr uint8_t DFB_INIT_TIMING_WORDS_PER_SLOT = 16;
constexpr uint32_t DFB_INIT_TIMING_REGION_BYTES = static_cast<uint32_t>(DFB_INIT_TIMING_NUM_SLOTS) *
                                                  static_cast<uint32_t>(DFB_INIT_TIMING_WORDS_PER_SLOT) *
                                                  sizeof(uint32_t);
// Cached L1 byte offset for host reads (Tensix L1 window is [0, 4 MiB)).
// Device writes use MEM_L1_UNCACHED_BASE + this offset so TL1 is updated without L2 flush.
constexpr uint32_t DFB_INIT_TIMING_L1_BYTE_OFFSET = (4u * 1024u * 1024u) - DFB_INIT_TIMING_REGION_BYTES;

constexpr uint32_t DFB_INIT_TIMING_MAGIC = 0xDFB07100u;

enum DfbInitTimingRole : uint8_t {
    DFB_INIT_TIMING_ROLE_DM0_ISR = 0,
    DFB_INIT_TIMING_ROLE_DM1_RMP = 1,
    DFB_INIT_TIMING_ROLE_DM_LOCAL = 2,
    DFB_INIT_TIMING_ROLE_TRISC_LOCAL = 3,
};

enum DfbInitTimingWord : uint8_t {
    DFB_INIT_TIMING_W_MAGIC = 0,
    DFB_INIT_TIMING_W_VALID = 1,
    DFB_INIT_TIMING_W_ROLE = 2,
    DFB_INIT_TIMING_W_E2E = 3,
    DFB_INIT_TIMING_W_METRIC_A = 4,
    DFB_INIT_TIMING_W_METRIC_B = 5,
    DFB_INIT_TIMING_W_METRIC_C = 6,
    DFB_INIT_TIMING_W_METRIC_D = 7,
    DFB_INIT_TIMING_W_METRIC_E = 8,
    DFB_INIT_TIMING_W_METRIC_F = 9,
    DFB_INIT_TIMING_W_START = 10,
    DFB_INIT_TIMING_W_END = 11,
    DFB_INIT_TIMING_W_METRIC_G = 12,
    DFB_INIT_TIMING_W_METRIC_H = 13,
    DFB_INIT_TIMING_W_METRIC_I = 14,
    DFB_INIT_TIMING_W_METRIC_J = 15,
};

}  // namespace dfb

// Return value of setup_local_dfb_interfaces()
// Contiguous packer remapper pairs programmed this launch ([lo, hi); lo==0xFF if none).
// Pack trisc.cc tears this range down after the kernel. DM/unpack ignore the return.
struct DfbPackerRemapperRange {
    uint8_t lo = 0xFFu;
    uint8_t hi = 0;
};
