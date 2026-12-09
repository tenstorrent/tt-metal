// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant scatter (regime scatter_route): the argument layout and the constants the program factory, its
// planner and the kernels share. Host-safe (no device types): aten_scatter_args.hpp includes it for the host, which
// fills every slot by these names; scatter_route_args.hpp includes it for the kernels and adds the device-side helpers.

#pragma once

#include <cstdint>

namespace scatter_route {

constexpr uint32_t MAX_LEAD = 6;              // leading dims (all but the last two), after the host collapses them
constexpr uint32_t ELEM_OFFSET_BITS = 20;     // element offset in an owner image < 2^20: owner_tiles <= 1024
constexpr uint32_t COMPACT_OFFSET_BITS = 16;  // compact record: element offset < 2^16 (owner_tiles <= 64), 16-bit value
constexpr uint32_t TILE_ELEMS_LOG2 = 10;      // 1024 elements per tile; an element's global id is page << 10 | in-tile
// position. Owners own units of 2^owner_unit_log2 consecutive ids (CT; 10 = whole tiles, < 10 under a reduce on a
// small x: face-row groups); element offset in an owner = id - first id of the owner
constexpr uint32_t FACE_ROW_ELEMS_LOG2 = 4;  // 16 elements per face row
constexpr uint32_t TABLE_ENTRY_WORDS = 4;    // {bucket L1 address, record count, -, -}: the 16-B L1-to-L1 read granule
constexpr uint32_t TABLE_ENTRY_BYTES = 4 * TABLE_ENTRY_WORDS;
constexpr uint32_t L1_GRANULE_BYTES = 16;  // L1-to-L1 NoC reads: 16-B aligned source and destination
// Fixed regions: a region's header is one table entry's 16 B, word 0 its record count, or SPILL_BIT | count with word 1
// the address of the spilled bucket. Region stride: REGION_HDR_BYTES + region_records record slots (whole granules).
constexpr uint32_t REGION_HDR_BYTES = TABLE_ENTRY_BYTES;
constexpr uint32_t SPILL_BIT = 1u << 31;
constexpr uint32_t SLOT_ALIGN_BYTES = 64;  // index / src slot and scratch CB granule: DRAM reads land at their tile
                                           // offset mod 64 (natural offsets: L1 = DRAM mod 64)
constexpr uint32_t MAX_TRID = 15;          // NoC read transaction ids 1 .. 15 (0 = untagged)

// Routers (scatter_route_route.hpp): the two data-movement RISCs, then up to three TRISCs.
constexpr uint32_t DM_ROUTERS = 2;  // routers 0 (NCRISC) and 1 (BRISC) also issue every read of the core's slices
constexpr uint32_t MAX_ROUTERS = 5;
constexpr uint32_t SEM_PHASE = 0;                         // + p: router p's phase (1 counted, 2 placed)
constexpr uint32_t SEM_LANDED = SEM_PHASE + MAX_ROUTERS;  // + i: TRISC i's slice landed
// program semaphores 0 .. 7: every router's phase, then every TRISC router's landing
constexpr uint32_t ROUTER_SEMS = SEM_LANDED + MAX_ROUTERS - DM_ROUTERS;

// Owners and their apply helpers (scatter_route_owner.hpp, scatter_route_apply.hpp).
constexpr uint32_t OWNER_RISCS = 2;                          // the dense owners: both data-movement RISCs
constexpr uint32_t MAX_APPLIERS = MAX_ROUTERS - DM_ROUTERS;  // the TRISCs that may apply part of a dense flush
// cb_owner_hdr's tail after the table entries and the pending pieces (ApplyLayout): one descriptor slot (a table
// entry's 16 B) per owner RISC, then one ack word per (helper, owner RISC)
constexpr uint32_t APPLY_SLOT_BYTES = (OWNER_RISCS * TABLE_ENTRY_BYTES) + (MAX_APPLIERS * OWNER_RISCS * 4);

// The compile-time layout every kernel of the variant shares (the program factory's scatter descriptor).
namespace ct {
enum : uint32_t {
    dim_kind,
    src_is_value,
    tile_bytes,
    face_bytes,
    face_row_bytes,
    index_tile_bytes,
    index_face_bytes,
    index_face_row_bytes,
    half,   // 0 the reader kernel (NCRISC), 1 the writer kernel (BRISC), DM_ROUTERS the router kernel (TRISCs)
    dense,  // owner regime: 1 dense (x pre-read), 0 touched-only
    cb_index_block,
    cb_src_block,
    compact,  // record format: 1 compact (one word), 0 wide (two words) — RecordFormat
    cb_buckets,
    cb_table,
    cb_counts,          // [cnt_0 | .. | cnt_{P-1} | cur_0 | .. | cur_{P-1}], num_owners words each
    cb_sync_to_writer,  // reader -> writer: the owner meetings
    cb_sync_to_reader,  // writer -> reader: go; then the owner meetings
    cb_owner_image,
    cb_owner_hdr,
    cb_owner_recv,
    cb_owner_bitmap,
    reduce_op,        // reduce_math::Op (R4): NONE plain writes; else the owner combines (touched-only)
    include_self,     // reduce: x's own value is a term
    elem,             // reduce_math::Elem of x
    cb_owner_reduce,  // reduce: the owner's accumulator words, then its term counts (per element)
    owner_unit_log2,  // owners own units of 2^this element ids (10: whole tiles; >= 4)
    partial_cols,     // partial_tiles (R5): the index's last tile column ends mid-tile
    routers,          // P (R8): 2 (the data-movement RISCs) + the TRISCs that route (0..3)
    appliers,         // R8: TRISCs that apply part of the dense owners' flushes (<= P - 2)
    apply_dm_parts,   // R8: an owner RISC's weight in its flush's split (each helper: 1)
    fixed,            // 1: fixed regions in cb_buckets, no table (scatter_route_args.hpp)
    accessors         // TensorAccessorArgs of the index, src (x's for a number src), x
};
}  // namespace ct

// The common args (every kernel, the same list): the fixed slots, the lead table, the knob tail, then rect_w NoC x
// coordinates and the rectangle's NoC y coordinates from core_xy on.
namespace common_arg {
enum : uint32_t {
    index_addr,      // index buffer (int32, TILE)
    src_addr,        // src buffer (x.dtype, TILE); 0 for a number src
    x_addr,          // x buffer, written in place
    value_bits,      // value_src: the number's bits in x's dtype
    H_i,             // index rows (index.shape[-2]; 1 for a 1-D index)
    Ht_i,            // ceil(H_i / 32)
    Wt_i,            // index tile columns (ceil(index.shape[-1] / 32))
    Ht_s,            // src tile rows per matrix
    Wt_s,            // src tile columns
    H_x,             // x rows per matrix
    Ht_x,            // ceil(H_x / 32)
    Wt_x,            // x tile columns
    D,               // x.size(d): entries are clamped to [0, D - 1]
    dstride_tiles,   // outer: x tiles per unit step along d
    x_units,         // x owner units in total (x tiles << (10 - owner_unit_log2))
    owner_tiles,     // Q: x tiles per virtual owner (>= 2)
    owner_magic,     // ceil(2^32 / Q): floor(g / Q) = mulhu(g, magic) for g < 2^20
    num_owners,      // M: virtual owners = ceil(x_units / Q)
    rounds,          // R = ceil(M / num_cores)
    num_cores,       // N: cores of the rectangle (row-major)
    num_senders,     // S: cores with index tiles (the first S)
    block_tiles,     // sender block extent: index tiles per read block
    idx_slot_bytes,  // L1 bytes per index tile slot (multiple of SLOT_ALIGN_BYTES)
    src_slot_bytes,  // L1 bytes per src tile slot (multiple of SLOT_ALIGN_BYTES)
    recv_records,    // receive buffer capacity per owner RISC in records (whole 16-B granules)
    rect_w,          // rectangle width: core i is (i % rect_w, i / rect_w)
    n_lead,          // leading dims of the walk (<= MAX_LEAD), innermost last
    Wv_i,            // valid columns of the index's last tile column (1..32; < 32: partial_tiles)
    lead,            // MAX_LEAD x {index extent, x stride, src stride} (in matrices)
    read_group_tiles = lead + (3 * MAX_LEAD),  // sender read pipeline: index tiles per transaction-id group
    read_groups_ahead,                         // groups in flight (the trid ring, 1..MAX_TRID)
    slice_unit_rows,  // router slices (R8, scatter_route_route.hpp::slice_of): 0 whole tiles; else tile rows, this many
                      // per tile (fewer tiles than routers on a core: every router still routes)
    region_records,   // fixed regions (ct::fixed; else 0): a region's record capacity (whole 16-B granules)
    recv_regions,     // fixed regions: regions pulled per flush into an owner RISC's receive part
    spill_records,    // fixed regions, touched-only: the spill chunk, before the regions in the part
    core_xy           // rect_w NoC x coords, then the rectangle's NoC y coords
};
}  // namespace common_arg

// The per-core args of every kernel.
namespace core_arg {
enum : uint32_t {
    core_index,  // row-major index of this core in the rectangle
    s_begin,     // first index tile of this sender
    s_count,     // index tiles of this sender (0: no records)
    count
};
}  // namespace core_arg

}  // namespace scatter_route
