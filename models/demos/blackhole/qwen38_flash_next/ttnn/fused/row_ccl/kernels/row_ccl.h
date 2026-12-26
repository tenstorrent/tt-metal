// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Row collectives on the TP4 line: one hub core per device moves only rows 0 .. rows - 1 (rows <= 16) of each bf16
// tile, over the 1D fabric from inside the program (gr_fold's LineSender: BRISC forward, NCRISC backward).
//
// Packed row: tile t's rows are two runs of rows x 32 bytes (faces 0 and 1, tile bytes 0 and face1_offset); the packed
// row keeps them at packed_tile_bytes t and packed_tile_bytes t + piece_bytes, piece_bytes = rows x 32 rounded up to
// 64, so every NoC transfer starts 64-byte aligned on both sides.
//
// Persistent state (created once per mesh, same addresses on every device, shared by the gather and the
// reduce-scatter): a slot buffer of two parity halves x line_devices slots, each slot sized for rows_max rows (a
// compile-time arg) whatever a call's row count (calls of either kind and any row count share it, so the halves never
// move), two data counters (one per parity) and a call counter. A slot travels as packets of at most packet_bytes whose
// increments add up to packet_slots per call, so call s uses parity s & 1 and waits until its parity's counter reaches
// (line_devices - 1) * packet_slots * (s / 2 + 1) whatever the kind and row count. No counter is ever reset: a peer
// cannot send call s + 2 before it has this device's call s + 1 row, which is sent only after call s is finished here.

#pragma once

#include "../../gr_fold/kernels/transport_phase.h"

constexpr uint32_t face_row_bytes = 32;
constexpr uint32_t fixed_runtime_args = 7;  // before the fabric connection
constexpr uint32_t packet_bytes = 2560;     // one slot of the one-row form
constexpr uint32_t packet_slots = 2;        // counter increments per slot and call

constexpr uint32_t piece_bytes(uint32_t rows) { return (rows * face_row_bytes + 63) / 64 * 64; }
constexpr uint32_t packed_tile_bytes(uint32_t rows) { return 2 * piece_bytes(rows); }
constexpr uint32_t slot_extra = 64;  // past a slot's packed rows, for every four of them (ttnn/fused/gr_span)
constexpr uint32_t slot_stride_bytes(uint32_t tiles, uint32_t rows_max) {
    return tiles * packed_tile_bytes(rows_max) + slot_extra * ((rows_max + 3) / 4);
}

struct RowCclArgs {
    uint32_t rank;
    uint32_t in_addr;
    uint32_t out_addr;
    uint32_t slots_addr;
    uint32_t data_addr[2];
    uint32_t seq_addr;

    FORCE_INLINE void load() {
        rank = get_arg_val<uint32_t>(0);
        in_addr = get_arg_val<uint32_t>(1);
        out_addr = get_arg_val<uint32_t>(2);
        slots_addr = get_arg_val<uint32_t>(3);
        data_addr[0] = get_arg_val<uint32_t>(4);
        data_addr[1] = get_arg_val<uint32_t>(5);
        seq_addr = get_arg_val<uint32_t>(6);
    }
};

FORCE_INLINE uint32_t read_call_counter(uint32_t seq_addr) {
    invalidate_l1_cache();
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(seq_addr);
}

FORCE_INLINE void write_call_counter(uint32_t seq_addr, uint32_t value) {
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(seq_addr) = value;
}

template <uint32_t line_devices>
FORCE_INLINE void wait_peers(uint32_t data_addr, uint32_t call) {
    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_addr), (line_devices - 1) * packet_slots * (call / 2 + 1));
}

// Rows 0 .. rows - 1 of pages [first, first + tiles) of `src` into the packed row at L1 `dst`; the caller barriers.
template <uint32_t rows, typename Accessor>
FORCE_INLINE void read_rows(const Accessor& src, uint32_t first, uint32_t tiles, uint32_t face1_offset, uint32_t dst) {
    constexpr uint32_t packed = packed_tile_bytes(rows), piece = piece_bytes(rows), bytes = rows * face_row_bytes;
    for (uint32_t t = 0; t < tiles; ++t) {
        noc_async_read(src.get_noc_addr(first + t, 0), dst + t * packed, bytes);
        noc_async_read(src.get_noc_addr(first + t, face1_offset), dst + t * packed + piece, bytes);
    }
}

// read_rows, landed.
template <uint32_t rows, typename Accessor>
FORCE_INLINE void pack_row(const Accessor& src, uint32_t first, uint32_t tiles, uint32_t face1_offset, uint32_t dst) {
    read_rows<rows>(src, first, tiles, face1_offset, dst);
    noc_async_read_barrier();
}

// The packed row at L1 `src` into rows 0 .. rows - 1 of pages [first, first + tiles) of `dst`; the caller barriers.
template <uint32_t rows, typename Accessor>
FORCE_INLINE void unpack_row(uint32_t src, const Accessor& dst, uint32_t first, uint32_t tiles, uint32_t face1_offset) {
    constexpr uint32_t packed = packed_tile_bytes(rows), piece = piece_bytes(rows), bytes = rows * face_row_bytes;
    for (uint32_t t = 0; t < tiles; ++t) {
        noc_async_write(src + t * packed, dst.get_noc_addr(first + t, 0), bytes);
        noc_async_write(src + t * packed + piece, dst.get_noc_addr(first + t, face1_offset), bytes);
    }
}

// Packets of `bytes` at L1 `src` into the same-address slot `dst` of the peer `hops` away along this RISC's
// direction, raising that peer's `data_addr` counter by packet_slots in all.
FORCE_INLINE void send_unicast(
    LineSender& line, uint32_t src, uint32_t bytes, uint32_t dst, uint32_t data_addr, uint32_t hops) {
    const uint32_t packets = (bytes + packet_bytes - 1) / packet_bytes;
    for (uint32_t p = 0; p < packets; ++p) {
        const uint32_t offset = p * packet_bytes;
        const uint32_t size = bytes - offset < packet_bytes ? bytes - offset : packet_bytes;
        const uint32_t increment = p + 1 == packets ? packet_slots - p : 1;
        noc_async_writes_flushed();
        fabric_unicast_noc_fused_unicast_with_atomic_inc(
            &line.connection,
            line.header,
            src + offset,
            size,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(my_x[0], my_y[0], dst + offset, 0),
                safe_get_noc_addr(my_x[0], my_y[0], data_addr, 0),
                increment,
                true},
            static_cast<uint8_t>(hops));
    }
}

// The packets to every peer along this RISC's direction (line.range of them).
FORCE_INLINE void send_multicast(LineSender& line, uint32_t src, uint32_t bytes, uint32_t dst, uint32_t data_addr) {
    const uint32_t packets = (bytes + packet_bytes - 1) / packet_bytes;
    for (uint32_t p = 0; p < packets; ++p) {
        const uint32_t offset = p * packet_bytes;
        const uint32_t size = bytes - offset < packet_bytes ? bytes - offset : packet_bytes;
        const uint32_t increment = p + 1 == packets ? packet_slots - p : 1;
        noc_async_writes_flushed();
        fabric_multicast_noc_fused_unicast_with_atomic_inc(
            &line.connection,
            line.header,
            src + offset,
            size,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(my_x[0], my_y[0], dst + offset, 0),
                safe_get_noc_addr(my_x[0], my_y[0], data_addr, 0),
                increment,
                true},
            1,
            static_cast<uint8_t>(line.range));
    }
}

// One device's `bytes` of a round to every peer along this RISC's direction as at most packet_slots packets whose
// increments add up to packet_slots (send_multicast with a compile-time size and larger packets).
template <uint32_t bytes>
FORCE_INLINE void multicast_packets(LineSender& line, uint32_t src, uint32_t dst, uint32_t data_addr) {
    constexpr uint32_t packets = bytes > packet_bytes ? 2 : 1;
    constexpr uint32_t size = bytes / packets;
    static_assert(size * packets == bytes && size % 16 == 0 && packets <= packet_slots && size <= 4096);
    for (uint32_t p = 0; p < packets; ++p) {
        noc_async_writes_flushed();
        fabric_multicast_noc_fused_unicast_with_atomic_inc(
            &line.connection,
            line.header,
            src + p * size,
            size,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(my_x[0], my_y[0], dst + p * size, 0),
                safe_get_noc_addr(my_x[0], my_y[0], data_addr, 0),
                packet_slots / packets,
                true},
            1,
            static_cast<uint8_t>(line.range));
    }
}
