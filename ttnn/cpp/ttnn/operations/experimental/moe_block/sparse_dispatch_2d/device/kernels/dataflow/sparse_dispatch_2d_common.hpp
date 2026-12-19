// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The sparse 2D dispatch's shared kernel constants and span helpers. The mesh constants come in as named compile-time
// args (sparse_dispatch_2d_names.hpp):
//   mesh_rows, mesh_columns    mesh rows / columns
//   rows_per_chip              own rows a chip
//   x_hops, y_hops         longest arm for each axis
//   route_words                route words per own row (1: mask | order << 16 | link << 17;
//                              2: mask, order | link << 1)
//   wrap_x, wrap_y             0 / 1: the axis is a ring
// The two compact ring tables precede the tensor accessors in the positional arguments.
//
// Manifest entries are 16 bytes: word 0 = slot, hops left, order (or END and phase), word 1 = the
// destination mask (sparse_dispatch_2d_layout.hpp has the fields). A port core's semaphore words (`words`, 16 B apart):
// the rings' three entry counters, then the neighbour fence's ready word.

#pragma once

#include <array>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_layout.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_names.hpp"

namespace sparse_dispatch {

namespace lay = sparse_dispatch_2d_layout;

constexpr uint32_t x_hops = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kXHops);
constexpr uint32_t y_hops = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kYHops);
constexpr uint32_t R = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMeshRows);
constexpr uint32_t C = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMeshColumns);
constexpr uint32_t S = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRowsPerChip);
constexpr bool WRAP_X = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWrapX) != 0;
constexpr bool WRAP_Y = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWrapY) != 0;
namespace relay = lay::relay;
namespace codec = lay::codec;
constexpr uint32_t enc_rows = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWaves);
constexpr bool staged = enc_rows != 0;
constexpr uint32_t prefix = S - enc_rows * relay::kWorkers;
constexpr uint32_t pieces = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kPieces);
constexpr uint32_t groups = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kGroupsPerPiece);
constexpr uint32_t piece_size = groups * codec::kGroupBytes;
constexpr uint32_t wire = codec::wire_bytes(groups);
constexpr uint32_t piece_tiles = codec::tiles(groups);
constexpr uint32_t landing_stride = piece_tiles * codec::kBfpTile;
constexpr uint32_t raw_stride = piece_tiles * codec::kTileBytes;
constexpr uint32_t worker_pages = enc_rows * R * C;
constexpr uint32_t worker_x = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWorkerX);
constexpr uint32_t worker_y = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWorkerY);
static_assert(
    prefix > 0 && enc_rows <= codec::kMaxWaves && worker_pages <= codec::kMaxPages && wire <= NOC_MAX_BURST_SIZE);

// Every hop uses the same split between direct DRAM rows and staged BFP8 rows.
constexpr bool is_encoded(uint32_t slot) { return staged && slot % S >= prefix; }

constexpr uint32_t relay_sem = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRelaySem);
constexpr uint32_t relay_read_sem = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRelayReadSem);
constexpr uint32_t wave_sem = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWaveSem);
constexpr uint32_t wave_read_sem = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWaveReadSem);

// One semaphore per owner wave in the first two contiguous worker columns.
FORCE_INLINE uint64_t wave_counter(uint32_t wave) {
    return get_noc_addr(worker_x + wave / relay::kHeight, worker_y + wave % relay::kHeight, get_semaphore(wave_sem));
}

// Encoder and destination use the same worker permutation. Each worker holds only
// complete waves of the suffix, one landing page per (source chip, wave, piece).
FORCE_INLINE uint64_t packet_address(uint32_t base, uint32_t slot, bool local, uint32_t piece) {
    const uint32_t t = slot % S - prefix;
    const uint32_t worker = t % relay::kWorkers;
    const uint32_t x = relay::x(worker);
    const uint32_t wave = t / relay::kWorkers;
    // Owner pages immediately follow the landing pages in the same arena.
    const uint32_t page = (local ? worker_pages : (slot / S) * enc_rows) + wave;
    return get_noc_addr(
        worker_x + relay::virtual_x_offset(x),
        worker_y + relay::y(worker),
        base + (page * pieces + piece) * landing_stride);
}
// The mesh launches a single merged program with the same semaphore offsets on every chip.
FORCE_INLINE uint64_t relay_counter() { return get_noc_addr(worker_x, worker_y, get_semaphore(relay_sem)); }

FORCE_INLINE uint32_t poll_counter() {
    noc_async_read_barrier();
    invalidate_l1_cache();
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(relay_read_sem));
}

// Each packet arrives through four independently ordered 16-byte NoC streams.
// The final bytes are BFP8_b mantissas. The packer always encodes zero
// magnitude with a clear sign, so 0x80 cannot occur in a complete packet.
constexpr uint32_t kEmptyWord = 0x80808080u;
FORCE_INLINE volatile tt_l1_ptr uint32_t* last_words(uint32_t src) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + wire - 64 + 12);
}
FORCE_INLINE bool complete_piece(uint32_t src) {
    auto* p = last_words(src);
    return p[0] != kEmptyWord && p[4] != kEmptyWord && p[8] != kEmptyWord && p[12] != kEmptyWord;
}

// A port core of another chip only (one program for the mesh, common/chip_program.hpp): the reader's direction arg
// or the sender's ready x is this, and the kernel returns.
constexpr uint32_t IDLE_PORT = lay::kIdlePort;

// ring spans by the destination mask rotated to the position (a ring looks the same from every chip: 2^n x 2 bytes, not
// n x 2^n x 2, which an 8-ring would put at 4 KB of the RISC's local memory); a line's span needs no table
template <uint32_t size>
constexpr auto read_ring(uint32_t offset) {
    std::array<uint8_t, size> table{};
    for (uint32_t i = 0; i < size; ++i) {
        table[i] = kernel_compile_time_args[offset + i];
    }
    return table;
}
constexpr auto XRING = read_ring<WRAP_X ? (2u << C) : 1>(0);
constexpr auto YRING = read_ring<WRAP_Y ? (2u << R) : 1>(XRING.size());
constexpr uint32_t accessor_offset = XRING.size() + YRING.size();
constexpr uint32_t END = lay::kEndBit;
constexpr uint32_t SKIP = lay::kSkipBit;
constexpr uint32_t META_WORDS = lay::kEntryWords;
constexpr uint32_t SEM_STRIDE = 16;  // bytes between the semaphore words
constexpr uint32_t READY_SEM = 3;    // the fence's ready word (after the three ring counters)

constexpr uint32_t RW = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRouteWords);
FORCE_INLINE uint32_t route_mask(const uint32_t* w, uint32_t t) {
    return RW == 2 ? w[2 * t] : lay::kMaskInWord.get(w[t]);
}
FORCE_INLINE uint32_t route_flags(const uint32_t* w, uint32_t t) {
    return RW == 2 ? w[2 * t + 1] : lay::kFlagsInWord.get(w[t]);
}
FORCE_INLINE uint32_t tie_of(uint32_t t) { return ((t * lay::kHashMultiplier) >> lay::kRingTieBit) & 1; }
// hops forward / backward (lay::span_byte) from pos covering mask m's set positions (pos itself ignored)
template <uint32_t n, bool wrap>
FORCE_INLINE uint32_t span_of(const uint8_t* ring, uint32_t pos, uint32_t m, uint32_t t) {
    m &= ~(1u << pos) & ((1u << n) - 1);
    if (m == 0) {
        return 0;
    }
    if constexpr (wrap) {
        return ring[(((m >> pos) | (m << (n - pos))) & ((1u << n) - 1)) * 2 + tie_of(t)];
    } else {
        const uint32_t hi = 31 - __builtin_clz(m), lo = __builtin_ctz(m);
        return lay::span_byte(hi > pos ? hi - pos : 0, lo < pos ? pos - lo : 0);
    }
}
FORCE_INLINE uint32_t xspan(uint32_t pos, uint32_t cm, uint32_t t) {
    return span_of<C, WRAP_X>(XRING.data(), pos, cm, t);
}
FORCE_INLINE uint32_t yspan(uint32_t pos, uint32_t rm, uint32_t t) {
    return span_of<R, WRAP_Y>(YRING.data(), pos, rm, t);
}
// columns holding a destination (any row)
FORCE_INLINE uint32_t cols_of(uint32_t m) {
    uint32_t cm = 0;
    for (uint32_t r = 0; r < R; ++r) {
        cm |= (m >> (r * C)) & ((1u << C) - 1);
    }
    return cm;
}
// rows holding a destination (any column)
FORCE_INLINE uint32_t rows_of(uint32_t m) {
    uint32_t rm = 0;
    for (uint32_t r = 0; r < R; ++r) {
        rm |= (((m >> (r * C)) & ((1u << C) - 1)) != 0) << r;
    }
    return rm;
}
// destinations in column c, as a row mask
FORCE_INLINE uint32_t rows_in_col(uint32_t m, uint32_t c) {
    uint32_t rm = 0;
    for (uint32_t r = 0; r < R; ++r) {
        rm |= ((m >> (r * C + c)) & 1) << r;
    }
    return rm;
}
// destinations in row r, as a column mask
FORCE_INLINE uint32_t cols_in_row(uint32_t m, uint32_t r) { return (m >> (r * C)) & ((1u << C) - 1); }

// The reader (own rows) and the sender (what the next chip does with a row) must compute the same spans, or the tree
// breaks: both go through these two.
// the span of a row's first leg along an axis from chip (r, c): over every column (or row) holding a destination
FORCE_INLINE uint32_t first_leg_span(bool axis_x, uint32_t r, uint32_t c, uint32_t m, uint32_t t) {
    return axis_x ? xspan(c, cols_of(m), t) : yspan(r, rows_of(m), t);
}
// the span of a row's turn at chip (r, c) into an axis: over the destinations in the chip's own row (or column)
FORCE_INLINE uint32_t turn_span(bool into_x, uint32_t r, uint32_t c, uint32_t m, uint32_t t) {
    return into_x ? xspan(c, cols_in_row(m, r), t) : yspan(r, rows_in_col(m, c), t);
}

}  // namespace sparse_dispatch
