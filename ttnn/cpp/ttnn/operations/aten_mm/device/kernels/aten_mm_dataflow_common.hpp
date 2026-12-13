// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_mm dataflow helpers shared by the reader (B windows; A windows when every core reads its own A) and the
// writer (A K-panel injection for the A multicast, Refinement 3): the face-granular K-pad zero-fill plan
// (op_design.md → Dataflow Strategy (R3)) and the A window load.
//
// The fill is face-granular (a tile is 4 row-major 16x16 faces, f0 f1 / f2 f3; KPadTilePlan, built once per
// kernel): the padded tile's bytes that hold valid K are read from DRAM, the bytes that hold only K padding are
// zeroed by a NoC loopback read from the zero page (Noc::async_write_zeros) instead of being read — disjoint
// L1 ranges, all on the read counter, so the window's ONE read barrier covers both (no extra barrier, no extra
// CB handshake, fewer DRAM bytes). K along tile rows (B, stored A^T) splits into contiguous byte runs, so it is
// NoC-only. K along tile columns (A, stored B^T) leaves, when K % 16 != 0, the partial columns of one face pair,
// which the RISC stores to zero after the barrier (<= 8 words per face row).
//
// transpose_a (Refinement 4): the A window load reads the STORED (k, m) tile into the logical slot (m, k) (a_row_page)
// and zeroes its K padding along the stored rows; the compute kernel transposes (bf16) or reads it transposed (fp32).
//
// Panel slice channels (PanelSliceChannels): the resident K-panels the multicasts land in — A along block-rows (writer,
// NoC1, Refinement 3) and B along block-columns (reader, NoC0, Refinement 7b) — travel in slices of whole K windows,
// one Flag channel per slice.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "aten_mm_split_k.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

namespace aten_mm {

// ---- K-padded tile plan ----
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACES_PER_TILE = 4;
constexpr uint32_t TILE_DATUMS = FACES_PER_TILE * FACE_DIM * FACE_DIM;

// Byte layout of the K-padded tile (K tile Kt-1). Offsets are relative to the tile; a zero length is unused.
struct KPadTilePlan {
    uint32_t read_off[2];
    uint32_t read_len[2];  // DRAM -> L1: bytes holding valid K
    uint32_t zero_off[2];
    uint32_t zero_len[2];   // NoC zero: bytes holding only K padding
    uint32_t cpu_face_off;  // partial-column face pair (cpu_face_off, cpu_face_off + 2 faces), or ...
    uint32_t cpu_col_byte;  // ... 0: no RISC stores. Else zero bytes [cpu_col_byte, face_row_bytes) of each face row
    uint32_t face_row_bytes;
};

// k_valid in [1, 31]: valid K positions of the tile. k_along_rows: K runs down the tile's rows (B as stored
// without transpose_b) rather than across its columns (A, B stored transposed).
FORCE_INLINE KPadTilePlan make_k_pad_plan(uint32_t tile_bytes, uint32_t k_valid, bool k_along_rows) {
    const uint32_t face_row_bytes = tile_bytes / (FACES_PER_TILE * FACE_DIM);
    const uint32_t face_bytes = FACE_DIM * face_row_bytes;
    KPadTilePlan p{};
    p.face_row_bytes = face_row_bytes;
    if (k_along_rows) {
        // Valid K = rows [0, k_valid): one contiguous run per face column (f0|f1 above row 16, f2|f3 below).
        const uint32_t top = k_valid <= FACE_DIM;
        const uint32_t r = top ? k_valid : k_valid - FACE_DIM;  // valid rows of the partial face pair
        const uint32_t pair_off = top ? 0 : 2 * face_bytes;     // partial face pair: (f0, f1) or (f2, f3)
        p.read_off[0] = 0;
        p.read_len[0] = pair_off + r * face_row_bytes;  // [all valid faces above] + valid rows of left face
        p.read_off[1] = pair_off + face_bytes;
        p.read_len[1] = r * face_row_bytes;  // valid rows of right face
        p.zero_off[0] = p.read_len[0];
        p.zero_len[0] = face_bytes - r * face_row_bytes;  // left face tail
        p.zero_off[1] = p.read_off[1] + p.read_len[1];
        p.zero_len[1] = tile_bytes - p.zero_off[1];  // right face tail + any face pair below
    } else {
        // Valid K = columns [0, k_valid) of every row: left faces (f0, f2) and right faces (f1, f3).
        if (k_valid <= FACE_DIM) {
            p.read_off[0] = 0;
            p.read_len[0] = face_bytes;  // f0
            p.read_off[1] = 2 * face_bytes;
            p.read_len[1] = face_bytes;  // f2
            p.zero_off[0] = face_bytes;
            p.zero_len[0] = face_bytes;  // f1
            p.zero_off[1] = 3 * face_bytes;
            p.zero_len[1] = face_bytes;  // f3
            p.cpu_face_off = 0;
            p.cpu_col_byte = (k_valid % FACE_DIM) * (face_row_bytes / FACE_DIM);  // 0 when k_valid == 16
        } else {
            p.read_off[0] = 0;
            p.read_len[0] = tile_bytes;  // every face holds valid K
            p.cpu_face_off = face_bytes;
            p.cpu_col_byte = (k_valid - FACE_DIM) * (face_row_bytes / FACE_DIM);
        }
    }
    return p;
}

// Issue the K-padded tile's DRAM reads and NoC zeros (completed by the window's read barrier).
template <typename Accessor>
FORCE_INLINE void read_k_padded_tile(
    const Accessor& acc,
    uint32_t page,
    uint32_t tile_l1,
    const KPadTilePlan& p,
    const Noc& noc,
    const CircularBuffer& cb) {
    // async_write_zeros addresses L1 relative to the CB's write pointer (the window base, or the A panel base).
    const uint32_t cb_write_base = cb.get_write_ptr();
    for (uint32_t s = 0; s < 2; ++s) {
        if (p.read_len[s] != 0) {
            noc_async_read(acc.get_noc_addr(page, p.read_off[s]), tile_l1 + p.read_off[s], p.read_len[s]);
        }
    }
    for (uint32_t s = 0; s < 2; ++s) {
        if (p.zero_len[s] != 0) {
            noc.async_write_zeros(cb, p.zero_len[s], {.offset_bytes = tile_l1 + p.zero_off[s] - cb_write_base});
        }
    }
}

// After the barrier: zero the partial K columns of the plan's face pair (no-op for K along rows / K % 16 == 0).
FORCE_INLINE void zero_k_pad_partial_cols(uint32_t tile_l1, const KPadTilePlan& p) {
    const uint32_t face_bytes = FACE_DIM * p.face_row_bytes;
    const bool half_word = (p.cpu_col_byte & 0x3) != 0;  // odd bfloat16 column: clear the upper half of its word
    const uint32_t first_word_byte = (p.cpu_col_byte + 0x3) & ~0x3u;
    const uint32_t words = (p.face_row_bytes - first_word_byte) >> 2;
    for (uint32_t pair = 0; pair < 2; ++pair) {
        uint32_t row_l1 = tile_l1 + p.cpu_face_off + pair * 2 * face_bytes;
        for (uint32_t r = 0; r < FACE_DIM; ++r, row_l1 += p.face_row_bytes) {
            if (half_word) {
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row_l1 + p.cpu_col_byte) = 0;
            }
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_l1 + first_word_byte);
            for (uint32_t i = 0; i < words; ++i) {
                w[i] = 0;
            }
        }
    }
}

// ---- Window loads ----

// A plan of a stored-transposed A (transpose_a, Refinement 4): the stored tile (k, m) holds K down its rows.
FORCE_INLINE KPadTilePlan make_a_k_pad_plan(uint32_t tile_bytes, uint32_t k_valid, bool transpose_a) {
    return make_k_pad_plan(tile_bytes, k_valid, /*k_along_rows=*/transpose_a);
}

// Stored page of the logical A tile (m_global, k) of a batch group. A is stored (..., M, K) per image, or
// (..., K, M) with transpose_a: tile (img, k, m) at img * Mt * Kt + k * Mt + m, where (img, m) splits m_global per
// image (the batch is folded into M while B is shared; one image per group otherwise). Returns the page of k = k0
// and, in `k_stride`, the page step between consecutive K tiles of the row.
template <uint32_t tensor_k_tiles, bool transpose_a, uint32_t m_tiles_per_image>
FORCE_INLINE uint32_t a_row_page(uint32_t a_group_base_page, uint32_t m_global, uint32_t k0, uint32_t& k_stride) {
    if constexpr (transpose_a) {
        const uint32_t img = m_global / m_tiles_per_image;
        const uint32_t m = m_global - img * m_tiles_per_image;
        k_stride = m_tiles_per_image;
        return a_group_base_page + img * m_tiles_per_image * tensor_k_tiles + k0 * m_tiles_per_image + m;
    } else {
        k_stride = 1;
        return a_group_base_page + m_global * tensor_k_tiles + k0;
    }
}

// Rows [0, rows) (1..31) of the tile at `page` into the same rows at `l1`: rows 0-15 are faces 0 / 1, rows 16-31 faces
// 2 / 3, a face row face_bytes / 16 contiguous bytes, so the rows are two runs (rows <= 16: the first rows of faces 0
// and 1) or three (faces 0-1 whole, then the first rows - 16 rows of faces 2 and 3). The tile's other rows are not
// read: decode's A (M <= 32 rows per image) holds them as tile padding, and they only feed output padding rows.
template <typename Accessor>
FORCE_INLINE void read_tile_top_rows(
    const Accessor& acc, uint32_t page, uint32_t l1, uint32_t tile_bytes, uint32_t rows) {
    const uint32_t face_bytes = tile_bytes / FACES_PER_TILE;
    const uint32_t row_bytes = face_bytes / FACE_DIM;
    if (rows <= FACE_DIM) {
        noc_async_read(acc.get_noc_addr(page, 0), l1, rows * row_bytes);
        noc_async_read(acc.get_noc_addr(page, face_bytes), l1 + face_bytes, rows * row_bytes);
    } else {
        noc_async_read(acc.get_noc_addr(page, 0), l1, 2 * face_bytes);
        noc_async_read(acc.get_noc_addr(page, 2 * face_bytes), l1 + 2 * face_bytes, (rows - FACE_DIM) * row_bytes);
        noc_async_read(acc.get_noc_addr(page, 3 * face_bytes), l1 + 3 * face_bytes, (rows - FACE_DIM) * row_bytes);
    }
}

// A window: rows [m0, m0 + valid_rows) of the block, K tiles [k0, k0 + k_width), landed as STORED tiles at the
// logical slot r * k_chunk_tiles + k (with transpose_a the compute kernel transposes each tile in its own L1). With
// has_k_pad the window's last K tile is K tile Kt-1 and is loaded through the K-pad plan.
// k_rotation (A bank stagger, Refinement 7b): each row's full K tiles are issued starting at tile k_rotation % full_k
// and wrapping (slots unchanged, only the order the reads leave the core): several injectors whose rows start on the
// same DRAM bank (row pages m * Kt with Kt * bm % banks == 0) then read different banks at the same time.
// trim_rows (1..31, decode): only rows [0, trim_rows) of each full K tile are read (read_tile_top_rows); the caller
// zeroed the window's slots once, so the rest of every tile stays zero. 0: whole tiles.
template <
    uint32_t tensor_k_tiles,
    uint32_t k_chunk_tiles,
    bool transpose_a,
    uint32_t m_tiles_per_image,
    typename Accessor>
FORCE_INLINE void load_a_window(
    const Accessor& a_acc,
    uint32_t l1_base,
    uint32_t tile_bytes,
    uint32_t a_group_base_page,
    uint32_t m0,
    uint32_t valid_rows,
    uint32_t k0,
    uint32_t k_width,
    bool has_k_pad,
    const KPadTilePlan& k_pad_plan,
    const Noc& noc,
    const CircularBuffer& cb,
    uint32_t k_rotation = 0,
    uint32_t trim_rows = 0) {
    const uint32_t full_k = k_width - (has_k_pad ? 1 : 0);
    const uint32_t rot = full_k != 0 ? k_rotation % full_k : 0;
    for (uint32_t r = 0; r < valid_rows; ++r) {
        uint32_t k_stride;
        const uint32_t row_page =
            a_row_page<tensor_k_tiles, transpose_a, m_tiles_per_image>(a_group_base_page, m0 + r, k0, k_stride);
        const uint32_t row_l1 = l1_base + r * k_chunk_tiles * tile_bytes;
        if (trim_rows != 0) {
            for (uint32_t k = 0; k < full_k; ++k) {
                read_tile_top_rows(a_acc, row_page + k * k_stride, row_l1 + k * tile_bytes, tile_bytes, trim_rows);
            }
        } else {
            for (uint32_t kk = 0; kk < full_k; ++kk) {
                const uint32_t k = kk + rot < full_k ? kk + rot : kk + rot - full_k;
                noc_async_read_page(row_page + k * k_stride, a_acc, row_l1 + k * tile_bytes);
            }
        }
        if (has_k_pad) {
            read_k_padded_tile(a_acc, row_page + full_k * k_stride, row_l1 + full_k * tile_bytes, k_pad_plan, noc, cb);
        }
    }
}

// A K-panel / window helper: zero the partial K columns of the valid rows of K tile Kt-1 in an A window laid out
// at the nominal stride (slot r * k_chunk_tiles + k); `last_k` is the window's column of K tile Kt-1.
template <uint32_t k_chunk_tiles>
FORCE_INLINE void zero_a_k_pad_partial_cols(
    uint32_t window_l1, uint32_t tile_bytes, uint32_t valid_rows, uint32_t last_k, const KPadTilePlan& p) {
    if (p.cpu_col_byte == 0) {
        return;
    }
    for (uint32_t r = 0; r < valid_rows; ++r) {
        zero_k_pad_partial_cols(window_l1 + (r * k_chunk_tiles + last_k) * tile_bytes, p);
    }
}

// ---- The A K-panel the A multicast delivers ----

// The A K-panel as laid out in cb_a_chunk (shared by the writer's injector and, on the 2D map, the reader that reads it
// on NoC0): num_k_chunks windows of bm x k_chunk_tiles (slot r * k_chunk_tiles + k within a window). It travels in
// `num_slices` slices; slice s covers units [first(s), first(s + 1)) (a_slice_first_window) of the panel, where a unit
// is one K window (unit_rows = 0: compute consumes the panel window by window) or unit_rows rows of the whole-K window
// (unit_rows > 0, the 2D map's row-sliced panel, num_k_chunks = 1: compute consumes it chunk of rows by chunk of
// rows). Rows past the tensor are never read (their slots stay stale and only feed output rows the writer skips).
template <
    uint32_t tensor_k_tiles,
    uint32_t k_chunk_tiles,
    uint32_t bm,
    bool transpose_a,
    uint32_t m_tiles_per_image,
    uint32_t num_slices,
    uint32_t unit_rows,
    typename Accessor>
struct APanel {
    static constexpr uint32_t window_tiles = bm * k_chunk_tiles;
    const Accessor& acc;
    uint32_t l1;  // the panel's base (cb_a_chunk's first slot)
    uint32_t tile_bytes;
    uint32_t group_base_page;
    uint32_t m0;
    uint32_t valid_rows;
    uint32_t k_tile_begin;
    uint32_t num_k_chunks;
    uint32_t last_k_chunk_tiles;
    bool core_holds_k_pad;  // the core's K range ends at K tile Kt-1 and K % 32 != 0
    KPadTilePlan plan;
    uint32_t issue_rotation;  // A bank stagger (0: in order)

    uint32_t units() const { return unit_rows != 0 ? bm / unit_rows : num_k_chunks; }
    uint32_t unit_tiles() const { return unit_rows != 0 ? unit_rows * k_chunk_tiles : window_tiles; }
    uint32_t first_unit(uint32_t slice) const { return a_slice_first_window<num_slices>(slice, units()); }
    uint32_t first_tile(uint32_t slice) const { return first_unit(slice) * unit_tiles(); }
    // Tiles of slice `slice` (0 when the panel has fewer units than slices).
    uint32_t tiles(uint32_t slice) const { return first_tile(slice + 1) - first_tile(slice); }
    uint32_t slice_l1(uint32_t slice) const { return l1 + first_tile(slice) * tile_bytes; }
    // Valid rows [r0, r0 + n) of a row slice.
    uint32_t row0(uint32_t slice) const { return first_unit(slice) * unit_rows; }
    uint32_t valid_slice_rows(uint32_t slice) const {
        const uint32_t r0 = row0(slice), r1 = first_unit(slice + 1) * unit_rows;
        return r0 >= valid_rows ? 0 : (r1 < valid_rows ? r1 : valid_rows) - r0;
    }
    // The slice holds K tile Kt-1 (row slices: every one; window slices: the one with the last window).
    bool holds_k_pad(uint32_t slice) const {
        return core_holds_k_pad && (unit_rows != 0 || first_unit(slice + 1) == num_k_chunks);
    }

    // Issue the slice's DRAM reads (and the K-pad tiles' NoC zeros) on `noc`.
    void read(uint32_t slice, const Noc& noc, const CircularBuffer& cb) const {
        if constexpr (unit_rows != 0) {
            const uint32_t r0 = row0(slice);
            load_a_window<tensor_k_tiles, k_chunk_tiles, transpose_a, m_tiles_per_image>(
                acc,
                l1 + r0 * k_chunk_tiles * tile_bytes,
                tile_bytes,
                group_base_page,
                m0 + r0,
                valid_slice_rows(slice),
                k_tile_begin,
                last_k_chunk_tiles,
                core_holds_k_pad,
                plan,
                noc,
                cb,
                issue_rotation);
        } else {
            for (uint32_t chunk = first_unit(slice); chunk < first_unit(slice + 1); ++chunk) {
                const bool last_chunk = chunk == num_k_chunks - 1;
                load_a_window<tensor_k_tiles, k_chunk_tiles, transpose_a, m_tiles_per_image>(
                    acc,
                    l1 + chunk * window_tiles * tile_bytes,
                    tile_bytes,
                    group_base_page,
                    m0,
                    valid_rows,
                    k_tile_begin + chunk * k_chunk_tiles,
                    last_chunk ? last_k_chunk_tiles : k_chunk_tiles,
                    core_holds_k_pad && last_chunk,
                    plan,
                    noc,
                    cb,
                    issue_rotation);
            }
        }
    }

    // After a full read barrier: the RISC's share of the K-pad fill (partial K columns) of a slice that holds it.
    void fix_k_pad(uint32_t slice) const {
        if constexpr (unit_rows != 0) {
            zero_a_k_pad_partial_cols<k_chunk_tiles>(
                l1 + row0(slice) * k_chunk_tiles * tile_bytes,
                tile_bytes,
                valid_slice_rows(slice),
                last_k_chunk_tiles - 1,
                plan);
        } else {
            zero_a_k_pad_partial_cols<k_chunk_tiles>(
                l1 + (num_k_chunks - 1) * window_tiles * tile_bytes,
                tile_bytes,
                valid_rows,
                last_k_chunk_tiles - 1,
                plan);
        }
    }
};

// ---- Panel slice channels ----

// The panel slices' channels: slice s travels on the s-th of N Flag channels the host attached back to back from one
// prefix's offsets (`a_mcast`: the A panel along block-rows, writer; `b_mcast`: the B panel along block-columns,
// reader; each channel a fixed-sender ttnn.Mcast of the same groups). N = 0: no multicast (nothing instantiated).
// Helper bypass (ergonomics, not capability): McastArgs decodes ONE channel; N channels are N decoders chained by
// their next-offset methods, indexed at runtime here.
template <uint32_t CT, uint32_t RT, uint32_t N>
struct PanelSliceChannels {
    using Head = dataflow_kernel_lib::McastArgs<CT, RT>;
    using Next = PanelSliceChannels<Head::next_compile_time_args_offset(), Head::next_runtime_args_offset(), N - 1>;
    // Multicast [l1, l1 + bytes) into the same address of the group's cores on channel `slice`. The resident panels'
    // slots are single-use and never rewritten after their send, and the channel's flag has one writer: no source guard
    // (CallerManaged). A ring slot that is rewritten (the streamed rows, Refinement 7c) passes Guard: the send returns
    // once its source has been read out, so the next DRAM read into the slot cannot overtake it.
    template <dataflow_kernel_lib::SourceL1Guard guard = dataflow_kernel_lib::SourceL1Guard::CallerManaged>
    static void send(uint32_t slice, const Noc& noc, uint32_t l1, uint32_t bytes) {
        if (slice == 0) {
            constexpr Head channel{};
            channel.sender(noc).template send<guard>(l1, l1, bytes);
        } else {
            Next::template send<guard>(slice - 1, noc, l1, bytes);
        }
    }
    static void receive(uint32_t slice, const Noc& noc) {
        if (slice == 0) {
            constexpr Head channel{};
            channel.receiver(noc).receive();
        } else {
            Next::receive(slice - 1, noc);
        }
    }
    // This core is slice `slice`'s sender (one injector per slice: the channels' fixed senders differ).
    static bool can_send(uint32_t slice) {
        if (slice == 0) {
            constexpr Head channel{};
            return channel.can_send();
        }
        return Next::can_send(slice - 1);
    }
};
template <uint32_t CT, uint32_t RT>
struct PanelSliceChannels<CT, RT, 0> {
    template <dataflow_kernel_lib::SourceL1Guard guard = dataflow_kernel_lib::SourceL1Guard::CallerManaged>
    static void send(uint32_t, const Noc&, uint32_t, uint32_t) {}
    static void receive(uint32_t, const Noc&) {}
    static bool can_send(uint32_t) { return false; }
};

// ---- Ring slot channels with rotating senders (the 1D A ring) ----

// N ring slots, slot s on the s-th of N channels the host attached back to back (as PanelSliceChannels), window g in
// slot g % N, round g / N: should_send(slot, round) says whether this core sends it (a fixed sender per slot: every
// round of its slot; a rotating one: its rounds), receive(slot, round) acks the round's sender and waits for its data.
template <uint32_t CT, uint32_t RT, uint32_t N>
struct RingChannels {
    using Head = dataflow_kernel_lib::McastArgs<CT, RT>;
    using Next = RingChannels<Head::next_compile_time_args_offset(), Head::next_runtime_args_offset(), N - 1>;
    static bool should_send(uint32_t slot, uint32_t round) {
        if (slot == 0) {
            constexpr Head channel{};
            return channel.should_send(round);
        }
        return Next::should_send(slot - 1, round);
    }
    // Guard: the send returns once its source has been read out (the slot is rewritten N windows later).
    static void send(uint32_t slot, const Noc& noc, uint32_t l1, uint32_t bytes) {
        if (slot == 0) {
            constexpr Head channel{};
            channel.sender(noc).template send<dataflow_kernel_lib::SourceL1Guard::Guard>(l1, l1, bytes);
        } else {
            Next::send(slot - 1, noc, l1, bytes);
        }
    }
    static void receive(uint32_t slot, uint32_t round, const Noc& noc) {
        if (slot == 0) {
            constexpr Head channel{};
            channel.receiver(noc).receive(round);
        } else {
            Next::receive(slot - 1, round, noc);
        }
    }
};
template <uint32_t CT, uint32_t RT>
struct RingChannels<CT, RT, 0> {
    static bool should_send(uint32_t, uint32_t) { return false; }
    static void send(uint32_t, const Noc&, uint32_t, uint32_t) {}
    static void receive(uint32_t, uint32_t, const Noc&) {}
};

}  // namespace aten_mm
