// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Dataflow helpers shared by the gdn_decode_step reader/writer kernels.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/debug/assert.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

namespace gdn_step_df {

template <typename Accessor>
inline void read_tiles_at(
    const Accessor& acc, DataflowBuffer& dfb, Noc& noc, uint32_t first_page, uint32_t count, uint32_t dst_tile) {
    const uint32_t entry = dfb.get_entry_size();
    for (uint32_t t = 0; t < count; ++t) {
        noc.async_read(acc, dfb, entry, {.page_id = first_page + t}, {.offset_bytes = (dst_tile + t) * entry});
    }
}

template <typename Accessor>
inline void read_tiles(const Accessor& acc, DataflowBuffer& dfb, Noc& noc, uint32_t first_page, uint32_t count) {
    dfb.reserve_back(count);
    read_tiles_at(acc, dfb, noc, first_page, count, 0);
    noc.async_read_barrier();
    dfb.push_back(count);
}

FORCE_INLINE uint32_t tile_elem_index(uint32_t row, uint32_t col) {
    // 32x32 tile stored as four 16x16 faces: f0 (r<16,c<16), f1 (r<16,c>=16), f2, f3
    return ((row < 16 ? 0u : 2u) + (col < 16 ? 0u : 1u)) * 256u + (row & 15u) * 16u + (col & 15u);
}

// Broadcast one fp32 value over a whole fp32 tile in `dfb` (slot must be reserved; lock covers 1 entry).
inline void fill_scalar_tile(DataflowBuffer& dfb, uint32_t value) {
    auto lock = dfb.scoped_write_lock(1);
    auto p32 = lock.template get_ptr<volatile uint32_t>();
    for (uint32_t i = 0; i < 1024; ++i) {
        p32[i] = value;
    }
}

// Read tile `page` of a tensor and return element (row 0, col) as fp32 bits (bf16 source is widened).
template <bool src_fp32, typename Accessor>
FORCE_INLINE uint32_t
load_tile_scalar(const Accessor& acc, DataflowBuffer& staging, Noc& noc, uint32_t page, uint32_t col) {
    constexpr uint32_t src_bytes = src_fp32 ? 4096 : 2048;
    noc.async_read(acc, staging, src_bytes, {.page_id = page}, {.offset_bytes = 0});
    noc.async_read_barrier();
    auto lock = staging.scoped_write_lock(1);
    const uint32_t idx = tile_elem_index(0, col);
    if constexpr (src_fp32) {
        auto p = lock.template get_ptr<volatile uint32_t>();
        return p[idx];
    } else {
        auto p16 = lock.template get_ptr<volatile uint16_t>();
        return static_cast<uint32_t>(p16[idx]) << 16;
    }
}

// Read tile 0 of a [.., H]-wide tensor and broadcast element (row 0, col) over an fp32 tile pushed into `dfb`.
template <bool src_fp32, typename Accessor>
inline void load_head_scalar(const Accessor& acc, DataflowBuffer& dfb, Noc& noc, uint32_t col) {
    dfb.reserve_back(1);
    const uint32_t value = load_tile_scalar<src_fp32>(acc, dfb, noc, 0, col);
    fill_scalar_tile(dfb, value);
    dfb.push_back(1);
}

// ---- row-0-only transfers: a 32x32 tile stores row 0 as two 32-byte face rows at byte offsets 0 and entry/4.
// Only the token row matters for the decode inputs, so moving 64 B instead of a whole tile cuts the per-core
// traffic ~30x. Tiles are zero-filled first so the untouched rows are finite (they are masked, not ignored).
template <typename Accessor>
inline void read_row0_at(const Accessor& acc, DataflowBuffer& dfb, Noc& noc, uint32_t page, uint32_t dst_tile) {
    const uint32_t entry = dfb.get_entry_size();
    const uint32_t seg = entry / 64;  // bytes of one face row: 32 for bf16, 64 for fp32
    const uint32_t base = dst_tile * entry;
    noc.async_read(acc, dfb, seg, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = base});
    noc.async_read(acc, dfb, seg, {.page_id = page, .offset_bytes = entry / 4}, {.offset_bytes = base + entry / 4});
}

// state_page_idx ([2*Nv, >= B] ROW_MAJOR, one page per row): issue the reads of value head h's two pages, row h (state
// pages) and row Nv + h (conv_hist pages), into `dfb` (2 entries, reserved and never pushed). The caller's next read
// barrier completes them.
template <typename Accessor>
inline void read_state_page_idx(const Accessor& acc, DataflowBuffer& dfb, Noc& noc, uint32_t h, uint32_t Nv) {
    dfb.reserve_back(2);
    const uint32_t entry = dfb.get_entry_size();
    noc.async_read(acc, dfb, entry, {.page_id = h}, {.offset_bytes = 0});
    noc.async_read(acc, dfb, entry, {.page_id = Nv + h}, {.offset_bytes = entry});
}

// Head h's first page for batch row b: which = 0 -> state (fp32 tiles), which = 1 -> conv_hist (bf16 tiles).
inline uint32_t state_page_idx_at(DataflowBuffer& dfb, uint32_t which, uint32_t b) {
    auto lock = dfb.scoped_write_lock(2);
    auto p = lock.template get_ptr<volatile uint32_t>();
    return p[which * (dfb.get_entry_size() / 4) + b];
}

// An accessor of the same type as the interleaved accessor `a` (same memory and page size, validated on the host) at
// the base address of another binding, so a second pool reuses the first pool's read / write code instead of
// instantiating it again (kernel size is paid on every launch). The interleaved accessor ignores the spec object; the
// other binding is noted as read and written for op-to-op R/W inference.
template <typename Acc, typename Token>
inline Acc same_layout_accessor(const Acc& a, Token token) {
    const auto other = TensorAccessor(token);
    tt_buf_rw::note_read_write<std::decay_t<decltype(other)>::DSpec::binding_id>();
    return Acc(
        typename Acc::DSpec{}, tensor_accessor::detail::TransferAccess::bank_base(other), a.get_aligned_page_size());
}

// Whether the run [page, page + count) lies inside one pool of a page space of pages_total pages: pages [0, pages_a)
// are pool a's and the rest pool b's, or with pages_a 0 there is one pool. Page indices come from device tensors that
// the host cannot validate, so the kernels ASSERT this on every indexed run (compiled in only with the watcher or
// lightweight kernel asserts).
inline bool page_run_in_one_pool(uint32_t page, uint32_t count, uint32_t pages_a, uint32_t pages_total) {
    const uint32_t end = page + count;
    return end >= page && end <= pages_total && (pages_a == 0 || page >= pages_a || end <= pages_a);
}

// Two-pool page space: pages [0, pages_a) are pool a's, pages from pages_a on are pool b's (page - pages_a). A run of
// pages never straddles the two (the caller's contract, see page_run_in_one_pool). With two_pools false only pool a
// exists and the code is the plain single-pool read.
template <bool two_pools, typename Acc>
inline void read_tiles_at_2(
    const Acc& a,
    const Acc& b,
    uint32_t pages_a,
    DataflowBuffer& dfb,
    Noc& noc,
    uint32_t page,
    uint32_t count,
    uint32_t dst_tile) {
    if constexpr (two_pools) {
        const bool in_b = page >= pages_a;
        read_tiles_at(in_b ? b : a, dfb, noc, in_b ? page - pages_a : page, count, dst_tile);
    } else {
        read_tiles_at(a, dfb, noc, page, count, dst_tile);
    }
}

template <bool two_pools, typename Acc>
inline void read_tiles_2(
    const Acc& a, const Acc& b, uint32_t pages_a, DataflowBuffer& dfb, Noc& noc, uint32_t page, uint32_t count) {
    dfb.reserve_back(count);
    read_tiles_at_2<two_pools>(a, b, pages_a, dfb, noc, page, count, 0);
    noc.async_read_barrier();
    dfb.push_back(count);
}

inline void zero_reserved(DataflowBuffer& dfb, Noc& noc, uint32_t tiles) {
    noc.async_write_zeros(dfb, tiles * dfb.get_entry_size());
    noc.write_zeros_l1_barrier();
}

// Copy row `src_row` of source tile `page` into row `dst_row` of tile `dst_tile` (two face-row segments). Source and
// destination rows must have the same parity so both segments keep their 64 B alignment class.
template <typename Accessor>
inline void pack_row_from_row(
    const Accessor& acc,
    DataflowBuffer& dfb,
    Noc& noc,
    uint32_t page,
    uint32_t src_row,
    uint32_t dst_tile,
    uint32_t dst_row) {
    const uint32_t entry = dfb.get_entry_size();
    const uint32_t seg = entry / 64;    // one face row: 32 B for bf16
    const uint32_t esz = entry / 1024;  // bytes per element
    const uint32_t base = dst_tile * entry;
    noc.async_read(
        acc,
        dfb,
        seg,
        {.page_id = page, .offset_bytes = tile_elem_index(src_row, 0) * esz},
        {.offset_bytes = base + tile_elem_index(dst_row, 0) * esz});
    noc.async_read(
        acc,
        dfb,
        seg,
        {.page_id = page, .offset_bytes = tile_elem_index(src_row, 16) * esz},
        {.offset_bytes = base + tile_elem_index(dst_row, 16) * esz});
}

// Copy one packed row within a tile after its NoC read has completed.
inline void copy_packed_row(DataflowBuffer& dfb, uint32_t tile, uint32_t src_row, uint32_t dst_row) {
    auto lock = dfb.scoped_write_lock(tile + 1);
    auto p = lock.template get_ptr<volatile uint32_t>();
    const uint32_t base = tile * (dfb.get_entry_size() / 4);
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t src = base + tile_elem_index(src_row, 16 * half) / 2;
        const uint32_t dst = base + tile_elem_index(dst_row, 16 * half) / 2;
        for (uint32_t w = 0; w < 8; ++w) {
            p[dst + w] = p[src + w];
            p[src + w] = 0;
        }
    }
}

// Build the packed [q | k0..kR-1 | v0..vR-1] tile of value head h for user row b into tile `dst_tile`
// (zeroed first). R=1 keeps the original parity layout (chunk c at row 2c + parity). R>1 uses compact rows
// (chunk c at row c), because the parity layout cannot hold more than 16 chunks in a 32-row tile. Compact rows
// whose parity differs from the source row are staged in unused row 30/31 to keep every NoC transfer 64 B aligned.
template <uint32_t Kt, uint32_t Vt, uint32_t Nk, uint32_t R = 1, uint32_t Nv = 0, typename Accessor>
inline void pack_head_tile_user(
    const Accessor& acc, DataflowBuffer& dfb, Noc& noc, uint32_t hk, uint32_t h, uint32_t b, uint32_t dst_tile) {
    const uint32_t par = b & 1u;
    static_assert(R >= 1 && (R == 1 || Nv > 0));
    auto pack = [&](uint32_t page, uint32_t chunk) {
        const uint32_t dst_row = R == 1 ? 2 * chunk + par : chunk;
        if constexpr (R == 1) {
            pack_row_from_row(acc, dfb, noc, page, b, dst_tile, dst_row);
        } else {
            if ((dst_row & 1u) == par) {
                pack_row_from_row(acc, dfb, noc, page, b, dst_tile, dst_row);
            } else {
                const uint32_t scratch_row = 30 + par;
                pack_row_from_row(acc, dfb, noc, page, b, dst_tile, scratch_row);
                noc.async_read_barrier();
                copy_packed_row(dfb, dst_tile, scratch_row, dst_row);
            }
        }
    };
    for (uint32_t c = 0; c < Kt; ++c) {
        pack(hk * Kt + c, c);
    }
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < Kt; ++c) {
            pack((1 + r) * Nk * Kt + hk * Kt + c, (1 + r) * Kt + c);
        }
        for (uint32_t c = 0; c < Vt; ++c) {
            pack((1 + R) * Nk * Kt + r * Nv * Vt + h * Vt + c, (1 + R) * Kt + r * Vt + c);
        }
    }
}

// Selector tiles for user row b: sel[c] has a single 1.0 at (row b, col 2c + parity(b)), so sel[c] @ P puts packed row
// 2c + parity(b) of P into row b. Also the row mask e_b (1.0 at (row b, col 0)).
inline void build_user_selectors(
    DataflowBuffer& sel, DataflowBuffer& mask, Noc& noc, uint32_t b, uint32_t Ct, bool compact = false) {
    sel.reserve_back(Ct);
    zero_reserved(sel, noc, Ct);
    {
        auto lock = sel.scoped_write_lock(Ct);
        auto p16 = lock.template get_ptr<volatile uint16_t>();
        for (uint32_t c = 0; c < Ct; ++c) {
            p16[c * 1024 + tile_elem_index(b, compact ? c : 2 * c + (b & 1u))] = 0x3F80;
        }
    }
    sel.push_back(Ct);
    mask.reserve_back(1);
    zero_reserved(mask, noc, 1);
    {
        auto lock = mask.scoped_write_lock(1);
        auto p16 = lock.template get_ptr<volatile uint16_t>();
        p16[tile_elem_index(b, 0)] = 0x3F80;
    }
    mask.push_back(1);
}

// Pooled conv history (state_page_idx) holds channel chunk c in both rows 2c and 2c + 1 (as the taps do), so a request
// reads correctly from a batch row of either parity. pack_head_tile_user fills only rows 2c + (b & 1) (the NoC copy
// keeps the source row's 64 B alignment class); this copies them to the other parity with RISC-V loads and stores.
// `tile` counts entries from the DFB's write pointer; the reads into it must have completed.
inline void packed_rows_mirror_parity(DataflowBuffer& dfb, uint32_t tile, uint32_t n_chunks, uint32_t b) {
    auto lock = dfb.scoped_write_lock(tile + 1);
    auto p = lock.template get_ptr<volatile uint32_t>();
    const uint32_t base = tile * (dfb.get_entry_size() / 4);
    const uint32_t par = b & 1u;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        for (uint32_t half = 0; half < 2; ++half) {
            // one face row = 16 bf16 = 8 words; rows 2c and 2c + 1 sit in the same face
            const uint32_t src = base + tile_elem_index(2 * c + par, 16 * half) / 2;
            const uint32_t dst = base + tile_elem_index(2 * c + 1 - par, 16 * half) / 2;
            for (uint32_t w = 0; w < 8; ++w) {
                p[dst + w] = p[src + w];
            }
        }
    }
}

// Write rows [r0, r0 + nr) of `count` consecutive L1 tiles to the same rows of the destination tiles. Rows are written
// as whole face-row spans; r0 must be even and nr even (or r0 == 0, nr == 1 -> rows 0..1, row 1 being zero padding),
// so every DRAM destination address is 64 B aligned.
template <typename Accessor>
inline void write_rows(
    const Accessor& acc, DataflowBuffer& dfb, Noc& noc, uint32_t first_page, uint32_t count, uint32_t r0, uint32_t nr) {
    dfb.wait_front(count);
    const uint32_t entry = dfb.get_entry_size();
    const uint32_t esz = entry / 1024;
    const uint32_t seg = entry / 64;  // one face row
    const uint32_t r1 = (nr == 1) ? r0 + 2 : r0 + nr;
    for (uint32_t t = 0; t < count; ++t) {
        const uint32_t base = t * entry;
        // rows below 16 live in faces 0/1, rows >= 16 in faces 2/3; write each face span separately
        for (uint32_t lo = r0; lo < r1;) {
            const uint32_t hi = (lo < 16) ? (r1 < 16 ? r1 : 16) : r1;
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t off = tile_elem_index(lo, half * 16) * esz;
                noc.async_write(
                    dfb,
                    acc,
                    seg * (hi - lo),
                    {.offset_bytes = base + off},
                    {.page_id = first_page + t, .offset_bytes = off});
            }
            lo = hi;
        }
    }
    noc.async_write_barrier();
    dfb.pop_front(count);
}

}  // namespace gdn_step_df
