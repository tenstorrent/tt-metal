// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_pool reader, the pool phase of the block_topk_route reader (included there) and all of the block_reduce
// reader.
//
// Unit = (tensor t, head h, output tile row g), see block_pool_units.hpp. For every tile row k of the group the reader
// streams the DT data tiles into cb_x (batches of ROWS_PER_BATCH rows = ROWS_PER_BATCH*DT pages, always full) and, in
// the mean modes, one pooling tile P[k] into cb_ps, 32x32. MEAN64: one nonzero row r = (k/2) mod 32 holding
// bf16(1/count) of block k/2 in the columns of that block's real rows inside tile row k. MEAN16: rows 2 (k mod 16) and
// 2 (k mod 16) + 1 hold bf16(1/n) of the two 16-row cells of tile row k, each in the columns of its n real rows. The
// block counts come from this device's uint32 count row (one word per local padded 64-row block, zero for pad
// blocks), so the same program runs on every device. Tile rows without a real row get a zero P tile and zero-filled
// data pages (never read from DRAM).
//
// FOLD16 has no cb_ps: a batch is a whole group, which compute multiplies by the fold tiles in cb_ptab. Tile
// 16 i + m takes plane i from the group's m-th tile row: two ones in each of rows 2m and 2m + 1, at columns i and
// i + 8 (+ 16 in row 2m + 1) for Q, 14 - 2i and 15 - 2i (+ 16) for K. cb_ptab holds one tensor's tiles: a core's units
// come K first, and when they turn to Q the reader waits until compute has popped the table and rewrites its ones.
// The rows past the real ones of a ragged tile row are zeroed in its data tiles once their read has landed.
//
// Pool core ci starts on unit ci (UNITS if there is none) and claims the rest one at a time from the queue on the
// first sender core (block_pool_queue.cpp): the reader writes (request number << 16) | (noc y << 8) | noc x to its
// request word there and the queue writes back (request number << 16) | unit into CLAIM_SEM. The request words live in
// the queue core's sender page; that core multicasts the page's address to FLAGS_ADDR_SEM once the page is zeroed, so
// the address arriving means requests may be sent. The next claim goes out with the current unit's second-to-last
// batch, so its round trip hides behind the last reads while a core never holds a unit it has not started (a starved
// core would sit on it). Each unit is published as a page of CB_UNITS (popped by compute; read by index by the writer
// once CLAIMS_SEM counts it), and a page holding UNITS ends the stream.
//
// The pooling tiles of full tile rows (MEAN64: of full 64-row blocks, 32 tiles; MEAN16: 16 tiles) are built once per
// core in cb_ptab and copied from there; the tiles of ragged ones are built in place. Two batches are in flight on the
// NoC (transaction ids 1 and 2) while compute consumes a third: a batch is pushed only after its own barrier, and a
// new batch is placed one batch past the write pointer while one is pending.
//
// Named compile-time arg: reduce (block_pool_units.hpp).
// Compile-time args from CT: 0 H, 1 RT, 2 DT, 3 NBPT, 4 NX, 5 NY, 6 UNITS, 7 NCORES (the pool cores, the first NCORES
// in row-major order), 8 NBGT, then TensorAccessorArgs of x0 (q), x1 (k), x2 (v) and counts.
// Common runtime args from ARG: 0..2 addresses of x0..x2, 3 counts address, 4..5 queue core noc x, y.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "block_pool_units.hpp"

namespace block_pool {
namespace reader {
constexpr uint32_t cb_x = 3, cb_ps = 4, cb_zero = 5, cb_counts = 23, cb_ptab = 27;
constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t BATCHES_IN_CB = 3;
constexpr uint32_t CELL = 16;
constexpr uint16_t ONE_BF16 = 0x3f80;

// bf16(1/len) for len = 0..64 (len 0 unused).
constexpr uint16_t RECIP_BF16[65] = {
    0x0000, 0x3f80, 0x3f00, 0x3eab, 0x3e80, 0x3e4d, 0x3e2b, 0x3e12, 0x3e00, 0x3de4, 0x3dcd, 0x3dba, 0x3dab,
    0x3d9e, 0x3d92, 0x3d89, 0x3d80, 0x3d71, 0x3d64, 0x3d58, 0x3d4d, 0x3d43, 0x3d3a, 0x3d32, 0x3d2b, 0x3d24,
    0x3d1e, 0x3d18, 0x3d12, 0x3d0d, 0x3d09, 0x3d04, 0x3d00, 0x3cf8, 0x3cf1, 0x3cea, 0x3ce4, 0x3cdd, 0x3cd8,
    0x3cd2, 0x3ccd, 0x3cc8, 0x3cc3, 0x3cbf, 0x3cba, 0x3cb6, 0x3cb2, 0x3cae, 0x3cab, 0x3ca7, 0x3ca4, 0x3ca1,
    0x3c9e, 0x3c9b, 0x3c98, 0x3c95, 0x3c92, 0x3c90, 0x3c8d, 0x3c8b, 0x3c89, 0x3c86, 0x3c84, 0x3c82, 0x3c80};

// Element index of (r, c) in a 32x32 bf16 tile (four 16x16 faces in row-major face order).
inline uint32_t tile_elem(uint32_t r, uint32_t c) {
    const uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return face * 256 + (r & 15) * 16 + (c & 15);
}

inline uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Row r of a zeroed tile, the ncols columns from c0 (even) set to v.
inline void write_row(uint32_t addr, uint32_t r, uint32_t c0, uint32_t ncols, uint16_t v) {
    CoreLocalMem<volatile uint32_t> w(addr);
    const uint32_t vv = (static_cast<uint32_t>(v) << 16) | v;
    uint32_t c = c0;
    for (; c + 1 < c0 + ncols; c += 2) {
        w[tile_elem(r, c) >> 1] = vv;
    }
    if (c < c0 + ncols) {
        CoreLocalMem<volatile uint16_t> e(addr);
        e[tile_elem(r, c)] = v;
    }
}

// The pooling tile of tile row k into a zeroed tile, from the count of block k/2 and the rc real columns of the row.
template <uint32_t MODE>
inline void write_ptile(uint32_t addr, uint32_t k, uint32_t count, uint32_t rc) {
    if constexpr (MODE == MEAN64) {
        write_row(addr, (k >> 1) & 31, 0, rc, RECIP_BF16[count]);
    } else {
        const uint32_t r = 2 * (k % Reduce<MODE>::GROUP), n0 = min_u(rc, CELL);
        write_row(addr, r, 0, n0, RECIP_BF16[n0]);
        write_row(addr, r + 1, CELL, rc - n0, RECIP_BF16[rc - n0]);
    }
}

// The four elements of the fold tile of (plane i, m-th tile row of the group) for K (key) or Q, set to v.
inline void write_fold_tile(uint32_t addr, uint32_t i, uint32_t m, bool key, uint16_t v) {
    CoreLocalMem<volatile uint16_t> e(addr);
    const uint32_t c0 = key ? 14 - 2 * i : i, c1 = key ? 15 - 2 * i : i + 8;
    for (uint32_t half = 0; half < 2; ++half) {
        e[tile_elem(2 * m + half, CELL * half + c0)] = v;
        e[tile_elem(2 * m + half, CELL * half + c1)] = v;
    }
}

// Rows [r0, 32) of a tile set to zero.
inline void zero_rows(uint32_t addr, uint32_t r0) {
    CoreLocalMem<volatile uint32_t> w(addr);
    for (uint32_t r = r0; r < 32; ++r) {
        for (uint32_t c = 0; c < 32; c += 2) {
            w[tile_elem(r, c) >> 1] = 0;
        }
    }
}
}  // namespace reader

template <uint32_t CT>
void read(uint32_t ARG) {
    using namespace reader;
    constexpr uint32_t MODE = get_named_compile_time_arg_val("reduce");
    constexpr uint32_t H = get_compile_time_arg_val(CT + 0);
    constexpr uint32_t RT = get_compile_time_arg_val(CT + 1);
    constexpr uint32_t DT = get_compile_time_arg_val(CT + 2);
    constexpr uint32_t NBPT = get_compile_time_arg_val(CT + 3);
    constexpr uint32_t NX = get_compile_time_arg_val(CT + 4);
    constexpr uint32_t UNITS = get_compile_time_arg_val(CT + 6);
    constexpr uint32_t NCORES = get_compile_time_arg_val(CT + 7);
    constexpr auto x0_args = TensorAccessorArgs<CT + 9>();
    constexpr auto x1_args = TensorAccessorArgs<x0_args.next_compile_time_args_offset()>();
    constexpr auto x2_args = TensorAccessorArgs<x1_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<x2_args.next_compile_time_args_offset()>();
    constexpr bool FOLD = MODE == FOLD16;
    constexpr uint32_t GROUP = Reduce<MODE>::GROUP;
    constexpr uint32_t PLANES = Reduce<MODE>::PLANES;
    constexpr uint32_t ROWS_PER_BATCH = FOLD ? GROUP : 4;
    constexpr uint32_t CLAIM_LEAD_ROWS = 2 * ROWS_PER_BATCH;
    // Tiles of cb_ptab: MEAN64 one per block of an output tile, MEAN16 one per tile row of a group, FOLD16 that per
    // plane.
    constexpr uint32_t TABLE = MODE == MEAN64 ? 32 : PLANES * GROUP;
    // One count word per padded 64-row block of the shard.
    constexpr uint32_t COUNTS_BYTES = ((RT + 1) / 2 + 31) / 32 * 32 * 4;

    using Layout = block_pool::ModeLayout<MODE, H, RT, NBPT>;
    static_assert(Layout::UNITS == UNITS, "host unit count must match the kernel layout");
    const auto x0 = TensorAccessor(x0_args, get_common_arg_val<uint32_t>(ARG + 0));
    const auto x1 = TensorAccessor(x1_args, get_common_arg_val<uint32_t>(ARG + 1));
    const auto x2 = TensorAccessor(x2_args, get_common_arg_val<uint32_t>(ARG + 2));
    const auto counts_acc = TensorAccessor(counts_args, get_common_arg_val<uint32_t>(ARG + 3));

    Noc noc;
    CircularBuffer cbx(cb_x), cbps(cb_ps), cbz(cb_zero), cbc(cb_counts), cbt(cb_ptab), cbu(CB_UNITS);
    const PrecomposedUnicastEndpoint local;

    using Page = SenderPage<Layout::KV_UNITS, NCORES>;
    const uint32_t ci = static_cast<uint32_t>(get_absolute_logical_y()) * NX + get_absolute_logical_x();
    volatile tt_l1_ptr uint32_t* reply = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(CLAIM_SEM));
    volatile tt_l1_ptr uint32_t* claims = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(CLAIMS_SEM));
    const uint32_t me = (static_cast<uint32_t>(my_y[noc_index]) << 8) | my_x[noc_index];
    uint64_t request = 0;
    uint32_t n_requests = 0;
    auto issue_claim = [&]() {
        if (n_requests == 0) {
            volatile tt_l1_ptr uint32_t* page_addr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FLAGS_ADDR_SEM));
            noc_semaphore_wait_min(page_addr, 1);
            request = get_noc_addr(
                get_common_arg_val<uint32_t>(ARG + 4),
                get_common_arg_val<uint32_t>(ARG + 5),
                *page_addr + (Page::REQ_WORD + ci) * 4);
        }
        noc_inline_dw_write(request, (++n_requests << 16) | me);
    };
    uint32_t n_pages = 0;
    auto publish = [&](uint32_t u) -> uint32_t {
        cbu.reserve_back(1);
        CoreLocalMem<volatile uint32_t>(cbu.get_write_ptr())[0] = u;
        cbu.push_back(1);
        *claims = ++n_pages;
        return u;
    };
    auto take_claim = [&]() -> uint32_t {
        uint32_t r;
        do {
            invalidate_l1_cache();
            r = *reply;
        } while (r >> 16 != n_requests);
        return publish(r & 0xFFFF);
    };

    cbc.reserve_back(1);
    noc.async_read(counts_acc, cbc, COUNTS_BYTES, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    CoreLocalMem<volatile uint32_t> counts(cbc.get_write_ptr());

    // Zero tile (compute's output for empty groups; P and data of rows without real tokens) and the pooling tiles of
    // full tile rows (MEAN64 tile r: 1/64 in row r, all columns; FOLD16: zero tiles, their ones set per tensor). Built
    // after the first batch's DRAM reads are issued, or at the first empty unit.
    cbz.reserve_back(1);
    const uint32_t zero_addr = cbz.get_write_ptr();
    cbt.reserve_back(TABLE);
    const uint32_t tab = cbt.get_write_ptr();
    bool table_built = false;
    auto build_table = [&]() {
        noc.async_write_zeros(CoreLocalMem<uint32_t>(zero_addr), TILE_BYTES);
        for (uint32_t i = 0; i < TABLE; ++i) {
            noc.async_write_zeros(CoreLocalMem<uint32_t>(tab + i * TILE_BYTES), TILE_BYTES);
        }
        noc.write_zeros_l1_barrier();
        cbz.push_back(1);
        if constexpr (!FOLD) {
            for (uint32_t i = 0; i < TABLE; ++i) {
                write_ptile<MODE>(tab + i * TILE_BYTES, MODE == MEAN64 ? 2 * i : i, BLOCK, 32);
            }
            cbt.push_back(TABLE);
        }
        table_built = true;
    };

    // FOLD16: the tensor whose fold tiles cb_ptab holds (2: none yet). A second tensor waits for compute's pop.
    uint32_t fold_t = 2;
    auto set_fold_table = [&](uint32_t t) {
        if (fold_t != 2) {
            cbt.reserve_back(TABLE);
        }
        for (uint32_t i = 0; i < PLANES; ++i) {
            for (uint32_t m = 0; m < GROUP; ++m) {
                const uint32_t addr = tab + (i * GROUP + m) * TILE_BYTES;
                if (fold_t != 2) {
                    write_fold_tile(addr, i, m, fold_t == 1, 0);
                }
                write_fold_tile(addr, i, m, t == 1, ONE_BF16);
            }
        }
        cbt.push_back(TABLE);
        fold_t = t;
    };

    // Real columns of tile row k: the rows of block k/2 inside it that hold real tokens.
    auto real_cols = [&](uint32_t k) -> uint32_t {
        const uint32_t count = counts[k >> 1];
        const uint32_t lo = (k & 1) * 32;
        return count > lo ? min_u(32, count - lo) : 0;
    };
    // Whether tile row k takes its pooling tile from the table, and that tile.
    auto full_row = [&](uint32_t k) { return MODE == MEAN64 ? counts[k >> 1] == BLOCK : real_cols(k) == 32; };
    auto table_tile = [&](uint32_t k) { return tab + (MODE == MEAN64 ? (k >> 1) & 31 : k % GROUP) * TILE_BYTES; };

    constexpr uint32_t NT = ROWS_PER_BATCH * DT;
    constexpr uint32_t X_BYTES = BATCHES_IN_CB * NT * TILE_BYTES;
    constexpr uint32_t P_BYTES = BATCHES_IN_CB * ROWS_PER_BATCH * TILE_BYTES;
    const uint32_t x_base = cbx.get_write_ptr();
    const uint32_t p_base = FOLD ? 0 : cbps.get_write_ptr();

    bool pending = false;
    uint32_t pend_trid = 2, pend_xa = 0, pend_k0 = 0, pend_nk = 0;
    auto finish_pending = [&]() {
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = pend_trid});
        if constexpr (FOLD) {
            for (uint32_t kk = 0; kk < pend_nk; ++kk) {
                const uint32_t rc = real_cols(pend_k0 + kk);
                for (uint32_t n = 0; rc != 0 && rc != 32 && n < DT; ++n) {
                    zero_rows(pend_xa + (kk * DT + n) * TILE_BYTES, rc);
                }
            }
        } else {
            cbps.push_back(ROWS_PER_BATCH);
        }
        cbx.push_back(NT);
        pending = false;
    };
    auto copy_ptile = [&](uint32_t src, uint32_t dst, uint32_t trid) {
        noc.async_read<NocOptions::TXN_ID>(
            local, CoreLocalMem<uint32_t>(dst), TILE_BYTES, {.noc_addr = get_noc_addr(src)}, {}, {.trid = trid});
    };

    for (uint32_t u = publish(ci < UNITS ? ci : UNITS); u < UNITS; u = take_claim()) {
        const Unit un = Layout::decode(u);
        const uint32_t t = un.t, h = un.h, g = un.g;
        const uint32_t k_begin = g * GROUP;
        const uint32_t k_end = min_u(k_begin + GROUP, RT);
        if (k_begin >= k_end && !table_built) {
            build_table();
        }

        auto read_page = [&](uint32_t page, uint32_t dst, uint32_t trid) {
            if (t == 0) {
                noc.async_read<NocOptions::TXN_ID>(
                    x0, CoreLocalMem<uint32_t>(dst), TILE_BYTES, {.page_id = page}, {}, {.trid = trid});
            } else if (t == 1) {
                noc.async_read<NocOptions::TXN_ID>(
                    x1, CoreLocalMem<uint32_t>(dst), TILE_BYTES, {.page_id = page}, {}, {.trid = trid});
            } else {
                noc.async_read<NocOptions::TXN_ID>(
                    x2, CoreLocalMem<uint32_t>(dst), TILE_BYTES, {.page_id = page}, {}, {.trid = trid});
            }
        };

        bool claimed = false;
        for (uint32_t k0 = k_begin; k0 < k_end; k0 += ROWS_PER_BATCH) {
            if (!claimed && k0 + CLAIM_LEAD_ROWS >= k_end) {
                issue_claim();
                claimed = true;
            }
            const uint32_t nk = min_u(ROWS_PER_BATCH, k_end - k0);
            // Place this batch one batch past the pending one (the CBs hold three batches).
            cbx.reserve_back(2 * NT);
            uint32_t xa = cbx.get_write_ptr(), pa = 0;
            if (pending) {
                xa += NT * TILE_BYTES;
                if (xa >= x_base + X_BYTES) {
                    xa -= X_BYTES;
                }
            }
            if constexpr (!FOLD) {
                cbps.reserve_back(2 * ROWS_PER_BATCH);
                pa = cbps.get_write_ptr();
                if (pending) {
                    pa += ROWS_PER_BATCH * TILE_BYTES;
                    if (pa >= p_base + P_BYTES) {
                        pa -= P_BYTES;
                    }
                }
            }
            const uint32_t trid = pending ? 3 - pend_trid : 1;

            uint32_t ragged_rows = 0;
            bool zeros = false;
            auto issue_ptiles = [&]() {
                if constexpr (!FOLD) {
                    for (uint32_t kk = 0; kk < nk; ++kk) {
                        const uint32_t k = k0 + kk;
                        const uint32_t prow = pa + kk * TILE_BYTES;
                        if (real_cols(k) == 0) {
                            copy_ptile(zero_addr, prow, trid);
                        } else if (full_row(k)) {
                            copy_ptile(table_tile(k), prow, trid);
                        } else {
                            noc.async_write_zeros(CoreLocalMem<uint32_t>(prow), TILE_BYTES);
                            zeros = true;
                            ragged_rows |= 1u << kk;
                        }
                    }
                }
            };
            auto issue_pages = [&]() {
                uint32_t off = 0;
                for (uint32_t kk = 0; kk < nk; ++kk) {
                    const uint32_t k = k0 + kk;
                    const bool real = real_cols(k) != 0;
                    for (uint32_t n = 0; n < DT; ++n) {
                        if (real) {
                            read_page((h * RT + k) * DT + n, xa + off, trid);
                        } else {
                            noc.async_write_zeros(CoreLocalMem<uint32_t>(xa + off), TILE_BYTES);
                            zeros = true;
                        }
                        off += TILE_BYTES;
                    }
                }
            };
            if (table_built) {
                issue_ptiles();
                issue_pages();
            } else {
                issue_pages();
                build_table();
                issue_ptiles();
            }
            if (zeros) {
                noc.write_zeros_l1_barrier();
                for (uint32_t kk = 0; kk < nk; ++kk) {
                    if (ragged_rows & (1u << kk)) {
                        const uint32_t k = k0 + kk;
                        write_ptile<MODE>(pa + kk * TILE_BYTES, k, counts[k >> 1], real_cols(k));
                    }
                }
            }
            if (pending) {
                finish_pending();
            }
            pending = true;
            pend_trid = trid;
            pend_xa = xa;
            pend_k0 = k0;
            pend_nk = nk;
            if constexpr (FOLD) {
                if (fold_t != t) {
                    set_fold_table(t);
                }
            }
        }
        if (!claimed) {
            issue_claim();
        }
    }
    if (pending) {
        finish_pending();
    }
    // The NoC packet tag is sticky per command buffer: leave it at 0 for the route phase.
    noc_async_read_set_trid(0, noc.get_noc_id());
}

}  // namespace block_pool
