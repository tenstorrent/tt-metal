// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_pool reader, the pool phase of the block_topk_route reader (included there).
//
// Unit = (tensor t, head h, output tile row g), see block_pool_units.hpp. A pooled tile is BPT 64-row blocks, so
// 2 BPT tile rows. For every tile row k of the group the reader streams the DT data tiles into cb_x (batches of 4 rows
// = 4*DT pages, always full) and one pooling tile P[k] into cb_ps: 32x32 with one nonzero row r = (k / 2 BPT) mod 32
// holding bf16(1/count) of tile k / 2 BPT in the columns of that tile's real rows inside tile row k. The tile counts
// come from this device's uint32 count row (one word per local padded tile, zero for pad tiles), so the same program
// runs on every device. Tile rows without a real row get a zero P tile and zero-filled data pages (never read from
// DRAM).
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
// The 32 P tiles of full (64 BPT-row) pooled tiles are built once per core in cb_ptab and copied from there; those of
// ragged pooled tiles are built in place. Two batches are in flight on the NoC (transaction ids 1 and 2) while compute
// consumes a third: a batch is pushed only after its own barrier, and a new batch is placed one batch past the write
// pointer while one is pending.
//
// Compile-time args from CT: 0 H, 1 RT_ARG (the common arg holding RT, the call's tile rows, followed by NG, its
// groups), 2 DT, 3 NBPT, 4 NX, 5 NY, 6 UNITS (at NG = NBPT), 7 NCORES (the pool cores, the first NCORES in row-major
// order), 8 NBGT, 9 BPT, then TensorAccessorArgs of x0 (q), x1 (k), x2 (v) and counts. Common runtime args from ARG:
// 0..2 addresses of x0..x2, 3 counts address, 4..5 queue core noc x, y.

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
constexpr uint32_t ROWS_PER_BATCH = 4;
constexpr uint32_t BATCHES_IN_CB = 3;
constexpr uint32_t CLAIM_LEAD_ROWS = 2 * ROWS_PER_BATCH;

// bf16(1/len) for len = 0..256 (len 0 unused).
constexpr uint16_t RECIP_BF16[257] = {
    0x0000, 0x3f80, 0x3f00, 0x3eab, 0x3e80, 0x3e4d, 0x3e2b, 0x3e12, 0x3e00, 0x3de4, 0x3dcd, 0x3dba, 0x3dab, 0x3d9e,
    0x3d92, 0x3d89, 0x3d80, 0x3d71, 0x3d64, 0x3d58, 0x3d4d, 0x3d43, 0x3d3a, 0x3d32, 0x3d2b, 0x3d24, 0x3d1e, 0x3d18,
    0x3d12, 0x3d0d, 0x3d09, 0x3d04, 0x3d00, 0x3cf8, 0x3cf1, 0x3cea, 0x3ce4, 0x3cdd, 0x3cd8, 0x3cd2, 0x3ccd, 0x3cc8,
    0x3cc3, 0x3cbf, 0x3cba, 0x3cb6, 0x3cb2, 0x3cae, 0x3cab, 0x3ca7, 0x3ca4, 0x3ca1, 0x3c9e, 0x3c9b, 0x3c98, 0x3c95,
    0x3c92, 0x3c90, 0x3c8d, 0x3c8b, 0x3c89, 0x3c86, 0x3c84, 0x3c82, 0x3c80, 0x3c7c, 0x3c78, 0x3c75, 0x3c71, 0x3c6d,
    0x3c6a, 0x3c67, 0x3c64, 0x3c60, 0x3c5d, 0x3c5a, 0x3c58, 0x3c55, 0x3c52, 0x3c4f, 0x3c4d, 0x3c4a, 0x3c48, 0x3c45,
    0x3c43, 0x3c41, 0x3c3f, 0x3c3c, 0x3c3a, 0x3c38, 0x3c36, 0x3c34, 0x3c32, 0x3c30, 0x3c2e, 0x3c2c, 0x3c2b, 0x3c29,
    0x3c27, 0x3c25, 0x3c24, 0x3c22, 0x3c21, 0x3c1f, 0x3c1e, 0x3c1c, 0x3c1b, 0x3c19, 0x3c18, 0x3c16, 0x3c15, 0x3c14,
    0x3c12, 0x3c11, 0x3c10, 0x3c0e, 0x3c0d, 0x3c0c, 0x3c0b, 0x3c0a, 0x3c09, 0x3c07, 0x3c06, 0x3c05, 0x3c04, 0x3c03,
    0x3c02, 0x3c01, 0x3c00, 0x3bfe, 0x3bfc, 0x3bfa, 0x3bf8, 0x3bf6, 0x3bf5, 0x3bf3, 0x3bf1, 0x3bef, 0x3bed, 0x3bec,
    0x3bea, 0x3be8, 0x3be7, 0x3be5, 0x3be4, 0x3be2, 0x3be0, 0x3bdf, 0x3bdd, 0x3bdc, 0x3bda, 0x3bd9, 0x3bd8, 0x3bd6,
    0x3bd5, 0x3bd3, 0x3bd2, 0x3bd1, 0x3bcf, 0x3bce, 0x3bcd, 0x3bcc, 0x3bca, 0x3bc9, 0x3bc8, 0x3bc7, 0x3bc5, 0x3bc4,
    0x3bc3, 0x3bc2, 0x3bc1, 0x3bc0, 0x3bbf, 0x3bbd, 0x3bbc, 0x3bbb, 0x3bba, 0x3bb9, 0x3bb8, 0x3bb7, 0x3bb6, 0x3bb5,
    0x3bb4, 0x3bb3, 0x3bb2, 0x3bb1, 0x3bb0, 0x3baf, 0x3bae, 0x3bad, 0x3bac, 0x3bac, 0x3bab, 0x3baa, 0x3ba9, 0x3ba8,
    0x3ba7, 0x3ba6, 0x3ba5, 0x3ba5, 0x3ba4, 0x3ba3, 0x3ba2, 0x3ba1, 0x3ba1, 0x3ba0, 0x3b9f, 0x3b9e, 0x3b9e, 0x3b9d,
    0x3b9c, 0x3b9b, 0x3b9b, 0x3b9a, 0x3b99, 0x3b98, 0x3b98, 0x3b97, 0x3b96, 0x3b96, 0x3b95, 0x3b94, 0x3b94, 0x3b93,
    0x3b92, 0x3b92, 0x3b91, 0x3b90, 0x3b90, 0x3b8f, 0x3b8e, 0x3b8e, 0x3b8d, 0x3b8d, 0x3b8c, 0x3b8b, 0x3b8b, 0x3b8a,
    0x3b8a, 0x3b89, 0x3b89, 0x3b88, 0x3b87, 0x3b87, 0x3b86, 0x3b86, 0x3b85, 0x3b85, 0x3b84, 0x3b84, 0x3b83, 0x3b83,
    0x3b82, 0x3b82, 0x3b81, 0x3b81, 0x3b80};

// Element index of (r, c) in a 32x32 bf16 tile (four 16x16 faces in row-major face order).
inline uint32_t tile_elem(uint32_t r, uint32_t c) {
    const uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return face * 256 + (r & 15) * 16 + (c & 15);
}

// Row r of a zeroed tile, the first ncols columns set to v.
inline void write_row(uint32_t addr, uint32_t r, uint32_t ncols, uint16_t v) {
    CoreLocalMem<volatile uint32_t> w(addr);
    const uint32_t vv = (static_cast<uint32_t>(v) << 16) | v;
    uint32_t c = 0;
    for (; c + 1 < ncols; c += 2) {
        w[tile_elem(r, c) >> 1] = vv;
    }
    if (c < ncols) {
        CoreLocalMem<volatile uint16_t> e(addr);
        e[tile_elem(r, c)] = v;
    }
}

inline uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }
}  // namespace reader

template <uint32_t CT>
void read(uint32_t ARG) {
    using namespace reader;
    constexpr uint32_t H = get_compile_time_arg_val(CT + 0);
    // The call's tile rows and groups: the common args at this index.
    const uint32_t RT = get_common_arg_val<uint32_t>(get_compile_time_arg_val(CT + 1));
    const uint32_t NG = get_common_arg_val<uint32_t>(get_compile_time_arg_val(CT + 1) + 1);
    constexpr uint32_t DT = get_compile_time_arg_val(CT + 2);
    constexpr uint32_t NBPT = get_compile_time_arg_val(CT + 3);
    constexpr uint32_t NX = get_compile_time_arg_val(CT + 4);
    constexpr uint32_t NCORES = get_compile_time_arg_val(CT + 7);
    constexpr uint32_t BPT = get_compile_time_arg_val(CT + 9);
    constexpr uint32_t TILE_ROWS = 2 * BPT;
    constexpr uint32_t FULL = BLOCK * BPT;
    constexpr auto x0_args = TensorAccessorArgs<CT + 10>();
    constexpr auto x1_args = TensorAccessorArgs<x0_args.next_compile_time_args_offset()>();
    constexpr auto x2_args = TensorAccessorArgs<x1_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<x2_args.next_compile_time_args_offset()>();
    constexpr uint32_t COUNTS_BYTES = NBPT * 32 * 4;

    using Layout = block_pool::Layout<H, NBPT>;
    static_assert(
        Layout::UNITS_MAX == get_compile_time_arg_val(CT + 6), "host unit count must match the kernel layout");
    const Layout layout(RT, NG, BPT);
    const uint32_t UNITS = layout.UNITS;
    const auto x0 = TensorAccessor(x0_args, get_common_arg_val<uint32_t>(ARG + 0));
    const auto x1 = TensorAccessor(x1_args, get_common_arg_val<uint32_t>(ARG + 1));
    const auto x2 = TensorAccessor(x2_args, get_common_arg_val<uint32_t>(ARG + 2));
    const auto counts_acc = TensorAccessor(counts_args, get_common_arg_val<uint32_t>(ARG + 3));

    Noc noc;
    CircularBuffer cbx(cb_x), cbps(cb_ps), cbz(cb_zero), cbc(cb_counts), cbt(cb_ptab), cbu(CB_UNITS);
    const PrecomposedUnicastEndpoint local;

    using Page = SenderPage<Layout::KV_UNITS_MAX, NCORES>;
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

    // Zero tile (compute's output for empty groups; P and data of rows without real tokens) and the 32 pooling tiles
    // of full pooled tiles (tile r: 1/FULL in row r, all columns). Built after the first batch's DRAM reads are issued,
    // or at the first empty unit.
    cbz.reserve_back(1);
    const uint32_t zero_addr = cbz.get_write_ptr();
    cbt.reserve_back(32);
    const uint32_t tab = cbt.get_write_ptr();
    bool table_built = false;
    auto build_table = [&]() {
        noc.async_write_zeros(CoreLocalMem<uint32_t>(zero_addr), TILE_BYTES);
        for (uint32_t r = 0; r < 32; ++r) {
            noc.async_write_zeros(CoreLocalMem<uint32_t>(tab + r * TILE_BYTES), TILE_BYTES);
        }
        noc.write_zeros_l1_barrier();
        for (uint32_t r = 0; r < 32; ++r) {
            write_row(tab + r * TILE_BYTES, r, 32, RECIP_BF16[FULL]);
        }
        cbz.push_back(1);
        cbt.push_back(32);
        table_built = true;
    };

    // Real columns of tile row k: the rows of pooled tile k / TILE_ROWS inside it that hold real tokens.
    auto real_cols = [&](uint32_t k) -> uint32_t {
        const uint32_t count = counts[k / TILE_ROWS];
        const uint32_t lo = (k % TILE_ROWS) * 32;
        return count > lo ? min_u(32, count - lo) : 0;
    };

    constexpr uint32_t NT = ROWS_PER_BATCH * DT;
    constexpr uint32_t X_BYTES = BATCHES_IN_CB * NT * TILE_BYTES;
    constexpr uint32_t P_BYTES = BATCHES_IN_CB * ROWS_PER_BATCH * TILE_BYTES;
    const uint32_t x_base = cbx.get_write_ptr();
    const uint32_t p_base = cbps.get_write_ptr();

    bool pending = false;
    uint32_t pend_trid = 2;
    auto finish_pending = [&]() {
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = pend_trid});
        cbps.push_back(ROWS_PER_BATCH);
        cbx.push_back(NT);
        pending = false;
    };
    auto copy_ptile = [&](uint32_t src, uint32_t dst, uint32_t trid) {
        noc.async_read<NocOptions::TXN_ID>(
            local, CoreLocalMem<uint32_t>(dst), TILE_BYTES, {.noc_addr = get_noc_addr(src)}, {}, {.trid = trid});
    };

    for (uint32_t u = publish(ci < UNITS ? ci : UNITS); u < UNITS; u = take_claim()) {
        const Unit un = layout.decode(u);
        const uint32_t t = un.t, h = un.h, g = un.g;
        const uint32_t k_begin = g * BLOCK * BPT;
        const uint32_t k_end = min_u(k_begin + BLOCK * BPT, RT);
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
            cbps.reserve_back(2 * ROWS_PER_BATCH);
            uint32_t xa = cbx.get_write_ptr(), pa = cbps.get_write_ptr();
            if (pending) {
                xa += NT * TILE_BYTES;
                if (xa >= x_base + X_BYTES) {
                    xa -= X_BYTES;
                }
                pa += ROWS_PER_BATCH * TILE_BYTES;
                if (pa >= p_base + P_BYTES) {
                    pa -= P_BYTES;
                }
            }
            const uint32_t trid = pending ? 3 - pend_trid : 1;

            uint32_t ragged_rows = 0;
            bool zeros = false;
            auto issue_ptiles = [&]() {
                for (uint32_t kk = 0; kk < nk; ++kk) {
                    const uint32_t k = k0 + kk;
                    const uint32_t prow = pa + kk * TILE_BYTES;
                    if (real_cols(k) == 0) {
                        copy_ptile(zero_addr, prow, trid);
                    } else if (counts[k / TILE_ROWS] == FULL) {
                        copy_ptile(tab + ((k / TILE_ROWS) & 31) * TILE_BYTES, prow, trid);
                    } else {
                        noc.async_write_zeros(CoreLocalMem<uint32_t>(prow), TILE_BYTES);
                        zeros = true;
                        ragged_rows |= 1u << kk;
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
                        write_row(
                            pa + kk * TILE_BYTES,
                            (k / TILE_ROWS) & 31,
                            real_cols(k),
                            RECIP_BF16[counts[k / TILE_ROWS]]);
                    }
                }
            }
            if (pending) {
                finish_pending();
            }
            pending = true;
            pend_trid = trid;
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
