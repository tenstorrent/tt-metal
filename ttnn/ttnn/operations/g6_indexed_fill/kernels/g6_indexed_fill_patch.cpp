// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_indexed_fill, element-patch program: the calls whose filled slices do not map onto whole pages
// (dim = last dim; dim = second-to-last on TILE; or input / value / result pages of different
// geometry, e.g. a WIDTH_SHARDED row-major input with an interleaved value tensor). One
// data-movement kernel per core, no compute kernel.
//
// Why a second kernel and not a branch of g6_indexed_fill_dm.cpp: that kernel routes whole pages
// (each result page has exactly one source page) and never touches a byte; here one result page
// is assembled from several source pages element run by element run, which needs a different
// schedule (per-page assemble-then-write instead of load-all / route / store-all).
//
// Every tensor is read as (outer, h, w): outer = product of the dims before the last two. The
// filled dim is either an outer dim (mode 0: index = (outer / post) % D), h (mode 1) or w (mode 2).
// A core owns the result pages [page_begin, page_begin + page_count). For each:
//   1. the result page starts as input_tensor's same page (one NoC read when the geometry matches,
//      else element runs copied from input_tensor's pages),
//   2. the element runs whose index along dim has an entry (the last i with ids[i] == index,
//      kept in the L1 map built from batch_ids on the device) are copied from value_tensor,
//   3. the page is written once.
// batch_ids is read on the device in every run; an entry >= D writes nothing.
//
// Helper library: none applies (no compute phase; the dataflow helpers move tiles / CB pages, not
// element runs inside a page). The CBs are plain L1 scratch of this one kernel, ordered by barriers.

#include <cstdint>

#include "api/alignment.h"
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t NONE = 0xFFFFFFFFu;
constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;

constexpr uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Element offset (in elements) of (r, c) inside a 32x32 tile of four 16x16 faces.
constexpr uint32_t tile_elem(uint32_t r, uint32_t c) {
    return (((r / FACE_DIM) * 2 + (c / FACE_DIM)) * FACE_DIM * FACE_DIM) + (r % FACE_DIM) * FACE_DIM + (c % FACE_DIM);
}

// Geometry of one tensor read as (outer, H, W).
struct Geom {
    uint32_t H;
    uint32_t W;
    uint32_t pw;      // ROW_MAJOR: elements per page (a row or a row segment)
    uint32_t nwp;     // ROW_MAJOR: pages per row
    uint32_t Ht, Wt;  // TILE: tiles per column / row
};

template <uint32_t es>
inline void copy_elems(uint32_t dst, uint32_t src, uint32_t n) {
    if constexpr (es == 4) {
        auto d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        for (uint32_t k = 0; k < n; ++k) {
            d[k] = s[k];
        }
    } else if constexpr (es == 2) {
        auto d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        auto s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        for (uint32_t k = 0; k < n; ++k) {
            d[k] = s[k];
        }
    } else {
        auto d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
        auto s = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
        for (uint32_t k = 0; k < n; ++k) {
            d[k] = s[k];
        }
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_batch_ids = get_compile_time_arg_val(0);
    constexpr uint32_t cb_index_map = get_compile_time_arg_val(1);
    constexpr uint32_t cb_source_pages = get_compile_time_arg_val(2);  // [x slot | value slot]
    constexpr uint32_t cb_result_page = get_compile_time_arg_val(3);
    constexpr bool is_tile = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t es = get_compile_time_arg_val(5);    // element bytes
    constexpr uint32_t mode = get_compile_time_arg_val(6);  // 0 outer dim, 1 h, 2 w
    constexpr uint32_t D = get_compile_time_arg_val(7);     // extent of dim in input_tensor
    constexpr uint32_t K = get_compile_time_arg_val(8);     // entries of batch_ids
    constexpr uint32_t post = get_compile_time_arg_val(9);  // mode 0: outer extent after dim
    constexpr uint32_t dram_align = get_compile_time_arg_val(10);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(11);  // one source slot (aligned)
    constexpr uint32_t y_page_bytes = get_compile_time_arg_val(12);
    constexpr bool x_same_geom = get_compile_time_arg_val(13) != 0;
    // Geometries: x, value, result (H, W, pw, nwp, Ht, Wt each).
    constexpr Geom gx{
        get_compile_time_arg_val(14),
        get_compile_time_arg_val(15),
        get_compile_time_arg_val(16),
        get_compile_time_arg_val(17),
        get_compile_time_arg_val(18),
        get_compile_time_arg_val(19)};
    constexpr Geom gv{
        get_compile_time_arg_val(20),
        get_compile_time_arg_val(21),
        get_compile_time_arg_val(22),
        get_compile_time_arg_val(23),
        get_compile_time_arg_val(24),
        get_compile_time_arg_val(25)};
    constexpr Geom gy{
        get_compile_time_arg_val(26),
        get_compile_time_arg_val(27),
        get_compile_time_arg_val(28),
        get_compile_time_arg_val(29),
        get_compile_time_arg_val(30),
        get_compile_time_arg_val(31)};

    constexpr auto ids_args = TensorAccessorArgs<32>();
    constexpr auto x_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

    const uint32_t ids_addr = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t s_addr = get_arg_val<uint32_t>(2);
    const uint32_t y_addr = get_arg_val<uint32_t>(3);
    const uint32_t page_begin = get_arg_val<uint32_t>(4);
    const uint32_t page_count = get_arg_val<uint32_t>(5);
    if (page_count == 0) {
        return;
    }

    const auto ids_acc = TensorAccessor(ids_args, ids_addr);
    const auto x_acc = TensorAccessor(x_args, x_addr);
    const auto s_acc = TensorAccessor(s_args, s_addr);
    const auto y_acc = TensorAccessor(y_args, y_addr);

    // batch_ids (one page) and the index map: map[d] = last i with ids[i] == d, or NONE.
    const uint32_t ids_l1 = get_write_ptr(cb_batch_ids);
    noc_async_read(ids_acc.get_noc_addr(0), ids_l1, align(4 * K, dram_align));
    auto map = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_index_map));
    for (uint32_t d = 0; d < D; ++d) {
        map[d] = NONE;
    }
    noc_async_read_barrier();
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
    for (uint32_t i = 0; i < K; ++i) {
        const uint32_t t = ids[i];
        if (t < D) {
            map[t] = i;
        }
    }

    const uint32_t x_slot = get_write_ptr(cb_source_pages);
    const uint32_t s_slot = x_slot + slot_bytes;
    const uint32_t out = get_write_ptr(cb_result_page);
    uint32_t x_cached = NONE;
    uint32_t s_cached = NONE;

    // L1 address of element (o, h, w) of x (src == 0) or value (src == 1), loading its page.
    auto source_elem = [&](uint32_t src, uint32_t o, uint32_t h, uint32_t w) -> uint32_t {
        const Geom& g = src == 0 ? gx : gv;
        uint32_t page, elem;
        if constexpr (is_tile) {
            page = (o * g.Ht + h / TILE_DIM) * g.Wt + w / TILE_DIM;
            elem = tile_elem(h % TILE_DIM, w % TILE_DIM);
        } else {
            page = (o * g.H + h) * g.nwp + w / g.pw;
            elem = w % g.pw;
        }
        uint32_t& cached = src == 0 ? x_cached : s_cached;
        const uint32_t slot = src == 0 ? x_slot : s_slot;
        if (cached != page) {
            const uint64_t addr = src == 0 ? x_acc.get_noc_addr(page) : s_acc.get_noc_addr(page);
            noc_async_read(addr, slot, slot_bytes);
            noc_async_read_barrier();
            cached = page;
        }
        return slot + elem * es;
    };

    // Copies n elements of row (o, h) starting at column w from x / value into the result page at
    // element offset dst_elem. In TILE the run never leaves a face row (n <= 16, same in-tile column).
    auto copy_run = [&](uint32_t src, uint32_t o, uint32_t h, uint32_t w, uint32_t n, uint32_t dst_elem) {
        if constexpr (is_tile) {
            copy_elems<es>(out + dst_elem * es, source_elem(src, o, h, w), n);
        } else {
            const Geom& g = src == 0 ? gx : gv;
            while (n > 0) {
                const uint32_t run = min_u32(n, g.pw - w % g.pw);
                copy_elems<es>(out + dst_elem * es, source_elem(src, o, h, w), run);
                n -= run;
                w += run;
                dst_elem += run;
            }
        }
    };

    // The value-tensor coordinates of result element (o, h, w) for entry i.
    auto value_outer = [&](uint32_t o, uint32_t i) -> uint32_t {
        if constexpr (mode == 0) {
            const uint32_t pre = o / (post * D);
            return (pre * K + i) * post + o % post;
        }
        return o;
    };

    // Patches one result row segment (o, h, columns [w0, w0 + n)) at result element dst_elem.
    auto patch_row = [&](uint32_t o, uint32_t h, uint32_t w0, uint32_t n, uint32_t dst_elem) {
        if constexpr (mode == 2) {
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t i = map[w0 + k];
                if (i != NONE) {
                    copy_elems<es>(out + (dst_elem + k) * es, source_elem(1, o, h, i), 1);
                } else if constexpr (!x_same_geom) {
                    copy_elems<es>(out + (dst_elem + k) * es, source_elem(0, o, h, w0 + k), 1);
                }
            }
        } else {
            const uint32_t i = map[mode == 1 ? h : (o / post) % D];
            if (i != NONE) {
                copy_run(1, value_outer(o, i), mode == 1 ? i : h, w0, n, dst_elem);
            } else if constexpr (!x_same_geom) {
                copy_run(0, o, h, w0, n, dst_elem);
            }
        }
    };

    for (uint32_t page = page_begin; page < page_begin + page_count; ++page) {
        // The previous page's write still reads the result slot.
        noc_async_writes_flushed();
        if constexpr (x_same_geom) {
            noc_async_read(x_acc.get_noc_addr(page), out, slot_bytes);
            noc_async_read_barrier();
        }
        if constexpr (is_tile) {
            const uint32_t wt = page % gy.Wt;
            const uint32_t row_tile = page / gy.Wt;
            const uint32_t o = row_tile / gy.Ht;
            const uint32_t ht = row_tile % gy.Ht;
            if constexpr (mode == 2) {
                // dim = last: list the tile's filled columns once, then copy only those per row
                // (a TILE result page always starts as input_tensor's tile: same geometry).
                uint32_t cols[TILE_DIM];
                uint32_t entries[TILE_DIM];
                uint32_t m = 0;
                for (uint32_t c = 0; c < TILE_DIM && wt * TILE_DIM + c < gy.W; ++c) {
                    const uint32_t i = map[wt * TILE_DIM + c];
                    if (i != NONE) {
                        cols[m] = c;
                        entries[m++] = i;
                    }
                }
                for (uint32_t r = 0; m > 0 && r < TILE_DIM && ht * TILE_DIM + r < gy.H; ++r) {
                    const uint32_t h = ht * TILE_DIM + r;
                    for (uint32_t k = 0; k < m; ++k) {
                        copy_elems<es>(out + tile_elem(r, cols[k]) * es, source_elem(1, o, h, entries[k]), 1);
                    }
                }
                noc_async_write(out, y_acc.get_noc_addr(page), y_page_bytes);
                continue;
            }
            for (uint32_t r = 0; r < TILE_DIM && ht * TILE_DIM + r < gy.H; ++r) {
                const uint32_t h = ht * TILE_DIM + r;
                for (uint32_t c0 = 0; c0 < TILE_DIM && wt * TILE_DIM + c0 < gy.W; c0 += FACE_DIM) {
                    const uint32_t w0 = wt * TILE_DIM + c0;
                    patch_row(o, h, w0, min_u32(FACE_DIM, gy.W - w0), tile_elem(r, c0));
                }
            }
        } else {
            const uint32_t row = page / gy.nwp;
            const uint32_t w0 = (page % gy.nwp) * gy.pw;
            if (w0 < gy.W) {
                patch_row(row / gy.H, row % gy.H, w0, min_u32(gy.pw, gy.W - w0), 0);
            }
        }
        noc_async_write(out, y_acc.get_noc_addr(page), y_page_bytes);
    }
    noc_async_write_barrier();
}
