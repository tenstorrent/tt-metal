// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// merge_rows, both data movement cores: output tiles [start, start + n) of out[r] = table[idx[r]], table = rows of the embeddings
// (row major), then those of the images (tiles). Up to COLS tiles of one output tile row at a time: the tiles of the images they need are
// read whole, then every run of rows that is contiguous in a face of the source and of the output is copied inside this L1.
// CTAs: cb (memory of this data movement core only), Kt, COLS, SLOTS, images, TensorAccessorArgs embeds, image, idx, out
// RTAs: n, start, embeds, rows of embeds, idx, out, then per image: address, end of its rows in the table

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0), Kt = get_compile_time_arg_val(1);
    constexpr uint32_t COLS = get_compile_time_arg_val(2), SLOTS = get_compile_time_arg_val(3), NI = get_compile_time_arg_val(4);
    constexpr auto e_args = TensorAccessorArgs<5>();
    constexpr auto i_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t TB = 2048, FACE = 512, LINE = 32;  // bytes of a bf16 tile, a face, a row of a face
    uint32_t left = get_arg_val<uint32_t>(0), tile = get_arg_val<uint32_t>(1);
    if (left == 0) {
        return;
    }
    const auto embeds = TensorAccessor(e_args, get_arg_val<uint32_t>(2));
    const uint32_t text = get_arg_val<uint32_t>(3);
    const auto idx = TensorAccessor(x_args, get_arg_val<uint32_t>(4));
    const auto out = TensorAccessor(o_args, get_arg_val<uint32_t>(5));

    const uint32_t src = get_write_ptr(cb), dst = src + SLOTS * COLS * TB, rows = dst + COLS * TB, list = rows + COLS * TB;
    volatile tt_l1_ptr uint32_t* pick = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list);

    auto copy = [&](uint32_t from, uint32_t to, uint32_t bytes) { noc_async_read(get_noc_addr(from), to, bytes); };
    // address of row r of tile j in a row of tiles at p, left half
    auto line = [&](uint32_t p, uint32_t j, uint32_t r) { return p + j * TB + r / 16 * 2 * FACE + r % 16 * LINE; };

    struct Run {
        uint32_t to, from, rows;  // output row, address of the first source line in tile 0 of its slot, rows
    } runs[32];
    uint32_t held = ~0u;  // the output tile row whose picks are in `list`
    while (left) {
        const uint32_t t = tile / Kt, c0 = tile % Kt;
        uint32_t n = Kt - c0 < left ? Kt - c0 : left;
        n = n < COLS ? n : COLS;
        if (held != t) {
            noc_async_read(idx.get_noc_addr(0, t * 32 * 4), list, 32 * 4);
            noc_async_read_barrier();
            held = t;
        }
        uint32_t r = 0;
        while (r < 32) {
            uint32_t slots = 0, n_runs = 0, text_rows = 0;  // text_rows: bit mask of output rows
            uint32_t slot_page[SLOTS], slot_addr[SLOTS];
            for (; r < 32;) {
                const uint32_t s = pick[r];
                if (s < text) {
                    noc_async_read(embeds.get_noc_addr(s, c0 * 64), rows + r * COLS * 64, n * 64);
                    text_rows |= 1u << r;
                    ++r;
                    continue;
                }
                uint32_t i = 0, base = text;
                while (i + 1 < NI && s >= get_arg_val<uint32_t>(7 + 2 * i)) {
                    base = get_arg_val<uint32_t>(7 + 2 * i++);
                }
                const uint32_t addr = get_arg_val<uint32_t>(6 + 2 * i), q = s - base, page = q / 32 * Kt + c0;
                uint32_t slot = 0;
                while (slot < slots && (slot_page[slot] != page || slot_addr[slot] != addr)) {
                    ++slot;
                }
                if (slot == slots) {
                    if (slots == SLOTS) {
                        break;  // the rest after these are copied
                    }
                    const auto image = TensorAccessor(i_args, addr);
                    for (uint32_t j = 0; j < n; ++j) {
                        noc_async_read(image.get_noc_addr(page + j), src + (slot * COLS + j) * TB, TB);
                    }
                    slot_page[slot] = page;
                    slot_addr[slot] = addr;
                    ++slots;
                }
                uint32_t m = 1;
                while ((r + m) % 16 && (q + m) % 16 && pick[r + m] == s + m) {
                    ++m;
                }
                runs[n_runs++] = {r, line(src + slot * COLS * TB, 0, q % 32), m};
                r += m;
            }
            noc_async_read_barrier();
            for (uint32_t k = 0; k < n_runs; ++k) {
                const uint32_t to = line(dst, 0, runs[k].to), bytes = runs[k].rows * LINE;
                for (uint32_t j = 0; j < n; ++j) {
                    copy(runs[k].from + j * TB, to + j * TB, bytes);
                    copy(runs[k].from + j * TB + FACE, to + j * TB + FACE, bytes);
                }
            }
            for (uint32_t q = 0; text_rows; ++q, text_rows >>= 1) {
                if (text_rows & 1) {
                    for (uint32_t j = 0; j < n; ++j) {
                        const uint32_t from = rows + (q * COLS + j) * 64, to = line(dst, j, q);
                        copy(from, to, LINE);
                        copy(from + LINE, to + FACE, LINE);
                    }
                }
            }
            noc_async_read_barrier();
        }
        for (uint32_t j = 0; j < n; ++j) {
            noc_async_write(dst + j * TB, out.get_noc_addr(tile + j), TB);
        }
        noc_async_write_barrier();
        tile += n;
        left -= n;
    }
}
