// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// verdict_advance P1 ("advance"), S1 of VERDICT_ADVANCE_DESIGN.md: the device-side half of the host's verdict glue of
// the V2 MTP round. One program, ONE core, data movement only (no compute kernel, no semaphore, no multicast, no
// cross-core wait): it runs inside the commit trace, BEFORE the GDN commit program, and turns the round's verdict /
// draft rows into what the host used to upload for the next step:
//
//   acc[u]   = (y0[u] == d_in[u])                     d_in = lanes B..2B-1 of the ids4 row this round was fed (the
//   draft the round verified) x'[u]    = acc ? y1[u] : y0[u]    d'[u] = acc ? d1[u] : d0[u]      pos'[u] = pos[u] + 1 +
//   acc[u]
//
//   ids4        4 stream rows (uint32 RM [4, 32] = 4 pages of 128 B): [x'(B) | d'(B) | 0 ...]                 (host:
//   ``upload_ids``) pos_dev     uint32 RM [1, 1, 1, 32]: lanes 0..B-1 = pos'; lane 31 = 1 when some pos' > max_pos
//   (overflow word, 0 otherwise) table words 0..15 of the GDN commit table (uint32, ONE 64 B write): acc[u] (0 / 1) for
//   u < rows, 0 for the others    (host: ``GdnCommit.set_accept``) write mask 1  bf16 TILE [9, 1, 32, 1] (9 tile pages
//   of 2048 B): all zero except bf16 1.0 (0x3F80) at tile (pos[u] + 1) % 9, lane u, for every accepting lane
//                (host: ``PleLaneRing.set_write1``; face row of lane u = ((u >> 4) * 2) * 512 + (u & 15) * 32 bytes in
//                the tile, column 0)
//
// Every operand is an integer (the fp32 verdict / draft rows hold integer-valued ids < 2^24: they are decoded from the
// IEEE bits, truncating toward zero exactly like the host's ``.long()``; no soft-float unit), so the outputs are
// bit-identical to the bytes the host path uploads for the same verdict rows and positions. L1 scratch, every DRAM
// transfer 64 B aligned / sized in 64 B units.
//
// Compile-time args: 0 B, 1 rows (GDN commit lanes), 2 max_pos (largest legal pos'), 3 ple (write mask 1 enabled),
//   then TensorAccessorArgs of: token_row, draft_row, ids4, pos_dev, table, mask1.
// Runtime args: 0..5 buffer addresses (token_row, draft_row, ids4, pos_dev, table, mask1).
// -DVA_MUTANT=n (default 0, the shipped kernel): audit mutants M1 / M2 / M3 / M4 / M8 and one extra (see
// tests/perf/verdict_advance/p1_sim.py), NEVER set in a model run.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef VA_MUTANT
#define VA_MUTANT 0
#endif

namespace {
constexpr uint32_t cb_scratch = 0;
constexpr uint32_t l1_align = 64;
constexpr uint32_t slots = 9, tile_bytes = 2048, bf16_face_bytes = 512, bf16_row_bytes = 32;
constexpr uint32_t one_bf16 = 0x3F80;
constexpr uint32_t max_lanes = 32;
constexpr uint32_t flag_words = 16;  // the first 64 B of the commit table: lanes 0..15

// scratch layout (offsets from the 64 B aligned base)
constexpr uint32_t o_tok = 0, o_drf = 128, o_ids_in = 256, o_pos_in = 384, o_ids_out = 512, o_pos_out = 640,
                   o_flags = 768;
constexpr uint32_t o_mask = 1024, mask_bytes = slots * tile_bytes;
constexpr uint32_t scratch_bytes = o_mask + mask_bytes;

// integer-valued fp32 (non-negative, < 2^24) -> uint32: truncation toward zero, no FPU
FORCE_INLINE uint32_t f32_int(uint32_t bits) {
    const uint32_t e = (bits >> 23) & 0xff;
    if (e < 127) {
        return 0;
    }
    const uint32_t m = (bits & 0x7fffff) | 0x800000;
    const uint32_t sh = e - 127;
    return sh >= 23 ? (m << (sh - 23)) : (m >> (23 - sh));
}
}  // namespace

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t max_pos = get_compile_time_arg_val(2);
    constexpr uint32_t ple = get_compile_time_arg_val(3);
    constexpr auto tok_args = TensorAccessorArgs<4>();
    constexpr auto drf_args = TensorAccessorArgs<tok_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<drf_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    static_assert(B >= 1 && B <= 16, "P1 serves B <= 16 users (2 B lanes of one tile row)");
    static_assert(rows >= 1 && rows <= flag_words, "the flags of the lanes sit in the first 64 B of the commit table");

    const uint32_t a_tok = get_arg_val<uint32_t>(0), a_drf = get_arg_val<uint32_t>(1), a_ids = get_arg_val<uint32_t>(2),
                   a_pos = get_arg_val<uint32_t>(3), a_table = get_arg_val<uint32_t>(4),
                   a_mask = get_arg_val<uint32_t>(5);
    const auto tok = TensorAccessor(tok_args, a_tok);
    const auto drf = TensorAccessor(drf_args, a_drf);
    const auto ids = TensorAccessor(ids_args, a_ids);
    const auto pos = TensorAccessor(pos_args, a_pos);
    const auto table = TensorAccessor(table_args, a_table);
    const auto mask = TensorAccessor(mask_args, a_mask);
    const Noc noc;

    CircularBuffer cb(cb_scratch);
    cb.reserve_back(1);
    const uint32_t base = (cb.get_write_ptr() + l1_align - 1) & ~(l1_align - 1);

    // ---- reads: row 0 of the two fp32 tiles (face 0 = lanes 0..15 at byte 0, face 1 = lanes 16..31 at byte 1024), the
    // ids4 row 0, pos_dev
    noc.async_read(
        tok, CoreLocalMem<uint32_t>(base + o_tok), 64, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(
        tok, CoreLocalMem<uint32_t>(base + o_tok + 64), 64, {.page_id = 0, .offset_bytes = 1024}, {.offset_bytes = 0});
    noc.async_read(
        drf, CoreLocalMem<uint32_t>(base + o_drf), 64, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(
        drf, CoreLocalMem<uint32_t>(base + o_drf + 64), 64, {.page_id = 0, .offset_bytes = 1024}, {.offset_bytes = 0});
    noc.async_read(
        ids, CoreLocalMem<uint32_t>(base + o_ids_in), 128, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(
        pos, CoreLocalMem<uint32_t>(base + o_pos_in), 128, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();

    const CoreLocalMem<volatile uint32_t> tokw(base + o_tok), drfw(base + o_drf), idsw(base + o_ids_in),
        posw(base + o_pos_in);
    const CoreLocalMem<volatile uint32_t> ids_out(base + o_ids_out), pos_out(base + o_pos_out), flags(base + o_flags);
    const CoreLocalMem<volatile uint16_t> maskh(base + o_mask);
    const CoreLocalMem<volatile uint32_t> maskw(base + o_mask);

    for (uint32_t i = 0; i < max_lanes; ++i) {
        ids_out[i] = 0;
        pos_out[i] = 0;
    }
    for (uint32_t i = 0; i < flag_words; ++i) {
        flags[i] = 0;
    }
    if (ple) {
        for (uint32_t i = 0; i < mask_bytes / 4; ++i) {
            maskw[i] = 0;
        }
    }

    uint32_t overflow = 0;
    for (uint32_t u = 0; u < B; ++u) {
        const uint32_t y0 = f32_int(tokw[u]), y1 = f32_int(tokw[B + u]);
        const uint32_t d0 = f32_int(drfw[u]), d1 = f32_int(drfw[B + u]);
        const uint32_t d_in = idsw[B + u];
#if VA_MUTANT == 1
        const uint32_t acc = (y0 != d_in) ? 1 : 0;  // M1: acc inverted
#else
        const uint32_t acc = (y0 == d_in) ? 1 : 0;
#endif
#if VA_MUTANT == 3
        ids_out[u] = acc ? y0 : y1;  // M3: x' / d' taken from the wrong row
        ids_out[B + u] = acc ? d0 : d1;
#else
        ids_out[u] = acc ? y1 : y0;
        ids_out[B + u] = acc ? d1 : d0;
#endif
        const uint32_t p = posw[u];
#if VA_MUTANT == 2
        const uint32_t np = p + 1;  // M2: the accept flag ignored
#else
        const uint32_t np = p + 1 + acc;
#endif
        pos_out[u] = np;
        if (np > max_pos) {
            overflow = 1;
        }
        flags[u] = (u < rows) ? acc : 0;
        if (ple && acc) {
#if VA_MUTANT == 4
            const uint32_t slot = (p + 2) % slots;  // M4: write mask 1 one slot late
#else
            const uint32_t slot = (p + 1) % slots;
#endif
            maskh[(slot * tile_bytes + (u >> 4) * 2 * bf16_face_bytes + (u & 15) * bf16_row_bytes) / 2] = one_bf16;
        }
    }
    pos_out[31] = overflow;

    // ---- writes (the trace order keeps the GDN commit program behind this one: the flags are in the table before it
    // reads them)
#if VA_MUTANT != 8
    for (uint32_t s = 0; s < 4; ++s) {
        noc.async_write(
            CoreLocalMem<uint32_t>(base + o_ids_out), ids, 128, {.offset_bytes = 0}, {.page_id = s, .offset_bytes = 0});
    }
#endif
    noc.async_write(
        CoreLocalMem<uint32_t>(base + o_pos_out), pos, 128, {.offset_bytes = 0}, {.page_id = 0, .offset_bytes = 0});
#if VA_MUTANT != 11
    noc.async_write(
        CoreLocalMem<uint32_t>(base + o_flags), table, 64, {.offset_bytes = 0}, {.page_id = 0, .offset_bytes = 0});
#endif
    if (ple) {
        for (uint32_t s = 0; s < slots; ++s) {
            noc.async_write(
                CoreLocalMem<uint32_t>(base + o_mask + s * tile_bytes),
                mask,
                tile_bytes,
                {.offset_bytes = 0},
                {.page_id = s, .offset_bytes = 0});
        }
    }
    noc.async_write_barrier();
}
