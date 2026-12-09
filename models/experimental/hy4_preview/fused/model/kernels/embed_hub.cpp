// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The hub of IN's gather program when the embedding table is held ONCE on the mesh, sharded by token id
// (fused/model/ends_fused.py EndsIn(sharded=True)): chip c holds the rows of tokens [c V / 32, (c + 1) V / 32) in its
// DRAM (one page a token, as the replicated table had). The pass's 8 token rows are brought to the root with the
// layer transport as it is (fused/layer_common/transport.py: the broadcast and the two-stage reduce of the MLP
// program, its sender, reduce and sum kernels unchanged):
//
//   root     reads the fed-back ids and the forced ids (two 64-byte DRAM pages; a forced id with bit 31 set wins; an
//            id outside the table reads token 0), writes the 8 token ids to the sender's staging and makes the
//            broadcast op ready: 64 bytes into the first words of every chip's partial buffer.
//   every chip (the root too): waits (bounded) for the ids; then fills its partial, 8 slots of one table row each:
//            slot r is the table row of token r when this chip holds it (one DRAM read), else zeros (DRAM reads of
//            the constants tensor's zero pages); hands the partial to the reduce (hy4l::feed_reduce).
// The reduce's sum over the chips of slot r is then token r's row plus zeros: the row itself, bit for bit (BFloat16
// values added in Float32 and rounded back; the table holds no zero, no subnormal and nothing that is not finite).
// With 8 reduce cores a part of the payload is one slot: the root's reduce core r writes token row r's two halves to
// the two site cores that spread them into F (kernels/ends_in.cpp HY4_IN_LOCAL, the program behind this one).
//
// Data movement only. Waits: the bounded wait for the ids (hy4l::wait_word: a status code and on with whatever the
// buffer holds), its own NoC barriers. Nothing waits for this kernel but the reduce (through feed_reduce, as for
// every layer hub).
//
// Compile-time args: the table's, the id tensors' and the constants' TensorAccessorArgs, then ROW_BYTES (a table
//   page), VOCAB, ROWS.
// Runtime args: 0 is_root; 1 sender NoC x | y << 16, 2 staging address, 3 ready word address, 4 the broadcast op's
//   ready bit; 5 ids address, 6 forced ids address (the root's DRAM); 7 the partial's address (this core's L1: ROWS
//   slots of ROW_BYTES; its first 64 bytes are where the ids land); 8 this chip's table address, 9 its first token,
//   10 its tokens; 11 the constants' address; 12 the index of a scratch buffer of 256 bytes on this core (the root's
//   id pages: fed back, forced, resolved);
//   then hy4l::feed_reduce's arguments.

// HY4_IN_WALK (DecodeModel(walk=True); fused/model/walk.py is this code as a Python function, and its pages): the
// ROOT does the acceptance walk of the pass before itself. It reads the read pack's four id pages (HEAD's, the fill's,
// the two draft steps': 4 x 64 B at consecutive addresses from the ids address), the forced page and the WALK PAGE
// (128 B: the tokens and positions the rows were fed, the wiring, the requests' last positions), and per row takes
// the host's forced token and position, or the walk's: a = the leading rows of its block whose fed token was HEAD's
// id of the row before; row 0 := id[row a] at P + a + 1, row k := the chain of row a at P + a + 1 + k, idle beyond
// the request's last position. The 8 tokens go out as today in words 0 .. 7 of the broadcast's 64 B, THE 8 POSITIONS
// IN ITS WORDS 8 .. 15 (zero today). The root writes what it feeds back into the walk page's first 64 B and into
// the read pack's fifth page (the host's one read of a pass then holds what the device fed). A pass that took a forced
// row CLEARS the forced page behind itself (64 B of zeros: the next pass is then the walk's without a host write),
// unless the page's word 8 is set (sticky: the same host-written pass at every replay, DecodeModel.time_pass).
// Every chip, behind the landing: the 8 positions into the first 64 B of its step page and of the two draft steps'
// pages (+ 1, + 2; an idle row stays idle), a write barrier, then ONE count in word W_GATHER of the query hub core:
// kernels/step_in.cpp (built with the same define) waits for it before it reads its page.
// Further runtime args behind hy4l::feed_reduce's (FEED_ARGS of them; index HY4_IN_WALK_ARGS): 0 the walk page's
//   address (the root's DRAM), 1 the step page's, 2 / 3 the draft steps' pages' (0: none), 4 the query hub core's
//   NoC x | y << 16, 5 the address of its word W_GATHER.
//
// HY4_IN_WALK == 2: THE DFLY2 FORM (DecodeModel(dfly=True); fused/model/walk.py ``dfly_walk`` / ``dfly_fed`` word
// for word; spec 3.6). No fill or step pages. The root reads HEAD's ids (the read pack's slot 0), the forced page,
// the DRAFT PAGE (the draft id of each draft row, by the row) and the host's SOURCE PAGE, and the walk page. Per row:
//   forced word with bit 31 (FORCED): the host's token at the walk page's position;  bit 30 (DRAFT): the host placed
//   the row at that position, its token is the draft page's word; either way the row's source is the host's word;
//   neither: the walk's row: a and the position as above; index 0: token id[first + a], else the draft page's word;
//   its source first + a. Idle rows: source NONE (0xFFFFFFFF), a host-written idle row the host's word.
// The root writes the fed tokens | positions into the walk page's first 64 B and into the read pack's slot 1, the
// rows' sources into its slot 2 (16 words, NONE beyond the 8 rows), and clears the forced page behind a pass that
// took a host row (FORCED or DRAFT) unless it is sticky. Every chip: its step page's positions, as above (the
// draft steps' page arguments are 0). Runtime args 6 and 7 behind the walk's: the draft page's and the host's source
// page's addresses (the root's DRAM).
//
// HY4_IN_WALK == 3 / 4: THE TWO IN PROGRAMS OF A DFLY2 PASS WITH A DRAFT SECTION (spec 3.6, "Kinds on the root, between
// the two IN programs"; WP6). The root's word arithmetic is kernels/dfly_in.hpp (fused/model/walk.py ``dfly_in_walk``
// / ``dfly_in_feed`` word for word; the host compiles the same header).
//   == 3 (D-in: the pass's first IN program, on the drafter's fusion table T'): the walk of form 2 (no DRAFT page
//     read). The BROADCAST IS 128 B: words 0 .. 7 the table ids (a TOKEN row its token, a DRAFT row the mask id:
//     runtime arg 8 behind the walk's; an idle row 0), 8 .. 15 the positions, 16 .. 23 the rows' sources, 24 .. 31
//     their STARTS (the block's first position: position - the wiring word's index). The root writes the FED page (the
//     read pack's slot 1) and the walk page's first 64 B with a TOKEN row's token and the word DRAFT (bit 30) on a
//     DRAFT row, | the positions; the sources into slot 2; clears the forced page as form 2. Every chip, behind the
//     landing: its step page's positions (as form 2) and its BLOCK PAGE (runtime arg 2 behind the walk's, the draft
//     steps' first page's slot, 0 in form 2: words 0 .. 7 the sources, 8 .. 15 the starts; the draft layers' row
//     readers read it, sparse_mla SM_SOURCE), a write barrier, then the count for step_in. Scratch: the root's pages in
//     bytes 0 .. 575 (ids | forced | the broadcast | the host's sources | SOURCES | the walk page | FED), the two
//     pages' images in 576 .. 703.
//   == 4 (the verify's IN behind the draft section, on the embedding table): no walk. The root reads FED (slot 1) and
//     the DRAFT page; a word with bit 30 becomes the DRAFT page's word (clamped to the table); the completed tokens |
//     positions go to FED, to the walk page's first 64 B and out in the 64-B broadcast. No forced page, no sources,
//     NO STEP KERNEL and no page write on the chips: the pass's positions, RoPE tiles and contexts are those form 3's
//     step kernel made in front of the draft section (the step page's counter advances once a pass, in form 3).
//   == 5 (a correction step's gather of a token table TG or TU, WP7; fused/dfly2/correction.py): no walk. The root
//     reads FED (slot 1, as form 3 left it) and the DRAFT page (as the step before left it) and broadcasts the 8 PREV
//     ids (kernels/dfly_in.hpp prev5: row r takes the token row r - 1 runs; row 0 token 0) in the 64-B broadcast. No
//     page write on the root or on the chips, no step kernel (form 4's landing).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "layer_common.hpp"

#ifndef HY4_IN_WALK
#define HY4_IN_WALK 0
#endif
#if HY4_IN_WALK >= 3
#include "dfly_in.hpp"
#endif

void kernel_main() {
    constexpr auto table_args = TensorAccessorArgs<0>();
    constexpr auto ids_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto const_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = const_args.next_compile_time_args_offset();
    constexpr uint32_t row_bytes = get_compile_time_arg_val(base + 0);
    constexpr uint32_t vocab = get_compile_time_arg_val(base + 1);
    constexpr uint32_t rows = get_compile_time_arg_val(base + 2);
    constexpr uint32_t PAGE = 4096;
    constexpr uint32_t IDS = 64;
    static_assert(row_bytes % PAGE == 0 && rows <= 8, "a slot is whole zero pages; 8 ids in a 64-byte page");

    hy4l::stamp(0);
    volatile tt_l1_ptr uint32_t* runs = hy4l::word(hy4l::W_RUNS);
    runs[0] = runs[0] + 1;
    const uint32_t partial = get_arg_val<uint32_t>(7);
    if (get_arg_val<uint32_t>(0)) {
        // the root: the pass's token ids to every chip
        const uint32_t scratch = (get_write_ptr(get_arg_val<uint32_t>(12)) + 63u) & ~63u;
        const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(5), IDS);
        const auto forced = TensorAccessor(ids_args, get_arg_val<uint32_t>(6), IDS);
        noc_async_read(ids.get_noc_addr(0), scratch, IDS);
        noc_async_read(forced.get_noc_addr(0), scratch + IDS, IDS);
#if HY4_IN_WALK == 1
        // scratch: [ids | forced | resolved (tokens | positions) | fill | step 1 | step 2 | the walk page (128 B)]
        constexpr uint32_t WALK = 128;
        constexpr uint32_t IDLE_FROM = 1u << 27;
        const uint32_t ids_addr = get_arg_val<uint32_t>(5);
        const uint32_t walk_addr = get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 0);
        for (uint32_t k = 1; k < 4; ++k) {
            noc_async_read(
                TensorAccessor(ids_args, ids_addr + k * IDS, IDS).get_noc_addr(0), scratch + (2 + k) * IDS, IDS);
        }
        const auto walk_page = TensorAccessor(ids_args, walk_addr, WALK);
        noc_async_read(walk_page.get_noc_addr(0), scratch + 6 * IDS, WALK);
#endif
#if HY4_IN_WALK == 2
        // scratch: [ids | forced | resolved (tokens | positions) | drafts | the host's sources | the walk's sources |
        // the walk page (128 B)]
        constexpr uint32_t WALK = 128;
        constexpr uint32_t IDLE_FROM = 1u << 27;
        constexpr uint32_t NONE = 0xFFFFFFFFu;
        const uint32_t ids_addr = get_arg_val<uint32_t>(5);
        const uint32_t walk_addr = get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 0);
        noc_async_read(
            TensorAccessor(ids_args, get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 6), IDS).get_noc_addr(0),
            scratch + 3 * IDS,
            IDS);
        noc_async_read(
            TensorAccessor(ids_args, get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 7), IDS).get_noc_addr(0),
            scratch + 4 * IDS,
            IDS);
        const auto walk_page = TensorAccessor(ids_args, walk_addr, WALK);
        noc_async_read(walk_page.get_noc_addr(0), scratch + 6 * IDS, WALK);
#endif
#if HY4_IN_WALK == 3
        // scratch: [ids | forced | the broadcast (128 B) | the host's sources | SOURCES | the walk page (128 B) | FED]
        constexpr uint32_t WALK = 128;
        const uint32_t ids_addr = get_arg_val<uint32_t>(5);
        const uint32_t walk_addr = get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 0);
        noc_async_read(
            TensorAccessor(ids_args, get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 7), IDS).get_noc_addr(0),
            scratch + 4 * IDS,
            IDS);
        const auto walk_page = TensorAccessor(ids_args, walk_addr, WALK);
        noc_async_read(walk_page.get_noc_addr(0), scratch + 6 * IDS, WALK);
#endif
#if HY4_IN_WALK == 4 || HY4_IN_WALK == 5
        // scratch: [ids | forced | the tokens | positions the rows run | the DRAFT page | FED as form 3 left it]
        // (form 5: [ids | forced | the prev ids | the DRAFT page | FED])
        constexpr uint32_t WALK = 128;
        const uint32_t ids_addr = get_arg_val<uint32_t>(5);
        const auto walk_page = TensorAccessor(ids_args, get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 0), WALK);
        noc_async_read(
            TensorAccessor(ids_args, get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 6), IDS).get_noc_addr(0),
            scratch + 3 * IDS,
            IDS);
        noc_async_read(TensorAccessor(ids_args, ids_addr + 1 * IDS, IDS).get_noc_addr(0), scratch + 4 * IDS, IDS);
#endif
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
#if HY4_IN_WALK == 2
        {
            volatile tt_l1_ptr uint32_t* drafts = words + 48;  // the draft page, by the row
            volatile tt_l1_ptr uint32_t* hsrc = words + 64;    // the host's sources
            volatile tt_l1_ptr uint32_t* src = words + 80;     // the walk's sources (the read pack's slot 2)
            volatile tt_l1_ptr uint32_t* fed = words + 96;     // the walk page: fed | pos | wiring | last
            volatile tt_l1_ptr uint32_t* pos = fed + 8;
            volatile tt_l1_ptr uint32_t* wiring = fed + 16;
            volatile tt_l1_ptr uint32_t* last = fed + 24;
            uint32_t any_host = 0;
            for (uint32_t r = 0; r < 8; ++r) {
                uint32_t token = 0;
                uint32_t position = 0xFFFFFFFFu;
                uint32_t source = NONE;
                const uint32_t force = words[16 + r];
                if (force >> 30) {  // FORCED (bit 31) or DRAFT (bit 30): the host's row
                    any_host = 1;
                    source = hsrc[r];
                    if (pos[r] < IDLE_FROM) {
                        position = pos[r];
                        token = (force >> 31) ? (force & 0x3FFFFFFFu) : drafts[r];
                    }
                } else {
                    const uint32_t first = wiring[r] & 0xFFu;
                    const uint32_t index = (wiring[r] >> 8) & 0xFFu;
                    const uint32_t width = (wiring[r] >> 16) & 0xFFu;
                    if (width != 0 && first + width <= 8 && pos[first] < IDLE_FROM) {
                        uint32_t a = 0;
                        while (a + 1 < width && pos[first + a + 1] < IDLE_FROM &&
                               fed[first + a + 1] == words[first + a]) {
                            ++a;
                        }
                        const uint32_t q = pos[first] + a + 1 + index;
                        if (q <= last[first]) {
                            position = q;
                            token = index == 0 ? words[first + a] : drafts[r];
                            source = first + a;
                        }
                    }
                }
                if (token >= vocab) {
                    token = 0;
                }
                words[32 + r] = token;
                words[40 + r] = position;
                src[r] = source;
                src[8 + r] = NONE;
            }
            // (the page's first 64 B are read above for every row before any is written: the walk's inputs are the
            // pass before's; they are written back only now)
            for (uint32_t r = 0; r < 16; ++r) {
                fed[r] = words[32 + r];
            }
            noc_async_write(scratch + 6 * IDS, walk_page.get_noc_addr(0), IDS);
            noc_async_write(scratch + 2 * IDS, TensorAccessor(ids_args, ids_addr + 1 * IDS, IDS).get_noc_addr(0), IDS);
            noc_async_write(scratch + 5 * IDS, TensorAccessor(ids_args, ids_addr + 2 * IDS, IDS).get_noc_addr(0), IDS);
            if (any_host != 0 && words[16 + 8] == 0) {  // (not sticky: the host's rows are this pass's only)
                for (uint32_t r = 0; r < 16; ++r) {
                    words[16 + r] = 0;
                }
                noc_async_write(scratch + IDS, forced.get_noc_addr(0), IDS);
            }
        }
#elif HY4_IN_WALK == 3
        {
            volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(scratch);
            const uint32_t mask = get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 8);
            const uint32_t clear = hy4w::walk3(w, w + 16, w + 64, w + 96, vocab, mask, w + 32, w + 128, w + 80);
            noc_async_write(scratch + 8 * IDS, walk_page.get_noc_addr(0), IDS);
            noc_async_write(scratch + 8 * IDS, TensorAccessor(ids_args, ids_addr + 1 * IDS, IDS).get_noc_addr(0), IDS);
            noc_async_write(scratch + 5 * IDS, TensorAccessor(ids_args, ids_addr + 2 * IDS, IDS).get_noc_addr(0), IDS);
            if (clear != 0) {  // (not sticky: the host's rows are this pass's only)
                for (uint32_t r = 0; r < 16; ++r) {
                    words[16 + r] = 0;
                }
                noc_async_write(scratch + IDS, forced.get_noc_addr(0), IDS);
            }
        }
#elif HY4_IN_WALK == 4
        {
            (void)words;
            volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(scratch);
            hy4w::feed4(w + 64, w + 48, vocab, w + 32);
            noc_async_write(scratch + 2 * IDS, walk_page.get_noc_addr(0), IDS);
            noc_async_write(scratch + 2 * IDS, TensorAccessor(ids_args, ids_addr + 1 * IDS, IDS).get_noc_addr(0), IDS);
        }
#elif HY4_IN_WALK == 5
        {
            (void)words;
            (void)walk_page;
            (void)ids_addr;
            volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(scratch);
            hy4w::prev5(w + 64, w + 48, vocab, w + 32);
        }
#elif HY4_IN_WALK
        {
            volatile tt_l1_ptr uint32_t* chain = words + 48;  // fill | step 1 | step 2: 16 words each
            volatile tt_l1_ptr uint32_t* fed = words + 96;    // the walk page: fed | pos | wiring | last
            volatile tt_l1_ptr uint32_t* pos = fed + 8;
            volatile tt_l1_ptr uint32_t* wiring = fed + 16;
            volatile tt_l1_ptr uint32_t* last = fed + 24;
            uint32_t any_forced = 0;
            for (uint32_t r = 0; r < 8; ++r) {
                uint32_t token = 0;
                uint32_t position = 0xFFFFFFFFu;
                const uint32_t force = words[16 + r];
                any_forced |= force >> 31;
                if (force >> 31) {
                    if (pos[r] < IDLE_FROM) {
                        token = force & 0x7FFFFFFFu;
                        position = pos[r];
                    }
                } else {
                    const uint32_t first = wiring[r] & 0xFFu;
                    const uint32_t index = (wiring[r] >> 8) & 0xFFu;
                    const uint32_t width = (wiring[r] >> 16) & 0xFFu;
                    if (width != 0 && first + width <= 8 && pos[first] < IDLE_FROM) {
                        uint32_t a = 0;
                        while (a + 1 < width && pos[first + a + 1] < IDLE_FROM &&
                               fed[first + a + 1] == words[first + a]) {
                            ++a;
                        }
                        const uint32_t q = pos[first] + a + 1 + index;
                        if (q <= last[first]) {
                            position = q;
                            token = index == 0 ? words[first + a] : chain[(index - 1) * 16 + first + a];
                        }
                    }
                }
                if (token >= vocab) {
                    token = 0;
                }
                words[32 + r] = token;
                words[40 + r] = position;
            }
            // (the page's first 64 B are read above for every row before any is written: the walk's inputs are the
            // pass before's; they are written back only now)
            for (uint32_t r = 0; r < 16; ++r) {
                fed[r] = words[32 + r];
            }
            noc_async_write(scratch + 6 * IDS, walk_page.get_noc_addr(0), IDS);
            noc_async_write(scratch + 2 * IDS, TensorAccessor(ids_args, ids_addr + 4 * IDS, IDS).get_noc_addr(0), IDS);
            if (any_forced != 0 && words[16 + 8] == 0) {  // (not sticky: the host's rows are this pass's only)
                for (uint32_t r = 0; r < 16; ++r) {
                    words[16 + r] = 0;
                }
                noc_async_write(scratch + IDS, forced.get_noc_addr(0), IDS);
            }
        }
#else
        for (uint32_t r = 0; r < 16; ++r) {
            uint32_t token = 0;
            if (r < rows) {
                const uint32_t force = words[16 + r];
                token = (force >> 31) ? (force & 0x7FFFFFFFu) : words[r];
                if (token >= vocab) {
                    token = 0;
                }
            }
            words[32 + r] = token;
        }
#endif
        const uint32_t sender = get_arg_val<uint32_t>(1);
        const uint32_t sx = sender & 0xFFFF;
        const uint32_t sy = sender >> 16;
#if HY4_IN_WALK == 3
        // (the 128-B broadcast: table ids | positions | sources | starts)
        noc_async_write(scratch + 2 * IDS, get_noc_addr(sx, sy, get_arg_val<uint32_t>(2)), 2 * IDS);
#else
        noc_async_write(scratch + 2 * IDS, get_noc_addr(sx, sy, get_arg_val<uint32_t>(2)), IDS);
#endif
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(sx, sy, get_arg_val<uint32_t>(3)), get_arg_val<uint32_t>(4));
        noc_async_atomic_barrier();
    }
    if (hy4l::wait_word(hy4l::W_X, 1, hy4l::ST_X)) {
        hy4l::take_word(hy4l::W_X, 1);
    }
    hy4l::stamp(1);
    invalidate_l1_cache();
    uint32_t tokens[8];
    {
        volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(partial);
        for (uint32_t r = 0; r < rows; ++r) {
            tokens[r] = landed[r];
        }
#if HY4_IN_WALK == 3
        // the pass's positions (the landing's words 8 .. 15) into the chip's step page and the rows' sources and
        // starts (words 16 .. 31) into its BLOCK page, then step_in's go. The two pages' images in this core's scratch
        // behind the root's ranges (bytes 576 .. 703); the landing itself is overwritten by the table rows below.
        {
            const uint32_t images = ((get_write_ptr(get_arg_val<uint32_t>(12)) + 63u) & ~63u) + 576u;
            volatile tt_l1_ptr uint32_t* image = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(images);
            for (uint32_t r = 0; r < 16; ++r) {
                uint32_t p = 0;
                if (r < 8) {
                    p = landed[8 + r];
                    p = p < (1u << 27) ? p : 0xFFFFFFFFu;
                }
                image[r] = p;
                image[16 + r] = landed[16 + r];  // (words 0 .. 7 the sources, 8 .. 15 the starts)
            }
            noc_async_write(
                images, get_noc_addr_from_bank_id<true>(0, get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 1)), 64u);
            noc_async_write(
                images + 64u, get_noc_addr_from_bank_id<true>(0, get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 2)), 64u);
            noc_async_write_barrier();
            const uint32_t hubq = get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 4);
            noc_semaphore_inc(get_noc_addr(hubq & 0xFFFF, hubq >> 16, get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 5)), 1);
            noc_async_atomic_barrier();
        }
#elif HY4_IN_WALK == 4 || HY4_IN_WALK == 5
        // (no page write and no step kernel: the pass's positions are the ones form 3's hubs wrote)
#elif HY4_IN_WALK
        // the pass's positions (the landing's words 8 .. 15) into the chip's step page and the draft steps' pages,
        // then step_in's go. The three pages' images are built in this core's scratch behind the root's ranges
        // (768 B: bytes 512 .. 703), the landing itself is overwritten by the table rows below.
        const uint32_t images = ((get_write_ptr(get_arg_val<uint32_t>(12)) + 63u) & ~63u) + 512u;
        volatile tt_l1_ptr uint32_t* image = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(images);
        for (uint32_t k = 0; k < 3; ++k) {
            for (uint32_t r = 0; r < 16; ++r) {
                uint32_t p = 0;
                if (r < 8) {
                    p = landed[8 + r];
                    p = p < (1u << 27) ? p + k : 0xFFFFFFFFu;
                }
                image[k * 16 + r] = p;
            }
        }
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t page_addr = get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 1 + k);
            if (page_addr != 0) {
                noc_async_write(images + k * 64u, get_noc_addr_from_bank_id<true>(0, page_addr), 64u);
            }
        }
        noc_async_write_barrier();
        const uint32_t hubq = get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 4);
        noc_semaphore_inc(get_noc_addr(hubq & 0xFFFF, hubq >> 16, get_arg_val<uint32_t>(HY4_IN_WALK_ARGS + 5)), 1);
        noc_async_atomic_barrier();
#endif
    }
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(8), row_bytes);
    const auto consts = TensorAccessor(const_args, get_arg_val<uint32_t>(11), PAGE);
    const uint32_t first = get_arg_val<uint32_t>(9);
    const uint32_t mine = get_arg_val<uint32_t>(10);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t slot = partial + r * row_bytes;
        const uint32_t local = tokens[r] - first;  // (unsigned: a token below this chip's first wraps far above)
        if (local < mine) {
            noc_async_read(table.get_noc_addr(local), slot, row_bytes);
        } else {
            for (uint32_t p = 0; p < row_bytes / PAGE; ++p) {
                noc_async_read(consts.get_noc_addr(p), slot + p * PAGE, PAGE);
            }
        }
    }
    noc_async_read_barrier();
    hy4l::stamp(2);
    hy4l::feed_reduce(13, partial);
    volatile tt_l1_ptr uint32_t* fed = hy4l::word(hy4l::W_FED);
    fed[0] = fed[0] + 1;
    hy4l::stamp(3);
}
