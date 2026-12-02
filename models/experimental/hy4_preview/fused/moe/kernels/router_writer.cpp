// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Router core control (BRISC, NOC1) of the Hy4 decode MoE program (fused/moe/program.py): wait (bounded) for the
// hub's x (program semaphore SEM_X), start the weight streamer and compute, then send this core's FP32 score tile
// (its 32 experts for the 8 rows) to tile `column` of the hub's score buffer and count it in the hub's semaphore
// SEM_SCORES.
//
// With ROUTER_CANDIDATES this core also cuts its 32 experts to the 8 best of every row (score + bias) and sends the
// lists to the hub, which then only merges.
//
// This core's column is its sync word CFG_INDEX.
// compile-time args: [cb_x, cb_ctl, cb_out, x_tiles, hub_x, hub_y, scores_addr, bias_addr, candidates_addr]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "moe_dm.hpp"
#ifdef ROUTER_ROWS
#include "router_pick.hpp"
#endif

void kernel_main() {
#ifdef HY4_LAUNCH_ONLY  // measurement only: what launching this program costs
    return;
#endif
    invalidate_l1_cache();
    const uint32_t column = hy4moe::cfg(hy4moe::CFG_INDEX);
    constexpr uint32_t scores_addr = get_compile_time_arg_val(6);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ctl = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t x_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t hub_x = get_compile_time_arg_val(4);
    constexpr uint32_t hub_y = get_compile_time_arg_val(5);

    volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl));
    volatile tt_l1_ptr uint32_t* start = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_X));
    HY4_MARK(3, get_write_ptr(cb_x));  // (program.py role_buffers: every role's large buffer starts at one address)
    HY4_MARK(0, 0xB001);               // waiting for x
    const uint32_t released = hy4moe::wait_ge(start, 1) ? 1 : 0;
    HY4_MARK(0, 0xB002 | (released << 16));  // x seen (or given up)
    if (released) {
        start[0] = 0;  // seen: cleared for the next launch
    }
#ifdef ROUTER_EARLY  // (program.py router_prefetch) the streamer started with the kernel and asks nothing of this core
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* unused_ctl = ctl;
#else
    ctl[0] = released;    // the streamer's item count
    ctl[1] = 0xFFFFFFFF;  // no plain slots
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_LOCAL)), 1);
#endif
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
    const uint32_t t0 = hy4moe::now();  // (measurement only: this core's cycles from x to its score tile, to its end)
    uint32_t t_scores = t0;
#ifdef STREAM_STAMPS
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(7))[0] =
        t0;  // (for the reader's stamps: the same clock)
#endif
#endif
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, released);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, released);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, released);
#if defined(ROUTER_SCAN) && ROWS == 16
    // (program.py rows=16 with router_scan) The scan below for 16 token rows on the same 8 router cores: core c
    // finishes rows c and c + 8. A score tile is [16, 32] FP32 (2048 B); it goes to the other seven cores as before
    // (this RISC to the cores 0..3, the NCRISC to 4..7), then each RISC takes the K best of BOTH rows over its four
    // columns (a column's tag is waited for and cleared once, with the first row), the NCRISC leaves two half lists
    // (the first two send slots of the row buffer), and this RISC merges, computes the weights and writes the two
    // rows into the hub's picks buffer (two staging words, 64 bytes apart: the two destinations are 16 K bytes
    // apart, so they share their offset in the 16-byte word).
    if (released) {
        constexpr uint32_t K = 8;
        constexpr uint32_t NR = hy4moe::ROWS_PER_CORE;
        constexpr uint32_t COLS = hy4moe::ROUTER_COLS;
        constexpr uint32_t bias_addr = get_compile_time_arg_val(7);
        constexpr uint32_t picks_addr = get_compile_time_arg_val(9);
        constexpr uint32_t scale_q16 = get_compile_time_arg_val(10);
        constexpr uint32_t status_addr = get_compile_time_arg_val(11);
        constexpr uint32_t peers_ct = 12;
        const uint32_t scratch = get_write_ptr(cb_ctl);
        const uint32_t rowbuf = HY4_ROWBUF;
        const uint32_t scan = get_write_ptr(HY4_SCAN_CB);  // (never pushed: the buffer's base)
        cb_push_back(cb_x, x_tiles);                       // written by the hub's multicast
        // every expert's bias, from the hub's table while compute runs
        noc_async_read(get_noc_addr(hub_x, hub_y, bias_addr), scan + hy4moe::SCAN_BIAS, 1024);
        HY4_MARK(0, 0xB003);  // waiting for the score tile
        cb_wait_front(cb_out, 1);
        HY4_MARK(0, 0xB004);  // the score tile is there; waiting for the bias
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        t_scores = hy4moe::now();
#endif
        noc_async_read_barrier();
        HY4_MARK(0, 0xB005);  // sending the tile, scanning
        invalidate_l1_cache();
        const uint32_t tile = get_read_ptr(cb_out);
        const int32_t* bias = reinterpret_cast<const int32_t*>(scan + hy4moe::SCAN_BIAS);
        auto tag_of = [&](uint32_t c) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::scan_tag(rowbuf, c));
        };
        tag_of(column)[0] = 1;  // (this core's own tag: the source of its tag writes)
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(12))[0] = hy4moe::now() - t0;
#endif
        volatile tt_l1_ptr uint32_t* cut_go =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_GO));
        volatile tt_l1_ptr uint32_t* cut_done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_DONE));
        cut_done[0] = 0;
        cut_go[0] = tile;  // the NCRISC starts on the tile's address
        bool sending = true;
        // (the tile to a core, then the tag through the same command buffer to the same core: it lands after it)
        auto send_tile = [&](uint32_t p) {
            if (p == column || !sending) {
                return;
            }
            const uint32_t px = kernel_compile_time_args[peers_ct + 2 * p];
            const uint32_t py = kernel_compile_time_args[peers_ct + 2 * p + 1];
            const uint32_t tag = hy4moe::scan_tag(rowbuf, column);
            sending = hy4moe::write_buf_free();
            if (sending) {
                noc_async_write(
                    tile,
                    get_noc_addr(px, py, scan + hy4moe::SCAN_TILES + column * hy4moe::SCAN_TILE_BYTES),
                    hy4moe::SCAN_TILE_BYTES);
                sending = hy4moe::write_buf_free();
            }
            if (sending) {
                noc_async_write(tag, get_noc_addr(px, py, tag), 4);
            }
        };
        auto column_tile = [&](uint32_t c) {
            return reinterpret_cast<const uint32_t*>(
                c == column ? tile : scan + hy4moe::SCAN_TILES + c * hy4moe::SCAN_TILE_BYTES);
        };
        for (uint32_t p = 0; p < COLS / 2; ++p) {
            send_tile(p);
        }
        hy4moe::Candidate best[NR][K];
        for (uint32_t i = 0; i < NR; ++i) {
            for (uint32_t j = 0; j < K; ++j) {
                best[i][j].key = INT32_MIN;
                best[i][j].score = 0;
                best[i][j].id = 0;
            }
        }
        bool all = true;
        auto scan_columns = [&](uint32_t c0, uint32_t c1) {
            for (uint32_t c = c0; c < c1; ++c) {
                for (uint32_t i = 0; i < NR; ++i) {  // (the column's tag: waited for and cleared with the first row)
                    all = hy4moe::scan_column<K>(
                              best[i],
                              c,
                              column + i * COLS,
                              column_tile(c),
                              bias,
                              (c == column || i > 0) ? nullptr : tag_of(c)) &&
                          all;
                }
            }
        };
        scan_columns(0, COLS / 2);
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(13))[0] = hy4moe::now() - t0;
#endif
        HY4_MARK(0, 0xB006);  // its half scanned; waiting for the NCRISC's
        if (hy4moe::wait_ge(cut_done, 1)) {
            invalidate_l1_cache();
            for (uint32_t i = 0; i < NR; ++i) {
                volatile tt_l1_ptr uint32_t* half = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    hy4moe::scan_half(rowbuf) + i * hy4moe::ROW_SLOT);
                for (uint32_t j = 0; j < K; ++j) {  // (ids above this RISC's: an equal key stays behind)
                    hy4moe::insert_candidate<K>(
                        best[i],
                        static_cast<int32_t>(half[3 * j]),
                        static_cast<int32_t>(half[3 * j + 1]),
                        half[3 * j + 2]);
                }
            }
        } else {
            cut_go[0] = 0;  // (the NCRISC gave up before it was asked: its half is done here)
            for (uint32_t p = COLS / 2; p < COLS; ++p) {
                send_tile(p);
            }
            scan_columns(COLS / 2, COLS);
            hy4moe::report(hub_x, hub_y, status_addr, hy4moe::ST_ROUTER, 8, scratch);
        }
        cut_done[0] = 0;
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(14))[0] = hy4moe::now() - t0;
#endif
        HY4_MARK(0, 0xB007 | (static_cast<uint32_t>(all) << 16));  // weights, the rows' results to the hub
        for (uint32_t i = 0; i < NR; ++i) {
            int32_t sq[K];
            uint16_t weights[K];
            for (uint32_t j = 0; j < K; ++j) {
                sq[j] = best[i][j].score;
            }
            hy4moe::pick_weights<K>(sq, scale_q16, weights);
            // row `column + i COLS` of [ROWS][K ids | K weights] uint16
            const uint32_t dst = picks_addr + (column + i * COLS) * 4 * K;
            const uint32_t stage = rowbuf + hy4moe::ROW_PICKS + 64 * i + (dst & 15u);  // (congruent mod 16 with dst)
            volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage);
            for (uint32_t j = 0; j < K; ++j) {
                out[j] = static_cast<uint16_t>(best[i][j].id);
                out[K + j] = weights[j];
            }
            if (hy4moe::write_buf_free()) {
                noc_async_write(stage, get_noc_addr(hub_x, hub_y, dst), 4 * K);
            }
        }
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(15))[0] = hy4moe::now() - t0;
#endif
        if (hy4moe::write_buf_free()) {  // the FP32 scores, for the host
            noc_async_write(
                tile,
                get_noc_addr(hub_x, hub_y, scores_addr + column * hy4moe::ROW_TILE_BYTES_F32),
                hy4moe::ROW_TILE_BYTES_F32);
            hy4moe::writes_flushed();  // (every write out of the tile has taken its data before it is popped)
        }
        cb_pop_front(cb_out, 1);
        if (!all || !sending) {
            hy4moe::report(hub_x, hub_y, status_addr, hy4moe::ST_ROUTER, all ? 5 : 6, scratch);
        }
    }
#elif defined(ROUTER_SCAN)
    // (program.py router_scan; with ROUTER_ROWS and ROUTER_CUT2 defined: the hub's side and the two hand-over words
    // are theirs) Router core r finishes row r from ALL 256 scores: every core sends its score tile to the other
    // seven (the tile, then a tag word, plain writes; this RISC to the cores 0..3, the NCRISC to 4..7), then this
    // RISC takes the K best of its row over the columns 0..3 and the NCRISC over 4..7 (router_pick.hpp scan_column:
    // the hub's keys and order), and this RISC merges the two halves, computes the weights and writes the row into
    // the hub's picks buffer. Against ROUTER_ROWS with ROUTER_CUT2: 256 candidates a core as before, but one list
    // of K over 128 candidates a RISC (about 30 insertions) in place of four lists of K over 32 (about 76), and no
    // merge of 64.
    if (released) {
        constexpr uint32_t K = 8;
        constexpr uint32_t bias_addr = get_compile_time_arg_val(7);
        constexpr uint32_t picks_addr = get_compile_time_arg_val(9);
        constexpr uint32_t scale_q16 = get_compile_time_arg_val(10);
        constexpr uint32_t status_addr = get_compile_time_arg_val(11);
        constexpr uint32_t peers_ct = 12;
        const uint32_t scratch = get_write_ptr(cb_ctl);
        const uint32_t rowbuf = HY4_ROWBUF;
        const uint32_t scan = get_write_ptr(HY4_SCAN_CB);  // (never pushed: the buffer's base)
        cb_push_back(cb_x, x_tiles);                       // written by the hub's multicast
        // every expert's bias, from the hub's table while compute runs
        noc_async_read(get_noc_addr(hub_x, hub_y, bias_addr), scan + hy4moe::SCAN_BIAS, 1024);
        HY4_MARK(0, 0xB003);  // waiting for the score tile
        cb_wait_front(cb_out, 1);
        HY4_MARK(0, 0xB004);  // the score tile is there; waiting for the bias
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        t_scores = hy4moe::now();
#endif
        noc_async_read_barrier();
        HY4_MARK(0, 0xB005);  // sending the tile, scanning
        invalidate_l1_cache();
        const uint32_t tile = get_read_ptr(cb_out);
        const int32_t* bias = reinterpret_cast<const int32_t*>(scan + hy4moe::SCAN_BIAS);
        auto tag_of = [&](uint32_t c) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::scan_tag(rowbuf, c));
        };
        tag_of(column)[0] = 1;  // (this core's own tag: the source of its tag writes)
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(12))[0] = hy4moe::now() - t0;
#endif
        volatile tt_l1_ptr uint32_t* cut_go =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_GO));
        volatile tt_l1_ptr uint32_t* cut_done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_DONE));
        cut_done[0] = 0;
        cut_go[0] = tile;  // the NCRISC starts on the tile's address
        bool sending = true;
        // (the tile to a core, then the tag through the same command buffer to the same core: it lands after it)
        auto send_tile = [&](uint32_t p) {
            if (p == column || !sending) {
                return;
            }
            const uint32_t px = kernel_compile_time_args[peers_ct + 2 * p];
            const uint32_t py = kernel_compile_time_args[peers_ct + 2 * p + 1];
            const uint32_t tag = hy4moe::scan_tag(rowbuf, column);
            sending = hy4moe::write_buf_free();
            if (sending) {
                noc_async_write(
                    tile,
                    get_noc_addr(px, py, scan + hy4moe::SCAN_TILES + column * hy4moe::SCAN_TILE_BYTES),
                    hy4moe::SCAN_TILE_BYTES);
                sending = hy4moe::write_buf_free();
            }
            if (sending) {
                noc_async_write(tag, get_noc_addr(px, py, tag), 4);
            }
        };
        auto column_tile = [&](uint32_t c) {
            return reinterpret_cast<const uint32_t*>(
                c == column ? tile : scan + hy4moe::SCAN_TILES + c * hy4moe::SCAN_TILE_BYTES);
        };
        for (uint32_t p = 0; p < ROWS / 2; ++p) {
            send_tile(p);
        }
        hy4moe::Candidate best[K];
        for (uint32_t j = 0; j < K; ++j) {
            best[j].key = INT32_MIN;
            best[j].score = 0;
            best[j].id = 0;
        }
        bool all = true;
        for (uint32_t c = 0; c < ROWS / 2; ++c) {
            all =
                hy4moe::scan_column<K>(best, c, column, column_tile(c), bias, c == column ? nullptr : tag_of(c)) && all;
        }
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(13))[0] = hy4moe::now() - t0;
#endif
        HY4_MARK(0, 0xB006);  // its half scanned; waiting for the NCRISC's
        if (hy4moe::wait_ge(cut_done, 1)) {
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* half =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::scan_half(rowbuf));
            for (uint32_t j = 0; j < K; ++j) {  // (ids above this RISC's: an equal key stays behind)
                hy4moe::insert_candidate<K>(
                    best, static_cast<int32_t>(half[3 * j]), static_cast<int32_t>(half[3 * j + 1]), half[3 * j + 2]);
            }
        } else {
            cut_go[0] = 0;  // (the NCRISC gave up before it was asked: its half is done here)
            for (uint32_t p = ROWS / 2; p < ROWS; ++p) {
                send_tile(p);
            }
            for (uint32_t c = ROWS / 2; c < ROWS; ++c) {
                all =
                    hy4moe::scan_column<K>(best, c, column, column_tile(c), bias, c == column ? nullptr : tag_of(c)) &&
                    all;
            }
            hy4moe::report(hub_x, hub_y, status_addr, hy4moe::ST_ROUTER, 8, scratch);
        }
        cut_done[0] = 0;
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(14))[0] = hy4moe::now() - t0;
#endif
        HY4_MARK(0, 0xB007 | (static_cast<uint32_t>(all) << 16));  // weights, the row's result to the hub
        int32_t sq[K];
        uint16_t weights[K];
        for (uint32_t j = 0; j < K; ++j) {
            sq[j] = best[j].score;
        }
        hy4moe::pick_weights<K>(sq, scale_q16, weights);
        const uint32_t dst = picks_addr + column * 4 * K;  // row `column` of [ROWS][K ids | K weights] uint16
        const uint32_t stage = rowbuf + hy4moe::ROW_PICKS + (dst & 15u);  // (congruent mod 16 with the destination)
        if ((stage & 3u) == 0) {
            // the same bytes as word stores (little endian: the even entry in the low half)
            volatile tt_l1_ptr uint32_t* out32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
            for (uint32_t j = 0; j < K / 2; ++j) {
                out32[j] = (best[2 * j].id & 0xFFFFu) | ((best[2 * j + 1].id & 0xFFFFu) << 16);
                out32[K / 2 + j] =
                    static_cast<uint32_t>(weights[2 * j]) | (static_cast<uint32_t>(weights[2 * j + 1]) << 16);
            }
        } else {
            volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage);
            for (uint32_t j = 0; j < K; ++j) {
                out[j] = static_cast<uint16_t>(best[j].id);
                out[K + j] = weights[j];
            }
        }
        if (hy4moe::write_buf_free()) {
            noc_async_write(stage, get_noc_addr(hub_x, hub_y, dst), 4 * K);
        }
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(15))[0] = hy4moe::now() - t0;
#endif
        if (hy4moe::write_buf_free()) {  // the FP32 scores, for the host
            noc_async_write(
                tile,
                get_noc_addr(hub_x, hub_y, scores_addr + column * hy4moe::ROW_TILE_BYTES_F32),
                hy4moe::ROW_TILE_BYTES_F32);
            hy4moe::writes_flushed();  // (every write out of the tile has taken its data before it is popped)
        }
        cb_pop_front(cb_out, 1);
        if (!all || !sending) {
            hy4moe::report(hub_x, hub_y, status_addr, hy4moe::ST_ROUTER, all ? 5 : 6, scratch);
        }
    }
#elif defined(ROUTER_ROWS)
    // (program.py router_rows) The top K of row r is finished on router core r instead of on the hub, the 8 rows at
    // once: every router core cuts its 32 experts to the K best of each row (as with ROUTER_CANDIDATES), hands row
    // r's list to core r (a write of the list, then a write of a tag word: plain writes, no atomics), core r merges
    // the 8 lists of its row in column order (the hub's merge, list by list), computes the weights with the hub's
    // arithmetic (router_pick.hpp) and writes [K ids | K weights] into the hub's picks buffer. The hub then only
    // builds the union. compile-time args from 9: picks_addr, scale_q16, status_addr, then the router cores' NoC
    // x, y in column order. The row buffer: router_pick.hpp.
    if (released) {
        constexpr uint32_t K = 8;
        constexpr uint32_t bias_addr = get_compile_time_arg_val(7);
        constexpr uint32_t picks_addr = get_compile_time_arg_val(9);
        constexpr uint32_t scale_q16 = get_compile_time_arg_val(10);
        constexpr uint32_t status_addr = get_compile_time_arg_val(11);
        constexpr uint32_t peers_ct = 12;
        static_assert(K * sizeof(hy4moe::Candidate) == hy4moe::ROW_LIST_BYTES, "a list is K candidates");
        const uint32_t scratch = get_write_ptr(cb_ctl);  // [16 control | 128 bias], on 16-byte words
        const uint32_t rowbuf = HY4_ROWBUF;
        cb_push_back(cb_x, x_tiles);  // written by the hub's multicast
        // the bias of this column's 32 experts, from the hub's table while compute runs
        noc_async_read(get_noc_addr(hub_x, hub_y, bias_addr + column * 128), scratch + 16, 128);
        HY4_MARK(0, 0xB003);  // waiting for the score tile
        cb_wait_front(cb_out, 1);
        HY4_MARK(0, 0xB004);  // the score tile is there; waiting for the bias
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        t_scores = hy4moe::now();
#endif
        noc_async_read_barrier();
        HY4_MARK(0, 0xB005);  // cutting
        invalidate_l1_cache();
        const int32_t* bias = reinterpret_cast<const int32_t*>(scratch + 16);
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_out));
        // (measurement only, this core's sync words 12..15: cycles after x to the bias in hand, the lists cut and
        // sent, the other columns' lists in, the row's result sent)
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(12))[0] = hy4moe::now() - t0;
#endif
        // 1. this column's K best of every row; row r's list to router core r
        bool sending = true;
        // (a row's list to its core: two writes through the same command buffer to the same core, so the tag lands
        // after the list)
        auto send_row = [&](uint32_t r) {
            if (r == column || !sending) {
                return;
            }
            const uint32_t slot = rowbuf + hy4moe::ROW_SEND + r * hy4moe::ROW_SLOT;
            const uint32_t px = kernel_compile_time_args[peers_ct + 2 * r];
            const uint32_t py = kernel_compile_time_args[peers_ct + 2 * r + 1];
            const uint32_t dst = rowbuf + hy4moe::ROW_RECV + column * hy4moe::ROW_SLOT;
            sending = hy4moe::write_buf_free();
            if (sending) {
                noc_async_write(slot, get_noc_addr(px, py, dst), hy4moe::ROW_LIST_BYTES);
                sending = hy4moe::write_buf_free();
            }
            if (sending) {
                noc_async_write(slot + hy4moe::ROW_LIST_BYTES, get_noc_addr(px, py, dst + hy4moe::ROW_LIST_BYTES), 4);
            }
        };
#ifdef ROUTER_CUT2
        // The NCRISC of this core (stream_reader.cpp STREAM_THEN_CUT), idle once the weights are in, cuts the upper
        // half of the rows while this RISC cuts and sends the lower half: the same function on the same tile and
        // bias, so the same lists. It is started by the tile's address in SEM_CUT_GO and answers in SEM_CUT_DONE
        // (bounded: without its answer the upper rows are cut here).
        volatile tt_l1_ptr uint32_t* cut_go =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_GO));
        volatile tt_l1_ptr uint32_t* cut_done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_DONE));
        cut_done[0] = 0;
        cut_go[0] = reinterpret_cast<uint32_t>(tile);
        for (uint32_t r = 0; r < ROWS / 2; ++r) {
            hy4moe::cut_rows<K>(tile, bias, column, rowbuf, r, r + 1);
            send_row(r);
        }
        if (!hy4moe::wait_ge(cut_done, 1)) {
            cut_go[0] = 0;  // (the NCRISC gave up before it was asked: nothing stays set for the next launch)
            hy4moe::cut_rows<K>(tile, bias, column, rowbuf, ROWS / 2, ROWS);
            hy4moe::report(hub_x, hub_y, status_addr, hy4moe::ST_ROUTER, 8, scratch);
        }
        cut_done[0] = 0;
        invalidate_l1_cache();
        for (uint32_t r = ROWS / 2; r < ROWS; ++r) {
            send_row(r);
        }
#else
        for (uint32_t r = 0; r < ROWS; ++r) {
            hy4moe::cut_rows<K>(tile, bias, column, rowbuf, r, r + 1);
            send_row(r);
        }
#endif
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(13))[0] = hy4moe::now() - t0;
#endif
        HY4_MARK(0, 0xB006);  // lists cut and sent; waiting for the other columns' lists
        // 2. the other columns' lists of this core's row (bounded: a list that never comes leaves what the slot
        //    held, valid candidates of an earlier launch or zeros, and a code in the status words)
        bool all = false;
        for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT && !all; ++spin) {
            invalidate_l1_cache();
            all = true;
            for (uint32_t c = 0; c < ROWS; ++c) {
                if (c != column &&
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        rowbuf + hy4moe::ROW_RECV + c * hy4moe::ROW_SLOT + hy4moe::ROW_LIST_BYTES)[0] == 0) {
                    all = false;
                }
            }
        }
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(14))[0] = hy4moe::now() - t0;
#endif
        HY4_MARK(0, 0xB007 | (static_cast<uint32_t>(all) << 16));  // merging
        // 3. the merge in column order (ties to the lower id), the weights, the row's result to the hub
        hy4moe::Candidate best[K];
        for (uint32_t j = 0; j < K; ++j) {
            best[j].key = INT32_MIN;
            best[j].score = 0;
            best[j].id = 0;
        }
        for (uint32_t c = 0; c < ROWS; ++c) {
            const uint32_t slot = c == column ? rowbuf + hy4moe::ROW_SEND + column * hy4moe::ROW_SLOT
                                              : rowbuf + hy4moe::ROW_RECV + c * hy4moe::ROW_SLOT;
            volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
            for (uint32_t j = 0; j < K; ++j) {
                hy4moe::insert_candidate<K>(
                    best, static_cast<int32_t>(list[3 * j]), static_cast<int32_t>(list[3 * j + 1]), list[3 * j + 2]);
            }
            if (c != column) {
                list[hy4moe::ROW_LIST_BYTES / 4] = 0;  // the tag, cleared for the next launch
            }
        }
        int32_t sq[K];
        uint16_t weights[K];
        for (uint32_t j = 0; j < K; ++j) {
            sq[j] = best[j].score;
        }
        hy4moe::pick_weights<K>(sq, scale_q16, weights);
        const uint32_t dst = picks_addr + column * 4 * K;  // row `column` of [ROWS][K ids | K weights] uint16
        const uint32_t stage = rowbuf + hy4moe::ROW_PICKS + (dst & 15u);  // (congruent mod 16 with the destination)
        volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage);
        for (uint32_t j = 0; j < K; ++j) {
            out[j] = static_cast<uint16_t>(best[j].id);
            out[K + j] = weights[j];
        }
        if (hy4moe::write_buf_free()) {
            noc_async_write(stage, get_noc_addr(hub_x, hub_y, dst), 4 * K);
        }
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(15))[0] = hy4moe::now() - t0;
#endif
        if (hy4moe::write_buf_free()) {  // the FP32 scores, for the host
            noc_async_write(
                get_read_ptr(cb_out),
                get_noc_addr(hub_x, hub_y, scores_addr + column * hy4moe::ROW_TILE_BYTES_F32),
                hy4moe::ROW_TILE_BYTES_F32);
            hy4moe::writes_flushed();
        }
        cb_pop_front(cb_out, 1);
        if (!all || !sending) {
            hy4moe::report(hub_x, hub_y, status_addr, hy4moe::ST_ROUTER, all ? 6 : 5, scratch);
        }
    }
#else
    if (released) {
        cb_push_back(cb_x, x_tiles);  // written by the hub's multicast
        cb_wait_front(cb_out, 1);
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
        t_scores = hy4moe::now();
#endif
#ifdef ROUTER_CANDIDATES
        // this column's K best experts of every row, by score + bias (Q30; the bias of the 32 experts read from the
        // hub's table while compute ran): best first, ties to the lower id
        {
            constexpr uint32_t K = 8;
            constexpr uint32_t bias_addr = get_compile_time_arg_val(7);
            constexpr uint32_t cand_addr = get_compile_time_arg_val(8);
            const uint32_t scratch =
                get_write_ptr(cb_ctl);  // [16 control | 128 bias | candidates], all on 16-byte words
            noc_async_read(get_noc_addr(hub_x, hub_y, bias_addr + column * 128), scratch + 16, 128);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const int32_t* bias = reinterpret_cast<const int32_t*>(scratch + 16);
            const uint32_t* tile = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_out));
            hy4moe::Candidate* cand = reinterpret_cast<hy4moe::Candidate*>(scratch + 144);
            for (uint32_t r = 0; r < ROWS; ++r) {
                hy4moe::Candidate* best = cand + r * K;
                for (uint32_t j = 0; j < K; ++j) {
                    best[j].key = INT32_MIN;
                    best[j].score = 0;
                    best[j].id = 0;
                }
                for (uint32_t face = 0; face < 2; ++face) {
                    const uint32_t* w = tile + (face * ROWS + r) * 16;
                    for (uint32_t j = 0; j < 16; ++j) {
                        const int32_t s = hy4moe::q30(w[j]);
                        hy4moe::insert_candidate<K>(best, s + bias[face * 16 + j], s, column * 32 + face * 16 + j);
                    }
                }
            }
            constexpr uint32_t cand_bytes = ROWS * K * sizeof(hy4moe::Candidate);
            if (hy4moe::write_buf_free()) {
                noc_async_write(scratch + 144, get_noc_addr(hub_x, hub_y, cand_addr + column * cand_bytes), cand_bytes);
            }
        }
#endif
        if (hy4moe::write_buf_free()) {  // (bounded NOC waits)
            noc_async_write(
                get_read_ptr(cb_out),
                get_noc_addr(hub_x, hub_y, scores_addr + column * hy4moe::ROW_TILE_BYTES_F32),
                hy4moe::ROW_TILE_BYTES_F32);
            hy4moe::writes_flushed();
        }
        cb_pop_front(cb_out, 1);
    }
#endif  // ROUTER_ROWS
#ifdef ROUTER_CUT2
    if (!released) {  // (the NCRISC waits for a tile or for this)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_GO))[0] = 0xFFFFFFFFu;
    }
#endif
#if defined(ROUTER_EARLY) || defined(ROUTER_ROWS)
    if (!released) {  // (the start word never came: said in the status words, which the forms before did not)
        hy4moe::report(hub_x, hub_y, get_compile_time_arg_val(11), hy4moe::ST_ROUTER, 7, get_write_ptr(cb_ctl));
    }
#endif
    HY4_MARK(0, 0xB008);  // counting itself on the hub
    // counted either way: the hub does not wait for a core that gave up
    if (hy4moe::atomic_buf_free()) {
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, hy4moe::sem(hy4moe::SEM_SCORES)), 1);
        hy4moe::atomics_flushed();
    }
    HY4_MARK(0, 0xB0FF);  // ended
#if defined(HY4_TIMING) && defined(ROUTER_STAMPS)
    hy4moe::report_timing(
        hub_x, hub_y, get_compile_time_arg_val(11), t_scores - t0, hy4moe::now() - t0, get_write_ptr(cb_ctl));
#endif
}
