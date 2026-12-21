// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// ds41_kv_compressor writer (BRISC, NoC 1): build_weight_tiles once, then scatter_unit per unit.
//
// build_weight_tiles: norm_weight (1 KB, one DRAM read) -> W tiles whose every DEST lane holds w of the
// column the latent lane holds (op_design.md "DEST lane layouts"). Persistent CB, popped at the end.
// scatter_unit: latent chunks (ratio 2: 64 B = 2 rows of a 16-col segment; ratio 1: 256 B = 8 rows) to the
// TILE latent; one 320-B record per output row, assembled from the record-word tiles (per 16-value group:
// exponent word in col p, nibble words in cols 6 + p and 14 + p, p = the unit tile's parity in the record
// tile). Rows >= valid get the all-zero record. One write barrier per unit.
// Writer-tail costs (perf_experiments/writer_tail): W slices loaded once and stored to every row that holds them;
// latent chunks via one-packet stateful writes (bank coordinate + size set once per destination tile); record
// words read with plain loads at constant offsets (BRISC L1 loads dominate the record assembly).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ds41_gather.hpp"
#include "ds41_records.hpp"
#include "api/debug/kernel_profiler.hpp"
#include "ds41_kv_compressor_args.hpp"
#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

void kernel_main() {
    using namespace ds41_kv_compressor;
    constexpr uint32_t ratio = get_compile_time_arg_val(writer_ct::RATIO);
    constexpr uint32_t cb_weight_tiles = get_compile_time_arg_val(writer_ct::CB_WEIGHT_TILES);
    constexpr uint32_t cb_latent_out = get_compile_time_arg_val(writer_ct::CB_LATENT_OUT);
    constexpr uint32_t cb_record_words = get_compile_time_arg_val(writer_ct::CB_RECORD_WORDS);
    constexpr uint32_t cb_writer_scratch = get_compile_time_arg_val(writer_ct::CB_WRITER_SCRATCH);
    constexpr uint32_t x_tiles = get_compile_time_arg_val(writer_ct::X_TILES);
    constexpr uint32_t r_tiles = get_compile_time_arg_val(writer_ct::R_TILES);
    constexpr uint32_t w_tiles = get_compile_time_arg_val(writer_ct::W_TILES);
    constexpr uint32_t rows_per_unit = get_compile_time_arg_val(writer_ct::ROWS_PER_UNIT);
    constexpr uint32_t record_bytes = get_compile_time_arg_val(writer_ct::RECORD_BYTES);
    constexpr uint32_t cb_p_chunks = get_compile_time_arg_val(writer_ct::CB_P_CHUNKS);
    constexpr uint32_t tiles_in = get_compile_time_arg_val(writer_ct::TILES_IN);
    constexpr uint32_t p_wt = get_compile_time_arg_val(writer_ct::P_WT);
    constexpr uint32_t nsplit = get_compile_time_arg_val(writer_ct::NSPLIT);
    constexpr uint32_t brisc_cols = get_compile_time_arg_val(writer_ct::BRISC_COLS);
    constexpr uint32_t sem_id = get_compile_time_arg_val(writer_ct::SEM_GATHER);
    // tail_overlap: record rows [0, nc_rows) are assembled by the reader (NCRISC, the CB's consumer), rows
    // [nc_rows, rows_per_unit) here; handoff on two local semaphores (ready: NCRISC saw the push; done: this RISC
    // finished reading the record words, NCRISC may pop).
    constexpr uint32_t nc_rows = get_compile_time_arg_val(writer_ct::NC_ROWS);
    constexpr uint32_t sem_ready_id = get_compile_time_arg_val(writer_ct::SEM_REC_READY);
    constexpr uint32_t sem_done_id = get_compile_time_arg_val(writer_ct::SEM_REC_DONE);
    constexpr uint32_t out_depth = get_compile_time_arg_val(writer_ct::OUT_DEPTH);
    static_assert(nc_rows > 0 && nc_rows <= rows_per_unit, "the reader owns cb_record_words");
    constexpr auto w_args = TensorAccessorArgs<writer_ct::COUNT>();
    constexpr auto lat_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto rec_args = TensorAccessorArgs<lat_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<rec_args.next_compile_time_args_offset()>();

    const uint32_t w_addr = get_common_arg_val<uint32_t>(writer_common::W_ADDR);
    const uint32_t lat_addr = get_common_arg_val<uint32_t>(writer_common::LAT_ADDR);
    const uint32_t rec_addr = get_common_arg_val<uint32_t>(writer_common::REC_ADDR);
    const uint32_t first = get_arg_val<uint32_t>(writer_rt::FIRST);
    const uint32_t count = get_arg_val<uint32_t>(writer_rt::COUNT_UNITS);
    const uint32_t valid = get_common_arg_val<uint32_t>(writer_common::VALID);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(writer_common::P_ADDR);

    constexpr uint32_t BF16_TILE = 2048;
    constexpr uint32_t BF16_FACE = 512;
    constexpr uint32_t BF16_ROW = 32;     // 16 bf16 values = one face row
    constexpr uint32_t WORD_TILE = 1024;  // uint32 words per tile
    constexpr uint32_t lat_wt = D / 32;   // latent width in tiles (16)

    const auto w_acc = TensorAccessor(w_args, w_addr, D * 2);
    const auto lat_acc = TensorAccessor(lat_args, lat_addr, BF16_TILE);
    const auto rec_acc = TensorAccessor(rec_args, rec_addr, record_bytes);

    // Writer-local scratch (never pushed): [w raw 1 KB][rows_per_unit records][zero record]
    const uint32_t scratch = get_write_ptr(cb_writer_scratch);
    const uint32_t w_raw = scratch;
    const uint32_t rec_buf = scratch + D * 2;
    const uint32_t zero_rec = rec_buf + rows_per_unit * record_bytes;

    // W tile stores (reserve .. push); the raw w must already be in w_raw.
    auto store_w = [&]() {
        MaybeDeviceZoneScope("W-weights");
        cb_reserve_back(cb_weight_tiles, w_tiles);
        {
            const uint32_t wbase = get_write_ptr(cb_weight_tiles);
            // Each 32-B w slice loaded once into registers and stored to every face row that holds it
            // (4x ratio 2, 8x ratio 1) instead of reloaded per row. One 8-row block (256 B) per step:
            //   ratio 2: block b of face f of tile t = column c = 8t + 2f + b, rows A A B B A A B B
            //            (A = half 0, B = half 1 of c: 16 contiguous words at 64c bytes);
            //   ratio 1: c = 4t + f, half = b, all 8 rows the same slice.
            const uint32_t* wsrc = reinterpret_cast<const uint32_t*>(w_raw);
            uint32_t* wdst = reinterpret_cast<uint32_t*>(wbase);
            for (uint32_t t = 0; t < w_tiles; ++t) {
                for (uint32_t f = 0; f < 4; ++f) {
#pragma GCC unroll 2
                    for (uint32_t b = 0; b < 2; ++b) {
                        uint32_t* d = wdst + (t * BF16_TILE + f * BF16_FACE + b * 8 * BF16_ROW) / 4;
                        // compact W (norm_encode_fusion): RG 2b + s = the w vector of X tile 2t + s (r1) / X_s
                        // (r2) for block b of face f. ratio 2: 4 rows A A B B of column 8s + 2f + b; ratio 1:
                        // 4 rows of the half-b slice of column 4(2t + s) + f.
                        if constexpr (ratio == 2) {
#pragma GCC unroll 2
                            for (uint32_t s = 0; s < 2; ++s) {
                                const uint32_t* sp = wsrc + 16 * (8 * s + 2 * f + b);
                                const uint32_t a0 = sp[0], a1 = sp[1], a2 = sp[2], a3 = sp[3];
                                const uint32_t a4 = sp[4], a5 = sp[5], a6 = sp[6], a7 = sp[7];
                                const uint32_t b0 = sp[8], b1 = sp[9], b2 = sp[10], b3 = sp[11];
                                const uint32_t b4 = sp[12], b5 = sp[13], b6 = sp[14], b7 = sp[15];
                                uint32_t* r = d + 32 * s;
                                r[0] = a0;
                                r[1] = a1;
                                r[2] = a2;
                                r[3] = a3;
                                r[4] = a4;
                                r[5] = a5;
                                r[6] = a6;
                                r[7] = a7;
                                r[8] = a0;
                                r[9] = a1;
                                r[10] = a2;
                                r[11] = a3;
                                r[12] = a4;
                                r[13] = a5;
                                r[14] = a6;
                                r[15] = a7;
                                r[16] = b0;
                                r[17] = b1;
                                r[18] = b2;
                                r[19] = b3;
                                r[20] = b4;
                                r[21] = b5;
                                r[22] = b6;
                                r[23] = b7;
                                r[24] = b0;
                                r[25] = b1;
                                r[26] = b2;
                                r[27] = b3;
                                r[28] = b4;
                                r[29] = b5;
                                r[30] = b6;
                                r[31] = b7;
                            }
                        } else {
#pragma GCC unroll 2
                            for (uint32_t s = 0; s < 2; ++s) {
                                const uint32_t* sp = wsrc + 16 * (4 * (2 * t + s) + f) + 8 * b;
                                const uint32_t a0 = sp[0], a1 = sp[1], a2 = sp[2], a3 = sp[3];
                                const uint32_t a4 = sp[4], a5 = sp[5], a6 = sp[6], a7 = sp[7];
#pragma GCC unroll 4
                                for (uint32_t q = 0; q < 4; ++q) {
                                    uint32_t* r = d + 32 * s + 8 * q;
                                    r[0] = a0;
                                    r[1] = a1;
                                    r[2] = a2;
                                    r[3] = a3;
                                    r[4] = a4;
                                    r[5] = a5;
                                    r[6] = a6;
                                    r[7] = a7;
                                }
                            }
                        }
                    }
                }
            }
        }
        asm volatile("" ::: "memory");
        cb_push_back(cb_weight_tiles, w_tiles);
    };

    // ---- gather share: p col tiles [p_wt - brisc_cols, p_wt) of every unit, part by part, on NoC 1 ----
    // Written into the cb_p_chunks slots the reader reserves and pushes (count <= P_DEPTH units, asserted on
    // the host, so unit u's slot is the CB base + (u - first) units); each finished part is signalled on the
    // local semaphore the reader waits on before its push (ds41_gather.hpp).
    {
        MaybeDeviceZoneScope("W-gather");
        const auto p_acc = TensorAccessor(p_args, p_addr, ds41_gather::P_TILE);
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
        const uint32_t pbase0 = get_write_ptr(cb_p_chunks);
        for (uint32_t u = first; u < first + count; ++u) {
            const uint32_t ubase = pbase0 + (u - first) * tiles_in * ds41_gather::P_TILE;
            for (uint32_t k = 0; k < nsplit; ++k) {
                ds41_gather::issue_part<ratio, p_wt>(p_acc, u, k, p_wt - brisc_cols, brisc_cols, ubase);
                noc_async_read_barrier();
                *sem = (u - first) * nsplit + k + 1;
            }
        }
    }
    {
        noc_async_read(w_acc.get_noc_addr(0), w_raw, D * 2);
        {
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_rec);
            for (uint32_t i = 0; i < record_bytes / 4; ++i) {
                z[i] = 0;
            }
        }
        noc_async_read_barrier();
        store_w();
    }

    for (uint32_t u = first; u < first + count; ++u) {
        // ---- latent ----
        {
            MaybeDeviceZoneScope("W-wait-latent");
            cb_wait_front(cb_latent_out, x_tiles);
        }
        const uint32_t lat = get_read_ptr(cb_latent_out);
        {
            MaybeDeviceZoneScope("W-latent-issue");
            // One-packet stateful writes: the destination tile's bank coordinate + size are set once per tile,
            // each chunk then only programs the source and the bank-local destination address.
            if constexpr (ratio == 2) {
                const uint32_t r0 = 4 * u;
                const uint32_t band = r0 / 32;
                const uint32_t fvo = (r0 % 32) / 16;
                const uint32_t row0 = r0 % 16;
                for (uint32_t h = 0; h < 2; ++h) {
                    for (uint32_t f = 0; f < 4; ++f) {
                        const uint32_t c = 8 * h + 2 * f;
#pragma GCC unroll 2
                        for (uint32_t cc = 0; cc < 2; ++cc) {
                            const uint64_t dst = lat_acc.get_noc_addr(band * lat_wt + c + cc, 0);
                            noc_async_write_one_packet_set_state(dst, 2 * BF16_ROW);
                            const uint32_t dlo = static_cast<uint32_t>(dst);
#pragma GCC unroll 2
                            for (uint32_t fh = 0; fh < 2; ++fh) {
#pragma GCC unroll 2
                                for (uint32_t jp = 0; jp < 2; ++jp) {
                                    const uint32_t src_row = 8 * fh + 2 * cc + 4 * jp;
                                    const uint32_t src = lat + h * BF16_TILE + f * BF16_FACE + src_row * BF16_ROW;
                                    const uint32_t off = (2 * fvo + fh) * BF16_FACE + (row0 + 2 * jp) * BF16_ROW;
                                    noc_async_write_one_packet_with_state(src, dlo + off);
                                }
                            }
                        }
                    }
                }
            } else {
                const uint32_t band = u / 4;
                const uint32_t fv = (u % 4) / 2;
                const uint32_t rh = u % 2;
                for (uint32_t i = 0; i < 4; ++i) {
                    for (uint32_t f = 0; f < 4; ++f) {
                        const uint32_t c = 4 * i + f;
                        const uint64_t dst = lat_acc.get_noc_addr(band * lat_wt + c, 0);
                        noc_async_write_one_packet_set_state(dst, 8 * BF16_ROW);
                        const uint32_t dlo = static_cast<uint32_t>(dst) + (2 * fv) * BF16_FACE + rh * 8 * BF16_ROW;
                        const uint32_t sbase = lat + i * BF16_TILE + f * BF16_FACE;
                        noc_async_write_one_packet_with_state(sbase, dlo);
                        noc_async_write_one_packet_with_state(sbase + 8 * BF16_ROW, dlo + BF16_FACE);
                    }
                }
            }
        }  // W-latent-issue

        // ---- records: rows [nc_rows, rows_per_unit) (none when the reader takes every row) ----
        if constexpr (nc_rows < rows_per_unit) {
            volatile tt_l1_ptr uint32_t* sem_ready =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready_id));
            volatile tt_l1_ptr uint32_t* sem_done =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
            {
                MaybeDeviceZoneScope("W-wait-records");
                noc_semaphore_wait_min(sem_ready, u - first + 1);
            }
            asm volatile("" ::: "memory");  // the plain loads below must not move above the wait
            {
                MaybeDeviceZoneScope("W-records");
                // This RISC never pops cb_record_words: its read pointer stays at the CB base.
                const uint32_t* wbase_r = reinterpret_cast<const uint32_t*>(
                    get_read_ptr(cb_record_words) + ((u - first) % out_depth) * r_tiles * 4 * WORD_TILE);
                ds41_records::write_rows<ratio, rows_per_unit, record_bytes>(
                    rec_acc, wbase_r, u, nc_rows, rows_per_unit, valid, rec_buf, zero_rec);
            }
            *sem_done = u - first + 1;  // record words read (the writes source rec_buf)
        }
        {
            MaybeDeviceZoneScope("W-barrier");
            noc_async_write_barrier();
        }
        cb_pop_front(cb_latent_out, x_tiles);
    }
}
