// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm worker writer (BRISC / NoC1). Block operations (op_design.md -> Block schedule):
//   publish_records_block  column 0 of each stat tile of cb_partial -> a 128 B fp32 record, written into BOTH hubs'
//                          stats tables at slot(p) + ((tr * k + m) * nstats + s) * 128; one barrier; one
//                          records_local increment per hub
//   store_own_block        the normalized block (cb_out_block, kept resident: the ports pull it from here) -> own
//                          output pages (aligned) / own staging slot (R_U); then one own_ready increment per port
//   assemble_block (R_U)   after every port announced its arrivals landed: the worker's output tiles, each built
//                          from the staging slots by element-shifted copies (segments split at 16-column faces on
//                          both sides), written to the output
//
// Raw dataflow (documented): record extraction and the element-shifted assembly are word / datum L1 copies no
// helper expresses (op_design.md "Helpers considered and rejected").

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "agrn_worker_args.hpp"

#ifndef AGRN_RP_V
#define AGRN_RP_V 0
#endif
#if AGRN_RP_V >= 4
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#endif
#if AGRN_RP_V >= 6
#include "agrn_affine.hpp"
#endif

using namespace agrn;

namespace {

inline uint32_t f32_tile_word(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

// Byte offset of datum (row, col) in a 32x32 tile of `eb`-byte datums.
inline uint32_t tile_datum_offset(uint32_t row, uint32_t col, uint32_t eb) {
    return ((((row >> 4) * 2 + (col >> 4)) * 256) + (row & 15) * 16 + (col & 15)) * eb;
}

template <uint32_t eb>
inline void copy_datums(uint32_t dst, uint32_t src, uint32_t n) {
    if constexpr (eb == 4) {
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        for (uint32_t i = 0; i < n; ++i) {
            d[i] = s[i];
        }
    } else {
        volatile tt_l1_ptr uint16_t* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        volatile tt_l1_ptr uint16_t* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        for (uint32_t i = 0; i < n; ++i) {
            d[i] = s[i];
        }
    }
}

}  // namespace

void kernel_main() {
    const WorkerId w = my_worker_id();
    if (!w.active) {
        return;
    }
    constexpr auto x_args = TensorAccessorArgs<WORKER_CT_ARGS>();
    constexpr auto dst_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto out_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();

    const uint32_t p = get_common_arg_val<uint32_t>(CRT_P);
    const uint32_t table = get_write_ptr(cb_stats_table);  // same address on every core of every chip
    const uint32_t fwd_hub = get_common_arg_val<uint32_t>(CRT_FWD_HUB);
    const uint32_t bwd_hub = get_common_arg_val<uint32_t>(CRT_BWD_HUB);
    const uint32_t far_port = get_common_arg_val<uint32_t>(CRT_FAR_PORT);  // 0: none
    constexpr uint32_t slot_bytes = R * KT * nstats_t * RECORD_BYTES;
    constexpr uint32_t f32_tile_bytes = TILE * TILE * 4;
    const uint32_t staging = get_write_ptr(cb_record_staging);

#if AGRN_RP_V >= 6
    // ---- worker constants + affine slices (EXPERIMENT reader_prefix V6) ----
    // The writer is idle until compute's first stats: it builds the 1.0 reduce scaler (compute's first input after
    // x) and issues the gamma / beta slice reads (agrn_affine.hpp), so the reader reaches the stats round with only x
    // and the combine constants. A direct slice is pushed as soon as it lands if that is before compute's first
    // stats (polled), else after the records; a scratch-built slice (element copy) always after the records.
    [[maybe_unused]] constexpr auto gamma_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto beta_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    {
        AGRN_ZONE("wr_scal");
        dataflow_kernel_lib::
            calculate_and_prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>();
    }
    bool g_dir = false;
    bool b_dir = false;
    uint32_t g_scratch = 0;
    uint32_t b_scratch = 0;
    if constexpr (has_gamma) {
        AGRN_ZONE("wr_ab_issue");
        g_scratch = (get_write_ptr(cb_gamma_rows) + 63) & ~63u;
        b_scratch = g_scratch + (cw_nom + 2) * 128;
        g_dir = affine_direct<cb_gamma>();
#if !defined(AGRN_ABL_NO_GAMMA)
        affine_issue<cb_gamma>(
            TensorAccessor(gamma_args, get_common_arg_val<uint32_t>(CRT_GAMMA_ADDR), gamma_src_page_bytes),
            p,
            w,
            g_scratch,
            g_dir);
#endif
        if constexpr (has_beta) {
            b_dir = affine_direct<cb_beta>();
#if !defined(AGRN_ABL_NO_GAMMA)
            affine_issue<cb_beta>(
                TensorAccessor(beta_args, get_common_arg_val<uint32_t>(CRT_BETA_ADDR), gamma_src_page_bytes),
                p,
                w,
                b_scratch,
                b_dir);
#endif
        }
    }
    bool ab_done = !has_gamma;
    auto ab_finish = [&]() {
        AGRN_ZONE("wr_ab_fin");
        noc_async_read_barrier();
#if defined(AGRN_ABL_NO_GAMMA)  // ablation: pages pushed unread (nothing was issued or reserved)
        cb_reserve_back(cb_gamma, w.cw);
        cb_push_back(cb_gamma, w.cw);
        if constexpr (has_beta) {
            cb_reserve_back(cb_beta, w.cw);
            cb_push_back(cb_beta, w.cw);
        }
#else
        affine_finish<cb_gamma>(p, w, g_scratch, g_dir);
        if constexpr (has_beta) {
            affine_finish<cb_beta>(p, w, b_scratch, b_dir);
        }
#endif
        ab_done = true;
    };
    if constexpr (has_gamma && !pre_combine) {
        // direct slices: push as soon as they land, unless compute's first stats come first
        if (g_dir && (!has_beta || b_dir)) {
            while (!cb_pages_available_at_front(cb_partial, w.crt)) {
                if (ncrisc_noc_reads_flushed(noc_index)) {
                    ab_finish();
                    break;
                }
            }
        }
    }
#elif AGRN_RP_V >= 4
    // ==== EXPERIMENT reader_prefix V4+: the writer (idle until compute's first stats) builds the 1.0 reduce scaler
    // and loads a tile-aligned TILE gamma / beta slice: ONE DRAM read per page (face 0 rows 0..15 + face 1 row 0,
    // g_face_bytes + 16 datums, straight into the cb page: compute reads row 0 of faces 0 / 1 only). Non-direct
    // slices stay in the reader. ====
    [[maybe_unused]] constexpr auto gamma_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto beta_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    {
        AGRN_ZONE("wr_scal");
        dataflow_kernel_lib::
            calculate_and_prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>();
    }
    constexpr bool ab_direct_ct = gamma_is_tile && (W_local % TILE == 0);
    bool g_dir = false;
    bool b_dir = false;
    auto ab_issue = [&]() {
        AGRN_ZONE("wr_ab_issue");
        constexpr uint32_t rd_bytes = FACE * FACE * gamma_elem_bytes + FACE * gamma_elem_bytes;
        const uint32_t s0 = (p * W_local) / TILE + w.w_start;
        if constexpr (has_gamma && ab_direct_ct) {
            g_dir = ((get_write_ptr(cb_gamma) | gamma_page_bytes) & 63u) == 0;
            if (g_dir) {
                cb_reserve_back(cb_gamma, w.cw);
#if !defined(AGRN_ABL_NO_GAMMA)
                const auto acc =
                    TensorAccessor(gamma_args, get_common_arg_val<uint32_t>(CRT_GAMMA_ADDR), gamma_src_page_bytes);
                for (uint32_t j = 0; j < w.cw; ++j) {
                    noc_async_read(acc.get_noc_addr(s0 + j), get_write_ptr(cb_gamma) + j * gamma_page_bytes, rd_bytes);
                }
#endif
            }
        }
        if constexpr (has_beta && ab_direct_ct) {
            b_dir = ((get_write_ptr(cb_beta) | gamma_page_bytes) & 63u) == 0;
            if (b_dir) {
                cb_reserve_back(cb_beta, w.cw);
#if !defined(AGRN_ABL_NO_GAMMA)
                const auto acc =
                    TensorAccessor(beta_args, get_common_arg_val<uint32_t>(CRT_BETA_ADDR), gamma_src_page_bytes);
                for (uint32_t j = 0; j < w.cw; ++j) {
                    noc_async_read(acc.get_noc_addr(s0 + j), get_write_ptr(cb_beta) + j * gamma_page_bytes, rd_bytes);
                }
#endif
            }
        }
    };
    auto ab_finish = [&]() {
        AGRN_ZONE("wr_ab_fin");
        noc_async_read_barrier();
        if (g_dir) {
            cb_push_back(cb_gamma, w.cw);
        }
        if (b_dir) {
            cb_push_back(cb_beta, w.cw);
        }
    };
    if constexpr (AGRN_RP_V == 4) {
        ab_issue();  // V4: in flight from the start, pushed after the records
    }
#endif

    // Column 0 of tile t of cb_partial (front) -> the 128 B record at staging slot t (face 0 rows 0..15, face 2
    // rows 16..31); returns the record's L1 address.
    auto extract_record = [&](uint32_t t) {
        const uint32_t src_base = get_read_ptr(cb_partial);
        asm volatile("" ::: "memory");
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(src_base + t * f32_tile_bytes);
        const uint32_t rec_addr = staging + t * RECORD_BYTES;
        uint32_t* rec = reinterpret_cast<uint32_t*>(rec_addr);
#pragma GCC unroll 16
        for (uint32_t i = 0; i < FACE; ++i) {
            rec[i] = tile[i * FACE];
            rec[FACE + i] = tile[512 + i * FACE];
        }
        asm volatile("" ::: "memory");
        return rec_addr;
    };
    // One (row, stat) record into BOTH hubs' tables, half-split: [values 0..15 of members 0..KT-1][values 16..31 of
    // members 0..KT-1], 64 B each — a gathering worker lands a slot's members as consecutive tile rows with one
    // contiguous read per half (see the reader).
    auto publish_to_hubs = [&](uint32_t rec_addr, uint32_t tr, uint32_t s, uint32_t m) {
        const uint32_t blk = table + p * slot_bytes + (tr * nstats_t + s) * KT * RECORD_BYTES;
        if constexpr (KT == 1) {
            // one member per (slot, row): its two half-records are adjacent (the half-split layout of one member is
            // the record itself) -> one 128 B write per destination instead of two 64 B ones
            noc_async_write(rec_addr, get_noc_addr(fwd_hub & 0xFFFF, fwd_hub >> 16, blk), RECORD_BYTES);
            noc_async_write(rec_addr, get_noc_addr(bwd_hub & 0xFFFF, bwd_hub >> 16, blk), RECORD_BYTES);
            if (far_port) {
                noc_async_write(rec_addr, get_noc_addr(far_port & 0xFFFF, far_port >> 16, blk), RECORD_BYTES);
            }
            return;
        }
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t off = blk + (h * KT + m) * (RECORD_BYTES / 2);
            const uint32_t src = rec_addr + h * (RECORD_BYTES / 2);
            noc_async_write(src, get_noc_addr(fwd_hub & 0xFFFF, fwd_hub >> 16, off), RECORD_BYTES / 2);
            noc_async_write(src, get_noc_addr(bwd_hub & 0xFFFF, bwd_hub >> 16, off), RECORD_BYTES / 2);
            if (far_port) {
                noc_async_write(src, get_noc_addr(far_port & 0xFFFF, far_port >> 16, off), RECORD_BYTES / 2);
            }
        }
    };
    auto inc_hubs_records = [&]() {
        const uint32_t sem = get_semaphore(sem_records_local);
        noc_semaphore_inc(get_noc_addr(fwd_hub & 0xFFFF, fwd_hub >> 16, sem), 1);
        noc_semaphore_inc(get_noc_addr(bwd_hub & 0xFFFF, bwd_hub >> 16, sem), 1);
        if (far_port) {
            noc_semaphore_inc(get_noc_addr(far_port & 0xFFFF, far_port >> 16, sem), 1);
        }
    };

    if constexpr (!pre_combine) {
        // ---- publish_records_block ----
        // cb_partial is pushed stat-major ([stat][row]) as compute finishes each stat: publish every stat as soon as
        // it lands (m leaves while T is still being computed), one barrier at the end. ln_k_is_m: K = m bit-exactly,
        // so the table carries no K record (nstats_t = 2; compute pushes no K tiles).
        const uint32_t n = w.crt * nstats_pushed;
        {
            AGRN_ZONE("wr_wait_partial");
            cb_wait_front(cb_partial, w.crt);
        }
        AGRN_ZONE("wr_records");
        for (uint32_t s = 0; s < nstats_pushed; ++s) {
            if (s > 0) {
                AGRN_ZONE("wr_wait_T");
                cb_wait_front(cb_partial, (s + 1) * w.crt);
            }
            for (uint32_t r = 0; r < w.crt; ++r) {
                const uint32_t rec = extract_record(s * w.crt + r);
                publish_to_hubs(rec, w.row_start + r, s, w.m);
            }
        }
        {
            AGRN_ZONE("wr_rec_bar");
            noc_async_write_barrier();
            inc_hubs_records();
        }
        cb_pop_front(cb_partial, n);
    } else {
        auto member_xy = [](uint32_t i) { return get_common_arg_val<uint32_t>(CRT_MEMBER_NOC + i); };
        // ---- local records -> the row owners' pre tables ([row][stat][half][member], 64 B), one row chunk at a
        // time (the staging records are rewritten per chunk: barrier first) ----
        const uint32_t pre_table = get_write_ptr(cb_pre_table);  // same address on every core
        for (uint32_t r0 = 0; r0 < w.crt; r0 += row_chunk) {
            const uint32_t n = min_u32(row_chunk, w.crt - r0);
            cb_wait_front(cb_partial, n * nstats);
            for (uint32_t s = 0; s < nstats; ++s) {
                for (uint32_t r = 0; r < n; ++r) {
                    const uint32_t rec = extract_record(s * n + r);
                    const uint32_t tr = r0 + r;
                    const uint32_t o = tr / rows_per_owner;
                    const uint32_t xy = member_xy(o);
                    const uint32_t blk = pre_table + ((tr - o * rows_per_owner) * nstats + s) * K * RECORD_BYTES;
                    for (uint32_t h = 0; h < 2; ++h) {
                        noc_async_write(
                            rec + h * (RECORD_BYTES / 2),
                            get_noc_addr(xy & 0xFFFF, xy >> 16, blk + (h * K + w.m) * (RECORD_BYTES / 2)),
                            RECORD_BYTES / 2);
                    }
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_partial, n * nstats);
        }
        {
            const uint32_t sem = get_semaphore(sem_pre);
            for (uint32_t o = 0; o < n_owners; ++o) {
                const uint32_t xy = member_xy(o);
                noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, sem), 1);
            }
        }
        const uint32_t orows = owner_rows(w.m);
        const uint32_t orow0 = w.m * rows_per_owner;
        if (orows > 0) {
            // ---- row owner: pre-combined records (one per row and stat) -> both hubs ----
            for (uint32_t r0 = 0; r0 < orows; r0 += row_chunk) {
                const uint32_t n = min_u32(row_chunk, orows - r0);
                cb_wait_front(cb_partial, n * nstats);
                for (uint32_t s = 0; s < nstats; ++s) {
                    for (uint32_t r = 0; r < n; ++r) {
                        publish_to_hubs(extract_record(s * n + r), orow0 + r0 + r, s, 0);
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_partial, n * nstats);
            }
            inc_hubs_records();
            // ---- row owner: final per-row stats -> every member's final table ([row][stat], 128 B) ----
            const uint32_t final_table = get_write_ptr(cb_final_table);
            for (uint32_t r0 = 0; r0 < orows; r0 += row_chunk) {
                const uint32_t n = min_u32(row_chunk, orows - r0);
                cb_wait_front(cb_partial, n * nstats);  // nfinal stats, padded to nstats (one block size per CB)
                for (uint32_t s = 0; s < nfinal; ++s) {
                    for (uint32_t r = 0; r < n; ++r) {
                        const uint32_t rec = extract_record(s * n + r);
                        const uint32_t dst = final_table + ((orow0 + r0 + r) * nfinal + s) * RECORD_BYTES;
                        for (uint32_t i = 0; i < K; ++i) {
                            const uint32_t xy = member_xy(i);
                            noc_async_write(rec, get_noc_addr(xy & 0xFFFF, xy >> 16, dst), RECORD_BYTES);
                        }
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_partial, n * nstats);
            }
            const uint32_t sem = get_semaphore(sem_final);
            for (uint32_t i = 0; i < K; ++i) {
                const uint32_t xy = member_xy(i);
                noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, sem), 1);
            }
        }
    }

#if AGRN_RP_V >= 6
    if (!ab_done) {
        ab_finish();
    }
#elif AGRN_RP_V >= 4
    if constexpr (AGRN_RP_V >= 5) {
        ab_issue();  // V5: issued after the records (the DRAM banks are quiet)
    }
    ab_finish();
#endif
    // ---- store_own_block ----
    {
        {
            AGRN_ZONE("wr_wait_out");
            cb_wait_front(cb_out_block, 1);
        }
        if constexpr (stage_on) {
            // own-entry staging (Perf 1): the pages go to their chunk homes before the DRAM own write
            AGRN_ZONE("wr_stage");
            stage_dist_block(w, get_common_arg_val<uint32_t>(CRT_P));
        }
        // own_bands > 1: my band's counter (a global semaphore, same address on every port core)
        const uint32_t sem = own_bands > 1 ? get_common_arg_val<uint32_t>(CRT_BANDS + w.g * own_bands / n_groups)
                                           : get_semaphore(sem_own_ready);
        auto announce_own = [&]() {
            for (uint32_t i = 0; i < n_ports; ++i) {
                const uint32_t c = get_common_arg_val<uint32_t>(CRT_PORT_NOC + i);
                noc_semaphore_inc(get_noc_addr(c & 0xFFFF, c >> 16, sem), 1);
            }
            noc_async_atomic_barrier();
        };
        if constexpr (own_pull) {
            // the ports pull the block from cb_out_block (L1): announce it as soon as it is packed, the DRAM own
            // write follows off the critical path (the atomic barrier keeps the increments ahead of its burst)
            AGRN_ZONE("wr_pull_inc");
            cb_wait_front(cb_out_block, w.crt * w.cw);
            announce_own();
        }
        AGRN_ZONE("wr_own");
        const auto dst = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(CRT_DST_ADDR), out_page_bytes);
        if constexpr (out_in_place) {
            // cb_out_block is the own slice of this core's output shard: the pages are already in place
            cb_wait_front(cb_out_block, w.crt * w.cw);
        }
        for (uint32_t r = 0; r < (out_in_place ? 0u : w.crt); ++r) {
            const uint32_t tr = w.row_start + r;
            const uint32_t first = is_ru ? (p * R + tr) * Wlt + w.w_start : tr * Wt + p * Wlt + w.w_start;
            for (uint32_t j = 0; j < w.cw; ++j) {
                cb_wait_front(cb_out_block, 1);
                noc_async_write(get_read_ptr(cb_out_block), dst.get_noc_addr(first + j), out_page_bytes);
                // popped pages stay in place: cb_out_block holds the whole block and nothing pushes again
                cb_pop_front(cb_out_block, 1);
            }
        }
        noc_async_write_barrier();
        if constexpr (!own_pull) {
            announce_own();  // the ports read the own pages back from the destination (or the staging)
        }
    }

    // ---- assemble_block (R_U) ----
    if constexpr (is_ru) {
        volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_landed));
        {
            AGRN_ZONE("wr_wait_landed");
            noc_semaphore_wait_min(landed, n_ports);
        }
        AGRN_ZONE("wr_assemble");
        const auto staging = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(CRT_DST_ADDR), out_page_bytes);
        const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(CRT_OUT_ADDR), out_page_bytes);
        constexpr uint32_t W = G * W_local;
        constexpr uint32_t eb = out_elem_bytes;
        constexpr uint32_t cwo = (Wt + K - 1) / K;  // output tile-columns per member
        const uint32_t oc0 = w.m * cwo;
        const uint32_t oc1 = (oc0 + cwo) < Wt ? oc0 + cwo : Wt;
        const uint32_t scratch = get_write_ptr(cb_assemble);
        const uint32_t out_tile = scratch + assemble_src_max * out_page_bytes;
        for (uint32_t r = 0; r < w.crt; ++r) {
            const uint32_t tr = w.row_start + r;
            if constexpr (W_local % TILE == 0) {
                // aligned slices (probe path): every output tile is one staging tile — whole-page copies
                for (uint32_t oc = oc0; oc < oc1; ++oc) {
                    const uint32_t q = oc / Wlt;
                    noc_async_read(staging.get_noc_addr((q * R + tr) * Wlt + (oc - q * Wlt)), out_tile, out_page_bytes);
                    noc_async_read_barrier();
                    noc_async_write(out_tile, out.get_noc_addr(tr * Wt + oc), out_page_bytes);
                    noc_async_write_barrier();
                }
                continue;
            }
            for (uint32_t oc = oc0; oc < oc1; ++oc) {
                // source tiles of this output tile, in column order (consecutive columns share a source)
                uint32_t src_page[assemble_src_max];
                uint32_t n_src = 0;
                for (uint32_t c = 0; c < TILE; ++c) {
                    const uint32_t g = oc * TILE + c;
                    if (g >= W) {
                        break;
                    }
                    const uint32_t q = g / W_local;
                    const uint32_t lc = g - q * W_local;
                    const uint32_t page = (q * R + tr) * Wlt + lc / TILE;
                    if (n_src == 0 || src_page[n_src - 1] != page) {
                        src_page[n_src] = page;
                        noc_async_read(staging.get_noc_addr(page), scratch + n_src * out_page_bytes, out_page_bytes);
                        ++n_src;
                    }
                }
                noc_async_read_barrier();
                // element-shifted copy: segments [c, c + n) with one source tile, contiguous source columns, and
                // no 16-column face boundary crossed on either side
                uint32_t si = 0;
                uint32_t c = 0;
                while (c < TILE) {
                    const uint32_t g = oc * TILE + c;
                    if (g >= W) {
                        // columns past W: zero (padding of the last output tile)
                        for (uint32_t row = 0; row < TILE; ++row) {
                            for (uint32_t cc = c; cc < TILE; ++cc) {
                                const uint32_t d = out_tile + tile_datum_offset(row, cc, eb);
                                if constexpr (eb == 4) {
                                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d) = 0;
                                } else {
                                    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(d) = 0;
                                }
                            }
                        }
                        break;
                    }
                    const uint32_t q = g / W_local;
                    const uint32_t lc = g - q * W_local;
                    const uint32_t page = (q * R + tr) * Wlt + lc / TILE;
                    while (src_page[si] != page) {
                        ++si;
                    }
                    const uint32_t sc = lc % TILE;
                    uint32_t n = FACE - (c % FACE);
                    const uint32_t n_src_face = FACE - (sc % FACE);
                    n = n < n_src_face ? n : n_src_face;
                    const uint32_t n_slice = (q + 1) * W_local - g;  // columns left in this slot
                    n = n < n_slice ? n : n_slice;
                    const uint32_t n_w = W - g;
                    n = n < n_w ? n : n_w;
                    const uint32_t src_tile = scratch + si * out_page_bytes;
                    for (uint32_t row = 0; row < TILE; ++row) {
                        copy_datums<eb>(
                            out_tile + tile_datum_offset(row, c, eb), src_tile + tile_datum_offset(row, sc, eb), n);
                    }
                    c += n;
                }
                noc_async_write(out_tile, out.get_noc_addr(tr * Wt + oc), out_page_bytes);
                noc_async_write_barrier();
            }
        }
    }
}
