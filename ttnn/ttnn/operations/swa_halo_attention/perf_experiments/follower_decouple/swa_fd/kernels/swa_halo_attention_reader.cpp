// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention worker reader (NCRISC). One core = one band of query tiles x HEADS_PER_CORE q heads of one
// kv group. Everything that depends on the chunk is derived here from the start / end device scalars:
//   - the window rows of the band, in order: for the band's first query tile (and the first one of a new run) its
//     4 halo rows + its own row, then one row per query tile. A row is k | v of one 32-position tile, read from
//     this chip's kv, or from the scratch rows (ring-old copy: wait RING_OLD; the peer's halo: wait HALO);
//   - cb_meta: per query tile, the index of its first window row (compute reads it once);
//   - per query tile, 5 mask tiles (first / zero / diag, full -inf for negative positions), copied from the
//     reader-private constant table;
//   - per (query tile, head) the 6 q tiles.

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "swa_common.hpp"

void kernel_main() {
    DeviceZoneScopedN("SWA-READER");
    [[maybe_unused]] constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    [[maybe_unused]] constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    [[maybe_unused]] constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    [[maybe_unused]] constexpr uint32_t cb_mask = get_compile_time_arg_val(3);
    [[maybe_unused]] constexpr uint32_t cb_col0 = get_compile_time_arg_val(4);
    [[maybe_unused]] constexpr uint32_t cb_sink_in = get_compile_time_arg_val(5);
    [[maybe_unused]] constexpr uint32_t cb_scaler = get_compile_time_arg_val(6);
    [[maybe_unused]] constexpr uint32_t cb_meta = get_compile_time_arg_val(7);
    [[maybe_unused]] constexpr uint32_t cb_scalar = get_compile_time_arg_val(8);
    [[maybe_unused]] constexpr uint32_t cb_mask_tbl = get_compile_time_arg_val(9);
    [[maybe_unused]] constexpr uint32_t sem_halo_id = get_compile_time_arg_val(10);
    [[maybe_unused]] constexpr uint32_t sem_ring_old_id = get_compile_time_arg_val(11);
    [[maybe_unused]] constexpr uint32_t heads_per_core = get_compile_time_arg_val(12);
    [[maybe_unused]] constexpr uint32_t rows = get_compile_time_arg_val(13);
    [[maybe_unused]] constexpr uint32_t q_rows_t = get_compile_time_arg_val(14);
    [[maybe_unused]] constexpr uint32_t d_t = get_compile_time_arg_val(15);
    [[maybe_unused]] constexpr uint32_t v_t = get_compile_time_arg_val(16);
    [[maybe_unused]] constexpr uint32_t kv_t = get_compile_time_arg_val(17);
    [[maybe_unused]] constexpr uint32_t ring_t = get_compile_time_arg_val(18);
    [[maybe_unused]] constexpr uint32_t num_kv_heads = get_compile_time_arg_val(19);
    [[maybe_unused]] constexpr uint32_t nslots = get_compile_time_arg_val(20);
    [[maybe_unused]] constexpr uint32_t num_links = get_compile_time_arg_val(21);
    [[maybe_unused]] constexpr uint32_t r_max = get_compile_time_arg_val(22);  // K row stride in cb_k
    [[maybe_unused]] constexpr uint32_t hb = get_compile_time_arg_val(23);     // heads per compute block
    [[maybe_unused]] constexpr uint32_t sem_rows_id = get_compile_time_arg_val(24);
    constexpr auto q_args = TensorAccessorArgs<25>();
    constexpr auto kv_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto scr_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<scr_args.next_compile_time_args_offset()>();
    constexpr auto sink_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto start_args = TensorAccessorArgs<sink_args.next_compile_time_args_offset()>();
    constexpr auto end_args = TensorAccessorArgs<start_args.next_compile_time_args_offset()>();
    static_assert(ring_t == swa::HALO_ROWS, "window = ring = 4 tile-rows");

    constexpr uint32_t tile_bytes = get_tile_size(cb_q);
    constexpr uint32_t sink_tile_bytes = get_tile_size(cb_sink_in);
    constexpr uint32_t win = swa::HALO_ROWS + 1;
    constexpr uint32_t MASK_FIRST = 0, MASK_ZERO = 1, MASK_DIAG = 2, MASK_FULL = 3, MASK_COL0 = 4;

    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t kv_addr = get_arg_val<uint32_t>(1);
    const uint32_t scr_addr = get_arg_val<uint32_t>(2);
    const uint32_t mask_addr = get_arg_val<uint32_t>(3);
    const uint32_t sink_addr = get_arg_val<uint32_t>(4);
    const uint32_t start_addr = get_arg_val<uint32_t>(5);
    const uint32_t end_addr = get_arg_val<uint32_t>(6);
    const uint32_t sp_row = get_arg_val<uint32_t>(7);
    const uint32_t g = get_arg_val<uint32_t>(8);
    const uint32_t head0 = get_arg_val<uint32_t>(9);
    const uint32_t qt0 = get_arg_val<uint32_t>(10);
    const uint32_t band = get_arg_val<uint32_t>(11);
    const bool is_leader = get_arg_val<uint32_t>(12) != 0;  // reads the band's rows; the follower copies them
    const uint32_t partner_x = get_arg_val<uint32_t>(13);
    const uint32_t partner_y = get_arg_val<uint32_t>(14);

    const auto q_acc = TensorAccessor(q_args, q_addr, tile_bytes);
    const auto kv_acc = TensorAccessor(kv_args, kv_addr, tile_bytes);
    const auto scr_acc = TensorAccessor(scr_args, scr_addr, tile_bytes);
    const auto mask_acc = TensorAccessor(mask_args, mask_addr, tile_bytes);
    const auto sink_acc = TensorAccessor(sink_args, sink_addr, sink_tile_bytes);
    const auto start_acc = TensorAccessor(start_args, start_addr, 64);
    const auto end_acc = TensorAccessor(end_args, end_addr, 64);

    const uint32_t scalar_l1 = get_write_ptr(cb_scalar);
    const uint32_t mask_tbl = get_write_ptr(cb_mask_tbl);  // fresh CB: the write pointer is the reserve address
    {
        MaybeDeviceZoneScope("R-SETUP");
        // ---- chunk scalars ----
        swa::issue_scalar_read(start_acc, scalar_l1);
        swa::issue_scalar_read(end_acc, scalar_l1 + 64);
        // ---- constants: mask table (private), col0 mask, sink tiles ----
        cb_reserve_back(cb_mask_tbl, 5);
        for (uint32_t m = 0; m < 5; ++m) {
            noc_async_read_page(m, mask_acc, mask_tbl + m * tile_bytes);
        }
        cb_reserve_back(cb_sink_in, heads_per_core);
        {
            const uint32_t l1 = get_write_ptr(cb_sink_in);
            for (uint32_t hh = 0; hh < heads_per_core; ++hh) {
                noc_async_read_page(head0 + hh, sink_acc, l1 + hh * sink_tile_bytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_sink_in, heads_per_core);
        cb_reserve_back(cb_col0, 1);
        noc_async_read(get_noc_addr(mask_tbl + MASK_COL0 * tile_bytes), get_write_ptr(cb_col0), tile_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_col0, 1);
        dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            1.0f);
    }
    const swa::Chunk ch = swa::make_chunk(swa::scalar_at(scalar_l1), swa::scalar_at(scalar_l1 + 64), rows);
    {
        MaybeDeviceZoneScope("R-META");

        // ---- pass 1: window base row of every query tile -> cb_meta ----
        cb_reserve_back(cb_meta, 1);
        {
            volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
            uint32_t emitted = 0;
            uint32_t prev_run = 0xFFFFFFFF;
            for (uint32_t i = 0; i < band; ++i) {
                const uint32_t run = ch.run_of_row(sp_row, (qt0 + i) * swa::TILE);
                if (run != prev_run) {
                    meta[i] = emitted;
                    emitted += win;
                } else {
                    meta[i] = emitted - swa::HALO_ROWS;
                    emitted += 1;
                }
                prev_run = run;
            }
        }
        cb_push_back(cb_meta, 1);
    }

    volatile tt_l1_ptr uint32_t* halo_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_halo_id));
    volatile tt_l1_ptr uint32_t* ring_sem =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ring_old_id));
    bool halo_ready = false;
    bool ring_ready = false;

    // cb_k holds the band's K tiles as [dt][row] (row stride r_max): the compute's QK matmul then addresses a window
    // of rows as one base offset with transposed tiles. cb_k and cb_v are reserved once (never wrap, popped at the
    // end); rows are pushed as they land, so the compute's cumulative waits still mean "rows 0..n loaded".
    // Band sharing: the two head-half cores of a band need the same rows. The leader reads them from DRAM (kv or
    // scratch) and, after each query tile's new rows landed, bumps the follower's ROWS semaphore by their count; the
    // follower copies those rows from the leader's L1 (cb_k / cb_v sit at the same addresses on every worker).
    cb_reserve_back(cb_k, r_max * d_t);
    cb_reserve_back(cb_v, r_max * v_t);
    const uint32_t k_region = get_write_ptr(cb_k);
    const uint32_t v_region = get_write_ptr(cb_v);
    volatile tt_l1_ptr uint32_t* rows_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rows_id));
    const uint64_t partner_rows_sem = get_noc_addr(partner_x, partner_y, get_semaphore(sem_rows_id));
    uint32_t row_idx = 0;

    // DRAM page of the first tile (k col 0) of the row at position t, for a query tile of run x starting at p_run
    auto row_page = [&](int32_t t, uint32_t x, int32_t p_run, bool& from_scratch) -> uint32_t {
        from_scratch = true;
        if (t >= p_run) {
            from_scratch = false;
            const uint32_t lt = static_cast<uint32_t>(ch.local_row_of_pos(sp_row, t)) / swa::TILE;
            return (g * q_rows_t + lt) * kv_t;
        }
        if (t < ch.s) {
            if (!ring_ready) {
                MaybeDeviceZoneScope("R-WAIT-RING");
                noc_semaphore_wait_min(ring_sem, 1);
                ring_ready = true;
            }
            const uint32_t slot =
                swa::SLOT_RING_OLD + static_cast<uint32_t>(t - ch.s + static_cast<int32_t>(swa::WINDOW)) / swa::TILE;
            return (g * nslots + slot) * kv_t;
        }
        if (!halo_ready) {
            MaybeDeviceZoneScope("R-WAIT-HALO");
            noc_semaphore_wait_min(halo_sem, num_links);
            halo_ready = true;
        }
        const uint32_t slot = swa::SLOT_HALO + swa::HALO_ROWS * x +
                              static_cast<uint32_t>(t - (p_run - static_cast<int32_t>(swa::WINDOW))) / swa::TILE;
        return (g * nslots + slot) * kv_t;
    };
    auto read_cols = [&](uint32_t page0, bool from_scratch, uint32_t c0, uint32_t n, uint32_t l1, uint32_t stride) {
#if defined(SWA_ABL_READ)
        return;
#endif
        for (uint32_t c = 0; c < n; ++c) {
            if (from_scratch) {
                noc_async_read_page(page0 + c0 + c, scr_acc, l1 + c * stride);
            } else {
                noc_async_read_page(page0 + c0 + c, kv_acc, l1 + c * stride);
            }
        }
    };

    // ---- pass 2: stream rows, masks and q in the order compute consumes them (K and q before V) ----
    // follower_decouple experiment (perf_experiments/follower_decouple). Band-sharing protocol variants, selected by
    // defines (all off = the op's Refinement-3 protocol):
    //   FD_SELF_FIRST : the follower reads its first-window rows (band / run start, 5 rows) from DRAM itself.
    //   FD_SPLIT      : first-window rows are split between the pair: K columns [0,3) + the first V rows by the
    //                   leader, K columns [3,6) + the last V rows by the follower; each signals, then copies the
    //                   other's half from the partner's L1. Later single rows: leader reads, follower copies.
    //   FD_KSIG       : the leader signals K and V separately; the follower copies K, reads masks / q, then V.
    //   FD_FQ_FIRST   : the follower reads masks + q of a query tile before waiting for its rows.
    //   FD_PUSH       : the leader writes landed rows into the follower's L1 (write barrier, then the signal).
    // Signals are counted in events (one inc each); both cores derive the same event sequence from the band.
#if defined(FD_SPLIT) && defined(FD_SELF_FIRST)
#error "FD_SPLIT and FD_SELF_FIRST are exclusive"
#endif
#if defined(FD_PUSH) && defined(FD_SELF_FIRST)
#error "FD_PUSH with FD_SELF_FIRST is not built"
#endif
#if defined(FD_KSIG)
    constexpr bool ksig = true;
#else
    constexpr bool ksig = false;
#endif
#if defined(FD_FQ_FIRST)
    constexpr bool fq_first = true;
#else
    constexpr bool fq_first = false;
#endif
    [[maybe_unused]] uint32_t ev_from_partner = 0;  // events this core expects on its own rows_sem
    [[maybe_unused]] const uint32_t me = is_leader ? 0 : 1;
    [[maybe_unused]] constexpr uint32_t k_half = d_t / 2;

    [[maybe_unused]] auto copy_k = [&](uint32_t r0, uint32_t n, uint32_t c0, uint32_t c1) {
#if !defined(SWA_ABL_READ)
        for (uint32_t c = c0; c < c1; ++c) {  // the rows of K column c are adjacent in [dt][row]
            const uint32_t a = k_region + (c * r_max + r0) * tile_bytes;
            noc_async_read(get_noc_addr(partner_x, partner_y, a), a, n * tile_bytes);
        }
#endif
    };
    [[maybe_unused]] auto copy_v = [&](uint32_t r0, uint32_t n) {
#if !defined(SWA_ABL_READ)
        if (n) {
            const uint32_t va = v_region + r0 * v_t * tile_bytes;
            noc_async_read(get_noc_addr(partner_x, partner_y, va), va, n * v_t * tile_bytes);
        }
#endif
    };
    [[maybe_unused]] auto push_k_to_partner = [&](uint32_t r0, uint32_t n) {
#if !defined(SWA_ABL_READ)
        for (uint32_t c = 0; c < d_t; ++c) {
            const uint32_t a = k_region + (c * r_max + r0) * tile_bytes;
            noc_async_write(a, get_noc_addr(partner_x, partner_y, a), n * tile_bytes);
        }
#endif
    };
    [[maybe_unused]] auto push_v_to_partner = [&](uint32_t r0, uint32_t n) {
#if !defined(SWA_ABL_READ)
        const uint32_t va = v_region + r0 * v_t * tile_bytes;
        noc_async_write(va, get_noc_addr(partner_x, partner_y, va), n * v_t * tile_bytes);
#endif
    };
    [[maybe_unused]] auto wait_partner = [&]() {
        ++ev_from_partner;
        MaybeDeviceZoneScope("R-WAIT-ROWS");
        noc_semaphore_wait_min(rows_sem, ev_from_partner);
    };
    [[maybe_unused]] auto signal_partner = [&]() { noc_semaphore_inc(partner_rows_sem, 1); };

    auto read_masks = [&](int32_t p0) {
        MaybeDeviceZoneScope("R-MASK");
        cb_reserve_back(cb_mask, win);
        {
            const uint32_t l1 = get_write_ptr(cb_mask);
            for (uint32_t j = 0; j < win; ++j) {
                const int32_t t = p0 - static_cast<int32_t>(swa::WINDOW) + static_cast<int32_t>(j * swa::TILE);
                uint32_t m = MASK_ZERO;
                if (t < 0) {
                    m = MASK_FULL;
                } else if (j == 0) {
                    m = MASK_FIRST;
                } else if (j == win - 1) {
                    m = MASK_DIAG;
                }
#if !defined(SWA_ABL_READ)
                noc_async_read(get_noc_addr(mask_tbl + m * tile_bytes), l1 + j * tile_bytes, tile_bytes);
#endif
            }
            noc_async_read_barrier();
        }
        cb_push_back(cb_mask, win);
    };
    auto read_q = [&](uint32_t qt) {
        for (uint32_t h0 = 0; h0 < heads_per_core; h0 += hb) {
            {
                MaybeDeviceZoneScope("R-RES-Q");
                cb_reserve_back(cb_q, hb * d_t);
            }
            MaybeDeviceZoneScope("R-Q");
            const uint32_t l1 = get_write_ptr(cb_q);
#if !defined(SWA_ABL_READ)
            for (uint32_t hh = 0; hh < hb; ++hh) {
                const uint32_t page0 = ((head0 + h0 + hh) * q_rows_t + qt) * d_t;
                for (uint32_t c = 0; c < d_t; ++c) {
                    noc_async_read_page(page0 + c, q_acc, l1 + (hh * d_t + c) * tile_bytes);
                }
            }
#endif
            noc_async_read_barrier();
            cb_push_back(cb_q, hb * d_t);
        }
    };

    if (!is_leader) {
        MaybeDeviceZoneScope("R-FOLLOWER");  // empty marker zone: tags the core's role for the analyzer
    }
    uint32_t prev_run = 0xFFFFFFFF;
    for (uint32_t i = 0; i < band; ++i) {
        const uint32_t qt = qt0 + i;
        const int32_t lr = static_cast<int32_t>(qt * swa::TILE);
        const uint32_t run = ch.run_of_row(sp_row, lr);
        const int32_t p0 = ch.pos_of_row(sp_row, lr);
        const int32_t p_run = ch.run_start(sp_row, run);
        // this query tile's new window rows: 4 halo rows + its own when it starts the band or a run, else its own
        const uint32_t n_new = run != prev_run ? win : 1;
        const int32_t t_first = p0 - static_cast<int32_t>((n_new - 1) * swa::TILE);
        prev_run = run;
        const uint32_t r0 = row_idx;
        [[maybe_unused]] const bool first_window = n_new == win;
        bool v_deferred = false;  // follower with KSIG: V rows are copied after masks / q

        if (!is_leader && fq_first) {
            read_masks(p0);
            read_q(qt);
        }

        {
            MaybeDeviceZoneScope("R-ROWS");
            [[maybe_unused]] uint32_t pages[win];
            [[maybe_unused]] bool scratch[win];
#if defined(FD_SPLIT)
            if (first_window) {
                // K columns [me*k_half, (me+1)*k_half) of every row; V rows [vr0, vr1)
                const uint32_t v_lead = (n_new + 1) / 2;
                const uint32_t vr0 = is_leader ? 0 : v_lead;
                const uint32_t vr1 = is_leader ? v_lead : n_new;
                for (uint32_t k = 0; k < n_new; ++k) {
                    pages[k] = row_page(t_first + static_cast<int32_t>(k * swa::TILE), run, p_run, scratch[k]);
                    read_cols(
                        pages[k],
                        scratch[k],
                        me * k_half,
                        k_half,
                        k_region + ((me * k_half) * r_max + r0 + k) * tile_bytes,
                        r_max * tile_bytes);
                }
                noc_async_read_barrier();
#if defined(FD_PUSH)
                // push model: write my K half into the partner's L1, then signal
                for (uint32_t c = me * k_half; c < (me + 1) * k_half; ++c) {
                    const uint32_t a = k_region + (c * r_max + r0) * tile_bytes;
                    noc_async_write(a, get_noc_addr(partner_x, partner_y, a), n_new * tile_bytes);
                }
                noc_async_write_barrier();
#endif
                signal_partner();  // my K half landed (PUSH: in the partner's L1 too)
                for (uint32_t k = vr0; k < vr1; ++k) {
                    read_cols(pages[k], scratch[k], d_t, v_t, v_region + ((r0 + k) * v_t) * tile_bytes, tile_bytes);
                }
                wait_partner();  // partner's K half landed
#if !defined(FD_PUSH)
                copy_k(r0, n_new, (1 - me) * k_half, (2 - me) * k_half);
#endif
                noc_async_read_barrier();  // my V rows (+ the partner's K half)
                cb_push_back(cb_k, n_new * d_t);
#if defined(FD_PUSH)
                if (vr1 > vr0) {
                    const uint32_t va = v_region + (r0 + vr0) * v_t * tile_bytes;
                    noc_async_write(va, get_noc_addr(partner_x, partner_y, va), (vr1 - vr0) * v_t * tile_bytes);
                }
                noc_async_write_barrier();
#endif
                signal_partner();  // my V rows landed
                wait_partner();
#if !defined(FD_PUSH)
                // the partner's V rows: the other part of [0, n_new)
                if (is_leader) {
                    copy_v(r0 + v_lead, n_new - v_lead);
                } else {
                    copy_v(r0, v_lead);
                }
                noc_async_read_barrier();
#endif
                cb_push_back(cb_v, n_new * v_t);
            } else
#endif
#if defined(FD_SELF_FIRST)
                if (first_window && !is_leader) {
                // the follower reads its first window itself (the leader's signal for these rows is still counted)
                for (uint32_t k = 0; k < n_new; ++k) {
                    pages[k] = row_page(t_first + static_cast<int32_t>(k * swa::TILE), run, p_run, scratch[k]);
                    read_cols(pages[k], scratch[k], 0, d_t, k_region + (r0 + k) * tile_bytes, r_max * tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(cb_k, n_new * d_t);
                for (uint32_t k = 0; k < n_new; ++k) {
                    read_cols(pages[k], scratch[k], d_t, v_t, v_region + ((r0 + k) * v_t) * tile_bytes, tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(cb_v, n_new * v_t);
            } else
#endif
                if (is_leader) {
#if defined(FD_SELF_FIRST)
                const bool tell = !first_window;  // the follower read the first window itself
#else
                constexpr bool tell = true;
#endif
                for (uint32_t k = 0; k < n_new; ++k) {
                    pages[k] = row_page(t_first + static_cast<int32_t>(k * swa::TILE), run, p_run, scratch[k]);
                    read_cols(pages[k], scratch[k], 0, d_t, k_region + (r0 + k) * tile_bytes, r_max * tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(cb_k, n_new * d_t);
#if defined(FD_PUSH)
                push_k_to_partner(r0, n_new);
#endif
                if (ksig && tell) {
#if defined(FD_PUSH)
                    noc_async_write_barrier();
#endif
                    signal_partner();
                }
                for (uint32_t k = 0; k < n_new; ++k) {
                    read_cols(pages[k], scratch[k], d_t, v_t, v_region + ((r0 + k) * v_t) * tile_bytes, tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(cb_v, n_new * v_t);
#if defined(FD_PUSH)
                push_v_to_partner(r0, n_new);
                noc_async_write_barrier();
#endif
                if (tell) {
                    signal_partner();
                }
            } else {
                wait_partner();  // K (KSIG) or K + V landed in the leader's L1 (PUSH: in mine)
#if !defined(FD_PUSH)
                copy_k(r0, n_new, 0, d_t);
                if (!ksig) {
                    copy_v(r0, n_new);
                }
                noc_async_read_barrier();
#endif
                cb_push_back(cb_k, n_new * d_t);
                if (!ksig) {
                    cb_push_back(cb_v, n_new * v_t);
                } else {
                    v_deferred = true;
                }
            }
        }
        row_idx += n_new;

        if (is_leader || !fq_first) {
            read_masks(p0);
            read_q(qt);
        }

        if (v_deferred) {
            MaybeDeviceZoneScope("R-ROWS-V");
            wait_partner();
#if !defined(FD_PUSH)
            copy_v(r0, n_new);
            noc_async_read_barrier();
#endif
            cb_push_back(cb_v, n_new * v_t);
        }
    }
    noc_async_atomic_barrier();
    noc_async_write_barrier();
}
