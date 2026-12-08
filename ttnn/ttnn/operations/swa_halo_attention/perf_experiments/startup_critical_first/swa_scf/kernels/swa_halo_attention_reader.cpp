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

// startup_critical_first bake-off (perf_experiments/startup_critical_first):
//   SCF_LOCAL_CONST: the constant tiles (mask table, col0) are built in this core's L1 by NCRISC stores / local
//     zero copies instead of 116 cores reading the same 5 DRAM pages at t = 0; the sink tile is read as its one
//     64 B datum row (the compute consumes it with a scalar broadcast: datum 0 only; the rest of face 0 is zeroed).
//   SCF_KFIRST: per query tile, K rows + q first (one barrier), then the masks, then V; the leader bumps the
//     follower's ROWS semaphore after K and again after V (2 counts per row).
// No kernel_lib helper builds mask tiles in L1; the stores below are plain dataflow L1 writes.
namespace scf {
constexpr uint32_t NINF2 = 0xFF80FF80u;  // two bf16 -inf
constexpr uint32_t FACE = 512;           // bytes of one 16 x 16 bf16 face
// bf16 tile = 4 faces of 16 x 16 (row-major in a face): face 0 rows 0-15 cols 0-15, 1 rows 0-15 cols 16-31,
// 2 rows 16-31 cols 0-15, 3 rows 16-31 cols 16-31. NCRISC writes only the faces that carry a pattern (128 word
// stores each); uniform faces and repeated faces are local NoC copies (of the hardware zero page or of a written face).
FORCE_INLINE void store_face(uint32_t addr, uint32_t kind) {  // 0: -inf; 1: tri j > a; 2: tri j <= a; 3: col0
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t a = 0; a < 16; ++a) {
        for (uint32_t w = 0; w < 8; ++w) {
            const uint32_t j0 = 2 * w;  // col of the word's low half
            uint32_t v = NINF2;
            if (kind == 1) {  // 0 iff j > a
                v = j0 + 1 <= a ? NINF2 : (j0 > a ? 0u : 0x0000FF80u);
            } else if (kind == 2) {  // 0 iff j <= a
                v = j0 + 1 <= a ? 0u : (j0 > a ? NINF2 : 0xFF800000u);
            } else if (kind == 3) {  // 0 iff j == 0
                v = w == 0 ? 0xFF800000u : NINF2;
            }
            t[a * 8 + w] = v;
        }
    }
    (void)t[127];  // in-order core: the stores have retired before any NoC read of this face is issued
}
FORCE_INLINE void copy_local(uint32_t src, uint32_t dst, uint32_t bytes) {
    noc_async_read(get_noc_addr(src), dst, bytes);
}
FORCE_INLINE void zero_local(uint32_t addr, uint32_t bytes) {  // local NoC copies of the hardware zero page
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    while (bytes) {
        const uint32_t n = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(z, addr, n);
        addr += n;
        bytes -= n;
    }
}
// col0 tile: 0 at col 0, -inf elsewhere. ninf_face: an already written all -inf face.
FORCE_INLINE void build_col0(uint32_t t, uint32_t ninf_face) {
    store_face(t, 3);
    copy_local(t, t + 2 * FACE, FACE);
    copy_local(ninf_face, t + FACE, FACE);
    copy_local(ninf_face, t + 3 * FACE, FACE);
}
// first (0 iff j > a): faces 0 / 3 the triangle, face 1 zero, face 2 -inf. diag (0 iff j <= a): face 1 -inf, 2 zero.
FORCE_INLINE void build_tri(uint32_t t, bool first, uint32_t ninf_face) {
    store_face(t, first ? 1 : 2);
    copy_local(t, t + 3 * FACE, FACE);
    if (first) {
        zero_local(t + FACE, FACE);
        copy_local(ninf_face, t + 2 * FACE, FACE);
    } else {
        copy_local(ninf_face, t + FACE, FACE);
        zero_local(t + 2 * FACE, FACE);
    }
}
}  // namespace scf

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
    [[maybe_unused]] constexpr uint32_t MASK_FIRST = 0, MASK_ZERO = 1, MASK_DIAG = 2, MASK_FULL = 3, MASK_COL0 = 4;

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
#if defined(SCF_LOCAL_CONST)
    // the full -inf tile is written first: its face 0 is the -inf source of every other uniform face. col0 and the
    // reduce scaler are built in the setup (the compute's sink prologue needs them before its first QK); the mask
    // table (needed after the first QK) under the first window's DRAM flight with SCF_KFIRST, else in the setup.
    const uint32_t full = mask_tbl + MASK_FULL * tile_bytes;
    auto build_mask_table = [&]() {
        MaybeDeviceZoneScope("R-CONST");
        scf::build_tri(mask_tbl + MASK_FIRST * tile_bytes, true, full);
        scf::zero_local(mask_tbl + MASK_ZERO * tile_bytes, tile_bytes);
        scf::build_tri(mask_tbl + MASK_DIAG * tile_bytes, false, full);
        // the local copies complete under the caller's next barrier, before any mask copy is issued
    };
    {
        MaybeDeviceZoneScope("R-SETUP");
        swa::issue_scalar_read(start_acc, scalar_l1);
        swa::issue_scalar_read(end_acc, scalar_l1 + 64);
        cb_reserve_back(cb_sink_in, heads_per_core);
        {
            const uint32_t l1 = get_write_ptr(cb_sink_in);
            for (uint32_t hh = 0; hh < heads_per_core; ++hh) {
                const uint32_t t = l1 + hh * sink_tile_bytes;
                noc_async_read(sink_acc.get_noc_addr(head0 + hh), t, 64);  // datum 0 (+ its face row)
                scf::zero_local(t + 64, 1024 - 64);                        // rest of face 0
            }
        }
        cb_reserve_back(cb_mask_tbl, 5);
        scf::store_face(full, 0);
        for (uint32_t f = 1; f < 4; ++f) {
            scf::copy_local(full, full + f * scf::FACE, scf::FACE);
        }
        cb_reserve_back(cb_col0, 1);
        scf::build_col0(get_write_ptr(cb_col0), full);
        dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            1.0f);
#if !defined(SCF_KFIRST)
        build_mask_table();
#endif
        noc_async_read_barrier();
        cb_push_back(cb_sink_in, heads_per_core);
        cb_push_back(cb_col0, 1);
    }
#else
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
#endif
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

#if defined(SCF_KFIRST)
    // ---- pass 2 (critical-first): per query tile K rows + q block 0 (one barrier), masks, V, the other q blocks ----
    uint32_t prev_run = 0xFFFFFFFF;
    for (uint32_t i = 0; i < band; ++i) {
        const uint32_t qt = qt0 + i;
        const int32_t lr = static_cast<int32_t>(qt * swa::TILE);
        const uint32_t run = ch.run_of_row(sp_row, lr);
        const int32_t p0 = ch.pos_of_row(sp_row, lr);
        const int32_t p_run = ch.run_start(sp_row, run);
        const uint32_t n_new = run != prev_run ? win : 1;
        const int32_t t_first = p0 - static_cast<int32_t>((n_new - 1) * swa::TILE);
        prev_run = run;
        const uint32_t r0 = row_idx;
        uint32_t pages[win];
        bool scratch[win];

        auto issue_q = [&](uint32_t h0) {
            {
                MaybeDeviceZoneScope("R-RES-Q");
                cb_reserve_back(cb_q, hb * d_t);
            }
            const uint32_t l1 = get_write_ptr(cb_q);
#if !defined(SWA_ABL_READ)
            for (uint32_t hh = 0; hh < hb; ++hh) {
                const uint32_t page0 = ((head0 + h0 + hh) * q_rows_t + qt) * d_t;
                for (uint32_t c = 0; c < d_t; ++c) {
                    noc_async_read_page(page0 + c, q_acc, l1 + (hh * d_t + c) * tile_bytes);
                }
            }
#endif
        };

        {
            MaybeDeviceZoneScope("R-ROWS");
            if (is_leader) {
                for (uint32_t k = 0; k < n_new; ++k) {
                    pages[k] = row_page(t_first + static_cast<int32_t>(k * swa::TILE), run, p_run, scratch[k]);
                    read_cols(pages[k], scratch[k], 0, d_t, k_region + (r0 + k) * tile_bytes, r_max * tile_bytes);
                }
                issue_q(0);
#if defined(SCF_LOCAL_CONST)
                if (i == 0) {
                    build_mask_table();  // NCRISC stores + local copies under the first window's DRAM flight
                }
#endif
                noc_async_read_barrier();
                cb_push_back(cb_k, n_new * d_t);
                cb_push_back(cb_q, hb * d_t);
                noc_semaphore_inc(partner_rows_sem, n_new);  // K of rows r0.. landed: 2 r0 + n_new
            } else {
                issue_q(0);
#if defined(SCF_LOCAL_CONST)
                if (i == 0) {
                    build_mask_table();
                }
#endif
                {
                    MaybeDeviceZoneScope("R-WAIT-ROWS");
                    noc_semaphore_wait_min(rows_sem, 2 * r0 + n_new);
                }
#if !defined(SWA_ABL_READ)
                for (uint32_t c = 0; c < d_t; ++c) {
                    const uint32_t a = k_region + (c * r_max + r0) * tile_bytes;
                    noc_async_read(get_noc_addr(partner_x, partner_y, a), a, n_new * tile_bytes);
                }
#endif
                noc_async_read_barrier();
                cb_push_back(cb_k, n_new * d_t);
                cb_push_back(cb_q, hb * d_t);
            }
        }
        row_idx += n_new;

        // masks of this query tile's 5 key tiles
        {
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
        }

        {
            MaybeDeviceZoneScope("R-ROWS-V");
            if (is_leader) {
                for (uint32_t k = 0; k < n_new; ++k) {
                    read_cols(pages[k], scratch[k], d_t, v_t, v_region + ((r0 + k) * v_t) * tile_bytes, tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(cb_v, n_new * v_t);
                noc_semaphore_inc(partner_rows_sem, n_new);  // V landed: 2 (r0 + n_new)
            } else {
                {
                    MaybeDeviceZoneScope("R-WAIT-ROWS");
                    noc_semaphore_wait_min(rows_sem, 2 * (r0 + n_new));
                }
#if !defined(SWA_ABL_READ)
                const uint32_t va = v_region + r0 * v_t * tile_bytes;
                noc_async_read(get_noc_addr(partner_x, partner_y, va), va, n_new * v_t * tile_bytes);
                noc_async_read_barrier();
#endif
                cb_push_back(cb_v, n_new * v_t);
            }
        }

        for (uint32_t h0 = hb; h0 < heads_per_core; h0 += hb) {
            MaybeDeviceZoneScope("R-Q");
            issue_q(h0);
            noc_async_read_barrier();
            cb_push_back(cb_q, hb * d_t);
        }
    }
#else
    // ---- pass 2: stream rows, masks and q in the order compute consumes them (K and q before V) ----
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

        {
            MaybeDeviceZoneScope("R-ROWS");
            if (is_leader) {
                uint32_t pages[win];
                bool scratch[win];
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
                noc_semaphore_inc(partner_rows_sem, n_new);
            } else {
                {
                    MaybeDeviceZoneScope("R-WAIT-ROWS");
                    noc_semaphore_wait_min(rows_sem, r0 + n_new);
                }
#if !defined(SWA_ABL_READ)
                for (uint32_t c = 0; c < d_t; ++c) {  // the new rows of K column c are adjacent in [dt][row]
                    const uint32_t a = k_region + (c * r_max + r0) * tile_bytes;
                    noc_async_read(get_noc_addr(partner_x, partner_y, a), a, n_new * tile_bytes);
                }
                const uint32_t va = v_region + r0 * v_t * tile_bytes;
                noc_async_read(get_noc_addr(partner_x, partner_y, va), va, n_new * v_t * tile_bytes);
                noc_async_read_barrier();
#endif
                cb_push_back(cb_k, n_new * d_t);
                cb_push_back(cb_v, n_new * v_t);
            }
        }
        row_idx += n_new;

        // masks of this query tile's 5 key tiles
        {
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
        }

        // q: one block of hb heads at a time, [head][dt] (the QK matmul's in0 rows)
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
    }
#endif
    noc_async_atomic_barrier();
}
