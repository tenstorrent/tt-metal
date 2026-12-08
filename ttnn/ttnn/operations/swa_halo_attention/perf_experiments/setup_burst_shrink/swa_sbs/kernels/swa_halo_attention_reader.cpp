// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention worker reader (NCRISC). One core = one band of query tiles x HEADS_PER_CORE q heads of one
// kv group. Everything that depends on the chunk is derived here from the start / end device scalars:
//   - the window rows of the band, in order: for the band's first query tile (and the first one of a new run) its
//     4 halo rows + its own row, then one row per query tile. A row is k | v of one 32-position tile, read from
//     this chip's kv, or from the scratch rows (ring-old copy: wait RING_OLD; the peer's halo: wait HALO);
//   - cb_meta: per query tile, the index of its first window row, bit 31 set when key tile 0 lies before position 0
//     (compute reads it once);
//   - per query tile, the masks of key tiles 1..4 (zero / diag, full -inf for negative positions), copied from the
//     reader-private constant table built in L1; cb_col0 = [E0, Z, FIRST0, FULL0] (key tile 0's mask + sink column);
//   - per (query tile, head block) the q tiles.
// Order per query tile is critical-first (Perf 1): K rows + q block 0 under one barrier, then the masks, then V (the
// compute waits K before QK and V only before PV). The two head-half cores of a band share its rows: the leader reads
// them and pushes them into the follower's L1 (push model, Perf 1).

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "swa_common.hpp"

// Constant tiles are built in this core's L1 (Perf 1, startup_critical_first): 116 cores reading the same few DRAM
// pages at t = 0 was a hot spot that delayed every core's first window. No kernel_lib helper builds mask tiles in L1;
// these are plain dataflow L1 stores (and local NoC copies of the hardware zero page / a written face).
// bf16 tile = 4 faces of 16 x 16 (row-major in a face): face 0 rows 0-15 cols 0-15, 1 rows 0-15 cols 16-31,
// 2 rows 16-31 cols 0-15, 3 rows 16-31 cols 16-31.
namespace swa_const {
constexpr uint32_t FACE = 512;                                           // bytes of one 16 x 16 bf16 face
constexpr uint16_t BF_NINF = 0xFF80, BF_ZERO = 0x0000, BF_ONE = 0x3F80;  // bf16 bit patterns
enum Kind : uint32_t {
    K_NINF,     // all -inf
    K_TRI_GT,   // 0 iff j > a (else -inf)
    K_TRI_LE,   // 0 iff j <= a (else -inf)
    K_COL0,     // 0 iff j == 0 (else -inf)
    K_TRI_GT0,  // 0 iff j > a or j == 0 (else -inf)
    K_E0,       // 1 iff j == 0 (else 0)
    K_Z,        // 0 iff j == 0 (else 1)
    K_ONE,      // all 1
    K_ZERO,     // all 0
};
template <uint32_t kind>
FORCE_INLINE uint16_t value(uint32_t a, uint32_t j) {
    switch (kind) {
        case K_TRI_GT: return j > a ? BF_ZERO : BF_NINF;
        case K_TRI_LE: return j <= a ? BF_ZERO : BF_NINF;
        case K_COL0: return j == 0 ? BF_ZERO : BF_NINF;
        case K_TRI_GT0: return (j > a || j == 0) ? BF_ZERO : BF_NINF;
        case K_E0: return j == 0 ? BF_ONE : BF_ZERO;
        case K_Z: return j == 0 ? BF_ZERO : BF_ONE;
        case K_ONE: return BF_ONE;
        case K_ZERO: return BF_ZERO;
        default: return BF_NINF;
    }
}
// one face by NCRISC word stores (128 stores, ~0.7 us); (a, j) are the face-local row / column. The cb_col0 build
// (16 faces, ~10.8 us measured) runs under the first window's DRAM flight, which lands later (Perf 1: ~59 us); if the
// startup gets faster it becomes exposed -- then write only the distinct faces and copy the rest locally.
template <uint32_t kind>
FORCE_INLINE void store_face(uint32_t addr) {
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t a = 0; a < 16; ++a) {
        for (uint32_t w = 0; w < 8; ++w) {
            t[a * 8 + w] = value<kind>(a, 2 * w) | (static_cast<uint32_t>(value<kind>(a, 2 * w + 1)) << 16);
        }
    }
    (void)t[127];  // in-order core: the stores have retired before any NoC read of this face is issued
}
// a whole tile by stores only (no NoC: usable before an unrelated read barrier); faces given in order 0..3
template <uint32_t f0, uint32_t f1, uint32_t f2, uint32_t f3>
FORCE_INLINE void store_tile(uint32_t t) {
    store_face<f0>(t);
    store_face<f1>(t + FACE);
    store_face<f2>(t + 2 * FACE);
    store_face<f3>(t + 3 * FACE);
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
}  // namespace swa_const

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
    [[maybe_unused]] constexpr uint32_t sem_cfg_id = get_compile_time_arg_val(25);
    [[maybe_unused]] constexpr uint32_t sem_qready_id = get_compile_time_arg_val(26);
    constexpr auto q_args = TensorAccessorArgs<27>();
    constexpr auto kv_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto scr_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto sink_args = TensorAccessorArgs<scr_args.next_compile_time_args_offset()>();
    constexpr auto start_args = TensorAccessorArgs<sink_args.next_compile_time_args_offset()>();
    constexpr auto end_args = TensorAccessorArgs<start_args.next_compile_time_args_offset()>();
    static_assert(ring_t == swa::HALO_ROWS, "window = ring = 4 tile-rows");

    constexpr uint32_t tile_bytes = get_tile_size(cb_q);
    constexpr uint32_t sink_tile_bytes = get_tile_size(cb_sink_in);
    constexpr uint32_t win = swa::HALO_ROWS + 1;
    // reader-private mask table (cb_mask_tbl): the masks of key tiles 1..4. Key tile 0's mask is folded into the
    // compute's per-head msink tiles (cb_col0 = [E0, Z, FIRST0, FULL0]), so cb_mask's tile 0 is never read.
    constexpr uint32_t MASK_ZERO = 0, MASK_DIAG = 1, MASK_FULL = 2;
    constexpr uint32_t COL0_TILES = 4;

    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t kv_addr = get_arg_val<uint32_t>(1);
    const uint32_t scr_addr = get_arg_val<uint32_t>(2);
    const uint32_t sink_addr = get_arg_val<uint32_t>(3);
    const uint32_t start_addr = get_arg_val<uint32_t>(4);
    const uint32_t end_addr = get_arg_val<uint32_t>(5);
    const uint32_t sp_row = get_arg_val<uint32_t>(6);
    const uint32_t g = get_arg_val<uint32_t>(7);
    const uint32_t head0 = get_arg_val<uint32_t>(8);
    const uint32_t qt0 = get_arg_val<uint32_t>(9);
    const uint32_t band = get_arg_val<uint32_t>(10);
    const bool is_leader = get_arg_val<uint32_t>(11) != 0;  // reads the band's rows and pushes them to the follower
    const uint32_t partner_x = get_arg_val<uint32_t>(12);
    const uint32_t partner_y = get_arg_val<uint32_t>(13);

    const auto q_acc = TensorAccessor(q_args, q_addr, tile_bytes);
    const auto kv_acc = TensorAccessor(kv_args, kv_addr, tile_bytes);
    const auto scr_acc = TensorAccessor(scr_args, scr_addr, tile_bytes);
    const auto sink_acc = TensorAccessor(sink_args, sink_addr, sink_tile_bytes);
    const auto start_acc = TensorAccessor(start_args, start_addr, 64);
    const auto end_acc = TensorAccessor(end_args, end_addr, 64);

    const uint32_t scalar_l1 = get_write_ptr(cb_scalar);
    const uint32_t mask_tbl = get_write_ptr(cb_mask_tbl);  // fresh CB: the write pointer is the reserve address
    // Startup (critical-first): only the chunk scalars, the sink datum rows and the reduce scaler before the first
    // window is issued. cb_col0 is built by pure stores right after the first window's reads are issued and pushed
    // before their barrier (the compute's sink prologue needs it before its first QK); the mask table is built under
    // the same DRAM flight and completes at that barrier, before the first mask copy.
    auto build_col0 = [&]() {
        MaybeDeviceZoneScope("R-CONST-COL0");
        using namespace swa_const;
        cb_reserve_back(cb_col0, COL0_TILES);
        const uint32_t t = get_write_ptr(cb_col0);
#if defined(SBS_COL0)
        // setup_burst_shrink: store only the 7 distinct faces (of 16) and replicate the rest by local NoC writes (own
        // L1 -> own L1, the zero page for zero faces), completed by a WRITE barrier: the window's reads in flight are
        // not waited for, so cb_col0 is still pushed before the first window's read barrier.
        const uint32_t E0 = t, Z = t + tile_bytes, F0 = t + 2 * tile_bytes, U0 = t + 3 * tile_bytes;
        store_face<K_E0>(E0);
        store_face<K_Z>(Z);
        store_face<K_ONE>(Z + FACE);
        store_face<K_TRI_GT0>(F0);
        store_face<K_COL0>(F0 + 2 * FACE);
        store_face<K_TRI_GT>(F0 + 3 * FACE);
        store_face<K_NINF>(U0 + FACE);
        auto self = [](uint32_t a) { return get_noc_addr(a); };
        noc_async_write(E0, self(E0 + 2 * FACE), FACE);
        noc_async_write(MEM_ZEROS_BASE, self(E0 + FACE), FACE);
        noc_async_write(MEM_ZEROS_BASE, self(E0 + 3 * FACE), FACE);
        noc_async_write(Z, self(Z + 2 * FACE), FACE);
        noc_async_write(Z + FACE, self(Z + 3 * FACE), FACE);
        noc_async_write(MEM_ZEROS_BASE, self(F0 + FACE), FACE);
        noc_async_write(F0 + 2 * FACE, self(U0), FACE);
        noc_async_write(F0 + 2 * FACE, self(U0 + 2 * FACE), FACE);
        noc_async_write(U0 + FACE, self(U0 + 3 * FACE), FACE);
        noc_async_write_barrier();
#else
        store_tile<K_E0, K_ZERO, K_E0, K_ZERO>(t + 0 * tile_bytes);           // E0: 1 at col 0
        store_tile<K_Z, K_ONE, K_Z, K_ONE>(t + 1 * tile_bytes);               // Z: 0 at col 0, 1 elsewhere
        store_tile<K_TRI_GT0, K_ZERO, K_COL0, K_TRI_GT>(t + 2 * tile_bytes);  // FIRST0: FIRST with col 0 = 0
        store_tile<K_COL0, K_NINF, K_COL0, K_NINF>(t + 3 * tile_bytes);       // FULL0: FULL with col 0 = 0
#endif
        cb_push_back(cb_col0, COL0_TILES);
    };
    auto build_mask_table = [&]() {
        MaybeDeviceZoneScope("R-CONST");
        using namespace swa_const;
        cb_reserve_back(cb_mask_tbl, 3);
        const uint32_t full = mask_tbl + MASK_FULL * tile_bytes;
        store_face<K_NINF>(full);
        for (uint32_t f = 1; f < 4; ++f) {
            copy_local(full, full + f * FACE, FACE);
        }
        zero_local(mask_tbl + MASK_ZERO * tile_bytes, tile_bytes);
        const uint32_t diag = mask_tbl + MASK_DIAG * tile_bytes;  // 0 iff j <= a: faces 0 / 3 the triangle
        store_face<K_TRI_LE>(diag);
        copy_local(diag, diag + 3 * FACE, FACE);
        copy_local(full, diag + FACE, FACE);
        zero_local(diag + 2 * FACE, FACE);
        // the local copies complete under the caller's next read barrier, before any mask copy is issued
    };
#if defined(SBS_MCAST)
    // setup_burst_shrink: start / end and the sink datum rows arrive by multicast from the ring core (cb_scalar =
    // [start 64 B][end 64 B][sink row of q head h at 128 + 64 h]); no DRAM read here. The local work (sink tile zero
    // fill, reduce scaler) runs while the multicast is in flight.
    {
        MaybeDeviceZoneScope("R-SETUP");
        (void)start_acc;
        (void)end_acc;
        (void)sink_acc;
        cb_reserve_back(cb_sink_in, heads_per_core);
        const uint32_t l1 = get_write_ptr(cb_sink_in);
        for (uint32_t hh = 0; hh < heads_per_core; ++hh) {
            swa_const::zero_local(l1 + hh * sink_tile_bytes + 64, 1024 - 64);
        }
        dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            1.0f);
        {
            MaybeDeviceZoneScope("R-WAIT-CFG");
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_cfg_id)), 1);
        }
        for (uint32_t hh = 0; hh < heads_per_core; ++hh) {
            volatile tt_l1_ptr uint32_t* dst =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + hh * sink_tile_bytes);
            volatile tt_l1_ptr uint32_t* src =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scalar_l1 + 128 + (head0 + hh) * 64);
            for (uint32_t w = 0; w < 16; ++w) {
                dst[w] = src[w];
            }
        }
        noc_async_read_barrier();  // the zero fills
        cb_push_back(cb_sink_in, heads_per_core);
    }
#else
    {
        MaybeDeviceZoneScope("R-SETUP");
        swa::issue_scalar_read(start_acc, scalar_l1);
        swa::issue_scalar_read(end_acc, scalar_l1 + 64);
        cb_reserve_back(cb_sink_in, heads_per_core);
        {
            const uint32_t l1 = get_write_ptr(cb_sink_in);
            for (uint32_t hh = 0; hh < heads_per_core; ++hh) {
                // the compute consumes the sink with a scalar broadcast (datum 0 only): read its 64 B row, zero the
                // rest of face 0
                const uint32_t t = l1 + hh * sink_tile_bytes;
                noc_async_read(sink_acc.get_noc_addr(head0 + hh), t, 64);
                swa_const::zero_local(t + 64, 1024 - 64);
            }
        }
        dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            1.0f);
        noc_async_read_barrier();
        cb_push_back(cb_sink_in, heads_per_core);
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
                if (ch.pos_of_row(sp_row, static_cast<int32_t>((qt0 + i) * swa::TILE)) <
                    static_cast<int32_t>(swa::WINDOW)) {
                    meta[i] |= 0x80000000u;  // key tile 0 lies before position 0: the compute uses FULL0, not FIRST0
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
    // lazy (setup_burst_shrink): the constant tiles are built once, at the first point where this NCRISC would
    // otherwise idle: before a HALO / RING wait that is not yet satisfied, else under the first window's flight
    bool consts_built = false;
    auto build_consts = [&]() {
        if (!consts_built) {
            build_col0();
            build_mask_table();
            consts_built = true;
        }
    };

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
#if defined(SBS_LAZY)
                if (*ring_sem < 1) {
                    build_consts();
                }
#endif
                MaybeDeviceZoneScope("R-WAIT-RING");
                noc_semaphore_wait_min(ring_sem, 1);
                ring_ready = true;
            }
            const uint32_t slot =
                swa::SLOT_RING_OLD + static_cast<uint32_t>(t - ch.s + static_cast<int32_t>(swa::WINDOW)) / swa::TILE;
            return (g * nslots + slot) * kv_t;
        }
        if (!halo_ready) {
#if defined(SBS_LAZY)
            if (*halo_sem < num_links) {
                build_consts();
            }
#endif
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

    // ---- pass 2 (critical-first): per query tile K rows + q block 0 (one barrier), masks, V, the other q blocks ----
    uint32_t prev_run = 0xFFFFFFFF;
#if defined(SBS_QNOC1L)
    const bool QW = is_leader;
#else
    const bool QW = true;
#endif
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
#if defined(SBS_QNOC1)
#if defined(SBS_QNOC1L)
            const bool q_on_writer = is_leader;
#else
            const bool q_on_writer = true;
#endif
            if (i == 0 && h0 == 0 && q_on_writer) {
                return;  // the writer reads it on NoC 1 (QREADY)
            }
#endif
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

        // K rows of this query tile's new window rows + q block 0, one barrier. Band sharing (push model): the leader
        // reads the rows and NoC-writes them into the follower's L1 (same CB addresses on every worker), then bumps the
        // follower's ROWS semaphore once after K and once after V: 2 counts per row, so "K of rows < r0 + n_new
        // landed" is 2 r0 + n_new and "V too" is 2 (r0 + n_new). The follower issues no row reads.
        {
            MaybeDeviceZoneScope("R-ROWS");
            if (is_leader) {
                for (uint32_t k = 0; k < n_new; ++k) {
                    pages[k] = row_page(t_first + static_cast<int32_t>(k * swa::TILE), run, p_run, scratch[k]);
                    read_cols(pages[k], scratch[k], 0, d_t, k_region + (r0 + k) * tile_bytes, r_max * tile_bytes);
                }
                issue_q(0);
                if (i == 0) {
#if defined(SBS_LAZY)
                    build_consts();
#else
                    build_col0();        // stores only: pushed before the barrier below
                    build_mask_table();  // stores + local copies, completed by the barrier below
#endif
                }
                noc_async_read_barrier();
                cb_push_back(cb_k, n_new * d_t);
#if defined(SBS_QNOC1)
                if (i == 0 && QW) {
                    MaybeDeviceZoneScope("R-WAIT-Q0");
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_qready_id)), 1);
                }
#endif
                cb_push_back(cb_q, hb * d_t);
#if !defined(SWA_ABL_READ)
                for (uint32_t c = 0; c < d_t; ++c) {  // the new rows of K column c are adjacent in [dt][row]
                    const uint32_t a = k_region + (c * r_max + r0) * tile_bytes;
                    noc_async_write(a, get_noc_addr(partner_x, partner_y, a), n_new * tile_bytes);
                }
#endif
            } else {
                issue_q(0);
                if (i == 0) {
#if defined(SBS_LAZY)
                    build_consts();
#else
                    build_col0();
                    build_mask_table();
#endif
                }
                {
                    MaybeDeviceZoneScope("R-WAIT-ROWS");
                    noc_semaphore_wait_min(rows_sem, 2 * r0 + n_new);
                }
                noc_async_read_barrier();
                cb_push_back(cb_k, n_new * d_t);
#if defined(SBS_QNOC1)
                if (i == 0 && QW) {
                    MaybeDeviceZoneScope("R-WAIT-Q0");
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_qready_id)), 1);
                }
#endif
                cb_push_back(cb_q, hb * d_t);
            }
        }
        row_idx += n_new;

        // masks of key tiles 1..4 (tile 0 is never read: see MASK_ZERO above)
        {
            MaybeDeviceZoneScope("R-MASK");
            cb_reserve_back(cb_mask, win);
            {
                const uint32_t l1 = get_write_ptr(cb_mask);
                for (uint32_t j = 1; j < win; ++j) {
                    const int32_t t = p0 - static_cast<int32_t>(swa::WINDOW) + static_cast<int32_t>(j * swa::TILE);
                    uint32_t m = MASK_ZERO;
                    if (t < 0) {
                        m = MASK_FULL;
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
        if (is_leader) {
            noc_async_write_barrier();                   // K rows landed in the follower
            noc_semaphore_inc(partner_rows_sem, n_new);  // -> 2 r0 + n_new
        }

        {
            MaybeDeviceZoneScope("R-ROWS-V");
            if (is_leader) {
                for (uint32_t k = 0; k < n_new; ++k) {
                    read_cols(pages[k], scratch[k], d_t, v_t, v_region + ((r0 + k) * v_t) * tile_bytes, tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(cb_v, n_new * v_t);
#if !defined(SWA_ABL_READ)
                const uint32_t va = v_region + r0 * v_t * tile_bytes;
                noc_async_write(va, get_noc_addr(partner_x, partner_y, va), n_new * v_t * tile_bytes);
#endif
                noc_async_write_barrier();
                noc_semaphore_inc(partner_rows_sem, n_new);  // -> 2 (r0 + n_new)
            } else {
                {
                    MaybeDeviceZoneScope("R-WAIT-ROWS");
                    noc_semaphore_wait_min(rows_sem, 2 * (r0 + n_new));
                }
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
    noc_async_atomic_barrier();
}
