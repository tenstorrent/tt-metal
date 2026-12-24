// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// relu2_expert_ffn writer (BRISC / NoC1).
//
// prep cores:    multicast each owned tilized x block [M_BLK x KB] from cb_x_tilized into cb_x slot
//                (round % X_DEPTH) of every compute core (ttnn.Mcast rotating sender over the prep cores).
// compute cores, per chunk n:
//   gather_a_block        one parallel phase inside my group: I unicast my cb_a_local slice into slot s of
//                         every member's cb_a_gathered (NoC per destination), fenced by two counters.
//   reduce_scatter_block  as owner: reserve my cb_red_in slot, publish "ready" to the G contributors;
//                         as contributor: write each owner's T_OWN partial tiles into its slot, then bump its
//                         arrival counter; as owner: wait G arrivals, push cb_red_in to compute.
//   store_y_block         write my T_OWN summed tiles (valid rows only) to DRAM.
//
// Raw NoC for the partial gather: the kernel_lib multicast helper is a one-payload broadcast
// (mcast/kernel/mcast_args.hpp); this is a many-to-one gather with a distinct payload per owner and no
// kernel_lib gather helper exists. Counters are monotonic (n-th chunk waits for G*(n+1)).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/semaphore.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "api/debug/kernel_profiler.hpp"
#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

using namespace dataflow_kernel_lib;

namespace {

constexpr uint32_t N_EXPERTS = 16;
constexpr uint32_t TILE_ROWS = 32;

constexpr uint32_t M_BLK = get_named_compile_time_arg_val("block_m_tiles");
constexpr uint32_t KB = get_named_compile_time_arg_val("block_k_tiles");
constexpr uint32_t LT = get_named_compile_time_arg_val("lt");
constexpr uint32_t N1 = get_named_compile_time_arg_val("n1");
constexpr uint32_t LJ = get_named_compile_time_arg_val("lj");
constexpr uint32_t S = get_named_compile_time_arg_val("group_size");
constexpr uint32_t G = get_named_compile_time_arg_val("n_groups");
constexpr uint32_t T_OWN = get_named_compile_time_arg_val("t_own");
constexpr uint32_t X_DEPTH = get_named_compile_time_arg_val("x_depth");
constexpr uint32_t N_PREP = get_named_compile_time_arg_val("n_prep");
constexpr uint32_t MM2_LAG = get_named_compile_time_arg_val("mm2_lag");
constexpr uint32_t NKB = LT / KB;
constexpr uint32_t XBLK = M_BLK * KB;
constexpr uint32_t A_LOCAL_TILES = M_BLK * N1;
constexpr uint32_t PARTIAL_TILES = M_BLK * LJ;
constexpr uint32_t RED_BLOCK_TILES = T_OWN * G;
constexpr uint32_t RED_DEPTH_BLOCKS = get_named_compile_time_arg_val("red_depth");

constexpr uint32_t cb_meta_id = get_named_compile_time_arg_val("cb_meta");
constexpr uint32_t cb_x_id = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_a_local_id = get_named_compile_time_arg_val("cb_a_local");
constexpr uint32_t cb_a_gathered_id = get_named_compile_time_arg_val("cb_a_gathered");
constexpr uint32_t cb_partial_id = get_named_compile_time_arg_val("cb_partial");
constexpr uint32_t cb_red_in_id = get_named_compile_time_arg_val("cb_red_in");
constexpr uint32_t cb_y_id = get_named_compile_time_arg_val("cb_y");
constexpr uint32_t cb_x_tilized_id = get_named_compile_time_arg_val("cb_x_tilized");
constexpr uint32_t sem_red_ready_id = get_named_compile_time_arg_val("sem_red_ready");
constexpr uint32_t sem_red_arrived_id = get_named_compile_time_arg_val("sem_red_arrived");
constexpr uint32_t sem_a_free_id = get_named_compile_time_arg_val("sem_a_free");
constexpr uint32_t sem_a_data_id = get_named_compile_time_arg_val("sem_a_data");

constexpr auto x_args = TensorAccessorArgs<0>();
constexpr auto off_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto cnt_args = TensorAccessorArgs<off_args.next_compile_time_args_offset()>();
constexpr auto w1_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
constexpr auto y_args = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();

struct ExpertTable {
    uint32_t off[N_EXPERTS];
    uint32_t cnt[N_EXPERTS];
    uint32_t row_tiles(uint32_t e) const { return (cnt[e] + TILE_ROWS - 1) / TILE_ROWS; }
    uint32_t chunks(uint32_t e) const { return (row_tiles(e) + M_BLK - 1) / M_BLK; }
    uint32_t next_nonempty(uint32_t e) const {
        while (e < N_EXPERTS && cnt[e] == 0) {
            ++e;
        }
        return e;
    }
};

// The writer reads its own copy of the device-resident offsets / counts (cb_meta is the reader->compute
// channel; a CB has one consumer). Compute cores use the first page of cb_partial as scratch: compute cannot
// pack into it before this writer has finished the first gather, which comes after this load.
FORCE_INLINE void load_expert_table(ExpertTable& t, uint32_t scratch_l1) {
    constexpr uint32_t PAGE = N_EXPERTS * sizeof(uint32_t);
    const auto off_acc = TensorAccessor(off_args, get_common_arg_val<uint32_t>(1), PAGE);
    const auto cnt_acc = TensorAccessor(cnt_args, get_common_arg_val<uint32_t>(2), PAGE);
    noc_async_read(off_acc.get_noc_addr(0), scratch_l1, PAGE);
    noc_async_read(cnt_acc.get_noc_addr(0), scratch_l1 + PAGE, PAGE);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_l1);
    for (uint32_t e = 0; e < N_EXPERTS; ++e) {
        t.off[e] = meta[e];
        t.cnt[e] = meta[N_EXPERTS + e];
    }
}

template <bool IS_PREP>
void run() {
    constexpr auto xmc = McastArgs<
        get_named_compile_time_arg_val("xmc_ct_offset") + (IS_PREP ? 0 : 0),
        get_named_compile_time_arg_val("xmc_rt_offset")>();
    Noc noc;
    ExpertTable table;

    if constexpr (IS_PREP) {
        // ---------------- prep core: x block multicast ----------------
        CircularBuffer cb_x_tilized(cb_x_tilized_id);
        CircularBuffer cb_x(cb_x_id);
        // cb_x exists on prep cores only to pin its address (the compute cores' landing zone); nothing on a
        // prep core uses its storage, so it doubles as the expert-table scratch.
        const uint32_t x_landing_base = cb_x.get_write_ptr();  // identical on every compute core
        load_expert_table(table, x_landing_base);
        const uint32_t q = get_arg_val<uint32_t>(2);
        const uint32_t xblk_bytes = XBLK * get_tile_size(cb_x_id);
        auto x_sender = xmc.sender(noc);
        auto x_receiver = xmc.receiver(noc);
        uint32_t round = 0;
        for (uint32_t e = table.next_nonempty(0); e < N_EXPERTS; e = table.next_nonempty(e + 1)) {
            const uint32_t n_chunks = table.chunks(e);
            for (uint32_t c = 0; c < n_chunks; ++c) {
                for (uint32_t b = 0; b < NKB; ++b, ++round) {
                    const uint32_t landing = x_landing_base + (round % X_DEPTH) * xblk_bytes;
                    if (round % N_PREP != q) {
                        // prep cores sit inside the x receiver rectangle: take the other senders' rounds
                        // (the data lands in this core's otherwise unused cb_x and is dropped).
                        MaybeDeviceZoneScope("prep-x-recv-other");
                        x_receiver.receive(round);
                        continue;
                    }
                    {
                        MaybeDeviceZoneScope("prep-x-tilized-wait");
                        cb_x_tilized.wait_front(XBLK);
                    }
                    MaybeDeviceZoneScope("prep-x-mcast");
                    x_sender.send(cb_x_tilized.get_read_ptr(), landing, xblk_bytes);
                    cb_x_tilized.pop_front(XBLK);
                }
            }
        }
    } else {
        // ---------------- compute core ----------------
        const uint32_t g = get_arg_val<uint32_t>(0);
        const uint32_t s = get_arg_val<uint32_t>(1);
        CircularBuffer cb_partial(cb_partial_id);
        load_expert_table(table, cb_partial.get_write_ptr());

        CircularBuffer cb_a_local(cb_a_local_id);
        CircularBuffer cb_a_gathered(cb_a_gathered_id);
        CircularBuffer cb_red_in(cb_red_in_id);
        CircularBuffer cb_y(cb_y_id);
        Semaphore<> red_ready(sem_red_ready_id);
        Semaphore<> red_arrived(sem_red_arrived_id);
        const uint32_t sem_a_free = get_semaphore(sem_a_free_id);
        const uint32_t sem_a_data = get_semaphore(sem_a_data_id);
        volatile tt_l1_ptr uint32_t* a_free_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_a_free);
        volatile tt_l1_ptr uint32_t* a_data_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_a_data);
        constexpr uint32_t MEMBER_ARG0 = 3 + 2 * G;  // runtime args: member r's virtual (x, y) at MEMBER_ARG0 + 2r
        // NoC whose route to member r does not wrap around the torus (NoC0 east/south, NoC1 west/north).
        auto noc_for = [&](uint32_t r) -> uint8_t {
            const uint32_t dx = get_arg_val<uint32_t>(MEMBER_ARG0 + 2 * r);
            const uint32_t dy = get_arg_val<uint32_t>(MEMBER_ARG0 + 2 * r + 1);
            const uint32_t mx = my_x[noc_index], my = my_y[noc_index];
            return (dx > mx || (dx == mx && dy > my)) ? 0 : 1;
        };
        auto signal_group = [&](uint32_t sem_l1) {
            for (uint32_t r = 0; r < S; ++r) {
                if (r != s) {
                    const uint8_t nc = noc_for(r);
                    noc_semaphore_inc(
                        get_noc_addr(
                            get_arg_val<uint32_t>(MEMBER_ARG0 + 2 * r),
                            get_arg_val<uint32_t>(MEMBER_ARG0 + 2 * r + 1),
                            sem_l1,
                            nc),
                        1,
                        nc);
                }
            }
            noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], sem_l1), 1);
        };

        const uint32_t a_slice_bytes = A_LOCAL_TILES * get_tile_size(cb_a_local_id);
        const uint32_t part_tile_bytes = get_tile_size(cb_partial_id);
        const uint32_t y_tile_bytes = get_tile_size(cb_y_id);
        const uint32_t red_base = cb_red_in.get_write_ptr();  // identical on every compute core
        const uint32_t red_block_bytes = RED_BLOCK_TILES * part_tile_bytes;
        const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(3), y_tile_bytes);

        // gather_a_block(n) for chunk n; reduce/store of chunk n - MM2_LAG follow (compute runs mm2 + owner sum
        // of the previous chunk after mm1 of this one).
        // Owner side: reserve my landing slot and tell the G contributors it is free.
        auto publish_ready = [&](uint32_t reserve_tiles) {
            MaybeDeviceZoneScope("w-owner-ready");
            cb_red_in.reserve_back(reserve_tiles);
            for (uint32_t g2 = 0; g2 < G; ++g2) {
                red_ready.up(noc, get_arg_val<uint32_t>(3 + 2 * g2), get_arg_val<uint32_t>(4 + 2 * g2), 1);
            }
        };
        auto gather = [&](uint32_t n) {
            if constexpr (MM2_LAG != 0) {
                // Publish ready for chunk n before its gather: chunk n-1's slot is still reserved (pushed later in
                // this iteration), so reserve the whole ring — that proves chunk n-2's slot has been consumed.
                static_assert(RED_DEPTH_BLOCKS == 2, "lagged reduce assumes a two-slot landing ring");
                publish_ready(RED_DEPTH_BLOCKS * RED_BLOCK_TILES);
            }
            // ---- gather_a_block ----
            {
                MaybeDeviceZoneScope("w-gather-a");
                // One parallel phase: every member writes its slice into slot s of every member's ring slot
                // n%2 (unicast, NoC chosen per destination), with two monotonic counters: "free" (all members'
                // slot n%2 released by compute) before writing, "data" (all slices landed) before pushing.
                // Raw NoC: a ttnn.Mcast channel carries one sender at a time (its rotating mode serializes
                // the senders with a handshake per round — the cost removed here, 9.8 -> 4.1 us per chunk
                // measured in perf_experiments/parallel_group_gather); S concurrent senders sharing one
                // counter pair are not expressible with it.
                cb_a_gathered.reserve_back(S * A_LOCAL_TILES);
                signal_group(sem_a_free);
                const uint32_t dst = cb_a_gathered.get_write_ptr() + s * a_slice_bytes;
                cb_a_local.wait_front(A_LOCAL_TILES);
                const uint32_t src = cb_a_local.get_read_ptr();
                noc_semaphore_wait_min(a_free_ptr, S * (n + 1));
                for (uint32_t i = 0; i < S; ++i) {
                    const uint32_t r = (s + i) % S;  // stagger destinations across members
                    const uint8_t nc = noc_for(r);
                    noc_async_write(
                        src,
                        get_noc_addr(
                            get_arg_val<uint32_t>(MEMBER_ARG0 + 2 * r),
                            get_arg_val<uint32_t>(MEMBER_ARG0 + 2 * r + 1),
                            dst,
                            nc),
                        a_slice_bytes,
                        nc);
                }
                noc_async_write_barrier(0);
                noc_async_write_barrier(1);
                cb_a_local.pop_front(A_LOCAL_TILES);
                signal_group(sem_a_data);
                noc_semaphore_wait_min(a_data_ptr, S * (n + 1));
                cb_a_gathered.push_back(S * A_LOCAL_TILES);
            }
        };
        auto reduce_store = [&](uint32_t n, uint32_t c, uint32_t m_e, uint32_t region_tile_row) {
            // ---- reduce_scatter_block ----
            if constexpr (MM2_LAG == 0) {
                publish_ready(RED_BLOCK_TILES);
            }
            {
                MaybeDeviceZoneScope("w-contribute");
                cb_partial.wait_front(PARTIAL_TILES);
                const uint32_t part_l1 = cb_partial.get_read_ptr();
                red_ready.wait_min(G * (n + 1));
                const uint32_t slot = red_base + (n % RED_DEPTH_BLOCKS) * red_block_bytes;
                for (uint32_t g2 = 0; g2 < G; ++g2) {
                    const uint32_t ox = get_arg_val<uint32_t>(3 + 2 * g2);
                    const uint32_t oy = get_arg_val<uint32_t>(4 + 2 * g2);
                    for (uint32_t t = 0; t < T_OWN; ++t) {
                        const uint32_t o = g2 * T_OWN + t;
                        if (o < PARTIAL_TILES) {
                            noc_async_write(
                                part_l1 + o * part_tile_bytes,
                                get_noc_addr(ox, oy, slot + (t * G + g) * part_tile_bytes),
                                part_tile_bytes);
                        }
                    }
                }
                noc_async_write_barrier();
                for (uint32_t g2 = 0; g2 < G; ++g2) {
                    red_arrived.up(noc, get_arg_val<uint32_t>(3 + 2 * g2), get_arg_val<uint32_t>(4 + 2 * g2), 1);
                }
                cb_partial.pop_front(PARTIAL_TILES);
            }
            {
                MaybeDeviceZoneScope("w-owner-arrive");
                red_arrived.wait_min(G * (n + 1));
                cb_red_in.push_back(RED_BLOCK_TILES);
            }
            // ---- store_y_block ----
            {
                MaybeDeviceZoneScope("w-store-y");
                cb_y.wait_front(T_OWN);
                const uint32_t y_l1 = cb_y.get_read_ptr();
                for (uint32_t t = 0; t < T_OWN; ++t) {
                    const uint32_t o = g * T_OWN + t;
                    const uint32_t m = o / LJ;
                    const uint32_t l = o % LJ;
                    if (o < PARTIAL_TILES && c * M_BLK + m < m_e) {
                        const uint32_t tile_row = region_tile_row + c * M_BLK + m;
                        noc_async_write(
                            y_l1 + t * y_tile_bytes, y_acc.get_noc_addr(tile_row * LT + s * LJ + l), y_tile_bytes);
                    }
                }
                noc_async_write_barrier();
                cb_y.pop_front(T_OWN);
            }
        };
        uint32_t n = 0;  // global chunk counter
        bool have_prev = false;
        uint32_t prev_c = 0, prev_m = 0, prev_row = 0;
        for (uint32_t e = table.next_nonempty(0); e < N_EXPERTS; e = table.next_nonempty(e + 1)) {
            const uint32_t m_e = table.row_tiles(e);
            const uint32_t n_chunks = table.chunks(e);
            const uint32_t region_tile_row = table.off[e] / TILE_ROWS;
            for (uint32_t c = 0; c < n_chunks; ++c, ++n) {
                gather(n);
                if constexpr (MM2_LAG == 0) {
                    reduce_store(n, c, m_e, region_tile_row);
                } else {
                    if (have_prev) {
                        reduce_store(n - 1, prev_c, prev_m, prev_row);
                    }
                    have_prev = true;
                    prev_c = c;
                    prev_m = m_e;
                    prev_row = region_tile_row;
                }
            }
        }
        if (have_prev) {
            reduce_store(n - 1, prev_c, prev_m, prev_row);
        }
        noc_async_atomic_barrier(0);
        noc_async_atomic_barrier(1);
    }
}

}  // namespace

void kernel_main() { run<get_named_compile_time_arg_val("is_prep") != 0>(); }
