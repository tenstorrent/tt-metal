// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// reduce_rendezvous bench writer (BRISC / NoC1): the 14-way cross-group reduce-scatter of relu2_expert_ffn,
// N_CHUNKS times. Variants (compile-time):
//   MODE 0 push, per-chunk ready (op baseline): owner reserve_back(block) + ready inc to G contributors at the
//          start of every chunk; contributor waits ready >= G*(n+1).
//   MODE 1 push, credit ring: owners grant D-1 chunks up front (one inc of D-1), then after pushing chunk n
//          (and once chunk n-1 is popped: reserve_back((D-1)*block)) grant chunk n+D-1 (inc 1).
//   MODE 2 pull: contributor incs p_ready on the G owners; owner reads its tiles from every contributor's
//          (same-address) source, read barrier, push, then incs `consumed` on the G contributors; the
//          contributor pops its partial once consumed >= G*(n+1). No remote landing-slot handshake.
//   FLUSH  (push) 0: noc_async_write_barrier before the arrival inc (op); 1: noc_async_writes_flushed.
//   LAYOUT 0: landing [t][g], one write per tile (op), REDUCE_ROW; 1: landing [g][t], one write of T tiles
//          per owner, REDUCE_COL.
// Raw NoC: many-to-one gather with a distinct payload per owner; no kernel_lib gather helper exists.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/semaphore.h"

constexpr uint32_t PARTIAL_TILES = get_named_compile_time_arg_val("partial_tiles");
constexpr uint32_t G = get_named_compile_time_arg_val("n_groups");
constexpr uint32_t T_OWN = get_named_compile_time_arg_val("t_own");
constexpr uint32_t N_CHUNKS = get_named_compile_time_arg_val("n_chunks");
constexpr uint32_t N_SETS = get_named_compile_time_arg_val("n_sets");
constexpr uint32_t D = get_named_compile_time_arg_val("red_depth");
constexpr uint32_t MODE = get_named_compile_time_arg_val("mode");
constexpr uint32_t FLUSH = get_named_compile_time_arg_val("flush");
constexpr uint32_t LAYOUT = get_named_compile_time_arg_val("layout");
constexpr uint32_t N_CORES = get_named_compile_time_arg_val("n_cores");
constexpr uint32_t BLOCK = T_OWN * G;
constexpr uint32_t cb_src_id = get_named_compile_time_arg_val("cb_src");
constexpr uint32_t cb_partial_id = get_named_compile_time_arg_val("cb_partial");
constexpr uint32_t cb_red_in_id = get_named_compile_time_arg_val("cb_red_in");
constexpr uint32_t cb_y_id = get_named_compile_time_arg_val("cb_y");
constexpr uint32_t sem_a_id = get_named_compile_time_arg_val("sem_a");
constexpr uint32_t sem_b_id = get_named_compile_time_arg_val("sem_b");
constexpr auto y_args = TensorAccessorArgs<0>();

void kernel_main() {
    const uint32_t core_idx = get_arg_val<uint32_t>(0);
    const uint32_t g = get_arg_val<uint32_t>(1);
    auto peer_x = [](uint32_t g2) { return get_arg_val<uint32_t>(3 + 2 * g2); };
    auto peer_y = [](uint32_t g2) { return get_arg_val<uint32_t>(4 + 2 * g2); };
    Noc noc;
    CircularBuffer cb_src(cb_src_id), cb_partial(cb_partial_id), cb_red_in(cb_red_in_id), cb_y(cb_y_id);
    Semaphore<> sem_a(sem_a_id);  // push: ready (owner->contributor); pull: p_ready (contributor->owner)
    Semaphore<> sem_b(sem_b_id);  // push: arrived (contributor->owner); pull: consumed (owner->contributor)
    const uint32_t tile_bytes = get_tile_size(cb_partial_id);
    const uint32_t y_tile_bytes = get_tile_size(cb_y_id);
    const uint32_t red_base = cb_red_in.get_write_ptr();
    const uint32_t block_bytes = BLOCK * tile_bytes;
    const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(0), y_tile_bytes);
    cb_src.wait_front(PARTIAL_TILES * N_SETS);
    const uint32_t src_base = cb_src.get_read_ptr();  // identical on every compute core
    // my tiles inside every contributor's partial: [g*T, g*T + my_cnt)
    const uint32_t my_cnt =
        (g * T_OWN >= PARTIAL_TILES) ? 0 : (PARTIAL_TILES - g * T_OWN < T_OWN ? PARTIAL_TILES - g * T_OWN : T_OWN);

    if constexpr (MODE == 1) {
        if constexpr (D > 1) {
            for (uint32_t g2 = 0; g2 < G; ++g2) {
                sem_a.up(noc, peer_x(g2), peer_y(g2), D - 1);
            }
        }
    }
    for (uint32_t n = 0; n < N_CHUNKS; ++n) {
        const uint32_t src = src_base + (n % N_SETS) * PARTIAL_TILES * tile_bytes;
        const uint32_t slot = red_base + (n % D) * block_bytes;
        if constexpr (MODE == 2) {
            cb_red_in.reserve_back(BLOCK);
            cb_partial.wait_front(PARTIAL_TILES);
            for (uint32_t g2 = 0; g2 < G; ++g2) {
                sem_a.up(noc, peer_x(g2), peer_y(g2), 1);
            }
            sem_a.wait_min(G * (n + 1));
            if (my_cnt) {
                for (uint32_t g2 = 0; g2 < G; ++g2) {
                    if constexpr (LAYOUT == 0) {
                        for (uint32_t t = 0; t < my_cnt; ++t) {
                            noc_async_read(
                                get_noc_addr(peer_x(g2), peer_y(g2), src + (g * T_OWN + t) * tile_bytes),
                                slot + (t * G + g2) * tile_bytes,
                                tile_bytes);
                        }
                    } else {
                        noc_async_read(
                            get_noc_addr(peer_x(g2), peer_y(g2), src + g * T_OWN * tile_bytes),
                            slot + g2 * T_OWN * tile_bytes,
                            my_cnt * tile_bytes);
                    }
                }
                noc_async_read_barrier();
            }
            cb_red_in.push_back(BLOCK);
            for (uint32_t g2 = 0; g2 < G; ++g2) {
                sem_b.up(noc, peer_x(g2), peer_y(g2), 1);
            }
            sem_b.wait_min(G * (n + 1));
            cb_partial.pop_front(PARTIAL_TILES);
        } else {
            if constexpr (MODE == 0) {
                cb_red_in.reserve_back(BLOCK);
                for (uint32_t g2 = 0; g2 < G; ++g2) {
                    sem_a.up(noc, peer_x(g2), peer_y(g2), 1);
                }
            }
            cb_partial.wait_front(PARTIAL_TILES);
            if constexpr (MODE == 0) {
                sem_a.wait_min(G * (n + 1));
            } else {
                sem_a.wait_min(G * (n + 1));
            }
            for (uint32_t g2 = 0; g2 < G; ++g2) {
                if constexpr (LAYOUT == 0) {
                    for (uint32_t t = 0; t < T_OWN; ++t) {
                        const uint32_t o = g2 * T_OWN + t;
                        if (o < PARTIAL_TILES) {
                            noc_async_write(
                                src + o * tile_bytes,
                                get_noc_addr(peer_x(g2), peer_y(g2), slot + (t * G + g) * tile_bytes),
                                tile_bytes);
                        }
                    }
                } else {
                    const uint32_t o = g2 * T_OWN;
                    if (o < PARTIAL_TILES) {
                        const uint32_t cnt = PARTIAL_TILES - o < T_OWN ? PARTIAL_TILES - o : T_OWN;
                        noc_async_write(
                            src + o * tile_bytes,
                            get_noc_addr(peer_x(g2), peer_y(g2), slot + g * T_OWN * tile_bytes),
                            cnt * tile_bytes);
                    }
                }
            }
            if constexpr (FLUSH) {
                noc_async_writes_flushed();
            } else {
                noc_async_write_barrier();
            }
            for (uint32_t g2 = 0; g2 < G; ++g2) {
                sem_b.up(noc, peer_x(g2), peer_y(g2), 1);
            }
            cb_partial.pop_front(PARTIAL_TILES);
            sem_b.wait_min(G * (n + 1));
            if constexpr (MODE == 1) {
                cb_red_in.reserve_back(BLOCK);  // the CB's own bookkeeping for my push
            }
            cb_red_in.push_back(BLOCK);
            if constexpr (MODE == 1) {
                // grant chunk n+D-1 (slot of chunk n-1) once compute has popped chunk n-1
                if (n + D - 1 < N_CHUNKS) {
                    cb_red_in.reserve_back((D - 1) * BLOCK);
                    for (uint32_t g2 = 0; g2 < G; ++g2) {
                        sem_a.up(noc, peer_x(g2), peer_y(g2), 1);
                    }
                }
            }
        }
        // ---- store_y: my T summed tiles -> DRAM [n][core][t] ----
        cb_y.wait_front(T_OWN);
        const uint32_t y_l1 = cb_y.get_read_ptr();
        for (uint32_t t = 0; t < T_OWN; ++t) {
            noc_async_write(
                y_l1 + t * y_tile_bytes, y_acc.get_noc_addr((n * N_CORES + core_idx) * T_OWN + t), y_tile_bytes);
        }
        noc_async_write_barrier();
        cb_y.pop_front(T_OWN);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
