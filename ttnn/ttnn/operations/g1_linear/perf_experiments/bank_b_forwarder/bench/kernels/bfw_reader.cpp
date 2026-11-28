// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// bank_b_forwarder stage 1: the R1b-bank B-delivery stage in isolation (NCRISC, NoC0).
// Raw NoC (no dataflow helper): the forwarder's whole point is the request ORDER the bank sees
// (one large sequential chunk stream vs ~12 members' interleaved 1.7 KB row reads) and per-member
// semaphore credits, which no helper expresses.
//
// MODE 0 (direct, the op's current reader): per K-delivery, reserve one B ring slot, one read per K row
//   of the member's w-tile bank run, one barrier, push.
// MODE 1 (forwarder, pull): the bank's forwarder streams the bank's region (rows back to back) in chunks of
//   R rows into an S-slot staging ring (AH chunks in flight, one trid each), announces each landed chunk to
//   every member (semaphore inc), copies its own slice; members pull their slice of each chunk from the
//   forwarder's L1 into their ring slot and return a credit to the chunk's staging slot.
// MODE 2 (forwarder, push): as MODE 1, but the forwarder WRITES every member's slice of a chunk into the
//   member's ring slot (members return ring-slot credits, the forwarder signals a delivery after a write
//   barrier). Members' NCRISC only waits; their consumer returns per-ring-slot pop credits.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t MODE = get_compile_time_arg_val(0);
constexpr uint32_t R = get_compile_time_arg_val(1);
constexpr uint32_t S = get_compile_time_arg_val(2);
constexpr uint32_t AH = get_compile_time_arg_val(3);
constexpr uint32_t BLOCK_N = get_compile_time_arg_val(4);
constexpr uint32_t TILE_BYTES = get_compile_time_arg_val(5);
constexpr uint32_t BANK_ROW_TILES = get_compile_time_arg_val(6);
constexpr uint32_t N_ROWS = get_compile_time_arg_val(7);
constexpr uint32_t BLOCK_K = get_compile_time_arg_val(8);
constexpr uint32_t N_FULL = get_compile_time_arg_val(9);
constexpr uint32_t TAIL = get_compile_time_arg_val(10);
constexpr uint32_t SEM_READY = get_compile_time_arg_val(11);
constexpr uint32_t SEM_CONS0 = get_compile_time_arg_val(12);
constexpr uint32_t NT = get_compile_time_arg_val(13);
constexpr uint32_t DEPTH = get_compile_time_arg_val(14);
constexpr uint32_t ANN = get_compile_time_arg_val(15);  // pull: announce landed chunks in batches of ANN

constexpr uint32_t K_REST = N_ROWS - N_FULL * BLOCK_K;
constexpr uint32_t N_DEL = N_FULL + (K_REST ? TAIL : 0);
constexpr uint32_t SLOT_TILES = BLOCK_K * BLOCK_N;
constexpr uint32_t SLOT_BYTES = SLOT_TILES * TILE_BYTES;
constexpr uint32_t ROW_PITCH = BLOCK_N * TILE_BYTES;
constexpr uint32_t BANK_ROW_BYTES = BANK_ROW_TILES * TILE_BYTES;
constexpr uint32_t CHUNK_BYTES = R * BANK_ROW_BYTES;
constexpr uint32_t N_CH = N_ROWS / R;
constexpr uint32_t CB_B = 0, CB_STAGE = 1, CB_STATS = 2;
constexpr uint32_t SELF_TRID = 15;
static_assert(N_ROWS % R == 0 && BLOCK_K % R == 0 && (K_REST / TAIL) % R == 0 && K_REST % TAIL == 0);
static_assert(AH < S && AH + 1 < SELF_TRID - 1);

FORCE_INLINE uint32_t del_rows(uint32_t d) { return d < N_FULL ? BLOCK_K : K_REST / TAIL; }

void kernel_main() {
    const uint32_t b_addr = get_arg_val<uint32_t>(0);
    const uint32_t role = get_arg_val<uint32_t>(1);  // 0 idle, 1 member, 2 forwarder (+ member)
    const uint32_t col0 = get_arg_val<uint32_t>(2);  // first B column (page within a K row) of the member
    const uint32_t t0 = get_arg_val<uint32_t>(3);    // its first tile within the bank row
    const uint32_t w = get_arg_val<uint32_t>(4);
    const uint32_t bank_col0 = get_arg_val<uint32_t>(5);  // the bank's first column (page of bank tile 0)
    const uint32_t fx = get_arg_val<uint32_t>(6);
    const uint32_t fy = get_arg_val<uint32_t>(7);
    const uint32_t n_members = get_arg_val<uint32_t>(8);  // forwarder: members incl. itself
    // forwarder: (x, y, t0, w) of every OTHER member from arg 9

    volatile tt_l1_ptr uint32_t* stats = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_STATS));
    stats[0] = get_timestamp_32b();
    if (role == 0) {
        return;
    }
    const auto b_acc = TensorAccessor(TensorAccessorArgs<16>(), b_addr, TILE_BYTES);
    const uint32_t wb = w * TILE_BYTES;

    if constexpr (MODE == 0) {
        uint32_t k0 = 0;
        for (uint32_t d = 0; d < N_DEL; ++d) {
            const uint32_t rows = del_rows(d);
            cb_reserve_back(CB_B, SLOT_TILES);
            const uint32_t l1 = get_write_ptr(CB_B);
            for (uint32_t k = 0; k < rows; ++k) {
                noc_async_read(b_acc.get_noc_addr((k0 + k) * NT + col0), l1 + k * ROW_PITCH, wb);
            }
            noc_async_read_barrier();
            stats[8 + d] = get_timestamp_32b();
            cb_push_back(CB_B, SLOT_TILES);
            k0 += rows;
        }
        stats[2] = get_timestamp_32b();
        return;
    }

    if constexpr (MODE == 3) {
        // K-lockstep WITHOUT a forwarder: direct reads in groups of R rows; group g is issued only after every
        // other member of the bank finished group g - AH (counters sem[g % S], S >= AH + 1: a member is at most
        // AH groups ahead of the slowest, so a slot's next use cannot be counted before its current one).
        const uint32_t n_others = n_members - 1;
        uint32_t k0 = 0, g = 0, t_gate = 0;
        for (uint32_t d = 0; d < N_DEL; ++d) {
            const uint32_t rows = del_rows(d);
            cb_reserve_back(CB_B, SLOT_TILES);
            const uint32_t l1 = get_write_ptr(CB_B);
            for (uint32_t r0 = 0; r0 < rows; r0 += R, ++g) {
                if (g >= AH) {
                    const uint32_t gg = g - AH;
                    const uint32_t t = get_timestamp_32b();
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_CONS0 + gg % S)),
                        n_others * (gg / S + 1));
                    t_gate += get_timestamp_32b() - t;
                }
                for (uint32_t k = 0; k < R; ++k) {
                    noc_async_read(b_acc.get_noc_addr((k0 + r0 + k) * NT + col0), l1 + (r0 + k) * ROW_PITCH, wb);
                }
                noc_async_read_barrier();
                const uint32_t sem = get_semaphore(SEM_CONS0 + g % S);
                for (uint32_t i = 0; i < n_others; ++i) {
                    noc_semaphore_inc(
                        get_noc_addr(get_arg_val<uint32_t>(9 + 4 * i), get_arg_val<uint32_t>(10 + 4 * i), sem), 1);
                }
            }
            stats[8 + d] = get_timestamp_32b();
            cb_push_back(CB_B, SLOT_TILES);
            k0 += rows;
        }
        stats[6] = t_gate;
        stats[2] = get_timestamp_32b();
        return;
    }

    const uint32_t stage = get_write_ptr(CB_STAGE);
    const uint32_t ready_addr = get_semaphore(SEM_READY);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);

    if (role == 2) {
        // ---------------- forwarder ----------------
        auto cons = [&](uint32_t slot) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_CONS0 + slot));
        };
        const uint32_t n_others = n_members - 1;
        uint32_t t_land = 0, t_cons = 0, t_self = 0;  // forwarder stall accounting (cycles)
        auto issue = [&](uint32_t c) {
            const uint32_t slot = c % S;
            if constexpr (MODE == 1) {
                if (c >= S) {
                    const uint32_t t = get_timestamp_32b();
                    noc_semaphore_wait_min(cons(slot), n_members * (c / S));
                    t_cons += get_timestamp_32b() - t;
                }
            } else {
                // push: the slot's previous chunk was written out (writes flushed = source free)
                if (c >= S) {
                    noc_async_writes_flushed();
                }
            }
            noc_async_read_set_trid(c % AH + 1);
            noc_async_read(b_acc.get_noc_addr(c * R * NT + bank_col0), stage + slot * CHUNK_BYTES, CHUNK_BYTES);
            noc_async_read_set_trid(0);
        };
        for (uint32_t c = 0; c < AH && c < N_CH; ++c) {
            issue(c);
        }
        const uint64_t self_base = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
        // own slice: a local NoC copy out of the staging slot, pipelined one chunk (trids SELF_TRID - c % 2)
        auto self_retire = [&](uint32_t cc) {
            const uint32_t t = get_timestamp_32b();
            noc_async_read_barrier_with_trid(SELF_TRID - cc % 2);
            t_self += get_timestamp_32b() - t;
            if constexpr (MODE == 1) {
                noc_semaphore_inc(self_base | get_semaphore(SEM_CONS0 + cc % S), 1);
            }
        };
        uint32_t c = 0;
        for (uint32_t d = 0; d < N_DEL; ++d) {
            const uint32_t rows = del_rows(d);
            if constexpr (MODE == 2) {
                // ring-slot credit: every other member popped the slot's previous use (per-slot pop counters:
                // a member pops a use of slot s only after it was delivered, so sum >= n * uses <=> each did)
                if (d >= DEPTH) {
                    noc_semaphore_wait_min(cons(d % DEPTH), n_others * (d / DEPTH));
                }
            }
            cb_reserve_back(CB_B, SLOT_TILES);
            const uint32_t l1 = get_write_ptr(CB_B);
            const uint32_t slot_off = (d % DEPTH) * SLOT_BYTES;  // members' ring slot offset (rings in lockstep)
            const uint32_t ring_base = l1 - slot_off;
            for (uint32_t r0 = 0; r0 < rows; r0 += R, ++c) {
                {
                    const uint32_t t = get_timestamp_32b();
                    noc_async_read_barrier_with_trid(c % AH + 1);
                    t_land += get_timestamp_32b() - t;
                }
                const uint32_t now = get_timestamp_32b();
                if (c == 0) {
                    stats[4] = now;
                }
                if (c == N_CH - 1) {
                    stats[3] = now;
                }
                const uint32_t src = stage + (c % S) * CHUNK_BYTES;
                if constexpr (MODE == 1) {
                    if ((c + 1) % ANN == 0 || c + 1 == N_CH) {
                        const uint32_t inc = (c + 1) % ANN == 0 ? ANN : (c + 1) % ANN;
                        for (uint32_t i = 0; i < n_others; ++i) {
                            const uint32_t mx = get_arg_val<uint32_t>(9 + 4 * i);
                            const uint32_t my = get_arg_val<uint32_t>(10 + 4 * i);
                            noc_semaphore_inc(get_noc_addr(mx, my, ready_addr), inc);
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < n_others; ++i) {
                        const uint32_t mx = get_arg_val<uint32_t>(9 + 4 * i);
                        const uint32_t my = get_arg_val<uint32_t>(10 + 4 * i);
                        const uint32_t mt0 = get_arg_val<uint32_t>(11 + 4 * i);
                        const uint32_t mwb = get_arg_val<uint32_t>(12 + 4 * i) * TILE_BYTES;
                        const uint64_t dst = get_noc_addr(mx, my, ring_base + slot_off + r0 * ROW_PITCH);
                        for (uint32_t r = 0; r < R; ++r) {
                            noc_async_write(src + mt0 * TILE_BYTES + r * BANK_ROW_BYTES, dst + r * ROW_PITCH, mwb);
                        }
                    }
                }
                noc_async_read_set_trid(SELF_TRID - c % 2);
                for (uint32_t r = 0; r < R; ++r) {
                    noc_async_read(
                        self_base | (src + t0 * TILE_BYTES + r * BANK_ROW_BYTES), l1 + (r0 + r) * ROW_PITCH, wb);
                }
                noc_async_read_set_trid(0);
                if (r0 > 0) {
                    self_retire(c - 1);
                }
                if (c + AH < N_CH) {
                    issue(c + AH);
                }
            }
            self_retire(c - 1);
            if constexpr (MODE == 2) {
                // every member's delivery d landed (write acks) -> signal it (the member's ready sem counts deliveries)
                noc_async_write_barrier();
                for (uint32_t i = 0; i < n_others; ++i) {
                    const uint32_t mx = get_arg_val<uint32_t>(9 + 4 * i);
                    const uint32_t my = get_arg_val<uint32_t>(10 + 4 * i);
                    noc_semaphore_inc(get_noc_addr(mx, my, ready_addr), 1);
                }
            }
            stats[8 + d] = get_timestamp_32b();
            cb_push_back(CB_B, SLOT_TILES);
        }
        stats[5] = t_land;
        stats[6] = t_cons;
        stats[7] = t_self;
        stats[2] = get_timestamp_32b();
        return;
    }

    // ---------------- member ----------------
    if constexpr (MODE == 1) {
        const uint64_t fbase = get_noc_addr(fx, fy, 0);
        uint32_t c = 0;
        for (uint32_t d = 0; d < N_DEL; ++d) {
            const uint32_t rows = del_rows(d);
            cb_reserve_back(CB_B, SLOT_TILES);
            const uint32_t l1 = get_write_ptr(CB_B);
            for (uint32_t r0 = 0; r0 < rows; r0 += R, ++c) {
                noc_semaphore_wait_min(ready, c + 1);
                const uint32_t src = stage + (c % S) * CHUNK_BYTES + t0 * TILE_BYTES;
                noc_async_read_set_trid(c % 2 + 1);
                for (uint32_t r = 0; r < R; ++r) {
                    noc_async_read(fbase | (src + r * BANK_ROW_BYTES), l1 + (r0 + r) * ROW_PITCH, wb);
                }
                noc_async_read_set_trid(0);
                if (r0 > 0) {
                    noc_async_read_barrier_with_trid((c - 1) % 2 + 1);
                    noc_semaphore_inc(fbase | get_semaphore(SEM_CONS0 + (c - 1) % S), 1);
                }
            }
            noc_async_read_barrier_with_trid((c - 1) % 2 + 1);
            noc_semaphore_inc(fbase | get_semaphore(SEM_CONS0 + (c - 1) % S), 1);
            stats[8 + d] = get_timestamp_32b();
            cb_push_back(CB_B, SLOT_TILES);
        }
    } else {
        // push: the forwarder writes our slot; we wait for its delivery signal, then push. Ring-slot credits
        // go back from the consumer (BRISC) after each pop (see bfw_consumer.cpp).
        for (uint32_t d = 0; d < N_DEL; ++d) {
            cb_reserve_back(CB_B, SLOT_TILES);
            noc_semaphore_wait_min(ready, d + 1);
            stats[8 + d] = get_timestamp_32b();
            cb_push_back(CB_B, SLOT_TILES);
        }
    }
    stats[2] = get_timestamp_32b();
}
