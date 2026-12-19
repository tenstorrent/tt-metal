// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "common.hpp"

constexpr uint32_t W = get_compile_time_arg_val(0);
constexpr uint32_t SP = get_compile_time_arg_val(1);
constexpr uint32_t S = get_compile_time_arg_val(2);
constexpr uint32_t Q = get_compile_time_arg_val(3);
constexpr uint32_t NL = get_compile_time_arg_val(4);
constexpr uint32_t HEADS = get_compile_time_arg_val(5);
constexpr uint32_t VOCAB = get_compile_time_arg_val(6);
constexpr uint32_t PAD = get_compile_time_arg_val(7);  // compressed id of the pad token
constexpr auto all_args = TensorAccessorArgs<8>();
constexpr auto hist_args = TensorAccessorArgs<all_args.next_compile_time_args_offset()>();
constexpr auto map_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
constexpr auto tl_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
constexpr uint32_t DEADC = 0xFFFFFFFFu;
constexpr uint32_t SLOTS = 3 * HEADS;

inline uint64_t mul64(uint64_t a, uint64_t b) { return a * b; }  // low 64 bits (wraps as torch's int64 multiply)

inline uint64_t mulhi64(uint64_t a, uint64_t b) {
    const uint64_t a0 = static_cast<uint32_t>(a), a1 = a >> 32, b0 = static_cast<uint32_t>(b), b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + static_cast<uint32_t>(p01) + static_cast<uint32_t>(p10);
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// x mod p (x < 2^64) by Barrett: m = floor((2^64 - 1) / p)
inline uint32_t umod(uint64_t x, uint32_t p, uint64_t m) {
    uint64_t r = x - mulhi64(x, m) * p;
    while (r >= p) {
        r -= p;
    }
    return static_cast<uint32_t>(r);
}

// torch.remainder of the int64 x by p > 0
inline uint32_t floormod(uint64_t x, uint32_t p, uint64_t m) {
    if (static_cast<int64_t>(x) >= 0) {
        return umod(x, p, m);
    }
    const uint32_t r = umod(~x + 1, p, m);
    return r ? p - r : 0;
}

void kernel_main() {
    size_t a = 0;
    const uint32_t start = get_arg_val<uint32_t>(a++);
    const uint32_t valid = get_arg_val<uint32_t>(a++);
    const uint32_t ids_all = get_arg_val<uint32_t>(a++);
    const uint32_t hist = get_arg_val<uint32_t>(a++);
    const uint32_t tmap = get_arg_val<uint32_t>(a++);
    const uint32_t tailp = get_arg_val<uint32_t>(a++);
    const uint32_t history_lo = get_arg_val<uint32_t>(a++);
    const uint32_t history_hi = get_arg_val<uint32_t>(a++);
    const uint32_t go_sem = get_arg_val<uint32_t>(a++);
    const uint32_t done_sem = get_arg_val<uint32_t>(a++);
    const uint32_t n_send = get_arg_val<uint32_t>(a++);
    const size_t send_xy = a;
    a += n_send;
    // per layer: 8 words of multipliers, rows per chip, then: slot, p, m_lo, m_hi, off
    const size_t layers = a + 1;
    const uint32_t lo = get_arg_val<uint32_t>(a++) * Q;
    const uint32_t hi = lo + (history_hi - history_lo);
    const auto ALL = TensorAccessor(all_args, ids_all, W * 4);
    const auto HIST = TensorAccessor(hist_args, hist, HIST_PAGE_BYTES);
    const auto MAP = TensorAccessor(map_args, tmap, 64);
    cb_reserve_back(1, 1);
    const uint32_t ids_l1 = ((get_write_ptr(1) + 63) & ~63u) + LANE * 32768;  // S ids (server order)
    const uint32_t comp_l1 = ids_l1 + S * 4;                                  // comp ids of [lo - 3, hi)
    // natural ids of [lo, hi) (the history write: a DRAM write's L1 source at the page's 64 B alignment)
    const uint32_t nat_l1 = (comp_l1 + (hi - lo + 3) * 4 + 63) & ~63u;
    const uint32_t rd_l1 = (nat_l1 + (hi - lo) * 4 + 64 + 63) & ~63u;  // token-map pages / history page
    const uint32_t items = get_write_ptr(0);                           // request lists followed by response locations
    volatile tt_l1_ptr uint32_t* it = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(items);

    // Six independent request lists [count, local rows..., padding].
    for (uint32_t g = LANE * 3; g < (LANE + 1) * 3; ++g) {
        it[g * REQUEST_WORDS] = 0;
        it[g * REQUEST_WORDS + PREFIX_COUNT] = 0;
    }
    const uint32_t go = get_semaphore(go_sem + LANE);
    bool ok = wait_min(go, 1);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go), 0);
    const uint32_t end = hi < valid ? hi : valid;
    if (ok && (lo < end || history_lo < valid)) {
        // For a page-aligned chunk, Q divides W. Each slot touches just one page
        // plus at most three preceding IDs. Lane zero also copies a history slice.
        if (start % W == 0) {
            const auto page = [&](uint32_t d) { return (start / W + d / W) % SP; };
            auto fetch = [&](uint32_t r) { noc_async_read(ALL.get_noc_addr(r), ids_l1 + r * W * 4, W * 4); };
            const uint32_t current = page(lo);
            const uint32_t previous = lo ? page(lo - 3) : current;
            fetch(current);
            if (previous != current) {
                fetch(previous);
            }
            const uint32_t history = page(history_lo);
            if (!LANE && history != current && history != previous) {
                fetch(history);
            }
        } else {
            for (uint32_t r = 0; r < SP; ++r) {
                noc_async_read(ALL.get_noc_addr(r), ids_l1 + r * W * 4, W * 4);
            }
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
        volatile tt_l1_ptr uint32_t* comp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(comp_l1);
        volatile tt_l1_ptr uint32_t* nat = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(nat_l1);
        if (lo < end && history_lo < SLOTS * Q) {
            // the 3 positions before lo: from the chunk, else the slot's explicit tail (compressed ids, flag set), else
            // the slot's id history, else DEAD
            uint32_t premapped = 0;
            if (lo == 0) {
                const auto TL = TensorAccessor(tl_args, tailp, 64);
                noc_async_read(TL.get_noc_addr(0), rd_l1, 64);
                noc_async_read_barrier();
                volatile tt_l1_ptr uint32_t* tv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd_l1);
                if (tv[0]) {
                    premapped = 3;
                    comp[0] = tv[1];
                    comp[1] = tv[2];
                    comp[2] = tv[3];
                }
            }
            for (uint32_t k = premapped; k < 3; ++k) {
                const int32_t d = static_cast<int32_t>(lo) - 3 + static_cast<int32_t>(k);
                const int32_t pos = static_cast<int32_t>(start) + d;
                uint32_t id = DEADC;
                if (d >= 0) {
                    id = ids[server_index<W, SP, S>(static_cast<uint32_t>(d), start)];
                } else if (pos >= 0) {
                    noc_async_read(
                        HIST.get_noc_addr(static_cast<uint32_t>(pos) / HIST_PAGE, 0), rd_l1, HIST_PAGE_BYTES);
                    noc_async_read_barrier();
                    id = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd_l1)[static_cast<uint32_t>(pos) % HIST_PAGE];
                }
                comp[k] = id;  // (an id for now; mapped below)
            }
            // A Q-token slice fits in one W-token page when the chunk is aligned.
            // The direct path handles history separately, possibly for another slice.
            static_assert(W % Q == 0);
            if (start % W == 0) {
                const uint32_t base = server_index<W, SP, S>(lo, start);
                for (uint32_t d = 0; d < end - lo; ++d) {
                    comp[3 + d] = ids[base + d];
                }
            } else {
                for (uint32_t d = lo; d < end; ++d) {
                    const uint32_t id = ids[server_index<W, SP, S>(d, start)];

                    comp[3 + d - lo] = id;
                }
            }
            // The entire map fits in one batch. Include
            // alignment, all IDs, both scratch slices and the guard before rd_l1.
            constexpr uint32_t batch = Q + 3;
            static_assert(64 + S * 4 + ((Q + 3) * 4 + 63) / 64 * 64 + Q * 4 + 64 + batch * 64 <= 32768);
            const uint32_t n = 3 + end - lo;
            for (uint32_t b0 = premapped; b0 < n; b0 += batch) {
                const uint32_t nb = (n - b0) < batch ? (n - b0) : batch;
                for (uint32_t i = 0; i < nb; ++i) {
                    const uint32_t id = comp[b0 + i];
                    if (id < VOCAB) {
                        noc_async_read(MAP.get_noc_addr(id / TMAP_PAGE), rd_l1 + i * 64, 64);
                    }
                }
                noc_async_read_barrier();
                for (uint32_t i = 0; i < nb; ++i) {
                    const uint32_t id = comp[b0 + i];
                    comp[b0 + i] = id < VOCAB
                                       ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd_l1 + i * 64)[id % TMAP_PAGE]
                                       : DEADC;
                }
            }
            auto append = [&](uint32_t l, uint32_t slot, uint32_t t, uint32_t owner, uint32_t lr) {
                const uint32_t group = (3 * l + owner % 3) * REQUEST_WORDS;
                const uint32_t j = it[group];
                // Interleaved pages advance by ROW_PAGE bytes after one turn across banks.
                // A 64-byte aligned window leaves the six low bits for its bank number.
                static_assert(NUM_DRAM_BANKS <= 64 && ROW_PAGE % 64 == 0);
                const uint32_t page = lr / ROWS_PER_PAGE;
                const uint32_t offset = page / NUM_DRAM_BANKS * ROW_PAGE + (lr % ROWS_PER_PAGE) * ROW_BYTES;
                it[group + 1 + j] = (offset & ~63u) | (page % NUM_DRAM_BANKS);
                it[group] = j + 1;
                // Word 161 in each request stores the prefix length, including zero.
                uint32_t ordinal = j;
                if (t - lo < PREFIX_TOKENS) {
                    it[group + PREFIX_COUNT] = j + 1;
                } else {
                    ordinal += PREFIX_ROWS - it[group + PREFIX_COUNT];
                }
                const uint32_t pos = (2 * l + slot % 2) * RESPONSE_ROWS + ordinal;
                it[PLAN_OFFSET / 4 + l * Q + t - lo] = (owner << 20) | (pos << 2) | (lr & 3u);
            };
            // Each active requester has one slot per layer. Hoist the slot descriptor
            // and compute only its n-gram. The host guarantees at most three owners.
            for (uint32_t l = LANE; l < LANE + 1; ++l) {
                const size_t la = layers + l * 14;
                auto wide = [&](uint32_t i) {
                    return static_cast<uint64_t>(get_arg_val<uint32_t>(la + i)) |
                           (static_cast<uint64_t>(get_arg_val<uint32_t>(la + i + 1)) << 32);
                };
                const uint64_t m0 = wide(0), m1 = wide(2), m2 = wide(4), m3 = wide(6);
                const uint32_t nc = get_arg_val<uint32_t>(la + 8);
                const uint32_t slot = get_arg_val<uint32_t>(la + 9);
                const uint32_t p = get_arg_val<uint32_t>(la + 10);
                const uint64_t reciprocal = wide(11);
                const uint32_t start_row = get_arg_val<uint32_t>(la + 13);
                const uint32_t first_owner = start_row / nc;
                const uint32_t offset = start_row - first_owner * nc;
                // Slide the three preceding tokens forward in registers.
                uint32_t c0 = comp[2], c1 = comp[1], c2 = comp[0];
                for (uint32_t t = lo; t < end; ++t) {
                    const uint32_t c3 = c2;
                    c2 = c1;
                    c1 = c0;
                    c0 = comp[t - lo + 3];
                    const bool stop0 = c0 == DEADC;
                    const bool stop1 = stop0 || c1 == DEADC;
                    const bool stop2 = stop1 || c2 == DEADC;
                    uint64_t hash = mul64(stop0 ? PAD : c0, m0) ^ mul64(stop1 ? PAD : c1, m1);
                    if (slot >= HEADS) {
                        hash ^= mul64(stop2 ? PAD : c2, m2);
                    }
                    if (slot >= 2 * HEADS) {
                        hash ^= mul64(stop2 || c3 == DEADC ? PAD : c3, m3);
                    }
                    uint32_t lr = offset + floormod(hash, p, reciprocal);
                    const uint32_t delta = (lr >= nc) + (lr >= 2 * nc);
                    append(l, slot, t, first_owner + delta, lr - delta * nc);
                }
            }
        }
        const uint32_t hist_end = valid < history_hi ? valid : history_hi;
        if (!LANE && history_lo < hist_end) {
            uint32_t src = nat_l1;
            if (start % W == 0) {
                src = ids_l1 + server_index<W, SP, S>(history_lo, start) * 4;
            } else {
                for (uint32_t t = history_lo; t < hist_end; ++t) {
                    nat[t - history_lo] = ids[server_index<W, SP, S>(t, start)];
                }
            }
            // my slice's ids -> the slot's id history [start + lo, start + end) (whole 32-id pages; the last one
            // merged)
            const uint32_t p0 = (start + history_lo) / HIST_PAGE;
            const uint32_t full = (hist_end - history_lo) / HIST_PAGE;
            for (uint32_t k = 0; k < full; ++k) {
                noc_async_write(src + k * HIST_PAGE_BYTES, HIST.get_noc_addr(p0 + k, 0), HIST_PAGE_BYTES);
            }
            const uint32_t rest = (hist_end - history_lo) - full * HIST_PAGE;
            if (rest) {
                noc_async_read(HIST.get_noc_addr(p0 + full, 0), rd_l1, HIST_PAGE_BYTES);
                noc_async_read_barrier();
                volatile tt_l1_ptr uint32_t* pg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd_l1);
                for (uint32_t i = 0; i < rest; ++i) {
                    pg[i] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src)[full * HIST_PAGE + i];
                }
                noc_async_write(rd_l1, HIST.get_noc_addr(p0 + full, 0), HIST_PAGE_BYTES);
            }
            noc_async_write_barrier();
        }
    }
    const uint32_t done = get_semaphore(done_sem);
    for (uint32_t i = 0; i < n_send; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(send_xy + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, done), 1);
    }
    noc_async_atomic_barrier();
}
