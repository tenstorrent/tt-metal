// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "common.hpp"

constexpr uint32_t Q = get_compile_time_arg_val(0);
constexpr uint32_t HEADS = get_compile_time_arg_val(1);
constexpr uint32_t VOCAB = get_compile_time_arg_val(2);
constexpr uint32_t PAD = get_compile_time_arg_val(3);  // compressed id of the pad token
constexpr auto local_args = TensorAccessorArgs<4>();
constexpr auto map_args = TensorAccessorArgs<local_args.next_compile_time_args_offset()>();
constexpr auto tl_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
constexpr uint32_t DEADC = 0xFFFFFFFFu;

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
    const auto tokens = TensorAccessor(local_args, get_arg_val<uint32_t>(a++), Q * 4);
    const uint32_t tmap = get_arg_val<uint32_t>(a++);
    const uint32_t tailp = get_arg_val<uint32_t>(a++);
    const uint32_t go_sem = get_arg_val<uint32_t>(a++);
    const uint32_t done_sem = get_arg_val<uint32_t>(a++);
    const uint32_t n_send = get_arg_val<uint32_t>(a++);
    const size_t send_xy = a;
    a += n_send;
    const size_t layers = a;
    constexpr uint32_t lo = 0;
    const auto MAP = TensorAccessor(map_args, tmap, 64);
    cb_reserve_back(1, 1);
    const auto context = TensorAccessor(tl_args, tailp, 64);
    constexpr uint32_t stride = 12288;
    const uint32_t base = ((get_write_ptr(1) + 63) & ~63u) + LANE * stride;
    const uint32_t comp_l1 = base + 64 - 12;
    const uint32_t rd_l1 = base + 64 + Q * 4;
    static_assert(128 + Q * 4 + (Q + 3) * 64 <= stride);
    noc_async_read(context.get_noc_addr(0), base, 64);
    noc_async_read(tokens.get_noc_addr(0), base + 64, Q * 4);
    const uint32_t items = get_write_ptr(0);  // request lists followed by response locations
    volatile tt_l1_ptr uint32_t* it = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(items);

    // Six independent request lists [count, local rows..., padding].
    for (uint32_t g = LANE * 3; g < (LANE + 1) * 3; ++g) {
        it[g * REQUEST_WORDS] = 0;
        it[g * REQUEST_WORDS + PREFIX_COUNT] = 0;
    }
    const uint32_t go = get_semaphore(go_sem + LANE);
    bool ok = wait_min(go, 1);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go), 0);
    noc_async_read_barrier();
    auto* prefix = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    auto* comp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(comp_l1);
    const uint32_t end = prefix[3];
    if (ok && end && end <= Q) {
        for (uint32_t i = 0; i < 3; ++i) {
            comp[i] = prefix[i];
        }
        constexpr uint32_t batch = Q + 3;
        const uint32_t n = 3 + end - lo;
        for (uint32_t b0 = 0; b0 < n; b0 += batch) {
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
                comp[b0 + i] =
                    id < VOCAB ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd_l1 + i * 64)[id % TMAP_PAGE] : DEADC;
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
    const uint32_t done = get_semaphore(done_sem);
    for (uint32_t i = 0; i < n_send; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(send_xy + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, done), 1);
    }
    noc_async_atomic_barrier();
}
