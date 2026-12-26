// K cores of the verify pass: attention over the sliding window of 512 latents, one row per core, or half a row (KLayer).
// A window unit is 32 positions x 640 values as 20 bf16 tiles: 16 latent, 2 krot high, 2 krot low. The user's DRAM ring is 32 units
// (1024 positions), a page each; position p is at window slot p % 512, so only the unit of p is merged from two pages.
#pragma once
#include "s.hpp"
constexpr uint32_t K_HEADS = 16, K_UNITS = 16, K_CT = 4, K_LT = 2048;
enum KArg : uint32_t { KA_RING = 11, KA_RINGS, KA_W, KA_K = KA_W + K_HEADS };  // after the common arguments: ring buffer, slots per layer, the first W core of each head, the 8 cores
// seq: layers so far, from 1; first: first page of the user's ring; jobs: batches so far; row: the row this core serves, whole or only its `half`
struct KLayer {
    uint32_t seq, item, first, sub;
    int32_t pos;
    uint32_t jobs, row, half;
    bool whole;
    inline uint32_t from() const { return 8 * half; }  // its units, and its tiles of the output: [from, to)
    inline uint32_t to() const { return whole ? 16 : 8 * half + 8; }
};
struct KJob { uint32_t seq, item, before, first, n, slot, layer; const volatile uint32_t* pos; };  // up to 4 rows of a sparse layer, a batch (s_d_map.h); layer: number among the sparse ones
// The rows in use are the first ones, all in one slot.
// f(layer) for every sliding-window item, g(job) for every batch of every sparse one. State of the RISC `who`: word 0 layers, 1 batches, 2 rows of them, 7 items
template <class Inv, class Wait, class F, class G>
inline void k_layers(uint32_t B, uint32_t who, uint32_t user, Inv invalidate, Wait wait, F f, G g) {
    auto w = [](uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); };
    const uint32_t items = get_common_arg_val<uint32_t>(sv::A_ITEMS), ntab = get_common_arg_val<uint32_t>(sv::A_TABLE), rings = get_common_arg_val<uint32_t>(KA_RINGS);
    invalidate();
    volatile uint32_t *state = w(B + sv::STATE + 32 * who), *h = w(B + sv::HDR);
    auto tab = [&](uint32_t i) { return w(B + sv::TABLE + i * 32); };
    const uint32_t item0 = state[7];
    uint32_t seq = state[0], jobs = state[1], rows = state[2], i = item0 % ntab, swa = 0, dsa = 0;
    for (uint32_t j = 0; j < i; ++j) swa += tab(j)[sv::T_KIND] == sv::SWA, dsa += sv::is_sparse(tab(j)[sv::T_KIND]);
    for (uint32_t it = item0; it < item0 + items; ++it) {
        const uint32_t kind = tab(i)[sv::T_KIND];
        if (kind == sv::START || kind == sv::FSTART) {  // a new header
            wait(B + sv::S_H, 2 * it + 1);
            invalidate();
        }
        if (kind == sv::SWA) {
            const bool two = sv::halved(h);
            const uint32_t row = two ? user & 3 : user;
            f(KLayer{++seq, it, (swa++ * rings + h[sv::H_SLOT + row]) * 32, tab(i)[sv::T_SUB], (int32_t)h[sv::H_POS + row], jobs, row, two ? user >> 2 & 1 : 0, !two});
        }
        if (sv::is_sparse(kind)) {
            uint32_t n = 0;
            while (n < sv::U && (int32_t)h[sv::H_POS + n] >= 0) ++n;
            for (uint32_t u = 0; u < n; u += 4) {
                const uint32_t k = n - u < 4 ? n - u : 4;
                g(KJob{++jobs, it, rows, u, k, h[sv::H_SLOT], dsa, h + sv::H_POS + u});
                rows += k;
            }
            ++dsa;
        }
        if (++i == ntab) i = swa = dsa = 0;
    }
#if !defined(TRISC_UNPACK) && !defined(TRISC_MATH)
    state[0] = seq;
    state[1] = jobs;
    state[2] = rows;
    state[7] = item0 + items;
#endif
}
