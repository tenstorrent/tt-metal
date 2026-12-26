// K cores of the 16-user program: attention over the sliding window of 512 latents, one user per core (k_common.h, bucket 16).
// A window unit is 32 positions x 640 values as 20 bf16 tiles: 16 latent, 2 krot high, 2 krot low. The user's DRAM ring is 32 units
// (1024 positions), a page each; position p is at window slot p % 512, so only the unit of p is merged from two pages.
#pragma once
#include "u.hpp"
constexpr uint32_t K_HEADS = 16, K_UNITS = 16, K_CT = 4, K_LT = 2048;
enum KArg : uint32_t { KA_RING = 11, KA_RINGS, KA_W };  // after the common arguments: ring buffer, slots per layer, the first W core of each head
struct KLayer { uint32_t seq, item, first, sub; int32_t pos; uint32_t jobs; };  // seq: layers so far, from 1; first: first page of the user's ring
struct KJob { uint32_t seq, item, user, slot, layer; int32_t pos; };  // a sparse layer, all users at once. seq: jobs so far, from 1; layer: number among the sparse ones
// KLayer::jobs, KJob::user, slot, pos: of the deleted first sparse version, unused. Without them the compiler orders some code differently; they
// stay so that the binaries are the qualified ones, and can go with the next real change of the K cores' kernels
// f(layer) for every sliding-window item, g(job) for every sparse one. State of the RISC `who`: word 0 layers, 1 jobs, 7 items
template <class Inv, class Wait, class F, class G>
inline void k_layers(uint32_t B, uint32_t who, uint32_t user, Inv invalidate, Wait wait, F f, G g) {
    auto w = [](uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); };
    const uint32_t items = get_common_arg_val<uint32_t>(d16::A_ITEMS), ntab = get_common_arg_val<uint32_t>(d16::A_TABLE), rings = get_common_arg_val<uint32_t>(KA_RINGS);
    invalidate();
    volatile uint32_t *state = w(B + d16::STATE + 32 * who), *h = w(B + d16::HDR);
    auto tab = [&](uint32_t i) { return w(B + d16::TABLE + i * 32); };
    const uint32_t item0 = state[7];
    uint32_t seq = state[0], jobs = state[1], i = item0 % ntab, swa = 0, dsa = 0;
    for (uint32_t j = 0; j < i; ++j) swa += tab(j)[d16::T_KIND] == d16::SWA, dsa += tab(j)[d16::T_KIND] == d16::DSA;
    for (uint32_t it = item0; it < item0 + items; ++it) {
        const uint32_t kind = tab(i)[d16::T_KIND];
        if (kind == d16::START) {  // a new header
            wait(B + d16::S_H, 2 * it + 1);
            invalidate();
        }
        if (kind == d16::SWA) f(KLayer{++seq, it, (swa++ * rings + h[d16::H_SLOT + user]) * 32, tab(i)[d16::T_SUB], (int32_t)h[d16::H_POS + user], jobs});
        if (kind == d16::DSA) {
            g(KJob{++jobs, it, 0, 0, dsa, 0});
            ++dsa;
        }
        if (++i == ntab) i = swa = dsa = 0;
    }
#if !defined(TRISC_UNPACK) && !defined(TRISC_MATH)
    state[0] = seq;
    state[1] = jobs;
    state[7] = item0 + items;
#endif
}
