// Experts read before anybody has asked for them. While an attention layer computes, the banks have nothing to read and the ring for
// experts is empty; the next layer's most popular experts fill it. A wrong guess costs a read that the bank had time for; the sums are exact
// (u.hpp OEX), so the order of the experts, and with it the guess, cannot change a result.
// The hub keeps a score per expert layer and expert, s -> s - s / 16 + 128 x (users that chose it), and sends the GN best for the next layer
// with the set of the layer at hand, as id + 1 (0: none), behind that set: item r of this kind finds its guesses in place r % 2.
// Guess j is reader j % 4's. The rest of the set goes to the readers in turn, as without guesses.
#pragma once
#include "u.hpp"
#ifndef U_GUESS
#define U_GUESS 0
#endif
namespace d16 {
constexpr uint32_t GN{U_GUESS};
constexpr uint32_t GAT = UNI + UNI_BYTES, GPLACE = 32;                                  // up to 16 guesses of 16 bits
constexpr uint32_t GSCORE = 0xF7000, GBEST = GSCORE + 42 * 1024, GEND = GBEST + 42 * 32, GHITS = 0xF6400;  // hub: scores, the best of each layer, hits (tests)
constexpr uint32_t GSUM = GHITS + 512;  // hub, sums since the program was loaded: guesses needed, guesses not needed, items without a guess, items (tests)
// U_GWRONG (tests): the hub hands out other experts than the best, so that nearly all guesses are wrong
#ifndef U_GWRONG
#define U_GWRONG 0
#endif
static_assert(GN <= 16 && GN % 4 == 0 && GAT + 2 * GPLACE <= K && GEND <= EVR);
inline uint32_t guess_at(uint32_t round) { return GAT + (round & 1) * GPLACE; }
inline uint32_t bits_of(uint32_t v) {
    v = v - ((v >> 1) & 0x55555555);
    v = (v & 0x33333333) + ((v >> 2) & 0x33333333);
    return ((v + (v >> 4) & 0x0F0F0F0F) * 0x01010101) >> 24;
}
// f(rank) for the experts of the set `uni` that are no guesses and fall to `reader`, in ascending order. It works on a copy of a word at a time
template <class F>
inline void rest_of(const volatile uint32_t* uni, const volatile uint16_t* g, uint32_t reader, F f) {
    uint32_t turn = 0;
    for (uint32_t j = 0; j < 16; ++j) {
        const uint32_t all = uni[j];
        uint32_t b = all;
        for (uint32_t k = 0; k < GN; ++k)
            if (g[k] && (g[k] - 1u) >> 5 == j) b &= ~(1u << ((g[k] - 1u) & 31));
        for (; b; b &= b - 1, ++turn)
            if ((turn & 3) == reader) {
                const uint32_t low = b & -b;
                f(j, low, uni[16 + j] + bits_of(all & (low - 1)));
            }
    }
}
}  // namespace d16
