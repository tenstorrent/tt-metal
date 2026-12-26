// The 24 attention cores of the decode program: the first 16 run the sliding-window kernels (k_*.cpp) and the sparse ones
// (d_*.hpp), the other 8 only the sparse ones. k_*.cpp loop over their layers with for_layers (k_common.h); here that name is
// for_items, which hands every sparse item to dsa::item in between.
#pragma once
namespace kd {
template <class Inv, class F>
inline void for_items(uint32_t who, uint32_t, Inv invalidate, F f) {
    static_assert(B == 1);
    const uint32_t D = get_common_arg_val<uint32_t>(A_DEC), items = get_common_arg_val<uint32_t>(A_DEC + 1), ntab = get_common_arg_val<uint32_t>(A_DEC + 2);
    const uint32_t rings = get_common_arg_val<uint32_t>(A_DEC + 3);
    invalidate();
    volatile uint32_t *state = word(D + dec::STATE + 32 * who), *h = word(D + dec::HDR);
    auto tab = [&](uint32_t i) { return word(D + dec::TABLE + i * 32); };
    const uint32_t item0 = state[7];
    uint32_t seq = state[0], dseq = state[1], i = item0 % ntab, swa = 0, dsa = 0;
    for (uint32_t j = 0; j < i; ++j) {
        swa += tab(j)[dec::T_KIND] == dec::SWA;
        dsa += tab(j)[dec::T_KIND] == dec::DSA;
    }
    ::dsa::start();
    for (uint32_t it = item0; it < item0 + items; ++it) {
        if (i == 0 || it == item0) {  // the header of this step comes with, or before, the input of the step's first item
            const uint32_t a = D + dec::S_X, v = it - i + 1;
            Patience p;
            do {
                invalidate();
            } while ((int32_t)(*word(a) - v) < 0 && !p.over(who, a, v));
            invalidate();
        }
        const uint32_t kind = tab(i)[dec::T_KIND];
        if (kind == dec::SWA) {
            f(Layer{++seq, (swa * rings + h[dec::H_SLOT]) * 32, D + dec::KTOK, D + dec::OL, D + dec::KSINK + tab(i)[dec::T_SUB] * 64, (int32_t)h[dec::H_POS],
                    word(D + dec::STAMPS + (it & 3) * 64)});
            ++swa;
        } else if (kind == dec::DSA) {
            ::dsa::item(::dsa::Job{++dseq, h[dec::H_POS], h[dec::H_SLOT], dsa++, D + dec::ROPE + 512});
#ifdef KD_AFTER
            KD_AFTER;
#endif
        }
        if (++i == ntab) i = swa = dsa = 0;
    }
    ::dsa::finish();
#if !defined(TRISC_UNPACK) && !defined(TRISC_MATH)  // of the three compute threads, the last one
    state[0] = seq;
    state[1] = dseq;
    state[7] = item0 + items;
#endif
}
}  // namespace kd
