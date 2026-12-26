// exp of the scores on the pack thread: fp32 in DEST, result rounded to bf16. Also compiled on the host: tests/host/score_exp_sim.cpp runs
// both versions on a model of the SFPU; tests/test_prefill_exp.py on one core.
#if defined(TRISC_PACK) || defined(SCORE_EXP_HOST)
// exp of the scores: _sfpu_exp_21f_bf16_tti_ (exp_packthread_tile) bit for bit for |x| < 87, without its clamps of
// t = x / ln2 + 127 to 0..255 (LOADI, SWAP, GT, AND). |q| <= 3.87 and |k| <= sqrt(128), so |x| <= 43.8, for masked tokens
// too: a chunk writes whole blocks (padding included) before they are read, and a row starts at a block boundary, so no score meets
// old contents (tests/test_prefill_stale.py). Two vectors interleaved, 12 instructions each: no latency stalls.
inline void score_exp_init() {  // ADDR_MOD_6 / 7: the pack thread's invariants, dest += 2 / 0
    sfpu::_sfpu_load_config32_(p_sfpu::LREG12, 0x3fb8, 0xaa3b);  // 1 / ln2
    sfpu::_sfpu_load_config32_(p_sfpu::LREG13, 0x27ac, 0xa418);  // c2
    sfpu::_sfpu_load_config32_(p_sfpu::LREG14, 0x42fe, 0x0000);  // 127
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, 0x33a8);  // c1, c0 as in the in-tree body
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, 0x5ada);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATA, 0x3c02);
    load_replay_buf<NoExec>(0, 24, [] {
        constexpr uint32_t A = p_sfpu::LREG0, AE = p_sfpu::LREG1, AI = p_sfpu::LREG2;
        constexpr uint32_t B = p_sfpu::LREG3, BE = p_sfpu::LREG4, BI = p_sfpu::LREG5;
        TTI_SFPLOAD(A, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLOAD(B, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
        TTI_SFPMAD(A, p_sfpu::LREG12, p_sfpu::LREG14, A, 0);  // t
        TTI_SFPMAD(B, p_sfpu::LREG12, p_sfpu::LREG14, B, 0);
        TTI_SFPEXEXP(0, A, AE, 0);
        TTI_SFPEXEXP(0, B, BE, 0);
        TTI_SFPEXMAN(0, A, AI, 0);
        TTI_SFPEXMAN(0, B, BI, 0);
        TTI_SFPSHFT(0, AE, AI, 0);  // t * 2^23: the integer part sits in the exponent field
        TTI_SFPSHFT(0, BE, BI, 0);
        TTI_SFPEXMAN(0, AI, A, sfpi::SFPEXMAN_MOD1_PAD9);  // fraction * 2^23
        TTI_SFPEXMAN(0, BI, B, sfpi::SFPEXMAN_MOD1_PAD9);
        TTI_SFPCAST(A, A, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPCAST(B, B, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPMAD(A, p_sfpu::LREG13, p_sfpu::LREG6, AE, 0);
        TTI_SFPMAD(B, p_sfpu::LREG13, p_sfpu::LREG6, BE, 0);
        TTI_SFPMAD(AE, A, p_sfpu::LREG7, A, 0);
        TTI_SFPMAD(BE, B, p_sfpu::LREG7, B, 0);
        TTI_SFPSETEXP(0, A, AI, 2);
        TTI_SFPSETEXP(0, B, BI, 2);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, p_sfpu::LCONST_0, AI, AI, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, p_sfpu::LCONST_0, BI, BI, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFPSTORE(AI, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPSTORE(BI, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    });
}
inline void score_exp_face() {
    TTI_REPLAY(0, 24, 0, 0);
    TTI_REPLAY(0, 24, 0, 0);
    TTI_REPLAY(0, 24, 0, 0);
    TTI_REPLAY(0, 24, 0, 0);
}

// EXP_MACRO: the same operations in 16 issue slots for two vectors (24 above): 8 operations ride on SFPLOADMACROs. Modulo schedule:
// slot s of pass i holds the operations of pair i with t = s and those of pair i - 1 with t = 16 + s; the pack thread's delays count issued
// instructions, so a gap in the issue does not break it. [] = scheduled by a macro.
//   t   vector a                                        t   vector b
//   0   L3 = load                                       13  L1 = load
//   2   L3 = t                                          14  L5 = t
//   5   L4 = man8(L3)        6  [L3 = exp(L3)]          16  [L1 = exp(L5)]       17  L4 = man8(L5)
//   7   [L3 = L4 << L3]      8  L5 = man9(L3)           18  [L1 = L4 << L1]      19  L0 = man9(L1)
//   9   L4 = junk load, 10  L4 = float(L5)              20  L0 = float(L0),      22  L2 = junk load
//   11  L0 = c2 L4 + c1      13 [L4 = L0 L4 + c0]       23  L2 = c2 L0 + c1      25  [L2 = L0 L2 + c0]
//   15  L4 = {exp L3, man L4}                           28  L1 = {exp L1, man L2}
//   16  [L16 = bf16(L4)]     17 [store L16]             29  [L2 = bf16(L1)]      30  [store L2]
// Rules used (tt-isa-documentation, SFPLOADMACRO.md): one operation per unit and cycle; simple and round units together only if one of
// them writes L16; nothing reads a product in the cycle after it; a store takes the address of its macro's load.
template <bool CUR, bool PREV>  // one pass of the schedule: operations of this pair, of the pair before
inline void score_exp_pass() {
    constexpr uint32_t L0 = p_sfpu::LREG0, L1 = p_sfpu::LREG1, L2 = p_sfpu::LREG2, L3 = p_sfpu::LREG3, L4 = p_sfpu::LREG4, L5 = p_sfpu::LREG5;
#define SLOT(on, ...)                                \
    if constexpr (on) { __VA_ARGS__; } else { TTI_SFPNOP; }
#define MACRO(seq, reg, mod, row) TTI_SFPLOADMACRO((seq) << 2 | ((reg) & 3), InstrModLoadStore::DEFAULT, mod, ((row) & 0x3ff) | (reg) >> 2)
    SLOT(CUR, MACRO(0, L3, ADDR_MOD_7, 0))
    SLOT(PREV, TTI_SFPEXMAN(0, L5, L4, 0))
    SLOT(CUR, TTI_SFPMAD(L3, p_sfpu::LREG12, p_sfpu::LREG14, L3, 0))
    SLOT(PREV, TTI_SFPEXMAN(0, L1, L0, sfpi::SFPEXMAN_MOD1_PAD9))
    SLOT(PREV, TTI_SFPCAST(L0, L0, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE))
    SLOT(CUR, TTI_SFPEXMAN(0, L3, L4, 0))
    SLOT(PREV, MACRO(3, L2, ADDR_MOD_7, -2))
    SLOT(PREV, TTI_SFPMAD(L0, p_sfpu::LREG13, p_sfpu::LREG6, L2, 0))
    SLOT(CUR, TTI_SFPEXMAN(0, L3, L5, sfpi::SFPEXMAN_MOD1_PAD9))
    SLOT(CUR, MACRO(2, L4, ADDR_MOD_6, 0))
    SLOT(CUR, TTI_SFPCAST(L5, L4, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE))
    SLOT(CUR, TTI_SFPMAD(L4, p_sfpu::LREG13, p_sfpu::LREG6, L0, 0))
    SLOT(PREV, TTI_SFPSETEXP(0, L2, L1, 2))
    SLOT(CUR, MACRO(1, L1, ADDR_MOD_6, 0))
    SLOT(CUR, TTI_SFPMAD(L1, p_sfpu::LREG12, p_sfpu::LREG14, L5, 0))
    SLOT(CUR, TTI_SFPSETMAN(0, L3, L4, 0))
#undef SLOT
#undef MACRO
}
inline void score_exp_macro_init() {
    sfpu::_sfpu_load_config32_(p_sfpu::LREG12, 0x3fb8, 0xaa3b);  // constants as above
    sfpu::_sfpu_load_config32_(p_sfpu::LREG13, 0x27ac, 0xa418);
    sfpu::_sfpu_load_config32_(p_sfpu::LREG14, 0x42fe, 0x0000);
    // sequence: store << 24 | round << 16 | mad << 8 | simple; a byte: 0x80 macro register is operand B (else C), 0x40 L16, delay << 3, 4 + template
    constexpr auto op = [](uint32_t flags, uint32_t t0, uint32_t t, uint32_t what) -> uint32_t { return flags | (t - t0 - 1) << 3 | what; };
    constexpr uint32_t EXPO = 4, SHIFT = 5, POLY = 6, ROUND = 7, STORE = 3;
    constexpr uint32_t LA = op(0, 0, 7, SHIFT) << 16 | op(0, 0, 6, EXPO);
    constexpr uint32_t LB = op(0, 13, 18, SHIFT) << 16 | op(0x80, 13, 16, EXPO);
    constexpr uint32_t SA = op(0x40, 9, 17, STORE) << 24 | op(0x40, 9, 16, ROUND) << 16 | op(0x80, 9, 13, POLY) << 8;
    constexpr uint32_t SB = op(0, 22, 30, STORE) << 24 | op(0x80, 22, 29, ROUND) << 16 | op(0x80, 22, 25, POLY) << 8;
    sfpu::_sfpu_load_config32_(4, LA >> 16, LA & 0xffff);
    sfpu::_sfpu_load_config32_(5, LB >> 16, LB & 0xffff);
    sfpu::_sfpu_load_config32_(6, SA >> 16, SA & 0xffff);
    sfpu::_sfpu_load_config32_(7, SB >> 16, SB & 0xffff);
    TTI_SFPCONFIG(0xff0, 8, 1);  // delays count issued instructions; a store has its load's format
    TTI_SFPNOP;
    TTI_SFPEXEXP(0, p_sfpu::LREG5, 12, 0);  // a destination of 12 + i loads template i
    TTI_SFPSHFT2(p_sfpu::LREG4, 0, 13, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
    TTI_SFPMAD(p_sfpu::LREG0, 0, p_sfpu::LREG7, 14, 0);
    TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, 0, p_sfpu::LREG1, 15, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, 0x33a8);  // c1, c0
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, 0x5ada);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATA, 0x3c02);
    load_replay_buf<NoExec>(0, 16, [] { score_exp_pass<true, true>(); });
}
inline void score_exp_macro(uint32_t pairs) {  // dest rows from the counter on, 4 per pair, across faces and tiles
    score_exp_pass<true, false>();
    for (uint32_t i = 1; i < pairs; ++i) TTI_REPLAY(0, 16, 0, 0);
    score_exp_pass<false, true>();
    TTI_SFPNOP;
}
#endif
#ifndef SCORE_EXP_HOST
ALWI void exp_init() {
#if EXP_MACRO
    PACK((score_exp_macro_init()));
#elif EXP_SHORT
    PACK((score_exp_init()));
#else
    exp_packthread_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();
#endif
}
ALWI void exp_tiles(uint32_t n) {  // DEST tiles 0..n-1, before they are packed
    if (DBG & 32) return;
#if EXP_MACRO
    PACK((_llk_math_eltwise_unary_sfpu_params_(score_exp_macro, 0, VectorMode::None, 16 * n)));
#elif EXP_SHORT
    PACK(({ for (uint32_t t = 0; t < n; ++t) _llk_math_eltwise_unary_sfpu_params_(score_exp_face, t, VectorMode::RC); }));
#else
    for (uint32_t t = 0; t < n; ++t) exp_packthread_tile<false, false, InputClamping::ClampToNegative, 8, false>(t);
#endif
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
}
#endif
