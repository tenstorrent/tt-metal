// K core of the sparse layers, compute, a batch of rows (s_d_map.h), from d_c.hpp: sums of the W cores' parts, norm of the new tokens' latents,
// new keys, group scores, sums of the histograms (hubs), exponentials of its units, its latent column of every row's output.
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/bnd_compute.hpp"
#include "s_d_map.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
namespace ckernel::sfpu {
// tile 0: 4 parts of 64 values, 16 a row -> their sum in the first group of tile 2
inline void sum_parts4() {
    dst_reg[64] = 0.0f;
    dst_reg[65] = 0.0f;
    using S = std::make_integer_sequence<int, 4>;
    sum_g_tile<64, 0, 0>(S{});
    sum_g_tile<64, 0, 1>(S{});
}
// four rows of 16 at plane x, neighbours are pairs; cos in the first group of tile t, sin in the second
template <int x, int t>
inline void rope64() {
    vFloat a = dst_reg[x], b = dst_reg[x + 1];
    dst_reg[x] = a * dst_reg[32 * t] - b * dst_reg[32 * t + 3];
    dst_reg[x + 1] = b * dst_reg[32 * t + 1] + a * dst_reg[32 * t + 2];
}
// head weights: 1 / sqrt(16 * 128) belongs to them; half of it, because relu(x) = (x + |x|) / 2
inline void rope_index() { rope64<64, 3>(); }
inline void rope_krot() { rope64<16, 2>(); }
inline void head_w() {
    dst_reg[64] = vFloat(dst_reg[64]) * 0.011048543456039806f;
    dst_reg[65] = vFloat(dst_reg[65]) * 0.011048543456039806f;
}
sfpi_inline vFloat exp16(vFloat x) {  // exp(x / 16) rounded to bf16 (exp_21f), as in k_compute.cpp
    vFloat z = x * vConstFloatPrgm0 + 127.f;
    z = clamp(z, 0.0f, 255.0f);
    z = as<vFloat>(_float_to_int32_for_exp_21f_(z));
    vInt e = exexp(z, ExponentMode::Biased);
    vMag m = exman(z);
    vFloat f = convert<vFloat>(m, RoundMode::Nearest);
    f = (f * vConstFloatPrgm2 + vConstFloatPrgm1) * f + EXP_21F_C0;
    return convert<vFloat16b>(setexp(f, e), RoundMode::Nearest);
}
// ---- pooling. token i of 4 is row 4 i: tile 0 = gate logits of 64 channels (two [16 x 32] tiles), 1 = values, 2 = biases -> tile 3, row 0
template <int c>
inline void pool_one() {
    vFloat m = -1e30f;
#define D_EACH(X) X(0) X(2) X(4) X(6)
#define D_GATE(i) { vFloat a = vFloat(dst_reg[c + i]) + dst_reg[64 + c + i]; dst_reg[c + i] = a; m = sfpi::max(m, a); }
    D_EACH(D_GATE)
    dst_reg[104 + c % 8] = m;
    dst_reg[112] = 0.0f;
    dst_reg[113] = 0.0f;
#define D_SUM(i) { vFloat e = _sfpu_exp_fp32_accurate_<false>(sfpi::max(vFloat(dst_reg[c + i]) - vFloat(dst_reg[104 + c % 8]), -80.0f)); \
                   dst_reg[112] = e + dst_reg[112]; dst_reg[113] = e * dst_reg[32 + c + i] + dst_reg[113]; }
    D_EACH(D_SUM)
    vFloat s = dst_reg[112], y = approx_recip(s);
    y = y * (2.0f - s * y);
    y = y * (2.0f - s * y);
    dst_reg[c] = y * dst_reg[113];
}
inline void pool() { pool_one<0>(); pool_one<1>(); pool_one<8>(); pool_one<9>(); pool_one<16>(); pool_one<17>(); pool_one<24>(); pool_one<25>(); }
// tile 0, channels 64-127, turned by the angles of position p - 3: tile 2 = cos, sin of p, tile 3 = of 3
template <int o>
inline void back3() {
    vFloat c = dst_reg[64 + o], s = dst_reg[66 + o];
    dst_reg[68 + o] = c * dst_reg[96 + o] + s * dst_reg[98 + o];
    dst_reg[70 + o] = s * dst_reg[96 + o] - c * dst_reg[98 + o];
}
inline void rope_key() {
    back3<0>();
    back3<1>();
    vFloat a = dst_reg[2], b = dst_reg[3];
    dst_reg[2] = a * dst_reg[68] - b * dst_reg[71];
    dst_reg[3] = b * dst_reg[69] + a * dst_reg[70];
}
// tile 0 = scores [32 heads x 32 tokens] -> exp(S / 16), 0 for the tokens from `valid` on
inline void exp_unit(int valid) {
    for (int f = 0; f < 4; ++f) {
        const int lim = valid - 16 * (f & 1);
        for (int p = 0; p < 8; ++p) {
            vFloat y = exp16(dst_reg[0]);
            if (lim < 16) {
                v_if((vConstTileId & 14) >= lim - (p & 1)) { y = 0.0f; }
                v_endif;
            }
            dst_reg[0] = y;
            dst_reg++;
        }
    }
}
}  // namespace ckernel::sfpu
namespace dscore {
using namespace ckernel;
constexpr auto FP = InstrModLoadStore::FP32;
constexpr auto IN = InstrModLoadStore::INT32;
// the head weights (rows 0-15 of tile 0) to LREG 4-7: they stay there while the groups are scored
inline void weights() {
    TTI_SFPLOAD(p_sfpu::LREG4, FP, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG5, FP, ADDR_MOD_7, 4);
    TTI_SFPLOAD(p_sfpu::LREG6, FP, ADDR_MOD_7, 8);
    TTI_SFPLOAD(p_sfpu::LREG7, FP, ADDR_MOD_7, 12);
}
// DEST address A = the even or odd columns of a [16 heads x 16 groups] face: sum_h w_h (x + |x|) over the heads, still one
// partial sum per row, to T
template <uint32_t A, uint32_t T>
inline void fold() {
    TTI_SFPLOAD(p_sfpu::LREG0, FP, ADDR_MOD_7, A);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG2, 1);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
#define D_ROW(G, W)                                                           \
    TTI_SFPLOAD(p_sfpu::LREG0, FP, ADDR_MOD_7, A + 4 * G);                    \
    TTI_SFPMAD(p_sfpu::LREG0, W, p_sfpu::LREG1, p_sfpu::LREG1, 0);            \
    TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG2, 1);                           \
    TTI_SFPMAD(p_sfpu::LREG2, W, p_sfpu::LREG3, p_sfpu::LREG3, 0);
    D_ROW(1, p_sfpu::LREG5)
    D_ROW(2, p_sfpu::LREG6)
    D_ROW(3, p_sfpu::LREG7)
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LREG1, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG1, FP, ADDR_MOD_7, T);
}
// two blocks (tiles 2P, 2P + 1) -> plane P of the first four rows: 32 scores + 96
template <uint32_t P>
inline void pair() {
    constexpr uint32_t T = 128 * P;
    fold<T, T + 16>();
    fold<T + 2, T + 20>();
    fold<T + 64, T + 24>();
    fold<T + 66, T + 28>();
    TTI_SFPLOAD(p_sfpu::LREG0, FP, ADDR_MOD_7, T + 16);
    TTI_SFPLOAD(p_sfpu::LREG1, FP, ADDR_MOD_7, T + 20);
    TTI_SFPLOAD(p_sfpu::LREG2, FP, ADDR_MOD_7, T + 24);
    TTI_SFPLOAD(p_sfpu::LREG3, FP, ADDR_MOD_7, T + 28);
    TTI_SFPTRANSP(0, 0, 0, 0);  // rows across registers, for LREG 4-7 too: undone below
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    TTI_SFPLOADI(p_sfpu::LREG3, 0, 0x42C0);  // 96
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG0, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG0, FP, ADDR_MOD_7, 2 * P);
    TTI_SFPTRANSP(0, 0, 0, 0);
}
inline void scores() { pair<0>(); pair<1>(); }
// integers: faces 0..n-1 (from tile 0) added to the face at tile 3
inline void add_faces(uint32_t n, bool first) {
    for (uint32_t p = 0; p < 16; p += 2) {
        if (first) TTI_SFPLOADI(p_sfpu::LREG0, 2, 0); else TT_SFPLOAD(p_sfpu::LREG0, IN, ADDR_MOD_7, 192 + p);
        for (uint32_t f = 0; f < n; ++f) {
            TT_SFPLOAD(p_sfpu::LREG1, IN, ADDR_MOD_7, f * 16 + p);
            TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);
        }
        TT_SFPSTORE(p_sfpu::LREG0, IN, ADDR_MOD_7, 192 + p);
    }
}
}  // namespace dscore
#define DSFPU(...) MATH((_llk_math_eltwise_unary_sfpu_params_(__VA_ARGS__)))
#else
#define DSFPU(...)
#endif

namespace dsa {
static uint32_t B, seq, cmds, tks;
inline volatile uint32_t* W(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(DSA_ARG0 + i); }
inline bool gave_up([[maybe_unused]] uint32_t t0, [[maybe_unused]] uint32_t a, [[maybe_unused]] uint32_t v) {
#ifdef DEC_BAIL
    volatile uint32_t* k = W(B - DBLK + D_STUCK + 32);
    if (now() - t0 > DEC_BAIL || k[0]) {
        if (k[0] == 0) { k[1] = v; k[2] = *W(a); k[0] = a; }
        return true;
    }
#endif
    return false;
}
__attribute__((noinline)) inline void wait_ge(uint32_t a, uint32_t v) {
    const uint32_t t0 = now();
    do { ckernel::invalidate_data_cache(); } while ((int32_t)(*W(a) - v) < 0 && !gave_up(t0, a, v));
}
__attribute__((noinline)) inline void wait_eq(uint32_t a, uint32_t v) {
    const uint32_t t0 = now();
    do { ckernel::invalidate_data_cache(); } while (*W(a) != v && !gave_up(t0, a, v));
}
// the tile at a is that of part `tag`
__attribute__((noinline)) inline void wait_tile(uint32_t a, uint32_t tag) {
    const uint32_t t0 = now();
    a += 2048;
    do { ckernel::invalidate_data_cache(); } while (!is_here(W(a)[0], W(a)[1], tag) && !gave_up(t0, a, tag));
}
__attribute__((noinline)) inline void get(uint32_t cb, uint32_t addr, uint32_t dst) { rd_at(cb, addr); copy_tile(cb, 0, dst); }
__attribute__((noinline)) inline void put(uint32_t cb, uint32_t addr, uint32_t dst) {
    wr_at(cb, addr);
    pack_tile<true>(dst, cb, 0);
}
inline void tell(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
// one bf16 tile product, in0 at a, in1 at b, added to DEST tile 0
inline void mm(uint32_t a, uint32_t b) {
    rd_at(C_L, a);
    rd_at(C_P, b);
    UNPACK((llk_unpack_AB_matmul(C_L, C_P, 0, 0, 1, 1, 1)));
    MATH((llk_math_matmul<MathFidelity::HiFi4>(0, 1, 1)));
}
inline void mm_init(uint32_t transpose) {
    UNPACK((llk_unpack_AB_matmul_init(C_L, C_P, transpose, 1, 1, 1)));
    MATH((llk_math_matmul_init<MathFidelity::HiFi4>(C_L, C_P, transpose, 1, 1)));
}
static uint32_t ring = 0;
inline void close_dest() { tile_regs_commit(); tile_regs_wait(); }

// the 16 x 32 query tiles against 4 key pages at once: a page is 4 tiles of [16 keys x 32], read as 32 x 16 tiles whose faces
// the unpacker transposes
// Rounds of as many pages as the ring holds: every row of sel is scored against them, then the pages go. n: batches of the last row, which has the most;
// of(i): of row i
template <class F>
void score_rounds(uint32_t rows, uint32_t sel, uint32_t n, F of) {
    constexpr uint32_t R4 = RINGP / 4;
    for (uint32_t b0 = 0; b0 < n; b0 += R4) {
        const uint32_t all = n - b0 < R4 ? n - b0 : R4;
        for (uint32_t i = 0; i < rows; ++i) {
            if (!(sel >> i & 1)) continue;
            const uint32_t e = of(i) < b0 + all ? of(i) : b0 + all;
            if (e <= b0) continue;
            tile_regs_acquire();
            begin_sfpu(C_F32);
            get(C_F32, B + fb(i) + FWT, 0);
            DSFPU(dscore::weights, 0, VectorMode::RC_custom);
            close_dest();
            tile_regs_release();
            reconfig_full_operand<SrcOrder::Reverse>(C_Q, C_KEY);
            pack_reconfig_data_format<true>(C_S);
            UNPACK((llk_unpack_AB_matmul_init(C_Q, C_KEY, 1, 4, 1, 4), _llk_unpack_AB_matmul_set_in1_column_stride_(544 >> 4, 4)));
            MATH((llk_math_matmul_init<MathFidelity::HiFi4>(C_Q, C_KEY, 0, 4, 1)));
            for (uint32_t b = b0; b < e; ++b) {
                cb_wait_front(KR, 4 * (b - b0 + 1));
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; ++k) {
                    rd_at(C_Q, B + fb(i) + FQI + k * 1024);
                    rd_at(C_KEY, B + KRINGS + (ring + b * 4) % RINGP * KEYPAGE + k * 544);
                    UNPACK((llk_unpack_AB_matmul(C_Q, C_KEY, 0, 0, 4, 1, 4)));
                    MATH((llk_math_matmul<MathFidelity::HiFi4>(0, 4, 1)));
                }
                DSFPU(dscore::scores, 0, VectorMode::RC_custom);
                close_dest();
                put(C_S, B + SCO + i * SCO1 + b * 256, 0);
                PACK((ckernel::tensix_sync()));
                tile_regs_release();
                tell(SB);
            }
            UNPACK((_llk_unpack_AB_matmul_set_in1_column_stride_(544 >> 4, 1)));
        }
        cb_wait_front(KR, 4 * all);
        cb_pop_front(KR, 4 * all);
    }
    ring = (ring + n * 4) % RINGP;
}
// nf faces of 256 counts at `from`, up to 12 at a time in DEST -> their sum
void sum_hists(uint32_t from, uint32_t nf, uint32_t to) {
    reconfig_full_operand_srca(C_INT);
    copy_init(C_INT);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    pack_reconfig_data_format<true>(C_INTO);
    tile_regs_acquire();
    for (uint32_t f = 0; f < nf; f += 12) {
        const uint32_t n = nf - f < 12 ? nf - f : 12;
        for (uint32_t k = 0; k < n; k += 4) get(C_INT, from + (f + k) * 1024, k >> 2);
        DSFPU(dscore::add_faces, 0, VectorMode::RC_custom, n, f == 0);
    }
    close_dest();
    put(C_INTO, to, 3);
    tile_regs_release();
}

// four [16 x 32] tiles at TKS @ the [128 x 128] matrix at `m` -> four fp32 [16 x 32] tiles
void key_product(uint32_t m, uint32_t to) {
    reconfig_full_operand<SrcOrder::Reverse>(C_Q, C_L);
    pack_reconfig_data_format<true>(C_H32);
    UNPACK((llk_unpack_AB_matmul_init(C_Q, C_L, 0, 4, 1, 4)));
    MATH((llk_math_matmul_init<MathFidelity::HiFi4>(C_Q, C_L, 0, 4, 1)));
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        rd_at(C_Q, B + TKS + k * 1024);
        rd_at(C_L, B + m + k * 8192);
        UNPACK((llk_unpack_AB_matmul(C_Q, C_L, 0, 0, 4, 1, 4)));
        MATH((llk_math_matmul<MathFidelity::HiFi4>(0, 4, 1)));
    }
    close_dest();
    wr_at(C_H32, to);
    for (uint32_t j = 0; j < 4; ++j) pack_tile<true>(j, C_H32, j);
    tile_regs_release();
}
inline void packed() {  // what was packed can be read by the unpacker
    PACK((ckernel::tensix_sync()));
    tell(SC);
    cb_wait_front(SC, 1);
    cb_pop_front(SC, 1);
}
// core KC: norm of row i's token key, and with a group's last token its pooled key
void keys(uint32_t i, uint32_t pos, uint32_t rope) {
    begin_sfpu(C_F32);
    tile_regs_acquire();
    get(C_F32, B + TKI + i * 4096, 0);
    get(C_F32, B + KN_T, 1);
    BSFPU(rms_norm<128>);
    close_dest();
    pack_reconfig_data_format<true>(C_B16);
    put(C_B16, B + TKO + i * 1024, 0);
    tile_regs_release();
    PACK((ckernel::tensix_sync()));
    tell(SB);
    if ((pos & 3) != 3) return;
    UNPACK((wait_ge(B + C_TKS, seq)));
    key_product(KM_G, B + KG);
    key_product(KM_V, B + KV);
    packed();
    begin_sfpu(C_F32);
    pack_reconfig_data_format<true>(C_O32);
    for (uint32_t j = 0; j < 2; ++j) {
        tile_regs_acquire();
        get(C_F32, B + KG + j * 4096, 0);
        get(C_F32, B + KV + j * 4096, 1);
        get(C_F32, B + APE + j * 4096, 2);
        BSFPU(pool);
        close_dest();
        put(C_O32, B + KPO + j * 4096, 0);
        tile_regs_release();
    }
    packed();
#ifdef TRISC_UNPACK
    ckernel::invalidate_data_cache();
    for (uint32_t g = 0; g < 8; ++g) {  // row 0 of the eight faces, one after the other
        for (uint32_t w = 0; w < 16; ++w) W(B + KLIN + g * 64)[w] = W(B + KPO + g * 1024)[w];
    }
    (void)*W(B + KLIN + 508);
#endif
    tile_regs_acquire();
    get(C_F32, B + KLIN, 0);
    get(C_F32, B + KN_K, 1);
    BSFPU(rms_norm<128>);
    get(C_F32, rope, 2);
    get(C_F32, B + ROPE3, 3);
    BSFPU(rope_key);
    close_dest();
    pack_reconfig_data_format<true>(C_F16);
    put(C_F16, B + KEYO, 0);
    tile_regs_release();
    PACK((ckernel::tensix_sync()));
    tell(SB);
}

inline void start() {
    B = arg(A_B);
    ckernel::invalidate_data_cache();
    cmds = W(B + SAVE + 40)[0];
    tks = W(B + SAVE + 40)[1];
    MATH((sfpi::vConstFloatPrgm0 = ckernel::sfpu::EXP_21F_ONE_LN2 / 16));
    MATH((sfpi::vConstFloatPrgm1 = ckernel::sfpu::EXP_21F_C1));
    MATH((sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2));
}
inline void finish() {
    PACK((W(B + SAVE + 40)[0] = cmds, W(B + SAVE + 40)[1] = tks));
}
void item(const Batch& J, uint32_t ropes) {  // ropes: cos, sin of the rows' positions, 512 B each
    const uint32_t me = get_arg_val<uint32_t>(0), chip = arg(A_CHIP), rows = J.before + J.n;
    seq = J.seq;
    uint32_t sel = 0, mine = 0;
    for (uint32_t i = 0; i < J.n; ++i) {
        const uint32_t own = J.pos[i] >> 2;
        if (HAS_INDEX && own > PRIOR) sel |= 1u << i;
        if (HAS_INDEX && (own & 3) == chip) mine |= 1u << i;
    }
    if (me < 20 || me == HOME) {
        if (me == HOME) UNPACK((wait_ge(B + C_HOME, 9 * rows))); else UNPACK((wait_ge(B + C_SUM, (me < 8 ? 4 : 32) * rows)));
        for (uint32_t i = 0; i < J.n; ++i) {
            const uint32_t rope = ropes + i * 512;
            begin_sfpu(C_F32);
            tile_regs_acquire();
            if (me == HOME) {
                get(C_F32, B + ZIN + i * 4096, 0);
                get(C_F32, B + LATW + J.sub * 2048, 1);
                get(C_F32, rope, 2);
                BSFPU(rms_norm<512>);
                BSFPU(rope_krot);
            } else {
                get(C_F32, B + fb(i) + FSUM, 0);
                if (me < 8) {
                    BSFPU(sum_parts4);
                    if (me & 1) {
                        get(C_F32, rope, 3);
                        BSFPU(rope_index);
                    }
                } else {
                    get(C_F32, B + fb(i) + FSUM + 4096, 1);
                    BSFPU(owner_sum);
                    if (me == WCORE) BSFPU(head_w);
                }
            }
            close_dest();
            const uint32_t f = me == HOME ? C_P : me < 8 ? C_ROW16 : C_S;
            pack_reconfig_data_format<true>(f);
            if (me == HOME) put(f, B + ZOUT + i * 2048, 0); else put(f, B + fb(i) + FOUT, 2);
            PACK((ckernel::tensix_sync()));
            tile_regs_release();
            tell(SB);
        }
    }
    if (me == J.sub && mine) {
        for (uint32_t i = 0; i < J.n; ++i) tks += 2 * (mine >> i & 1);
        UNPACK((wait_ge(B + C_TK, tks)));
        for (uint32_t i = 0; i < J.n; ++i)
            if (mine >> i & 1) keys(i, J.pos[i], ropes + i * 512);
    }
    if (sel) {
        for (uint32_t i = 0; i < J.n; ++i)
            if (sel >> i & 1) UNPACK((wait_ge(B + C_W + 4 * i, seq), wait_ge(B + C_QI + 4 * i, seq), wait_ge(B + C_QI + 16 + 4 * i, seq)));
        auto of = [&](uint32_t i) {
            const uint32_t nb = (((J.pos[i] >> 2) + 3 - chip >> 2) + 15) >> 4;
            return ((nb > me ? (nb - me + K - 1) / K : 0) + 3) >> 2;
        };
        score_rounds(J.n, sel, of(J.n - 1), of);
        for (uint32_t i = 0; i < J.n; ++i) {
            if (!(sel >> i & 1) || me != hub_of(i)) continue;
            for (;;) {
                ++cmds;
                wait_eq(B + CMD, cmds);
                const uint32_t type = W(B + CMD)[1], gen = W(B + CMD)[2];
                if (type == 3) break;
                if (type == 1) sum_hists(B + YIN, K, B + YSUM); else sum_hists(B + YXIN + gen * 4096, 4, B + YTOT);
                PACK((ckernel::tensix_sync()));
                tell(SB);
            }
        }
    }
    uint32_t m[NB], tokens[NB];
    for (uint32_t i = 0; i < J.n; ++i) {
        wait_ge(B + C_L2 + 4 * i, seq);
        m[i] = W(B + fb(i) + FHDR)[0], tokens[i] = W(B + fb(i) + FHDR)[1];
        UNPACK((wait_ge(B + C_QV + 4 * i, seq), wait_ge(B + C_QV + 16 + 4 * i, seq)));
    }
    reconfig_full_operand<SrcOrder::Reverse>(C_L, C_P);
    for (uint32_t i0 = 0, part = 0; i0 < J.n; ++part) {
        const uint32_t i1 = part_end(i0, J.n, [&](uint32_t i) { return m[i]; }), tag = tag_of(seq, part);
        // units: scores of 32 heads x 32 tokens, exponentials
        pack_reconfig_data_format<true>(C_P);
        mm_init(1);
        for (uint32_t i = i0, n0 = 0; i < i1; n0 += units_of(m[i++])) {
            for (uint32_t u = 0; u < units_of(m[i]); ++u) {
                const uint32_t n = n0 + u;
                if (n % K != me) continue;
                UNPACK((wait_ge(B + DONE_A, tag), wait_ge(B + DONE_B, tag)));
                tile_regs_acquire();
                for (uint32_t j = 0; j < 18; ++j) {
                    const uint32_t q = j < 2 ? 16 + j : j - 2;
                    mm(B + qv_of(i, q), B + UNIT4 + n / K * UNIT + q * TS);
                }
                const uint32_t left = tokens[i] - u * 32;
                DSFPU(ckernel::sfpu::exp_unit, 0, VectorMode::RC_custom, left > 32 ? 32 : (int)left);
                close_dest();
                put(C_P, B + pin(n), 0);
                tile_regs_release();
                PACK((ckernel::tensix_sync()));
                tell(SA);
                tell(SB);
            }
        }
        if (me < COLS) {  // this core's columns of the output
            mm_init(0);
            const uint32_t o = me < 16 ? C_P : C_O32;
            pack_reconfig_data_format<true>(o);
            for (uint32_t i = i0, n0 = 0; i < i1; n0 += units_of(m[i++])) {
                tile_regs_acquire();
                for (uint32_t u = 0; u < units_of(m[i]); ++u) {
                    const uint32_t p = B + pin(n0 + u), l = me < 16 ? B + lin(n0 + u) : B + ONES;
                    UNPACK((wait_tile(p, tag)));
                    if (me < 16) UNPACK((wait_tile(l, tag)));
                    mm(p, l);
                }
                close_dest();
                put(o, B + OOUTS + i * 4096, 0);
                PACK((ckernel::tensix_sync()));
                tile_regs_release();
                tell(SA);
                tell(SB);
            }
        }
        i0 = i1;
        PACK((ckernel::tensix_sync()));
        tell(SB);  // done with the part's tiles; the last time also with the lists
    }
}
}  // namespace dsa
