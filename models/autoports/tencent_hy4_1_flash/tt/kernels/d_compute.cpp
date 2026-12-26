// K core of the DSA layers, compute (d_map.h): sums of the W cores' parts, norm of the new token's latent, group scores, sums
// of the histograms (HUB), exponentials of its units, its latent column of the output.
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/bnd_compute.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_map.h"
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

using namespace dsa;
static uint32_t B, seq;
inline volatile uint32_t* W(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
inline void wait_ge(uint32_t a, uint32_t v) {
    do { ckernel::invalidate_data_cache(); } while ((int32_t)(*W(a) - v) < 0);
}
inline void wait_eq(uint32_t a, uint32_t v) {
    do { ckernel::invalidate_data_cache(); } while (*W(a) != v);
}
inline void get(uint32_t cb, uint32_t addr, uint32_t dst) { rd_at(cb, addr); copy_tile(cb, 0, dst); }
inline void put(uint32_t cb, uint32_t addr, uint32_t dst) {
    wr_at(cb, addr);
    pack_tile<true>(dst, cb, 0);
}
inline void tell(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
static uint32_t mm_t = 0;
// one bf16 tile product, in0 at a, in1 at b, added to DEST tile 0
inline void mm(uint32_t a, uint32_t b) {
    rd_at(C_L, a);
    rd_at(C_P, b);
    matmul_block(C_L, C_P, 0, 0, 0, mm_t, 1, 1, 1);
}
inline void mm_init(uint32_t transpose) {
    mm_t = transpose;
    matmul_block_init(C_L, C_P, transpose, 1, 1, 1);
}
static uint32_t ring = 0;
inline void close_dest() { tile_regs_commit(); tile_regs_wait(); }

// the 16 x 32 query tiles against 4 key pages at once: a page is 4 tiles of [16 keys x 32], read as 32 x 16 tiles whose faces
// the unpacker transposes
void score_batches(uint32_t n) {
    tile_regs_acquire();
    begin_sfpu(C_F32);
    get(C_F32, B + WTILE, 0);
    DSFPU(dscore::weights, 0, VectorMode::RC_custom);
    close_dest();
    tile_regs_release();
    reconfig_full_operand<SrcOrder::Reverse>(C_Q, C_KEY);
    pack_reconfig_data_format<true>(C_S);
    UNPACK((llk_unpack_AB_matmul_init(C_Q, C_KEY, 1, 4, 1, 4), _llk_unpack_AB_matmul_set_in1_column_stride_(544 >> 4, 4)));
    MATH((llk_math_matmul_init<MathFidelity::HiFi4>(C_Q, C_KEY, 0, 4, 1)));
    for (uint32_t i = 0; i < n; ++i) {
        cb_wait_front(KR, 4);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            rd_at(C_Q, B + QIDX + k * 1024);
            rd_at(C_KEY, B + KRING + (ring + (i & 3) * 4) % RINGP * KEYPAGE + k * 544);
            UNPACK((llk_unpack_AB_matmul(C_Q, C_KEY, 0, 0, 4, 1, 4)));
            MATH((llk_math_matmul<MathFidelity::HiFi4>(0, 4, 1)));
        }
        close_dest();
        pack_reconfig_data_format<true>(C_O32);
        put(C_O32, B + SCORES + 4096, 0);
        tile_regs_release();
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            rd_at(C_Q, B + QIDX + k * 1024);
            rd_at(C_KEY, B + KRING + (ring + (i & 3) * 4) % RINGP * KEYPAGE + k * 544);
            UNPACK((llk_unpack_AB_matmul(C_Q, C_KEY, 0, 0, 4, 1, 4)));
            MATH((llk_math_matmul<MathFidelity::HiFi4>(0, 4, 1)));
        }
        DSFPU(dscore::scores, 0, VectorMode::RC_custom);
        close_dest();
        put(C_O32, B + SCORES + 8192, 0);
        pack_reconfig_data_format<true>(C_S);
        put(C_S, B + SCORES + i * 256, 0);
        tile_regs_release();
        cb_pop_front(KR, 4);
        tell(SB);
    }
    ring = (ring + n * 4) % RINGP;
    UNPACK((_llk_unpack_AB_matmul_set_in1_column_stride_(544 >> 4, 1)));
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

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0), chip = get_common_arg_val<uint32_t>(A_CHIP), N = get_common_arg_val<uint32_t>(A_N);
    B = get_common_arg_val<uint32_t>(A_B);
    uint32_t sums = 0, cmds = 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(C_L, C_P, C_P);
    MATH((sfpi::vConstFloatPrgm0 = ckernel::sfpu::EXP_21F_ONE_LN2 / 16));
    MATH((sfpi::vConstFloatPrgm1 = ckernel::sfpu::EXP_21F_C1));
    MATH((sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2));
    for (uint32_t it = 0; it < N; ++it) {
        seq = it + 1;
        volatile uint32_t* t = W(B + TABLE + it * 32);
        [[maybe_unused]] volatile uint32_t* st = W(B + STAMPS + it * 192 + 128);
        const uint32_t pos = t[T_POS], own = pos >> 2, rope = B + ITD + it * 1024, n = (own + 3 - chip) >> 2;
        const bool sel = own > PRIOR;
        if (me < 20) {
            sums += me < 8 ? 4 : 32;
            UNPACK((wait_ge(B + C_SUM, sums)));
            UNPACK((st[0] = now()));
            begin_sfpu(C_F32);
            tile_regs_acquire();
            get(C_F32, B + SUMIN, 0);
            if (me < 8) {
                BSFPU(sum_parts4);
                if (me & 1) {
                    get(C_F32, rope, 3);
                    BSFPU(rope_index);
                }
            } else {
                get(C_F32, B + SUMIN + 4096, 1);
                BSFPU(owner_sum);
                if (me == WCORE) BSFPU(head_w);
            }
            close_dest();
            if (me < 8) pack_reconfig_data_format<true>(C_ROW16); else pack_reconfig_data_format<true>(C_S);
            put(me < 8 ? C_ROW16 : C_S, B + SUMOUT, 2);
            tile_regs_release();
            tell(SB);
        } else if (me == HOME) {
            UNPACK((wait_ge(B + C_HOME, 9 * seq)));
            UNPACK((st[0] = now()));
            begin_sfpu(C_F32);
            tile_regs_acquire();
            get(C_F32, B + HOMEIN, 0);
            get(C_F32, B + LATW, 1);
            get(C_F32, rope, 2);
            BSFPU(rms_norm<512>);
            BSFPU(rope_krot);
            close_dest();
            pack_reconfig_data_format<true>(C_P);
            put(C_P, B + ROWOUT, 0);
            tile_regs_release();
            tell(SB);
        }
        if (sel) {
            const uint32_t nb = (n + 15) >> 4, mine = nb > me ? (nb - me + K - 1) / K : 0;
            UNPACK((wait_ge(B + C_W, seq), wait_ge(B + C_QI, seq), wait_ge(B + C_QI + 16, seq)));
            UNPACK((st[1] = now()));
            score_batches((mine + 3) >> 2);
            UNPACK((st[2] = now()));
            if (me == HUB) {
                for (;;) {
                    ++cmds;
                    wait_eq(B + CMD, cmds);
                    const uint32_t type = W(B + CMD)[1], gen = W(B + CMD)[2];
                    if (type == 3) break;
                    if (type == 1) sum_hists(B + HIN, K, B + HSUM); else sum_hists(B + HXIN + gen * 4096, 4, B + HTOT);
                    tell(SB);
                }
            }
        }
        wait_ge(B + C_L2, seq);
        const uint32_t m = W(B + HDR2)[0], tokens = W(B + HDR2)[1], U = (m + 7) >> 3;
        // units: scores of 32 heads x 32 tokens, exponentials
        reconfig_full_operand<SrcOrder::Reverse>(C_L, C_P);
        pack_reconfig_data_format<true>(C_P);
        mm_init(1);
        UNPACK((wait_ge(B + C_QV, seq), wait_ge(B + C_QV + 16, seq)));
        for (uint32_t u = me; u < U; u += K) {
            UNPACK((wait_ge(B + DONE_A, seq), wait_ge(B + DONE_B, seq)));
            UNPACK((st[3] = now()));
            tile_regs_acquire();
            for (uint32_t j = 0; j < 18; ++j) {
                const uint32_t q = j < 2 ? 16 + j : j - 2;
                mm(B + qv_at(q), B + UNITS + u / K * UNIT + q * TS);
            }
            const uint32_t left = tokens - u * 32;
            DSFPU(ckernel::sfpu::exp_unit, 0, VectorMode::RC_custom, left > 32 ? 32 : (int)left);
            close_dest();
            put(C_P, B + PIN + u * TS, 0);
            tile_regs_release();
            PACK((ckernel::tensix_sync()));
            tell(SA);
            tell(SB);
        }
        UNPACK((st[4] = now()));
        // this core's columns of the output
        if (me < COLS) {
            mm_init(0);
            tile_regs_acquire();
            for (uint32_t u = 0; u < U; ++u) {
                const uint32_t p = B + PIN + u * TS, l = me < 16 ? B + LIN + u * TS : B + ONES;
                UNPACK((wait_eq(p + 2048, seq)));
                if (me < 16) UNPACK((wait_eq(l + 2048, seq)));
                mm(p, l);
            }
            close_dest();
            const uint32_t o = me < 16 ? C_P : C_O32;
            pack_reconfig_data_format<true>(o);
            put(o, B + OOUT, 0);
            tile_regs_release();
            tell(SA);
            tell(SB);
        }
        PACK((ckernel::tensix_sync(), st[5] = now()));
        tell(SB);  // done with the item's header and lists
    }
}
