// W core, compute: all products with weights, in place in the two rings, and the elementwise steps between them
// (u_w_c.cpp for 8 rows: matmuls take and give row tiles as 8x32, SFPU steps as 16x16, see s.hpp).
#include "s_math.hpp"
#include "att_sfpu.hpp"
#include "x_llk.h"
using namespace sv;
constexpr uint32_t BURST = 16384, SLOTS_S = get_compile_time_arg_val(0), SLOTS_E = get_compile_time_arg_val(1), APRON = get_compile_time_arg_val(2);
// CBs. Weights: bfp8, bfp8 half tiles (32x16), bfp4, bfp4 half tiles, bf16. CIN bf16 8x32, OUT fp32 8x32, Y the gated
// activations; D32 fp32 32x32, DN32 fp32 16x32 and DH32 fp32 16x16 (a row tile) into DEST. H: results ready, to the io RISC; HL: packed data read back here;
// HE: engram inputs ready
constexpr uint32_t W8 = 0, W8H = 1, W4 = 2, W16 = 3, CIN = 4, CHALF = 5, OUT = 6, HE = 7, SS = 8, W4H = 9, Y = 10, SE = 12, D32 = 13, DH32 = 14, DN32 = 15, H = 16, HL = 17, W8F = 18, B32 = 19,
                   BH = 20, B32H = 21;  // CHALF, BH: bf16 16x16. B32: bf16 32x32, B32H: 16x32

#ifdef TRISC_MATH
namespace sd {  // xp::down_init for bfp8: all four fidelity phases, up to 8 rows
using namespace ckernel;
inline void down_init() {
    addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 0}, .dest = {.incr = 16}}.set(ADDR_MOD_1);
    addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 0, .cr = 1}, .dest = {.incr = 0, .clr = 0, .cr = 1}, .fidelity = {.incr = 1, .clr = 0}}.set(ADDR_MOD_2);
    addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 0, .cr = 1}, .dest = {.incr = 64, .clr = 0, .cr = 1}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_3);
    addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 16, .clr = 0, .cr = 1}, .dest = {.incr = 0, .clr = 1, .cr = 1}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_4);
    addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 1, .cr = 1}, .dest = {.incr = 0, .clr = 1, .cr = 1}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_5);
    load_replay_buf(ckernel::math::replay_buf_offset, 7, [] {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    });
    ckernel_template t(3, 4, TT_OP_REPLAY(ckernel::math::replay_buf_offset, 7, 0, 0), TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, 0));
    t.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_4, 0));
    t.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_5, 0));
    t.program();
    math::reset_counters(p_setrwc::SET_ABD_F);
}
}  // namespace sd
#endif

uint32_t B;
inline uint32_t volatile* L(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
inline void wait_sem(uint32_t s, uint32_t v) {
#ifdef TRISC_UNPACK
#ifdef U_BAIL
    const uint32_t t0 = now();
#endif
    while ((int32_t)(*L(B + s) - v) < 0) {
        invalidate_l1_cache();
#ifdef U_BAIL
        if (now() - t0 > U_BAIL) {
            volatile uint32_t* k = L(B + sv::STUCK + 16 * sv::TR);
            if (k[0] == 0) { k[1] = v; k[2] = *L(B + s); k[0] = B + s; }
            return;
        }
#endif
    }
#endif
}
inline void wait_all(uint32_t s, uint32_t v) {  // on every thread that calls it
#ifdef U_BAIL
    const uint32_t t0 = now();
#endif
    do {
        invalidate_l1_cache();
#ifdef U_BAIL
        if (now() - t0 > U_BAIL) {
            volatile uint32_t* k = L(B + sv::STUCK + 16 * sv::TR);
            if (k[0] == 0) { k[1] = v; k[2] = *L(B + s); k[0] = B + s; }
            return;
        }
#endif
    } while ((int32_t)(*L(B + s) - v) < 0);
}
uint32_t item;
#define STAMP_U(k) UNPACK((*L(B + sv::stamp_at(sv::TR, item, k)) = now()))
#define STAMP_P(k) PACK((ckernel::tensix_sync(), *L(B + sv::stamp_at(sv::TR, item, k)) = now()))
inline void rd(uint32_t cb, uint32_t addr) { UNPACK((get_local_cb_interface(cb).fifo_rd_ptr = addr >> 4)); }
inline void wr(uint32_t cb, uint32_t addr) { PACK((get_local_cb_interface(cb).fifo_wr_ptr = addr >> 4)); }
inline void ready() { cb_reserve_back(H, 1); cb_push_back(H, 1); }
inline void readback() {
    PACK((ckernel::tensix_sync()));
    cb_reserve_back(HL, 1); cb_push_back(HL, 1);
    cb_wait_front(HL, 1); cb_pop_front(HL, 1);
}

struct Static {  // position in the static stream
    uint32_t pos = 0, in = 0;
    bool hold = false;  // bursts stay in the ring, to be used again (the drafter's chain)
    uint32_t have = 0;  // bursts waited for, from the current one on
    inline void need(uint32_t bytes) {
        const uint32_t n = (in + bytes + BURST - 1) / BURST;
        if (n > have) { cb_wait_front(SS, n); have = n; }
    }
    inline uint32_t addr() const { return B + sv::RINGS + pos; }
    inline void adv(uint32_t bytes) {
        in += bytes; pos += bytes;
        if (pos >= SLOTS_S * BURST) pos -= SLOTS_S * BURST;
        if (in >= BURST && !hold) { const uint32_t n = in / BURST; cb_pop_front(SS, n); in -= n * BURST; have = have > n ? have - n : 0; }
    }
    inline void align() { if (in) { need(1); adv(BURST - in); } }
} S;

#ifdef DFLY
bool add_to_l1 = false;  // the next products are added to what lies at `out`
#endif
// [8 x 32 NR] @ [32 NR x 32 NC], blocks of CT columns; tell: ready() after every so many columns. One copy for all shapes: the
// kernels of a core share 69 KB. (Without noclone the compiler makes a copy per shape after all, and larger ones.)
__attribute__((noinline, noclone)) void mm_any(uint32_t NR, uint32_t NC, uint32_t CT, uint32_t W, uint32_t TB, uint32_t cb, uint32_t tell, uint32_t in, uint32_t out) {
    reconfig_full_operand<SrcOrder::Reverse>(CIN, W);
    pack_reconfig_data_format<true>(cb);
#ifdef DFLY
    pack_reconfig_l1_acc(add_to_l1);
#endif
    rd(CIN, B + in);
    wr(cb, B + out);
    uint32_t told = 0;
    for (uint32_t c = 0; c < NC; c += CT) {
        const uint32_t cc = NC - c < CT ? NC - c : CT, step = cc * TB;
        if (c == 0 || cc != CT) matmul_block_init(CIN, W, 0, cc, 1, NR);
        tile_regs_acquire();
        for (uint32_t k = 0; k < NR; ++k) {
            S.need(step);
            rd(W, S.addr());
            matmul_block(CIN, W, k, 0, 0, 0, cc, 1, NR);
            S.adv(step);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < cc; ++j) pack_tile<true>(j, cb, c + j);
        tile_regs_release();
        told += cc;
        if (told == tell) { told = 0; ready(); }
    }
    const uint32_t pad = -(NR * NC * TB) & 63;
    if (pad) { S.need(pad); S.adv(pad); }
#ifdef DFLY
    pack_reconfig_l1_acc(0);
#endif
}
template <uint32_t NR, uint32_t NC, uint32_t CT, uint32_t W = W8, uint32_t TB = 1088, uint32_t OUT = ::OUT, uint32_t TELL = 0>
inline void mm(uint32_t in, uint32_t out) { mm_any(NR, NC, CT, W, TB, OUT, TELL, in, out); }
// [8 x 16 NR] @ [16 NR x 32 NC], half tiles, inputs as 16x16 tiles
template <uint32_t NR, uint32_t NC, uint32_t CT>
void mm_half(uint32_t in, uint32_t out) {
    reconfig_full_operand<SrcOrder::Reverse>(CHALF, W8F);
    pack_reconfig_data_format<true>(OUT);
    rd(CHALF, B + in);
    wr(OUT, B + out);
    matmul_block_init(CHALF, W8F, 0, CT, 1, NR);
    for (uint32_t c = 0; c < NC; c += CT) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < NR; ++k) {
            S.need(CT * 544);
            rd(W8F, S.addr());
            matmul_block(CHALF, W8F, k, 0, 0, 0, CT, 1, NR);
            S.adv(CT * 544);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < CT; ++j) pack_tile<true>(j, OUT, c + j);
        tile_regs_release();
        if ((c + CT) % 12 == 0) ready();
    }
    constexpr uint32_t n = NR * NC * 544, pad = (n + 63) / 64 * 64 - n;
    if constexpr (pad > 0) { S.need(pad); S.adv(pad); }
}
void pack_y() {
    cb_reserve_back(Y, 1);
    for (uint32_t j = 0; j < 3; ++j) {  // each pack overwrites the one before from its second face on
        PACK((get_local_cb_interface(OUT).fifo_wr_ptr = get_local_cb_interface(Y).fifo_wr_ptr + j * (1024 >> 4)));
        pack_tile<true>(j, OUT, 0);
    }
    tile_regs_release();
    cb_push_back(Y, 1);
}
void sfpu_begin(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
}
void shared_down(uint32_t out) {
    reconfig_full_operand<SrcOrder::Reverse>(Y, W8H);
    UNPACK((xp::down_init()));
    MATH((sd::down_init()));
    cb_wait_front(Y, 1);
    wr(OUT, B + out);
    for (uint32_t b = 0; b < 6; ++b) {
        S.need(12 * 544);
        tile_regs_acquire();
        UNPACK((xp::down_block(get_local_cb_interface(Y).fifo_rd_ptr - 1, (S.addr() >> 4) - 1)));
        MATH((xp::down_block()));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; ++c) pack_tile<true>(c, OUT, b * 4 + c);
        tile_regs_release();
        S.adv(12 * 544);
    }
    cb_pop_front(Y, 1);
    constexpr uint32_t n = 72 * 544, pad = (n + 63) / 64 * 64 - n;
    if constexpr (pad > 0) { S.need(pad); S.adv(pad); }
}
// this core's routed experts (x_compute.cpp), from their own ring
uint32_t slot = 0, round_ = 0;
#ifdef TRISC_PACK
inline void sfpu_here() {  // SFPU work of the pack thread on the half of DEST it is about to pack
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_CFG | p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
}
#endif
void experts(uint32_t x, uint32_t out, uint32_t reader, uint32_t big) {
    constexpr uint32_t BURSTS = 8, GU = 144 * 576, ROW = 3 * 576, BLOCK = 12 * 288;
    const uint32_t ring = B + sv::RINGS + SLOTS_S * BURST + APRON;
    PACK((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::silu_glu_init)));
    wait_all(S_ID, round_ + 1);
    const uint32_t n = (L(B + sv::UNI)[32] + 3 - reader) / 4;
    if (n == 0) {
        sfpu_begin(DH32);
        pack_reconfig_data_format<true>(OUT);
        tile_regs_acquire();
        BSFPU(u_zero1);
        tile_regs_commit();
        tile_regs_wait();
        wr(OUT, B + out);
        for (uint32_t j = 0; j < 48; ++j) pack_tile<true>(0, OUT, j);
        tile_regs_release();
        for (uint32_t j = 0; j < 6; ++j) ready();
    }
    for (uint32_t e = 0; e < n; ++e) {
        uint32_t have = 0, freed = 0;
        const uint32_t base = ring + slot * BURST;
        auto need = [&](uint32_t end) {
            const uint32_t k = (end + BURST - 1) / BURST;
            if (k > have) { cb_wait_front(SE, k - freed); have = k; }
        };
        auto done = [&](uint32_t end) {
            const uint32_t k = end / BURST;
            if (k > freed) { cb_pop_front(SE, k - freed); freed = k; }
        };
        need(ROW);
        if (e == 0) STAMP_U(3);
        reconfig_full_operand<SrcOrder::Reverse>(CIN, W4);
        pack_reconfig_data_format<true>(OUT);
        UNPACK((llk_unpack_AB_matmul_init(CIN, W4, 0, 3, 1, 48)));
        MATH((llk_math_matmul_init<MathFidelity::HiFi2>(CIN, W4, 0, 3, 1), xp::phases_0_2()));
        rd(CIN, B + x);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 48; ++k) {
            need((k + 1) * ROW);
            rd(W4, base + k * ROW);
            UNPACK((llk_unpack_AB_matmul(CIN, W4, k, 0, 3, 1, 48)));
            MATH((llk_math_matmul<MathFidelity::HiFi2>(0, 3, 1)));
            done((k + 1) * ROW);
        }
        tile_regs_commit();
#ifdef TRISC_PACK
        sfpu_here();
        if (e == 0) wait_all(S_TW, round_ + 1);  // the weights come after the numbers
        sfpu::x_activation<8>(L(B + sv::TW) + 16 * (4 * e + reader));
        TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
        pack_reconfig_l1_acc(0);
        pack_y();
        pack_reconfig_l1_acc(e > 0);
        wr(OUT, B + out);
        reconfig_full_operand<SrcOrder::Reverse>(Y, W4H);
        UNPACK((xp::down_init()));
        MATH((xp::down_init<8>()));
        cb_wait_front(Y, 1);
        for (uint32_t b = 0; b < 12; ++b) {
            need(GU + (b + 1) * BLOCK);
            tile_regs_acquire();
            UNPACK((xp::down_block(get_local_cb_interface(Y).fifo_rd_ptr - 1, ((base + GU + b * BLOCK) >> 4) - 1)));
            MATH((xp::down_block()));
            tile_regs_commit();
#ifdef TRISC_PACK
            sfpu_here();
            sfpu::u_grid(big);
            TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
            for (uint32_t c = 0; c < 4; ++c) pack_tile<true>(c, OUT, b * 4 + c);
            tile_regs_release();
            if (e == n - 1 && b % 2) ready();  // the sums for four owners are complete
            done(GU + (b + 1) * BLOCK);
        }
        cb_pop_front(Y, 1);
        cb_pop_front(SE, BURSTS - freed);
        slot += BURSTS;
        if (slot >= SLOTS_E) slot -= SLOTS_E;
    }
    pack_reconfig_l1_acc(0);
    ++round_;
}

void kernel_main() {
    B = get_common_arg_val<uint32_t>(A_BASE);
    invalidate_l1_cache();
    volatile uint32_t* state = L(B + STATE + 32 * TR);
    const uint32_t item0 = state[7], items = get_common_arg_val<uint32_t>(A_ITEMS), ntab = get_common_arg_val<uint32_t>(A_TABLE);
    const uint32_t w = get_arg_val<uint32_t>(0), part = w & 1, chip = get_common_arg_val<uint32_t>(A_CHIP);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CIN, W8, OUT);
    uint32_t moe = state[0], att = state[1], swa = state[2], pairs = state[3], jobs = state[4];
    (void)jobs;
    round_ = moe;
    auto to_pack = [] { tile_regs_commit(); tile_regs_wait(); };
    // n row tiles fp32 -> the same as bf16
    auto to_bf16 = [&](uint32_t from, uint32_t to, uint32_t n) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) { rd(DH32, B + from + j * H32); copy_tile(DH32, 0, j); }
        to_pack();
        for (uint32_t j = 0; j < n; ++j) { wr(BH, B + to + j * H16); pack_tile<true>(j, BH, 0); }
        tile_regs_release();
    };
    // rotary part of the head's query, 64 values per user at `from`, turned at angle `theta` (tiles from ROPE); its first `n` of high and low part to OQR
    auto rotate = [&](uint32_t from, uint32_t theta, uint32_t n) {
        sfpu_begin(DN32);
        tile_regs_acquire();
        rd(DN32, B + from);
        copy_tile(DN32, 0, 0);
        for (uint32_t j = 0; j < 2; ++j) { rd(DN32, B + ROPE + (theta + j) * RT); copy_tile(DN32, 0, 1 + j); }
        BSFPU(u_rot);
        BSFPU(u_split);
        to_pack();
        pack_reconfig_data_format<true>(B32H);
        for (uint32_t j = 0; j < n; ++j) { wr(B32H, B + OQR + j * 2 * H16); pack_tile<true>(3 * j, B32H, 0); }
        tile_regs_release();
    };
    auto best = [&]() {  // of every row's logits on this core, with the sampler's noise
        sfpu_begin(D32);
        pack_reconfig_data_format<true>(D32);
        readback();
        tile_regs_acquire();
        rd(D32, B + PARM);
        copy_tile(D32, 0, 2);
        sfpu_begin(DN32);
        BSFPU(u_best_zero);
        for (uint32_t j = 0; j < 15; ++j) {
            rd(DN32, B + OHD + 2 * j * H32); copy_tile(DN32, 0, 0);  // two row tiles
            MATH(({
                invalidate_l1_cache();
                const uint32_t noise = L(B + HDR)[H_NOISE];
                SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, u_best, 0, VectorMode::RC_custom, chip * 30208 + w * 960, 64 * j, w == 31 ? 448 : 960, noise);
            }));
        }
        to_pack();
        wr(D32, B + OBEST);
        pack_tile<true>(3, D32, 0);
        tile_regs_release();
        ready();
    };
    uint32_t fe = state[5];  // steps of the drafter's chain
    (void)fe;
    for (item = item0; item < item0 + items; ++item) {
        volatile uint32_t* t = L(B + TABLE + (item - item0 + first_entry(items, ntab)) * 32);
        const uint32_t kind = t[T_KIND];
        if (is_start(kind)) continue;
        wait_sem(S_X, item + 1);
        STAMP_U(0);
#ifdef DFLY
        if (kind == FUSE) {
            cb_wait_front(HE, 1);  // this core's 48 inputs, in rows 0-2
            cb_pop_front(HE, 1);
            mm_half<3, 96, 4>(FIN, OOP);
        } else if (kind == FHEAD) {
            mm<96, 30, 3>(X, OHD);
            ready();
        } else if (kind == FCHAIN) {
            mm<96, 2, 2>(X, FLH);
            S.hold = true;  // the rest serves every step
            const Static from = S;
            const uint32_t drafts = L(B + HDR)[H_DRAFTS];
            for (uint32_t i = 0; i < drafts; ++i) {
                S.pos = from.pos, S.in = from.in;
                wait_sem(S_FE, ++fe);
                mm<96, 2, 2>(FE, FOE);
                sfpu_begin(DH32);
                pack_reconfig_data_format<true>(BH);
                readback();
                for (uint32_t j = 0; j < 2; ++j) {  // the second face of a pack is overwritten by the next one, or lies behind the tile
                    tile_regs_acquire();
                    rd(DH32, B + FLH + j * H32); copy_tile(DH32, 0, 0);
                    rd(DH32, B + FOE + j * H32); copy_tile(DH32, 0, 1);
                    rd(DH32, B + FR); copy_tile(DH32, 0, 2);
                    BSFPU(f_glu);
                    to_pack();
                    wr(BH, B + FGL + j * (H16 / 2)); pack_tile<true>(0, BH, 0);
                    tile_regs_release();
                }
                readback();
                mm<1, 4, 4>(FGL, FOL);
                ready();
                wait_sem(S_FLB, fe);
                add_to_l1 = true;
                mm<4, 30, 3>(FLB, OHD);
                add_to_l1 = false;
                best();
            }
            S.hold = false;
            S.adv(0);  // the ring's bursts are free now
        } else
#endif
        if (!IS_DFLY && kind == MOE) {
            mm<3, 4, 4, W16, 2048>(X + 3 * H16 * w, OPR + 12 * H32);
            mm<3, 12, 4>(X + 3 * H16 * w, OPR);
            ready();
            mm<24, 3, 3>(X + 24 * H16 * (w & 3), OGU);
            ready();
            STAMP_U(1);
            wait_sem(S_GU, 4 * (moe + 1));
            sfpu_begin(DH32);
            pack_reconfig_data_format<true>(OUT);
            cb_reserve_back(Y, 1);
            for (uint32_t j = 0; j < 3; ++j) {
                tile_regs_acquire();
                for (uint32_t q = 0; q < 4; ++q) { rd(DH32, B + GUIN + (3 * q + j) * H32); copy_tile(DH32, 0, q); }
                BSFPU(u_glu4);
                to_pack();  // each pack overwrites the one before from its second face on
                PACK((get_local_cb_interface(OUT).fifo_wr_ptr = get_local_cb_interface(Y).fifo_wr_ptr + j * (1024 >> 4)));
                pack_tile<true>(0, OUT, 0);
                tile_regs_release();
            }
            cb_push_back(Y, 1);
            shared_down(OSD);
            ready();
            STAMP_P(2);
            wait_sem(S_MX, moe + 1);
            experts(MX, OEX, w & 3, t[T_BIG]);
            STAMP_P(4);
            wait_sem(S_MS, moe + 1);
            STAMP_U(5);
            mm<12, 3, 3>(MS, OPO);
            ready();
            STAMP_P(6);
            ++moe;
        } else if (kind == SWA || is_sparse(kind)) {
            mm<96, 1, 1>(X, OQA);
            cb_wait_front(HE, 1);  // the norm's weights are laid out
            cb_pop_front(HE, 1);
            sfpu_begin(DH32);
            readback();
            tile_regs_acquire();
            rd(DH32, B + OQA); copy_tile(DH32, 0, 0);
            sfpu_begin(DN32);
            rd(DN32, B + WQX); copy_tile(DN32, 0, 1);
            BSFPU(u_qn);
            to_pack();
            pack_reconfig_data_format<true>(DH32);
            wr(DH32, B + OQS); pack_tile<true>(2, DH32, 0);
            pack_reconfig_data_format<true>(BH);
            wr(BH, B + OQN); pack_tile<true>(0, BH, 0);
            tile_regs_release();
            ready();
            uint32_t n = 4;  // row tiles of gate and values: 128 values per core, 64 in a sparse layer
#if HAS_DSA
            if (IS_DFLY || is_sparse(kind)) {  // d_map.h: the K cores find the 512 groups and attend, 8 heads per chip here
                const uint32_t r = w & 3;
                n = 2;
#ifdef DFLY
                mm<3, 18, 4>(X + 3 * H16 * w, DKV);  // no index: what is sent in its place is not used
#else
                mm<3, 23, 4>(X + 3 * H16 * w, DKV);
#endif
                ready();
                wait_sem(S_Q, att + 1);
                STAMP_U(2);
                pack_reconfig_data_format<true>(BH);
                for (uint32_t j = 0; j < 32; j += 3) {  // the query times 1 / rms
                    const uint32_t m = 32 - j < 3 ? 32 - j : 3;
                    tile_regs_acquire();
                    sfpu_begin(DH32);
                    rd(DH32, B + QF); copy_tile(DH32, 0, 3);
                    sfpu_begin(BH);
                    for (uint32_t i = 0; i < m; ++i) { rd(BH, B + Q + (j + i) * H16); copy_tile(BH, 0, i); }
                    BSFPU(u_rows3);
                    to_pack();
                    for (uint32_t i = 0; i < m; ++i) { wr(BH, B + Q + (j + i) * H16); pack_tile<true>(i, BH, 0); }
                    tile_regs_release();
                }
                readback();
#ifndef DFLY
                mm<8, 2, 2>(Q + 8 * H16 * r, DIQ);
#endif
                ready();
                mm<32, 2, 2>(Q, OQB);
                pack_reconfig_data_format<true>(BH);
                readback();
                if (r < 3) {
                    sfpu_begin(DH32);
                    to_bf16(OQB, AO, 2);
                } else {
                    rotate(OQB, 2, 1);
                }
                ready();
                wait_sem(S_PAIR, pairs += 3);
                mm<6, 4, 4, W8, 1088, CIN>(QP, OQV);
                ready();
                STAMP_P(1);
                mm<96, 2, 2>(X, OG);  // while the K cores attend
                STAMP_P(3);
                pack_reconfig_data_format<true>(B32);
                invalidate_l1_cache();
                for (uint32_t u = 0; u < U && (int32_t)L(B + HDR)[H_POS + u] >= 0; ++u) {
                    if (u % 4 == 0) {  // the rows of a batch come together, in any order
                        for (uint32_t i = u; i < u + 4 && (int32_t)L(B + HDR)[H_POS + i] >= 0; ++i) jobs += 4;
                        wait_sem(S_DO, jobs);
                        if (u == 0) STAMP_U(6);
                    }
                    // the four chips' sums / (exp(sink) + the four divisors)
                    const uint32_t a = B + OSUM + u * OSUM1;
                    tile_regs_acquire();
                    sfpu_begin(DH32);
                    rd(DH32, a + 4096); copy_tile(DH32, 0, 2);
                    sfpu_begin(B32);
                    rd(B32, a);
                    copy_tile(B32, 0, 0);
                    copy_tile(B32, 1, 1);
                    MATH(({ SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, u_dsa_out, 0, VectorMode::RC_custom, t[T_BIG]); }));
                    to_pack();
                    wr(B32, B + OLU + u * 1024);
                    pack_tile<true>(0, B32, 0);
                    tile_regs_release();
                    PACK((ckernel::tensix_sync()));
                    ready();
                }
                cb_wait_front(HE, 1);  // all of them are in place
                cb_pop_front(HE, 1);
                STAMP_U(4);
                mm<16, 2, 2>(OL, OV);
            } else
#endif
            {
            mm<3, 18, 4>(X + 3 * H16 * w, OKV);
            ready();
            wait_sem(S_Q, att + 1);
            STAMP_U(2);
            mm<32, 4, 4>(Q, OQB);
            // the plain part again as bf16, the next product's input; the head's other core gets it too
            sfpu_begin(DH32);
            pack_reconfig_data_format<true>(BH);
            readback();
            to_bf16(OQB, AO, part ? 2 : 4);
            ready();
            if (part) {
                rotate(OQB + 2 * H32, 0, 2);
                ready();
            }
            wait_sem(S_PAIR, pairs += 2);
            mm<6, 8, 4, W8, 1088, CIN>(QP, OQV);
            ready();
            STAMP_P(1);
            mm<96, 4, 4>(X, OG);  // while the K cores attend
            STAMP_P(3);
            wait_sem(S_OL, ++swa);
            STAMP_U(4);
            mm<16, 4, 4>(OL, OV);
            }
            sfpu_begin(D32);
            pack_reconfig_data_format<true>(B32);
            readback();
            tile_regs_acquire();
            rd(D32, B + OG); copy_tile(D32, 0, 0);  // one full tile, half of it used in a sparse layer
            rd(D32, B + OV); copy_tile(D32, 0, 2);
            BSFPU(u_gate);
            to_pack();
            wr(B32, B + AO); pack_tile<true>(2, B32, 0);
            tile_regs_release();
            readback();
            mm_any(n, 96, 4, W8, 1088, OUT, 12, AO, OOP);
            STAMP_P(5);
            ++att;
        } else if (!IS_DFLY && kind == ENG) {
            cb_wait_front(HE, 1);
            cb_pop_front(HE, 1);
            mm<12, 15, 4>(TEV, OEG);
            ready();
        } else if (kind == (IS_DFLY ? FMLP : DENSE)) {
            constexpr uint32_t N = IS_DFLY ? 5 : 7;  // 16 N intermediates per core
            mm<96, N, 4>(X, OPD);
            sfpu_begin(DH32);
            pack_reconfig_data_format<true>(BH);
            readback();
            for (uint32_t j = 0; j < N; j += 4) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < 4 && i + j < N; ++i) { rd(DH32, B + OPD + (i + j) * H32); copy_tile(DH32, 0, i); }
                BSFPU(u_glu_tiles);
                to_pack();
                for (uint32_t i = 0; i < 4 && i + j < N; ++i) { wr(BH, B + DGI + (i + j) * 512); pack_tile<true>(i, BH, 0); }
                tile_regs_release();
            }
            readback();
            mm_half<N, 96, 4>(DGI, OOP);
        } else if (!IS_DFLY && kind == HEAD) {
            mm<96, 30, 3>(X, OHD);
            best();
        }
        if (t[T_FLAGS] & 1) S.align();
    }
    PACK((state[0] = moe, state[1] = att, state[2] = swa, state[3] = pairs, state[4] = jobs, state[5] = fe, state[7] = item0 + items));
}
