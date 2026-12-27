// W core, compute: all products with weights, in place in the two rings, and the elementwise steps between them.
#include "bnd_compute.hpp"  // SFPU math shared with the boundary
#include "att_sfpu.hpp"
#include "x_llk.h"
#include "dec.hpp"
#include "k_map.h"
constexpr uint32_t BURST = 16384, SLOTS_S = get_compile_time_arg_val(0), SLOTS_E = get_compile_time_arg_val(1), APRON = get_compile_time_arg_val(2);
// CBs. Weights: bfp8, bfp8 half tiles, bfp4, bfp4 half tiles. CIN bf16 1x32, OUT fp32 1x32, Y the gated activations;
// D32, D16 fp32 into DEST (32x32, 16x16); B16 bf16 16x16. H: results ready, to the io RISC; HL: packed data read back here
constexpr uint32_t W8 = 0, W8H = 1, W16 = 3, W4 = 2, W4H = 9, CIN = 4, OUT = 6, Y = 10, SS = 8, SE = 12, D32 = 13, D16 = 14, B16 = 15, H = 16, HL = 17,
                   W8F = 18, CHALF = 5, B32 = 19;  // layer 0: bfp8 16x32, bf16 16x16 input; bf16 32x32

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
namespace ckernel::sfpu {
// tile 3: the four readers' parts of [g0 u0 g1 u1 | g2 u2], 16 values a row, reader r from row 8 r. -> tile t: silu(g_t) u_t in row 0
template <int to, int from>
sfpi_inline void glu_rows() {
    vFloat a = dst_reg[from], e = dst_reg[from + 1];
    a = a + dst_reg[from + 4]; e = e + dst_reg[from + 5];
    a = a + dst_reg[from + 8]; e = e + dst_reg[from + 9];
    a = a + dst_reg[from + 12]; e = e + dst_reg[from + 13];
    vFloat b = 0.0f, c = 0.0f, d = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    subvec_transp(a, b, c, d, e, f, g, h);
    dst_reg[to] = a; dst_reg[to + 8] = b;
    dst_reg[to + 1] = e; dst_reg[to + 9] = f;
    if constexpr (to == 0) {
        dst_reg[32] = c; dst_reg[40] = d;
        dst_reg[33] = g; dst_reg[41] = h;
    }
}
template <int at>
sfpi_inline void glu_one() {
    vFloat y = sigmoid32(vFloat(dst_reg[at]));
    dst_reg[at] = y * dst_reg[at] * dst_reg[at + 8];
}
inline void shared_glu() {
    glu_rows<0, 96>(); glu_rows<64, 98>();
    glu_one<0>(); glu_one<1>(); glu_one<32>(); glu_one<33>(); glu_one<64>(); glu_one<65>();
}
// tile 0 gate logits, tile 1 head values, 128 each in the first 8 rows of a face -> tile 1
template <int p>
sfpi_inline void gate_one() {
    vFloat y = sigmoid32(vFloat(dst_reg[p]));
    dst_reg[32 + p] = y * dst_reg[32 + p];
}
// sparse layers. tiles 0, 1 = the chips' sums [4 x 512], tile 2 rows 0-3 = their divisors; -> [512] / (sum of divisors + sink)
template <int... p>
sfpi_inline void dsa_out_(std::integer_sequence<int, p...>) {
    ((dst_reg[p] = to16((vFloat(dst_reg[p]) + dst_reg[16 + p] + dst_reg[32 + p] + dst_reg[48 + p]) * dst_reg[80])), ...);
}
inline void dsa_out(uint32_t sink) {
    vFloat a = dst_reg[64], e = 0.0f;
    rowsum2(a, e);
    a = a + Converter::as_float(sink);
    vFloat y = approx_recip(a);
    y = y * (2.0f - a * y);
    y = y * (2.0f - a * y);
    dst_reg[80] = y;
    dsa_out_(std::make_integer_sequence<int, 16>{});
}
inline void gate_mul() { gate_one<0>(); gate_one<1>(); gate_one<2>(); gate_one<3>(); }
}  // namespace ckernel::sfpu
#endif

uint32_t B;
inline uint32_t volatile* L(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
inline void wait_sem(uint32_t s, uint32_t v) {
#ifdef TRISC_UNPACK
#ifdef DEC_BAIL
    const uint32_t t0 = now();
#endif
    while ((int32_t)(*L(B + s) - v) < 0) {
        invalidate_l1_cache();
#ifdef DEC_BAIL
        if (now() - t0 > DEC_BAIL || L(B + dec::STUCK + 16 * dec::TR)[0]) {
            volatile uint32_t* k = L(B + dec::STUCK + 16 * dec::TR);
            if (k[0] == 0) { k[1] = v; k[2] = *L(B + s); k[0] = B + s; }
            return;
        }
#endif
    }
#endif
}
inline void wait_feed(uint32_t s, uint32_t v) {  // the host sets all bits to release everyone, also a core that waits already
#ifdef TRISC_UNPACK
#ifdef DEC_BAIL
    const uint32_t t0 = now();
#endif
    for (;;) {
        invalidate_l1_cache();
        const uint32_t f = *L(B + s);
        if (f == 0xffffffff || (int32_t)(f - v) >= 0) return;
#ifdef DEC_BAIL
        if (now() - t0 > DEC_BAIL) { wait_sem(s, v); return; }
#endif
    }
#endif
}
// OL comes as 16 packets of 64 B, one from each K core, without a count: the last word of each tells that it is there
inline void clear_o() {
    for (uint32_t d = 0; d < 16; ++d) L(B + dec::OL + d * 64 + 60)[0] = kmap::EMPTY;
}
inline void wait_o() {
#ifdef TRISC_UNPACK
    const uint32_t t0 = now();
    for (uint32_t d = 0; d < 16;) {
        invalidate_l1_cache();
        const uint32_t a = B + dec::OL + d * 64 + 60;
        if (*L(a) != kmap::EMPTY) { ++d; continue; }
#ifdef DEC_BAIL
        if (now() - t0 > DEC_BAIL || L(B + dec::STUCK + 16 * dec::TR)[0]) {
            volatile uint32_t* k = L(B + dec::STUCK + 16 * dec::TR);
            if (k[0] == 0) { k[1] = 0; k[2] = *L(a); k[0] = a; }
            return;
        }
#endif
    }
    (void)t0;
#endif
}
uint32_t item;
#define STAMP_U(k) UNPACK((*L(B + dec::stamp_at(dec::TR, item, k)) = now()))
#define STAMP_P(k) PACK((ckernel::tensix_sync(), *L(B + dec::stamp_at(dec::TR, item, k)) = now()))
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
    uint32_t have = 0;  // bursts waited for, from the current one on
    inline void need(uint32_t bytes) {
        const uint32_t n = (in + bytes + BURST - 1) / BURST;
        if (n > have) { cb_wait_front(SS, n); have = n; }
    }
    inline uint32_t addr() const { return B + dec::RINGS + pos; }
    inline void adv(uint32_t bytes) {
        in += bytes; pos += bytes;
        if (pos >= SLOTS_S * BURST) pos -= SLOTS_S * BURST;
        if (in >= BURST) { const uint32_t n = in / BURST; cb_pop_front(SS, n); in -= n * BURST; have = have > n ? have - n : 0; }
    }
    inline void align() { if (in) { need(1); adv(BURST - in); } }
} S;

#if HAS_SPARSE
// [1 x 32 NR] @ [32 NR x 32 NC], blocks of CT columns. A program with all kinds of layers does not fit the kernel buffer with a
// copy for every shape. each: an event for the data-movement kernel after every block
__attribute__((noinline, noclone)) void mm_any(uint32_t NR, uint32_t NC, uint32_t CT, uint32_t W, uint32_t TB, uint32_t cb, uint32_t in, uint32_t out, bool each) {
    reconfig_full_operand<SrcOrder::Reverse>(CIN, W);
    pack_reconfig_data_format<true>(cb);
    rd(CIN, B + in);
    wr(cb, B + out);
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
        if (each) ready();
    }
    const uint32_t pad = -(NR * NC * TB) & 63;
    if (pad) { S.need(pad); S.adv(pad); }
}
template <uint32_t NR, uint32_t NC, uint32_t CT, uint32_t W = W8, uint32_t TB = 1088, uint32_t OUT = ::OUT, bool EACH = false>
inline void mm(uint32_t in, uint32_t out) { mm_any(NR, NC, CT, W, TB, OUT, in, out, EACH); }
#else
// [1 x 32 NR] @ [32 NR x 32 NC], blocks of CT columns
template <uint32_t NR, uint32_t NC, uint32_t CT, uint32_t W = W8, uint32_t TB = 1088, uint32_t OUT = ::OUT, bool EACH = false>  // EACH: an event for the data-movement kernel after every block
void mm(uint32_t in, uint32_t out) {
    reconfig_full_operand<SrcOrder::Reverse>(CIN, W);
    pack_reconfig_data_format<true>(OUT);
    rd(CIN, B + in);
    wr(OUT, B + out);
    for (uint32_t c = 0; c < NC; c += CT) {
        const uint32_t cc = NC - c < CT ? NC - c : CT;
        if (c == 0 || cc != CT) matmul_block_init(CIN, W, 0, cc, 1, NR);
        tile_regs_acquire();
        for (uint32_t k = 0; k < NR; ++k) {
            S.need(cc * TB);
            rd(W, S.addr());
            matmul_block(CIN, W, k, 0, 0, 0, cc, 1, NR);
            S.adv(cc * TB);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < cc; ++j) pack_tile<true>(j, OUT, c + j);
        tile_regs_release();
        if constexpr (EACH) ready();
    }
    constexpr uint32_t n = NR * NC * TB, pad = (n + 63) / 64 * 64 - n;
    if constexpr (pad > 0) { S.need(pad); S.adv(pad); }
}
#endif
// [1 x 16 NR] @ [16 NR x 32 NC], half tiles, inputs as 16x16 tiles with the user in row 0; an event after every block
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
        ready();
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
void experts(uint32_t x, uint32_t out) {
    constexpr uint32_t BURSTS = 8, GU = 144 * 576, ROW = 3 * 576, BLOCK = 12 * 288;
    volatile uint32_t* meta = L(B + dec::META);
    const uint32_t ring = B + dec::RINGS + SLOTS_S * BURST + APRON;
    PACK((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::silu_glu_init)));
    uint32_t n = 1;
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
        if (e == 0) {
            while (meta[0] < round_ + 1) invalidate_l1_cache();
            invalidate_l1_cache();
            n = meta[1];
        }
#ifdef TRISC_PACK
        TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_CFG | p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
        sfpu::x_activation<1>(meta + 4 + e);
        TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
        pack_reconfig_l1_acc(0);
        pack_y();
        pack_reconfig_l1_acc(e > 0);
        wr(OUT, B + out);
        reconfig_full_operand<SrcOrder::Reverse>(Y, W4H);
        UNPACK((xp::down_init()));
        MATH((xp::down_init<1>()));
        cb_wait_front(Y, 1);
        for (uint32_t b = 0; b < 12; ++b) {
            need(GU + (b + 1) * BLOCK);
            tile_regs_acquire();
            UNPACK((xp::down_block(get_local_cb_interface(Y).fifo_rd_ptr - 1, ((base + GU + b * BLOCK) >> 4) - 1)));
            MATH((xp::down_block()));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < 4; ++c) pack_tile<true>(c, OUT, b * 4 + c);
            tile_regs_release();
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
    using namespace dec;
    B = get_common_arg_val<uint32_t>(A_BASE);
    invalidate_l1_cache();
    volatile uint32_t* state = L(B + STATE + 32 * TR);
    const uint32_t item0 = state[7], items = get_common_arg_val<uint32_t>(A_ITEMS), ntab = get_common_arg_val<uint32_t>(A_TABLE);
    const uint32_t w = get_arg_val<uint32_t>(0), part = w & 1, chip = get_common_arg_val<uint32_t>(A_CHIP);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CIN, W8, OUT);
    uint32_t moe = state[0], att = state[1], pairs = state[2], dsa = state[3];
    round_ = moe;
    for (item = item0; item < item0 + items; ++item) {
        volatile uint32_t* t = L(B + TABLE + item % ntab * 32);
        const uint32_t kind = t[T_KIND];
        if (kind == START) continue;
#ifdef ENG_EARLY  // the engram projections need the token's rows, not the input: they are made while the item before is summed up
        if (kind != ENG)
#endif
        wait_sem(S_X, item + 1);
        STAMP_U(0);
        if (kind == MOE) {
            mm<3, 4, 4, W16, 2048>(X + 192 * w, OPR + 1536);
            mm<3, 12, 4>(X + 192 * w, OPR);
            ready();
            mm<24, 3, 3>(X + 1536 * (w & 3), OGU);
            ready();
            STAMP_U(1);
            wait_sem(S_GU, 4 * (moe + 1));
            sfpu_begin(D32);
            tile_regs_acquire();
            rd(D32, B + GUIN);
            copy_tile(D32, 0, 3);
            BSFPU(shared_glu);
            tile_regs_commit();
            tile_regs_wait();
            pack_y();
            shared_down(OSD);
            ready();
            STAMP_P(2);
            experts(MX, OEX);
            ready();
            STAMP_P(4);
            wait_sem(S_MS, moe + 1);
            STAMP_U(5);
            mm<12, 3, 3>(MS, OPO);
            ready();
            STAMP_P(6);
            ++moe;
        } else if (kind == SWA) {
            mm<96, 1, 1>(X, OQA);
            ready();
            mm<3, 18, 4>(X + 192 * w, OKV);
            ready();
            wait_sem(S_Q, att + 1);
            STAMP_U(2);
            mm<32, 4, 4>(Q, OQB);
            // the plain part again as bf16, the next product's input; the head's other core gets it too
            sfpu_begin(D16);
            pack_reconfig_data_format<true>(B16);
            readback();
            tile_regs_acquire();
            rd(D16, B + OQB);
            copy_tile(D16, 0, 0);
            if (part) {
                rd(D16, B + OQB + 256);
                copy_tile(D16, 0, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            wr(B16, B + AO);  // a face is 512 B: pack aside, the io RISC copies what is used
            pack_tile<true>(0, B16, 0);
            tile_regs_release();
            ready();
            if (part) {
                tile_regs_acquire();
                rd(D16, B + OQB + 256);
                copy_tile(D16, 0, 0);
                rd(D16, B + ROPE);
                copy_tile(D16, 0, 1);
                BSFPU(rope_split_q);
                tile_regs_commit();
                tile_regs_wait();
                wr(B16, B + OQR);
                pack_tile<true>(2, B16, 0);
                tile_regs_release();
                ready();
            }
            wait_sem(S_PAIR, pairs += 2);
            mm<6, 8, 4, W8, 1088, CIN>(QP, OQV);
            ready();
            STAMP_P(1);
            mm<96, 4, 4>(X, OG);  // while the K cores attend
            STAMP_P(3);
            wait_o();
            STAMP_U(4);
            mm<16, 4, 4>(OL, OV);
            sfpu_begin(D16);
            pack_reconfig_data_format<true>(B16);
            readback();
            UNPACK((clear_o()));
            tile_regs_acquire();
            rd(D16, B + OG);
            copy_tile(D16, 0, 0);
            rd(D16, B + OV);
            copy_tile(D16, 0, 1);
            BSFPU(gate_mul);
            tile_regs_commit();
            tile_regs_wait();
            wr(B16, B + AO);
            pack_tile<true>(1, B16, 0);
            tile_regs_release();
            readback();
            mm<4, 96, 4, W8, 1088, OUT, true>(AO, OOP);
            STAMP_P(5);
            ++att;
#if HAS_SPARSE
        } else if (kind == DSA) {  // tt/kernels/d_map.h: the K cores find the 512 groups and attend, 8 heads per chip here
            const uint32_t r = w & 3;
            mm<96, 1, 1>(X, OQA);
            ready();
            mm<3, 23, 4>(X + 192 * w, OKV);
            ready();
            wait_sem(S_Q, att + 1);
            STAMP_U(2);
            mm<8, 2, 2>(Q + 512 * r, OIQ);
            ready();
            mm<32, 2, 2>(Q, OQB);
            sfpu_begin(D16);
            pack_reconfig_data_format<true>(B16);
            readback();
            tile_regs_acquire();
            rd(D16, B + OQB);
            copy_tile(D16, 0, 0);
            if (r == 3) {
                rd(D16, B + ROPE);
                copy_tile(D16, 0, 1);
                BSFPU(rope_split_q7);
            }
            tile_regs_commit();
            tile_regs_wait();
            wr(B16, B + (r == 3 ? OQR : AO));
            pack_tile<true>(r == 3 ? 2 : 0, B16, 0);
            tile_regs_release();
            ready();
            wait_sem(S_PAIR, pairs += 3);
            mm<6, 4, 4, W8, 1088, CIN>(QP, OQV);
            ready();
            STAMP_P(1);
            mm<96, 2, 2>(X, OG);  // while the K cores attend
            STAMP_P(3);
            wait_sem(S_OL, 4 * ++dsa);
            STAMP_U(4);
            // the four chips' sums / (exp(sink) + the four divisors)
            pack_reconfig_data_format<true>(B32);
            tile_regs_acquire();
            sfpu_begin(D16);
            rd(D16, B + OSUM + 4096);
            copy_tile(D16, 0, 2);
            sfpu_begin(B32);
            rd(B32, B + OSUM);
            copy_tile(B32, 0, 0);
            copy_tile(B32, 1, 1);
            MATH(({
                SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, dsa_out, 0, VectorMode::RC_custom, t[T_SINK]);
            }));
            tile_regs_commit();
            tile_regs_wait();
            wr(B32, B + OL);
            pack_tile<true>(0, B32, 0);
            tile_regs_release();
            readback();
            mm<16, 2, 2>(OL, OV);
            sfpu_begin(D16);
            pack_reconfig_data_format<true>(B16);
            readback();
            UNPACK((clear_o()));
            tile_regs_acquire();
            rd(D16, B + OG);
            copy_tile(D16, 0, 0);
            rd(D16, B + OV);
            copy_tile(D16, 0, 1);
            BSFPU(gate_mul);
            tile_regs_commit();
            tile_regs_wait();
            wr(B16, B + AO);
            pack_tile<true>(1, B16, 0);
            tile_regs_release();
            readback();
            mm<2, 96, 4, W8, 1088, OUT, true>(AO, OOP);
            STAMP_P(5);
            ++att;
#endif
        } else if (kind == ENG) {
#ifdef ENG_EARLY
            invalidate_l1_cache();  // no wait in front that would have done it
#endif
#ifndef ENG_FAKE  // tests, times only: rows of any step
            wait_feed(evw_at(t[T_SUB]), L(B + HDR)[H_FEED]);
#endif
            mm<12, 15, 4>(evw_at(t[T_SUB]) + 64 + 768 * chip, OEG);
            ready();
        } else if (kind == DENSE) {
            mm<96, 7, 4>(X, OPR);
            sfpu_begin(D16);
            pack_reconfig_data_format<true>(B32);
            readback();
            tile_regs_acquire();
            rd(D16, B + OPR);
            copy_tile(D16, 0, 0);
            BSFPU(dense_glu);
            tile_regs_commit();
            tile_regs_wait();
            wr(B32, B + DGI);
            pack_tile<true>(2, B32, 0);
            pack_tile<true>(3, B32, 1);
            tile_regs_release();
            readback();
            mm_half<7, 96, 4>(DGI, OOP);
        } else if (kind == HEAD) {
            mm<96, 30, 3>(X, OHD);
            sfpu_begin(D32);
            pack_reconfig_data_format<true>(D32);
            readback();
            tile_regs_acquire();
            rd(D32, B + OHD);
            copy_tile(D32, 0, 0);
            MATH(({
                invalidate_l1_cache();
                volatile uint32_t* s = L(B + HDR + 4 * H_INVT);
                const uint32_t it = s[0], noise = s[1], s0 = s[2], s1 = s[3];
                SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, sample_best, 0, VectorMode::RC_custom, it, noise, s0, s1, chip * 30208 + w * 960, w == 31 ? 448 : 960);
            }));
            tile_regs_commit();
            tile_regs_wait();
            wr(D32, B + OBEST);
            pack_tile<true>(1, D32, 0);
            tile_regs_release();
            ready();
        }
        if (t[T_FLAGS] & 1) S.align();
    }
    PACK((state[0] = moe, state[1] = att, state[2] = pairs, state[3] = dsa, state[7] = item0 + items));
}
