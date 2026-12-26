// Prefill sliding-window attention, compute. See p_k.hpp. bfp8 weights go to SrcB where they are in0: SrcB has 7 bits in the first two
// fidelity phases, what bfp8 has; values for SrcA keep 10 bits. A bf16 in0 is rounded to 7 bits first.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "p_k.hpp"
#include "p_k_sfpu.hpp"
// The SFPU runs on the pack thread, on the half of DEST that waits to be packed, while the math thread fills the other half.
#define SFPU(f, ...) PACK((TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()), ckernel::sfpu::f(__VA_ARGS__), \
                           ckernel::math::reset_counters(ckernel::p_setrwc::SET_D), TTI_STALLWAIT(ckernel::p_stall::STALL_PACK, ckernel::p_stall::WAIT_SFPU)))
constexpr auto M2 = MathFidelity::HiFi2, M4 = MathFidelity::HiFi4;
#define ONCE __attribute__((noipa))  // one copy of the code
#ifndef ROUND_V
#define ROUND_V 1  // V to the nearest bf16 on the SFPU; 0 leaves it to the packer
#endif
uint32_t B;
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
inline void stamp(uint32_t i) { PACK((ckernel::tensix_sync(), W32(B + STAMP_C)[i] = now())); }
// cycles that thread T spent in a wait, all passes, behind the stamps: 10 query inputs, 11 latents, 12 room for gates, 13 for K and V, 14 and 15 the unpack thread's
// set-up for a matmul and for copies
[[maybe_unused]] uint32_t since;
#define WAITED(T, i, ...) { T((since = now())); __VA_ARGS__; T((W32(B + STAMP_C)[i] += now() - since)); }
inline void rd(uint32_t cb, uint32_t a) { UNPACK((get_local_cb_interface(cb).fifo_rd_ptr = (B + a) >> 4)); }
ONCE void begin(uint32_t cb) {
    WAITED(UNPACK, 15, reconfig_full_operand_srca(cb); copy_init(cb));
}
inline void load(uint32_t cb, uint32_t a, uint32_t dst) {
    rd(cb, a);
    copy_tile(cb, 0, dst);
}
inline void store(uint32_t cb, uint32_t a, uint32_t dst) {
    PACK((get_local_cb_interface(cb).fifo_wr_ptr = (B + a) >> 4));
    pack_tile<true>(dst, cb, 0);
}
inline void math_done() {
    tile_regs_commit();
    PACK((TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_CFG | p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO)));
}
inline void signal(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void await(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void packed() { signal(H_L1); await(H_L1); }  // what was packed so far may be unpacked
// matmul with the fidelity as an argument; in1's tiles side by side in DEST are `stride` tiles apart in L1
ONCE void mm_formats(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt, uint32_t kt, uint32_t stride) {
    UNPACK((since = now()));
    reconfig_full_operand<SrcOrder::Reverse>(in0, in1);
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, ct, rt, kt)));
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(in1, stride)));
    UNPACK((W32(B + STAMP_C)[14] += now() - since));
}
template <MathFidelity F>
inline void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt, uint32_t kt, uint32_t stride = 1) {
    mm_formats(in0, in1, transpose, ct, rt, kt, stride);
    MATH((llk_math_matmul_init<F, 0, true>(in0, in1, transpose, ct, rt)));
}
template <MathFidelity F>
inline void mm(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt, uint32_t steps, uint32_t kstride) {
    UNPACK(({ for (uint32_t k = 0; k < steps; ++k) llk_unpack_AB_matmul(in0, in1, i0 + k, i1 + k * kstride, ct, rt, kt); }));
    MATH((llk_math_matmul<F, 0, true>(dst, ct, rt, steps)));
}

// one normalised row of n tiles, raw at `raw`, to `out`; `valid` tokens, the others become 0
ONCE void normalise(bool Q, uint32_t raw, uint32_t out, uint32_t weights, uint32_t valid) {
    const uint32_t n = Q ? 32 : 16;
    begin(F32D);
    pack_reconfig_data_format(O32);
    for (uint32_t t = 0; t < n; t += 3) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 3; ++i) load(F32D, t + i < n ? raw + (t + i) * T32 : P_ZERO, i);
        math_done();
        SFPU(squares);
        pack_reconfig_l1_acc(t > 0);
        store(O32, P_ACC, 3);
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
    packed();
    tile_regs_acquire();
    load(F32D, P_ACC, 0);
    math_done();
    SFPU(inverse_rms, Q ? 1.0f / 1024 : 1.0f / 512, (int)valid);
    store(O32, P_ACC, 0);
    tile_regs_release();
    packed();
    pack_reconfig_data_format(O16);
    for (uint32_t t = 0; t < n; t += 2) {
        tile_regs_acquire();
        load(F32D, raw + t * T32, 0);
        load(F32D, raw + (t + 1) * T32, 1);
        load(F32D, weights + t / 8 * T32, 2);
        load(F32D, P_ACC, 3);
        math_done();
        if (Q) SFPU(scale_q, t % 8);
        else SFPU(scale_k, t % 8);
        store(O16, out + t * T16, 0);
        store(O16, out + (t + 1) * T16, 1);
        tile_regs_release();
    }
}

// sigmoid of the core's gates, four tiles per step; the packer writes bf16
struct Gates {
    uint32_t rows, r = 0, c = 0, n = 0;
    Gates(const Me& me) : rows(me.rows()) {}
    __attribute__((noinline)) bool step() {
        uint32_t src[4], k = 0;
        for (; r < rows && k < 4; ++c) {
            if (c == PK_COLS) { c = -1; ++r; continue; }
            if (W32(B + TILECOLS)[c] >> 8 == 0) src[k++] = P_IN + (r * PK_COLS + c) * T32;
        }
        if (!k) return false;
        begin(F32D);
        tile_regs_acquire();
        for (uint32_t i = 0; i < k; ++i) load(F32D, src[i], i);
        math_done();
        SFPU(sigmoid4);
        for (uint32_t i = 0; i < k; ++i) {
            WAITED(PACK, 12, cb_reserve_back(H_GATE, 1));
            store(O16, P_GN + (n++ % GSLOTS) * T16, i);
            cb_push_back(H_GATE, 1);
        }
        tile_regs_release();
        return true;
    }
};
// a tile row of one head's attention; exponentials, gates and values of two rows in turn
struct Row {
    uint32_t i, v, w0, nw, first, q, e, g, out;
    Row(const Me& me, Span a, uint32_t i, uint32_t v0) : i(i) {
        v = a.a + i + me.P, w0 = v > 16 ? v - 16 : 0, nw = v - w0 + 1, first = w0 - v0, q = P_Q + i * QROW;
        e = P_E + (i & 1) * 17 * T16, g = P_GATE + (i & 1) * OPAGE, out = P_OUT + (i & 1) * OPAGE;
    }
};
// exponentials of the window's tiles w .. w + 3
__attribute__((noinline)) void scores(const Row& o, uint32_t w) {
    const uint32_t n = umin(4, o.nw - w), s = o.first + w;
    mm_init<M2>(F16, F8, 0, n, 1, 6, 6);
    tile_regs_acquire();
    rd(F16, o.q);
    rd(F8, P_K);
    mm<M2>(F16, F8, 0, s * 6, 0, n, 1, 6, 6, 1);
    mm_init<M4>(F32S, F32S, 1, n, 1, 2, 2);  // keys lie as [tokens][values]
    UNPACK(({ for (uint32_t k = 0; k < 2; ++k) {
        get_local_cb_interface(F32S).fifo_rd_ptr = B >> 4;
        llk_unpack_AB_matmul(F32S, F32S, (o.q + 6 * T16) / T32 + k, P_KR / T32 + s * 2 + k, n, 1, 2);
    } }));
    MATH((llk_math_matmul<M4, 0, true>(0, n, 1, 2)));
    math_done();
    SFPU(exps, n, o.v >= 16 && w == 0 ? 0u : 99u, w + 4 >= o.nw ? n - 1 : 99u);
    for (uint32_t t = 0; t < n; ++t) store(O16, o.e + (w + t) * T16, t);
    tile_regs_release();
}
// gate / (sum of the exponentials + bias), in place of the gate
__attribute__((noinline)) void gates(const Row& o, float bias) {
    for (uint32_t d = 0; d < 8; d += 3) {
        if (d == 0) mm_init<M2>(F16, F16, 0, 1, 1, o.nw);
        tile_regs_acquire();
        if (d == 0) {
            UNPACK(({ get_local_cb_interface(F16).fifo_rd_ptr = B >> 4; for (uint32_t k = 0; k < o.nw; ++k) llk_unpack_AB_matmul(F16, F16, o.e / T16 + k, P_ONES / T16, 1, 1, o.nw); }));
            MATH((llk_math_matmul<M2, 0, true>(3, 1, 1, o.nw)));
        } else {
            begin(F32D);
            load(F32D, P_SUM, 3);
        }
        begin(F16);
        for (uint32_t t = 0; t < 3; ++t) load(F16, o.g + umin(d + t, 7) * T16, t);
        math_done();
        if (d == 0) SFPU(recips, bias);
        SFPU(gates3);
        for (uint32_t t = 0; t < 3 && d + t < 8; ++t) store(O16, o.g + (d + t) * T16, t);
        if (d == 0) {
            pack_reconfig_data_format(O32);
            store(O32, P_SUM, 3);
            pack_reconfig_data_format(O16);
            signal(H_L1);
        }
        tile_regs_release();
        if (d == 0) await(H_L1);
    }
}
// value tiles d and d + 1
__attribute__((noinline)) void values(const Row& o, uint32_t d) {
    if (d == 0) await(H_L1), cb_reserve_back(H_OUT, 1);  // the row's gates; place
    mm_init<M2>(F16, F16, 1, 2, 1, o.nw);
    tile_regs_acquire();
    UNPACK(({ get_local_cb_interface(F16).fifo_rd_ptr = B >> 4; for (uint32_t k = 0; k < o.nw; ++k) llk_unpack_AB_matmul(F16, F16, o.e / T16 + k, P_V / T16 + (o.first + k) * 8 + d, 2, 1, o.nw); }));
    MATH((llk_math_matmul<M2, 0, true>(0, 2, 1, o.nw)));
    begin(F16);
    load(F16, o.g + d * T16, 2);
    load(F16, o.g + (d + 1) * T16, 3);
    math_done();
    SFPU(times2);
    store(O16, o.out + d * T16, 0);
    store(O16, o.out + (d + 1) * T16, 1);
    tile_regs_release();
    if (d == 6) cb_push_back(H_OUT, 1), cb_pop_front(H_G, 1);
}

void kernel_main() {
    B = get_common_arg_val<uint32_t>(A_B);
    const Chunk ch = chunk(B, [] { ckernel::invalidate_data_cache(); });
    const uint32_t start = ch.start, len = ch.end - start;
    const Me me(get_arg_val<uint32_t>(0), start);
    compute_kernel_hw_startup<SrcOrder::Reverse>(F16, F8, O32);
    PACK((_llk_math_eltwise_unary_sfpu_init_once_(), ckernel::sfpu::constants()));
    stamp(0);
    if (me.owns_q() || me.n_k()) {
        pack_reconfig_data_format(O32);
        tile_regs_acquire();
        math_done();
        SFPU(zeros);
        store(O32, P_ZERO, 0);
        tile_regs_release();
        packed();
    }
    auto valid = [&](uint32_t r) { return r * 32 >= len ? 0u : umin(len - r * 32, 32); };
    // 1. norms, rope; some of the gates while the rows come together
    Gates gate(me);
    pack_reconfig_data_format(O16);
    for (uint32_t i = 0; i < GSLOTS / 4; ++i) gate.step();  // no more: the BRISC takes them after the rows
    if (me.owns_q()) {
        await(H_TASK);
        normalise(true, P_QRAW, P_QN, P_NW, valid(me.row0() + me.y));
        signal(H_DONE);
    }
    for (uint32_t i = 0; i < me.n_k(); ++i) {
        const uint32_t raw = P_KRAW + i * 18 * T32, out = P_LN + i * (LPAGE + KRPAGE);
        await(H_TASK);
        normalise(false, raw, out, P_NW + 4 * T32, valid(me.k_row(i)));
        for (uint32_t t = 0; t < 2; ++t) {
            tile_regs_acquire();
            load(F32D, raw + (16 + t) * T32, 0);
            load(F32D, P_ROPE + i * KRPAGE + t * T32, 1);
            load(F32D, P_ACC, 3);
            math_done();
            SFPU(rope_k);
            pack_reconfig_data_format(O16);
            store(O16, out + (16 + t) * T16, 0);
            store(O16, out + (18 + t) * T16, 1);
            pack_reconfig_data_format(O32);
            store(O32, out + LPAGE + t * T32, 2);
            tile_regs_release();
        }
        signal(H_DONE);
    }
    if (me.prior() >= 0) {
        await(H_TASK);
        begin(F16);
        pack_reconfig_data_format(O32);
        for (uint32_t t = 0; t < 2; ++t) {
            tile_regs_acquire();
            load(F16, P_PRIOR + (16 + t) * T16, 0);
            load(F16, P_PRIOR + (18 + t) * T16, 1);
            math_done();
            SFPU(join);
            store(O32, P_PRIOR + LPAGE + t * T32, 2);
            tile_regs_release();
        }
        signal(H_DONE);
    }
    stamp(1);
    // 2. passes
    for (uint32_t p = 0; p < PASSES; ++p) {
        if (!me.works(p)) {
            pack_reconfig_data_format(O16);
            while (gate.step());
            continue;
        }
        const Span a = me.att(), kv = me.kv();
        cb_wait_front(H_W, 1);
        if (p == 0) stamp(3);
        pack_reconfig_data_format(O16);
        for (uint32_t i = 0; i < a.n(); ++i) {
            WAITED(UNPACK, 10, cb_wait_front(H_QA, 1));
            const uint32_t in = P_QA + (i & 1) * QPAGE, out = P_Q + i * QROW;
            for (uint32_t d = 0; d < 8; d += d ? 2 : 4) {
                const uint32_t n = d ? 2 : 4;
                mm_init<M2>(F16, F8, 0, n, 1, 32);
                tile_regs_acquire();
                rd(F16, in);
                rd(F8, P_WQ);
                mm<M2>(F16, F8, 0, d, 0, n, 1, 32, 32, 8);
                if (d == 6) {
                    begin(F32D);
                    load(F32D, P_QROPE + (i & 1) * KRPAGE, 2);
                    load(F32D, P_QROPE + (i & 1) * KRPAGE + T32, 3);
                }
                math_done();
                if (d == 6) SFPU(rope_q);
                else if (d == 4) SFPU(plain_q2);
                else SFPU(plain_q4);
                if (d == 6) pack_reconfig_data_format(O32);
                for (uint32_t t = 0; t < n; ++t) store(d < 6 ? O16 : O32, out + (d < 6 ? (d + t) * T16 : 6 * T16 + t * T32), t);
                tile_regs_release();
                if (d == 6) pack_reconfig_data_format(O16);
                gate.step();
            }
            cb_pop_front(H_QA, 1);
        }
        cb_pop_front(H_W, 1);  // the weights of K and V may come; meanwhile the gates that are left
        if (p == 0) stamp(4);
        while (gate.step());
        if (p == 0) stamp(2);
        cb_wait_front(H_W, 1);
        for (uint32_t i = 0; i < kv.n(); ++i) {
            WAITED(UNPACK, 11, cb_wait_front(H_LAT, 1));
            WAITED(PACK, 13, cb_reserve_back(H_PROD, 1));
            const uint32_t in = P_LAT + (i & 1) * 16 * T16, out = P_PROD + (i % PRODS) * PROW;
            // [K 6 | V 8] rows of weights: 4 and 2 of K, then 4 and 4 of V
            for (uint32_t d = 0; d < 14; d += d == 4 ? 2 : 4) {
                const uint32_t n = d == 4 ? 2 : 4;
                if (d == 0 || d == 4 || d == 6) mm_init<M2>(F8, F16, 1, 1, n, 16);
                tile_regs_acquire();
                rd(F8, P_WKV);
                rd(F16, in);
                mm<M2>(F8, F16, d * 16, 0, 0, 1, n, 16, 16, 1);
                math_done();
                if (d >= 6 && ROUND_V) SFPU(round4);
                if (d == 0) pack_reconfig_data_format(O8);
                if (d == 6) pack_reconfig_data_format(O16);
                for (uint32_t t = 0; t < n; ++t) store(d < 6 ? O8 : O16, out + (d < 6 ? (d + t) * T8 : KROW + (d - 6 + t) * T16), t);
                tile_regs_release();
            }
            cb_pop_front(H_LAT, 1);
            cb_push_back(H_PROD, 1);
            if (p == 0 && i == 0) stamp(9);
        }
        cb_pop_front(H_W, 1);
        if (p == 0) stamp(5);
        if (!a.n()) continue;
        await(H_KR);
        await(H_KV);
        if (p == 0) stamp(6);
        // A tile of ones: its product with the exponentials is their row sum in every column. The tile loaded first is only there to make the
        // math and pack threads wait for the unpacker, which waits for the window: a group without rows of K and V has nothing else to
        // hold them back, and packed the ones where weights were still arriving.
        begin(F16);
        tile_regs_acquire();
        load(F16, P_V, 0);
        math_done();
        SFPU(ones);
        pack_reconfig_data_format(O16);
        store(O16, P_ONES, 0);
        tile_regs_release();
        packed();
        const uint32_t v0 = me.first(me.gi());
        // A row's scores wait for the SFPU, the row before it has its values left, which wait for the FPU: one step of each in turn.
        uint32_t left = 8;  // the next value tile of row i - 1
        for (uint32_t i = 0; i <= a.n(); ++i) {
            const Row now(me, a, i, v0), old(me, a, i - 1, v0);
            if (i < a.n()) {
                for (uint32_t w = 0; w < now.nw; w += 4) {
                    scores(now, w);
                    if (left < 8) values(old, left), left += 2;
                }
                signal(H_L1);
            }
            while (left < 8) values(old, left), left += 2;
            if (i == a.n()) break;
            cb_wait_front(H_G, 1);
            await(H_L1);
            gates(now, __builtin_bit_cast(float, (uint32_t)W32(B + SINK)[me.head(p)]));
            signal(H_L1);
            left = 0;
        }
        if (p == 0) stamp(7);
    }
    PACK((ckernel::tensix_sync(), W32(B + STAMP_C)[8] = now()));
}
