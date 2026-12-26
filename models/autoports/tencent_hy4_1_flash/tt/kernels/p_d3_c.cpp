// Prefill sparse attention, stage 3a, head core, compute. See p_d3.hpp. F16 and G16 are the same format: a matmul of two bf16
// operands needs two read pointers.
#include "p_d3_llk.hpp"
#if defined(P_CNT) && defined(TRISC_UNPACK)
#include "perf_counters/inventory.h"
#include "perf_counters/registers.h"
#include "perf_counters/hw.h"
#define HW(...) __VA_ARGS__
#else
#define HW(...)
#endif
void kernel_main() {
    B = get_common_arg_val<uint32_t>(A_B);
    const Role me(get_arg_val<uint32_t>(0));
    const uint32_t rows = rows_of(me.set());
    if (!rows) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(F16, F8, O32);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    // The unpack thread's clock is that of all three, as every phase ends when the packer is done (packed()): 0 start and first weights,
    // 1 waiting for a query's inputs, 2 q, 3 qv with the wait for the last weights, 4 waiting for halves, 5 scores and exponentials,
    // 6 sums over the latents, 7 values. The hardware's counters run over the same time and are read behind it
    UNPACK(Clock clock(B, 2);)
    HW(using namespace llk::perf; constexpr Bank banks[4] = {Bank::FPU, Bank::TDMA_UNPACK, Bank::TDMA_PACK, Bank::INSTRN_THREAD};
       for (Bank b : banks) configure(bank_regs(b)), start(bank_regs(b));)
    await(H_W);
    stamp(0);
    UNPACK((clock(0)));
    constexpr uint32_t G16 = 12, WQ = P_W, WK = P_W + 16 * WPAGE, WV = P_W + 22 * WPAGE;
    uint32_t N = 0;  // halves so far
    for (uint32_t i = 0; i < rows; ++i) {
        // q: [32 inputs][8 outputs]; 6 plain tiles, 2 rotary ones behind the 16 of qv
        cb_wait_front(H_Q, 1);
        UNPACK((clock(1)));
        pack_reconfig_data_format(O16);
        for (uint32_t d = 0; d < 8; d += 2) {
            mm_init<M3>(F16, F8, 0, 2, 32, 1);
            tile_regs_acquire();
            mm<M3>(F16, F8, P_QN, WQ, d, 2, 32, 8);
            begin(F32D);
            if (d == 6) {
                load(F32D, P_ROPE, 2);
                load(F32D, P_ROPE + T32, 3);
                SFPU(turn2, 0, VectorMode::RC_custom);
            } else {
                SFPU(round_n, 0, VectorMode::RC_custom, 2);
            }
            math_done();
            const uint32_t out = d == 6 ? P_QV + 16 * T16 : P_Q + d * T16;
            store(O16, out, 0);
            store(O16, out + T16, 1);
            tile_regs_release();
        }
        cb_pop_front(H_Q, 1);
        packed();
        UNPACK((clock(2)));
        if (i == 0) await(H_W);  // the weights of keys and values
        for (uint32_t d = 0; d < 16; d += 4) {
            mm_init<M4>(F16, F8, 0, 4, 6, 1);
            tile_regs_acquire();
            mm<M4>(F16, F8, P_Q, WK, d, 4, 6, 16);
            SFPU(round_n, 0, VectorMode::RC_custom, 4);
            math_done();
            for (uint32_t t = 0; t < 4; ++t) store(O16, P_QV + (d + t) * T16, t);
            tile_regs_release();
        }
        packed();
        if (i == 0) stamp(1);
        UNPACK((clock(3)));
        cb_wait_front(H_HALF, 1);
        do { ckernel::invalidate_data_cache(); } while ((int32_t)(W32(B + F_ROW + (i & 1) * 16)[0] - (i + 1)) < 0);
        const uint32_t blocks = W32(B + F_ROW + (i & 1) * 16)[1];
        UNPACK((clock(4)));
        if (i == 0) stamp(2);
        for (uint32_t b = 0; b < blocks; b += HALF) {
            const uint32_t n = umin(HALF, blocks - b), ring = P_RING + (N++ & 1) * HALF * BLOCK;
            cb_wait_front(H_HALF, 1);
            UNPACK((clock(4)));
            pack_reconfig_data_format(O16);
            for (uint32_t c = 0; c < n; c += 2) {
                const uint32_t ct = umin(2, n - c);
                mm_init<M4>(F16, G16, 1, ct, 18, BT);
                tile_regs_acquire();
                MATH((ckernel::sfpu::exp_constants()));
                mm<M4>(F16, G16, P_QV, ring + c * BLOCK, 0, ct, 18, 1);
                begin(F16);
                for (uint32_t t = 0; t < 2; ++t) load(F16, ring + umin(c + t, n - 1) * BLOCK + 18 * T16, 2 + t);
                SFPU(expmask, 0, VectorMode::RC_custom);
                math_done();
                for (uint32_t t = 0; t < ct; ++t) store(O16, P_E + (c + t) * T16, t);
                tile_regs_release();
            }
            packed();
            UNPACK((clock(5)));
            pack_reconfig_data_format(O32);
            pack_reconfig_l1_acc(b > 0);
            for (uint32_t d = 0; d < 17; d += 4) {  // 16 latents, then the sums of the exponentials
                const uint32_t ct = d < 16 ? 4 : 1;
                mm_init<M4>(F16, G16, 0, ct, n, 1);
                tile_regs_acquire();
                mm<M4>(F16, G16, P_E, d < 16 ? ring : P_ONES, d < 16 ? d : 0, ct, n, d < 16 ? BT : 0);
                math_done();
                for (uint32_t t = 0; t < ct; ++t) store(O32, P_N + (d + t) * T32, t);
                tile_regs_release();
            }
            pack_reconfig_l1_acc(0);
            packed();
            UNPACK((clock(6)));
            cb_pop_front(H_HALF, 1);
        }
        // values: [16 latents][8 outputs]
        const uint32_t out = P_PART + i * PART;
        pack_reconfig_data_format(O16);
        for (uint32_t d = 0; d < 8; d += 4) {
            mm_init<M4>(F32S, F8, 0, 4, 16, 1);
            tile_regs_acquire();
            mm<M4>(F32S, F8, P_N, WV, d, 4, 16, 8);
            SFPU(round_n, 0, VectorMode::RC_custom, 4);
            math_done();
            for (uint32_t t = 0; t < 4; ++t) store(O16, out + (d + t) * T16, t);
            tile_regs_release();
        }
        begin(F32D);
        tile_regs_acquire();
        load(F32D, P_N + 16 * T32, 0);
        SFPU(round_n, 0, VectorMode::RC_custom, 1);
        math_done();
        store(O16, out + 8 * T16, 0);
        tile_regs_release();
        packed();
        UNPACK((clock(7)));
    }
    stamp(3);
    UNPACK((clock.end(7)));
    HW({
        volatile uint32_t* to = W32(B + P_CNT + 5 * 128);
        for (Bank b : banks) stop(bank_regs(b));
        for (Bank b : banks) {
            const Table t = table_for(b, 0);
            *to++ = read_ref(bank_regs(b));
            for (std::size_t i = 0; i < t.size; ++i) (void)select<0>(bank_regs(b), t.data[i].second), *to++ = read_count(bank_regs(b));
        }
    })
}
