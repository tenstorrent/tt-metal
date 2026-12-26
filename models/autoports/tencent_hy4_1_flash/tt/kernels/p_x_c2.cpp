// Worker core, compute: per task tilize the gathered inputs, then for each of the expert's 8 slices and each 32 tokens
//   gate|up [32 x 1536] @ [1536 x 96], y = silu(min(gate, 10)) clamp(up) weight, y [2 x 16 x 48] @ [48 x 1536] added to the task's sum
// (the math of x_compute.cpp), then untilize the sums.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "p_llk.hpp"
#include "p_x.hpp"

constexpr uint32_t XRM = 0, X32 = 1, WGU = 2, OUT32 = 5, RMO = 7, WDN = 9, Y = 10;
constexpr uint32_t GU = 144 * 576, BLOCK = 12 * 288, CAPT = PCAP / 32 * 48, BLK = 48 * 2048;

inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(X32, WGU, OUT32);
    PACK((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::silu_glu_init)));
    [[maybe_unused]] uint32_t starved = 0, first = 0, q = 0;
    // unpack thread, cycles: 0 no task or no inputs yet, 1 tilize, 2 slices with their weights there, 3 output of a task; units done
    [[maybe_unused]] uint32_t ph[4] = {0, 0, 0, 0}, nunits = 0, mark = now();
#define PHASE(i) UNPACK((ph[i] += now() - mark, mark = now()))
    for (uint32_t t = 0;; ++t) {
        volatile uint32_t* h = hdr(B, t);
        do invalidate_l1_cache();  // at least once: the task's weights behind this word are read too
        while (h[0] != t + 1);
        const uint32_t units = h[1], blocks = (units + 1) / 2;
        if (units == 0) break;
        nunits += blocks;
        reconfig_full_operand_srca(XRM);
        pack_reconfig_data_format<true>(X32);
        fast_tilize_init(XRM, 48, X32);
        cb_reserve_back(X32, CAPT);
        PHASE(1);
        for (uint32_t b = 0; b < blocks; ++b) {
            cb_wait_front(XRM, 48);
            PHASE(0);
            fast_tilize_block(XRM, 48, X32, 0, b * 48);
            cb_pop_front(XRM, 48);
            PHASE(1);
        }
        cb_push_back(X32, CAPT);
        fast_tilize_uninit(XRM, X32, 48);
        cb_wait_front(X32, CAPT);
        PHASE(1);
        cb_reserve_back(OUT32, CAPT);
        [[maybe_unused]] uint32_t x = 0, out = 0;
        UNPACK((x = get_local_cb_interface(X32).fifo_rd_ptr));
        PACK((out = get_local_cb_interface(OUT32).fifo_wr_ptr));

        for (uint32_t s = 0; s < 8; ++s, ++q) {
            [[maybe_unused]] const uint32_t slot = B + PRING + (q % PSLOTS) * EXPERT;
#ifdef TRISC_UNPACK
            const uint32_t t0 = now();
            while (*W32(B + FLAGS + (q % PSLOTS) * 16) != q + 1) invalidate_l1_cache();
            if (q) starved += now() - t0; else first = now();
            mark = now();
#endif
            auto gate_up = [&](uint32_t u) {
                const uint32_t halves = 2 * u + 1 < units ? 2 : 1;
                reconfig_full_operand<SrcOrder::Reverse>(X32, WGU);
                UNPACK((llk_unpack_AB_matmul_init(X32, WGU, 0, 3, 1, 48)));
                MATH((llk_math_matmul_init<MathFidelity::HiFi2>(X32, WGU, 0, 3, 1), xp::phases_0_2()));
                UNPACK((get_local_cb_interface(X32).fifo_rd_ptr = x + (u * BLK >> 4)));
                tile_regs_acquire();
                for (uint32_t k = 0; k < 48; ++k) {
                    UNPACK((get_local_cb_interface(WGU).fifo_rd_ptr = (slot + k * 3 * 576) >> 4));
                    UNPACK((llk_unpack_AB_matmul(X32, WGU, k, 0, 3, 1, 48)));
                    MATH((llk_math_matmul<MathFidelity::HiFi2>(0, 3, 1)));
                }
                tile_regs_commit();
#ifdef TRISC_PACK
                TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_CFG | p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
                TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
                sfpu::p_activation_half<false>(W32((uint32_t)h + H_W) + u * 32);
                if (halves == 2) sfpu::p_activation_half<true>(W32((uint32_t)h + H_W) + u * 32 + 16);
                TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
                cb_reserve_back(Y, 2);
                pack_reconfig_l1_acc(0);
                PACK((get_local_cb_interface(OUT32).fifo_wr_ptr = get_local_cb_interface(Y).fifo_wr_ptr));
                pack_tile<true>(3, OUT32, 0);
                if (halves == 2) pack_tile<true>(0, OUT32, 1);
                tile_regs_release();
                cb_push_back(Y, 2);
            };
            auto down = [&](uint32_t u) {
                const uint32_t halves = 2 * u + 1 < units ? 2 : 1;
                pack_reconfig_l1_acc(s > 0);
                PACK((get_local_cb_interface(OUT32).fifo_wr_ptr = out + (u * BLK >> 4)));
                reconfig_full_operand<SrcOrder::Reverse>(Y, WDN);
                UNPACK((xp::down_init()));
                MATH((xp::down_init<16>()));
                cb_wait_front(Y, 2);
                for (uint32_t b = 0; b < 12; ++b) {
                    tile_regs_acquire();
                    for (uint32_t half = 0; half < halves; ++half) {
                        UNPACK((xp::down_block(get_local_cb_interface(Y).fifo_rd_ptr + half * (2048 >> 4) - 1, ((slot + GU + b * BLOCK) >> 4) - 1)));
                        MATH((xp::down_half(half)));
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t c = 0; c < 4; ++c) pack_tile<true>(c, OUT32, b * 4 + c);
                    tile_regs_release();
                }
                cb_pop_front(Y, 2);
            };
            // the next unit's gate|up runs while this unit's activation is computed and packed
            gate_up(0);
            for (uint32_t u = 0; u < blocks; ++u) {
                if (u + 1 < blocks) gate_up(u + 1);
                down(u);
            }
#ifdef TRISC_UNPACK
            ckernel::tensix_sync();
            *W32(B + C_FREED) = q + 1;
            PHASE(2);
#endif
        }
        pack_reconfig_l1_acc(0);
        UNPACK((get_local_cb_interface(X32).fifo_rd_ptr = x));
        PACK((get_local_cb_interface(OUT32).fifo_wr_ptr = out));
        cb_pop_front(X32, CAPT);
        cb_push_back(OUT32, CAPT);
        cb_wait_front(OUT32, CAPT);
        reconfig_full_operand_srca(OUT32);
        pack_untilize_init<4, 48>(OUT32, RMO);
        for (uint32_t b = 0; b < blocks; ++b) {
            cb_reserve_back(RMO, 48);
            for (uint32_t c = 0; c < 12; ++c) {
                pack_untilize_block<4, 48>(OUT32, 1, RMO, c);
                UNPACK((get_local_cb_interface(OUT32).fifo_rd_ptr += 4 * 2048 >> 4));
            }
            cb_push_back(RMO, 48);
        }
        UNPACK((get_local_cb_interface(OUT32).fifo_rd_ptr -= blocks * BLK >> 4));
        pack_untilize_uninit(RMO);
        cb_pop_front(OUT32, CAPT);
        PHASE(3);
    }
#ifdef TRISC_UNPACK
    W32(B + STAMPS)[10] = first;
    W32(B + STAMPS)[11] = starved;
    W32(B + STAMPS)[12] = now();
    for (uint32_t i = 0; i < 4; ++i) W32(B + STAMPS)[28 + i] = ph[i];
    W32(B + STAMPS)[32] = nunits;
#endif
}
