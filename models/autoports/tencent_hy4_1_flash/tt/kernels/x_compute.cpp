// W core, compute: this core's routed experts, multiplied in place in the weight ring. Per expert:
//   gate|up  [b x 1536] @ [1536 x 96] into DEST; the pack thread's SFPU makes y = silu(min(gate, 10)) clamp(up) weight
//   down     y [b x 48] @ [48 x 1536], added to the partial sum in L1 by the packer (the first expert overwrites it)
// so the weights of the users are in before `down` and nothing else is summed. y is packed in the output's format and
// shape: three packs, each overwriting the one before from its second face on, leave the three y tiles contiguous.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "x_llk.h"

constexpr uint32_t BURST = 16384, SYNC = get_compile_time_arg_val(0), SLOTS = get_compile_time_arg_val(1), B = get_compile_time_arg_val(2);
constexpr bool STAGES = get_compile_time_arg_val(3);  // measure: start an expert only when all of it has landed, stamp its stages
constexpr uint32_t RING = SLOTS * BURST, BURSTS = 8, GU = 144 * 576, ROW = 3 * 576, BLOCK = 12 * 288;
// CBs shared with w_compute.cpp: bfp4 32x32 weights, bf16 [b x 32] input, fp32 [b x 32] output. Own: bfp4 half tiles, y
constexpr uint32_t WGU = 2, X = 4, OUT = 6, WDN = 9, Y = 10;

inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

uint32_t slot;                  // ring slot of the expert's first burst
uint32_t have, freed, starved;  // bursts of the expert waited for and given back; cycles spent waiting

inline void need(uint32_t end) {
    const uint32_t n = (end + BURST - 1) / BURST;
    if (n > have) {
#ifdef TRISC_UNPACK
        const uint32_t t = now();
        cb_wait_front(SYNC, n - freed);
        starved += now() - t;
#endif
        have = n;
    }
}
inline void done(uint32_t end) {
    const uint32_t n = end / BURST;
    if (n > freed) {
        cb_pop_front(SYNC, n - freed);
        freed = n;
    }
}
inline uint32_t at(uint32_t ring, uint32_t off) {
    const uint32_t a = slot * BURST + off;
    return ring + (a >= RING ? a - RING : a);
}

void kernel_main() {
    const uint32_t ring = get_common_arg_val<uint32_t>(0), rounds = get_common_arg_val<uint32_t>(1);
    const uint32_t x_base = get_common_arg_val<uint32_t>(2), x_step = get_common_arg_val<uint32_t>(3);
    const uint32_t out_base = get_common_arg_val<uint32_t>(4), out_step = get_common_arg_val<uint32_t>(5);
    const uint32_t meta_base = get_common_arg_val<uint32_t>(6), meta_step = get_common_arg_val<uint32_t>(7);
    [[maybe_unused]] const uint32_t flags = get_common_arg_val<uint32_t>(8), res_base = get_common_arg_val<uint32_t>(9);
    slot = get_common_arg_val<uint32_t>(10);
    compute_kernel_hw_startup<SrcOrder::Reverse>(X, WGU, OUT);
    PACK((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::silu_glu_init)));

    for (uint32_t round = 0; round < rounds; ++round) {
        [[maybe_unused]] volatile uint32_t* res = reinterpret_cast<volatile uint32_t*>(res_base + round * 128);
        volatile uint32_t* meta = reinterpret_cast<volatile uint32_t*>(meta_base + round * meta_step);
        [[maybe_unused]] const uint32_t x = (x_base + round * x_step) >> 4, out = (out_base + round * out_step) >> 4;
        uint32_t n = 1;  // experts of this core, known when the first gate|up is under way
        starved = 0;
        for (uint32_t e = 0; e < n; ++e) {
            have = freed = 0;
            if constexpr (STAGES) {
                need(GU + 12 * BLOCK);
                UNPACK((res[9] = now()));
            }
            reconfig_full_operand<SrcOrder::Reverse>(X, WGU);
            // the fidelity is named here: the static stream's kernel is built for HiFi4, too slow for these tiles
            UNPACK((llk_unpack_AB_matmul_init(X, WGU, 0, 3, 1, 48)));
            MATH((llk_math_matmul_init<MathFidelity::HiFi2>(X, WGU, 0, 3, 1), xp::phases_0_2()));
            UNPACK((get_local_cb_interface(X).fifo_rd_ptr = x));
            tile_regs_acquire();
            for (uint32_t k = 0; k < 48; ++k) {
                need((k + 1) * ROW);
                UNPACK((get_local_cb_interface(WGU).fifo_rd_ptr = at(ring, k * ROW) >> 4));
                UNPACK((llk_unpack_AB_matmul(X, WGU, k, 0, 3, 1, 48)));
                MATH((llk_math_matmul<MathFidelity::HiFi2>(0, 3, 1)));
                done((k + 1) * ROW);
            }
            tile_regs_commit();
            if constexpr (STAGES) MATH((ckernel::tensix_sync(), res[10] = now()));
            if (e == 0) {
                while (meta[0] < round + 1) invalidate_l1_cache();
                invalidate_l1_cache();
                n = meta[1];
            }
#ifdef TRISC_PACK
            TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_CFG | p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
            TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
            sfpu::x_activation<B>(meta + 4 + e * B);
            TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
            cb_reserve_back(Y, 1);
            pack_reconfig_l1_acc(0);
            for (uint32_t j = 0; j < 3; ++j) {
                PACK((get_local_cb_interface(OUT).fifo_wr_ptr = get_local_cb_interface(Y).fifo_wr_ptr + j * (1024 >> 4)));
                pack_tile<true>(j, OUT, 0);
            }
            tile_regs_release();
            cb_push_back(Y, 1);
            if constexpr (STAGES) PACK((ckernel::tensix_sync(), res[11] = now()));
            pack_reconfig_l1_acc(e > 0);
            PACK((get_local_cb_interface(OUT).fifo_wr_ptr = out));

            reconfig_full_operand<SrcOrder::Reverse>(Y, WDN);
            UNPACK((xp::down_init()));
            MATH((xp::down_init<B>()));
            cb_wait_front(Y, 1);
            for (uint32_t b = 0; b < 12; ++b) {
                need(GU + (b + 1) * BLOCK);
                tile_regs_acquire();
                UNPACK((xp::down_block(get_local_cb_interface(Y).fifo_rd_ptr - 1, (at(ring, GU + b * BLOCK) >> 4) - 1)));
                MATH((xp::down_block()));
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < 4; ++c) pack_tile<true>(c, OUT, b * 4 + c);
                tile_regs_release();
                done(GU + (b + 1) * BLOCK);
            }
            cb_pop_front(Y, 1);
            cb_pop_front(SYNC, BURSTS - freed);
            slot += BURSTS;
            if (slot >= SLOTS) slot -= SLOTS;
        }
        pack_reconfig_l1_acc(0);
        UNPACK((res[8] = starved));
#ifdef TRISC_PACK
        ckernel::tensix_sync();
        res[7] = now();
        *reinterpret_cast<volatile uint32_t*>(flags + 32) = round + 1;
#endif
    }
}
