// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fast compute for ct2_act_mul (BF16 or BFP8):
//   mode == 0: out = silu(a) * b              (stock silu_tile, 2 tensors)
//   mode == 1: out = a * sigmoid(b)           (stock sigmoid_tile, 2 tensors)
//   mode == 2: out = (a * b) * fast_sig(a)    (FPU a*b + fused SFPU sig(a)*ab, 2 tensors)
//   mode == 3: out = a * fast_sig(b)          (single fused SFPU pass, 2 tensors)
//   mode == 4: out = (a * b) * fast_sig(a)    (FPU a*b + fused SFPU sig(a)*ab, 1-tensor split width)
//   mode == 5: out = a * fast_sig(b)          (single fused SFPU pass, 1-tensor split width)
//   mode == 6: out = a * silu(b)              (stock silu_tile, 1-tensor split width [up, gate])
//   mode == 7: out = (a * b) * fast_sig(b)    (FPU a*b + fused SFPU sig(b)*ab, 1-tensor split width)

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_hw_startup.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void ct2_fast_sigmoid_init() {
    // Scaled-by-0.5 3-segment LUT covering |x| in [0,2), [2,4), [4,inf) (max err ~0.015)
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut8si(0.3828125f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut8si(0.1015625f, 0.28125f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut8si(0.0f, 0.4921875f);
}

// Compute dst_out = dst_in1 * fast_sig(dst_in0)  (2-way interleaved to hide Blackhole SFPU RAW latency!)
template <int ITERATIONS = 8>
inline void calculate_ct2_fast_sig_mul(const uint dst_in0, const uint dst_in1, const uint dst_out) {
    constexpr uint dst_tile_size_sfpi = 32;
    const uint off0 = dst_in0 * dst_tile_size_sfpi;
    const uint off1 = dst_in1 * dst_tile_size_sfpi;
    const uint off_out = dst_out * dst_tile_size_sfpi;
    sfpi::vLut8si si0 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut8si si1 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut8si si2 = sfpi::l_reg[sfpi::LRegs::LReg2];
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[off0];
        sfpi::vFloat x1 = sfpi::dst_reg[off0 + 1];
        sfpi::vFloat v0 = x0 * 0.5f;
        sfpi::vFloat v1 = x1 * 0.5f;
        sfpi::vFloat l0 = sfpi::lut(v0, si0, si1, si2);
        sfpi::vFloat y0 = sfpi::dst_reg[off1];
        sfpi::vFloat s0 = l0 + 0.5f;
        sfpi::vFloat l1 = sfpi::lut(v1, si0, si1, si2);
        sfpi::vFloat y1 = sfpi::dst_reg[off1 + 1];
        sfpi::vFloat s1 = l1 + 0.5f;
        sfpi::dst_reg[off_out] = y0 * s0;
        sfpi::dst_reg[off_out + 1] = y1 * s1;
        sfpi::dst_reg += 2;
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = si0;
    sfpi::l_reg[sfpi::LRegs::LReg1] = si1;
    sfpi::l_reg[sfpi::LRegs::LReg2] = si2;
}

// Compute dst_out = (dst_in0 * dst_in1) * fast_sig(dst_in0) in ONE fused SFPU pass (zero mul_init/copy_init switching!)
template <int ITERATIONS = 8>
inline void calculate_ct2_fast_silu_mul(const uint dst_in0, const uint dst_in1, const uint dst_out) {
    constexpr uint dst_tile_size_sfpi = 32;
    const uint off0 = dst_in0 * dst_tile_size_sfpi;
    const uint off1 = dst_in1 * dst_tile_size_sfpi;
    const uint off_out = dst_out * dst_tile_size_sfpi;
    sfpi::vLut8si si0 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut8si si1 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut8si si2 = sfpi::l_reg[sfpi::LRegs::LReg2];
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[off0];
        sfpi::vFloat y = sfpi::dst_reg[off1];
        sfpi::vFloat xh = x * 0.5f;
        sfpi::vFloat sx = x * sfpi::lut(xh, si0, si1, si2) + xh;
        sfpi::dst_reg[off_out] = sx * y;
        sfpi::dst_reg++;
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = si0;
    sfpi::l_reg[sfpi::LRegs::LReg1] = si1;
    sfpi::l_reg[sfpi::LRegs::LReg2] = si2;
}
}  // namespace ckernel::sfpu
#endif

FORCE_INLINE void fast_sig_mul_tile_init() {
    MATH(llk_math_eltwise_binary_sfpu_init<SfpuType::sigmoid>(sfpu::ct2_fast_sigmoid_init));
}

FORCE_INLINE void fast_sig_mul_tile(uint32_t idst_sig_arg, uint32_t idst_mul_arg, uint32_t idst_out) {
    MATH(SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        false,
        calculate_ct2_fast_sig_mul,
        (8),
        idst_sig_arg,
        idst_mul_arg,
        idst_out,
        VectorMode::RC));
}

FORCE_INLINE void fast_silu_mul_tile(uint32_t idst_a, uint32_t idst_b, uint32_t idst_out) {
    MATH(SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        false,
        calculate_ct2_fast_silu_mul,
        (8),
        idst_a,
        idst_b,
        idst_out,
        VectorMode::RC));
}

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_a   = tt::CBIndex::c_0;
    constexpr uint32_t cb_b   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup(cb_a, cb_b, cb_out);

    if constexpr (MODE == 2 || MODE == 4 || MODE == 7) {
        // FPU computes dst[4+i] = a * b (using both unpackers in parallel!),
        // copy_tile puts sig-arg (a for mode 2/4, b for mode 7) into dst[i],
        // SFPU computes dst[i] = dst[4+i] * fast_sig(dst[i]) (1 fewer SFPU mul per element!).
        constexpr uint32_t cb_sig = (MODE == 7) ? cb_b : cb_a;
        fast_sig_mul_tile_init();

        uint32_t rem = num_tiles;
        while (rem > 0) {
            uint32_t blk = (rem >= 4) ? 4 : rem;
            cb_wait_front(cb_a, blk);
            cb_wait_front(cb_b, blk);
            tile_regs_acquire();
            mul_init(cb_a, cb_b, false);
            for (uint32_t i = 0; i < blk; ++i) {
                mul_tiles(cb_a, cb_b, i, i, 4 + i);
            }
            copy_init(cb_sig);
            for (uint32_t i = 0; i < blk; ++i) {
                copy_tile(cb_sig, i, i);
            }
            for (uint32_t i = 0; i < blk; ++i) {
                fast_sig_mul_tile(i, 4 + i, i);
            }
            tile_regs_commit();
            cb_pop_front(cb_a, blk);
            cb_pop_front(cb_b, blk);

            cb_reserve_back(cb_out, blk);
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, blk);
            rem -= blk;
        }
    } else if constexpr (MODE == 3 || MODE == 5 || MODE == 8 || MODE == 9) {
        // Hoist ALL inits ONCE outside loop (zero mul_init/copy_init switching!)
        copy_init(cb_a);
        fast_sig_mul_tile_init();

        uint32_t rem = num_tiles;
        while (rem > 0) {
            uint32_t blk = (rem >= 4) ? 4 : rem;
            cb_wait_front(cb_a, blk);
            cb_wait_front(cb_b, blk);
            tile_regs_acquire();
            for (uint32_t i = 0; i < blk; ++i) {
                copy_tile(cb_a, i, i);
                copy_tile(cb_b, i, 4 + i);
            }
            for (uint32_t i = 0; i < blk; ++i) {
                if constexpr (MODE == 8) {
                    fast_silu_mul_tile(i, 4 + i, i);
                } else {
                    fast_sig_mul_tile(4 + i, i, i);
                }
            }
            tile_regs_commit();
            cb_pop_front(cb_a, blk);
            cb_pop_front(cb_b, blk);

            cb_reserve_back(cb_out, blk);
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, blk);
            rem -= blk;
        }
    } else {
        uint32_t rem = num_tiles;
        while (rem > 0) {
            uint32_t blk = (rem >= 4) ? 4 : rem;
            cb_wait_front(cb_a, blk);
            cb_wait_front(cb_b, blk);
            tile_regs_acquire();
            copy_init(cb_a);
            for (uint32_t i = 0; i < blk; ++i) {
                copy_tile(cb_a, i, i);
                copy_tile(cb_b, i, 4 + i);
            }
            if constexpr (MODE == 0) {
                silu_tile_init();
                for (uint32_t i = 0; i < blk; ++i) {
                    silu_tile(i);
                }
            } else if constexpr (MODE == 6) {
                silu_tile_init();
                for (uint32_t i = 0; i < blk; ++i) {
                    silu_tile(4 + i);
                }
            } else {
                sigmoid_tile_init<false>();
                for (uint32_t i = 0; i < blk; ++i) {
                    sigmoid_tile<VectorMode::RC, false>(4 + i);
                }
            }
            mul_binary_tile_init();
            for (uint32_t i = 0; i < blk; ++i) {
                mul_binary_tile(i, 4 + i, i);
            }
            tile_regs_commit();
            cb_pop_front(cb_a, blk);
            cb_pop_front(cb_b, blk);

            cb_reserve_back(cb_out, blk);
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, blk);
            rem -= blk;
        }
    }
}
