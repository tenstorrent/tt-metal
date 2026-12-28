// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// A Blackhole tile spans four faces of eight SFPU vectors. Walk the
// same vector of all three channels together in FP32 DEST.
constexpr uint32_t vectors_per_tile = 32;

// Round each product to FP32. Contracting the multiply and add changes BF16 ties in the writer.
inline sfpi::vFloat mul_rounded(sfpi::vFloat a, sfpi::vFloat b) {
    return __builtin_rvtt_sfpmul(a.get(), b.get(), SFPMAD_MOD1_OFFSET_NONE);
}

inline sfpi::vFloat add_rounded(sfpi::vFloat a, sfpi::vFloat b) {
    sfpi::vFloat one = 1.0f;
    return __builtin_rvtt_sfpmad(a.get(), one.get(), b.get(), SFPMAD_MOD1_OFFSET_NONE);
}

template <uint32_t Output>
inline void residual_read(uint32_t a, uint32_t b, uint32_t c) {
    const sfpi::vFloat f0 = __builtin_bit_cast(float, a);
    const sfpi::vFloat f1 = __builtin_bit_cast(float, b);
    const sfpi::vFloat f2 = __builtin_bit_cast(float, c);
    for (int i = 0; i < 8; ++i) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat y = sfpi::dst_reg[vectors_per_tile];
        const sfpi::vFloat z = sfpi::dst_reg[2 * vectors_per_tile];
        sfpi::dst_reg[Output * vectors_per_tile] =
            add_rounded(add_rounded(mul_rounded(x, f0), mul_rounded(y, f1)), mul_rounded(z, f2));
        sfpi::dst_reg++;
    }
}

template <uint32_t Output>
inline void residual_write(uint32_t keep, uint32_t add) {
    const sfpi::vFloat retention = __builtin_bit_cast(float, keep);
    const sfpi::vFloat write = __builtin_bit_cast(float, add);
    for (int i = 0; i < 8; ++i) {
        const sfpi::vFloat x = sfpi::dst_reg[Output * vectors_per_tile];
        const sfpi::vFloat update = sfpi::dst_reg[3 * vectors_per_tile];
        sfpi::dst_reg[Output * vectors_per_tile] = add_rounded(mul_rounded(x, retention), mul_rounded(update, write));
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    const uint32_t count = get_arg(args::count);
    constexpr bool write_update = get_arg(args::write_update);
    constexpr bool extra_read = get_arg(args::extra_read);
    constexpr uint32_t inputs = 3 + write_update;
    constexpr uint32_t outputs = (write_update ? 3 : 1) + extra_read;
    static_assert(compute_kernel_lib::DEST_AUTO_LIMIT >= 4);
    [[maybe_unused]] const auto coeff = get_arg(args::coefficients);
    DataflowBuffer src(dfb::src);
    DataflowBuffer dst(dfb::dst);
    compute_kernel_hw_startup(dfb::src, dfb::dst);
    copy_init(dfb::src);
    binop_with_scalar_tile_init();
    // A dual read needs all three sources intact until the second sum.
    constexpr uint32_t first_output = !write_update && extra_read ? 3 : 0;
    constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
    typecast_tile_init<f32, bf16>();
    for (uint32_t i = 0; i < count; ++i) {
        src.wait_front(inputs);
        tile_regs_acquire();
        copy_tile(dfb::src, 0, 0);
        copy_tile(dfb::src, 1, 1);
        copy_tile(dfb::src, 2, 2);
        if constexpr (write_update) {
            // The update stays in tile 3 while each stream receives a different scale.
            copy_tile(dfb::src, 3, 3);
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, residual_write, (0), 0, VectorMode::RC, coeff[0], coeff[3])));
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, residual_write, (1), 0, VectorMode::RC, coeff[1], coeff[4])));
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, residual_write, (2), 0, VectorMode::RC, coeff[2], coeff[5])));
        } else if constexpr (extra_read) {
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                residual_read,
                (first_output),
                0,
                VectorMode::RC,
                coeff[0],
                coeff[1],
                coeff[2])));
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, residual_read, (1), 0, VectorMode::RC, coeff[3], coeff[4], coeff[5])));
        } else {
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, residual_read, (0), 0, VectorMode::RC, coeff[0], coeff[1], coeff[2])));
        }
        // Match the explicit BF16 cast's round-to-nearest-even, including exact ties.
        for (uint32_t s = 0; s < outputs; ++s) {
            // Reuse the update tile for the read after rounding all three streams.
            if (write_update && extra_read && s == 3) {
                MATH((SFPU_UNARY_CALL(
                    DST_SYNC_MODE,
                    DST_ACCUM_MODE,
                    residual_read,
                    (3),
                    0,
                    VectorMode::RC,
                    coeff[6],
                    coeff[7],
                    coeff[8])));
            }
            typecast_tile<f32, bf16>(s == 0 ? first_output : s);
        }
        tile_regs_commit();
        src.pop_front(inputs);
        dst.reserve_back(outputs);
        tile_regs_wait();
        for (uint32_t s = 0; s < outputs; ++s) {
            pack_tile(s == 0 ? first_output : s, dfb::dst, s);
        }
        tile_regs_release();
        dst.push_back(outputs);
    }
}
