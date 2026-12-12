// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The shape every vector function file (llk_lib/vec/<function>.h) has, and the helpers their SFPI code uses.
//
// A function is a specialization of vec_function<VecFunction::X> with:
//   template <vec_params P> static void init();            its own constants, tables, address modifiers (or nothing)
//   template <vec_params P, class Loop, ...> static void face(Loop loop, std::uint32_t scalar...);
//                                                          one face (or half face) of one tile: load the scalars
//                                                          (FP32 bit patterns, vec_scalar), then loop(body), where
//                                                          body is one iteration on dst_reg[0]. The driver
//                                                          (llk_lib/vec.h) owns the tile and face walk; Loop holds
//                                                          the iteration count and the row step of the region.
// A function that schedules its face by hand ignores Loop's body form and reads Loop::iterations / Loop::step.
// Only the SFPU threads (math, pack) compile SFPI: LLK2_SFPU_THREAD.

#include <cstdint>

#include "resolver/plan.h"
#include "resolver/vec_function.h"

#if defined(LLK_TRISC_MATH) || defined(TRISC_MATH) || defined(LLK_TRISC_PACK) || defined(TRISC_PACK)
#define LLK2_SFPU_THREAD 1
#include "sfpi.h"
#else
#define LLK2_SFPU_THREAD 0
#endif

namespace llk::llk_lib
{

struct vec_params
{
    VecFunction function    = VecFunction::None;
    VecForm form            = VecForm::Exact;
    VecRegion region        = VecRegion::All;
    bool dest_fp32          = false;
    std::uint32_t num_faces = 4;
};

// The function's code; specialized in llk_lib/vec/<function>.h.
template <VecFunction F>
struct vec_function;

// Iterations of one face; each is the body on dst_reg[0], then Dest moves Step vectors (2 * Step rows).
template <std::uint32_t Iterations, std::uint32_t Step>
struct vec_loop
{
    static constexpr std::uint32_t iterations = Iterations;
    static constexpr std::uint32_t step       = Step;

#if LLK2_SFPU_THREAD
    template <class Body>
    __attribute__((always_inline)) inline void operator()(Body&& body) const
    {
#pragma GCC unroll 8
        for (std::uint32_t i = 0; i < Iterations; i++)
        {
            body();
            sfpi::dst_reg += Step;
        }
    }
#endif
};

#if LLK2_SFPU_THREAD
// A run-time scalar, given as its FP32 bit pattern, in every lane.
sfpi_inline sfpi::vFloat vec_scalar(const std::uint32_t bits)
{
    return sfpi::vFloat(__builtin_bit_cast(float, bits));
}
#endif

} // namespace llk::llk_lib
