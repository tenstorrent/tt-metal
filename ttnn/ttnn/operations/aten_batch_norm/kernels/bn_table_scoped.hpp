// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm — the eval channel table (channels outer) and the save values derived in ONE fused SFPU pass over
// only the SFPU vectors of a staging tile that hold staged slots (Perf 1, perf_experiments/eval_table_scoped, option
// scoped_exact: bit-identical to the library chains it replaces).
//
// Helper bypassed (raw sfpi inside an eltwise_chain element; the chain still owns CB sync, DEST sync, unpack / pack
// init and reconfig). Measured: (3, 24, 17, 50) eval 6.69 -> 5.42 us, (2, 48, 30, 40) float32 7.95 -> 6.55 us,
// (1, 2048, 7, 7) 18.5 -> 17.1 us; flat on the DRAM-bound shapes. Do not restore the library chain: the library chain AddUnary -> Rsqrt<Exact> -> [MulBinary] -> MulBinary -> [SubBinary | Negative]
// (and the save chain's AddUnary -> Rsqrt<Exact>). Each library element is a whole-tile SFPU pass (32 vectors) with
// its own init, but a staging tile holds channels only in its first ceil(slots * slot_elems / 16) DEST rows
// (C = 24: 2 of 32 vectors; C = 64 bf16: 4). No library element takes a vector count, and none fuses the derive, so
// the fused element runs the same arithmetic (rv + eps, the LLK's rsqrt body in the kernel's APPROX mode, the same
// multiplies and subtraction) once per staged vector. The other vectors keep whatever DEST held (the unpacked rows):
// the table / save pages are read only at e(c) of staged channels (read_tile_value, the writer's face-row copies),
// which all lie inside the computed vectors.
//
// SFPU vector geometry (Blackhole / Wormhole): vector k of a DEST tile (dst_reg offset k, k = 0..31, one dst_reg++ =
// 2 DEST rows) covers DEST rows 4 (k / 2) .. 4 (k / 2) + 3, columns of parity k % 2; faces are consecutive 16-row
// blocks, so a linear dst_reg++ walk crosses faces in order. Element e of a page sits in DEST row e / 16. A window
// staging tile with s slots fills elements [0, s * slot_elems) -> rows [0, R), R = ceil(s * slot_elems / 16) ->
// vectors [0, 2 ceil(R / 4)).

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#include "api/compute/eltwise_unary/rsqrt.h"  // rsqrt_tile_init: the exact body's programmable constants
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "channel_window.hpp"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace bn {

constexpr uint32_t TILE_SFPU_VECTORS = 32;

// SFPU vectors of a staging tile holding s staged slots of slot_elems elements each.
inline uint32_t staged_vectors(uint32_t s, uint32_t slot_elems) {
    const uint32_t rows = (s * slot_elems + FACE_DIM - 1) / FACE_DIM;
    const uint32_t v = 2 * ((rows + 3) / 4);
    return v < TILE_SFPU_VECTORS ? v : TILE_SFPU_VECTORS;
}

// Slots of staging tile i of a window of n_slots slots (slots_per_tile per staging tile).
inline uint32_t tile_slots(uint32_t n_slots, uint32_t i, uint32_t slots_per_tile) {
    const uint32_t left = n_slots - i * slots_per_tile;
    return left < slots_per_tile ? left : slots_per_tile;
}

#ifdef TRISC_MATH
// DEST operand offsets from the base slot (D0): one DEST tile = 32 SFPU vectors (fp32 DEST).
constexpr int TS_D1 = 32;
constexpr int TS_D2 = 64;
constexpr int TS_D3 = 96;

// In: D0 = running_var, D1 = weight (has_weight), D2 = running_mean, D3 = bias (has_bias).
// Out: D0 = scale = [w *] rsqrt(rv + eps), D1 = shift = [b -] rm * scale. nvec vectors from vector 0.
template <bool has_weight, bool has_bias>
inline void table_derive_vectors(uint32_t nvec, uint32_t eps_bits) {
    const sfpi::vFloat eps = ckernel::sfpu::Converter::as_float(eps_bits);
#pragma GCC unroll 0
    for (uint32_t k = 0; k < nvec; ++k) {
        const sfpi::vFloat rv = sfpi::dst_reg[0];
        const sfpi::vFloat invstd = ckernel::sfpu::_calculate_sqrt_body_<APPROX, true, false>(rv + eps);
        sfpi::vFloat scale = invstd;
        if constexpr (has_weight) {
            scale = invstd * sfpi::dst_reg[TS_D1];
        }
        const sfpi::vFloat rm = sfpi::dst_reg[TS_D2];
        sfpi::vFloat shift = rm * scale;
        if constexpr (has_bias) {
            // rm * scale rounded through DEST on its own before the subtraction (w was read above): the library
            // chain's two roundings, so the table is bit-identical (a fused b - rm * scale MAD would round once).
            sfpi::dst_reg[TS_D1] = shift;
            const sfpi::vFloat bias = sfpi::dst_reg[TS_D3];
            const sfpi::vFloat product = sfpi::dst_reg[TS_D1];
            shift = bias - product;
        } else {
            shift = -shift;
        }
        sfpi::dst_reg[0] = scale;
        sfpi::dst_reg[TS_D1] = shift;
        sfpi::dst_reg++;
    }
}

// In/out at the base slot: running_var -> rsqrt(running_var + eps), nvec vectors from vector 0.
inline void save_invstd_vectors(uint32_t nvec, uint32_t eps_bits) {
    const sfpi::vFloat eps = ckernel::sfpu::Converter::as_float(eps_bits);
#pragma GCC unroll 0
    for (uint32_t k = 0; k < nvec; ++k) {
        const sfpi::vFloat rv = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = ckernel::sfpu::_calculate_sqrt_body_<APPROX, true, false>(rv + eps);
        sfpi::dst_reg++;
    }
}
#endif  // TRISC_MATH

namespace ckl_ts = compute_kernel_lib;

// Chain element: D0 <- scale, D1 <- shift of staging tile i (D0 rv, D1 w, D2 rm, D3 b), staged vectors only.
template <bool has_weight, bool has_bias>
struct TableDeriveScoped : ckl_ts::UnaryOp<TableDeriveScoped<has_weight, has_bias>, ckl_ts::Dst::D0> {
    static constexpr uint32_t lane_width = 4;  // D0..D3
    uint32_t n_slots;
    uint32_t slots_per_tile;
    uint32_t slot_elems;
    uint32_t eps_bits;
    constexpr TableDeriveScoped(uint32_t n, uint32_t spt, uint32_t se, uint32_t eps) noexcept :
        n_slots(n), slots_per_tile(spt), slot_elems(se), eps_bits(eps) {}
    static ALWI void init() { ckernel::rsqrt_tile_init(); }
    ALWI void exec(uint32_t i, uint32_t slot_offset) const {
#ifdef TRISC_MATH
        const uint32_t nvec = staged_vectors(tile_slots(n_slots, i, slots_per_tile), slot_elems);
        ::ckernel::_sfpu_check_<DST_SYNC_MODE>(slot_offset + 3, VectorMode::None);
        _llk_math_eltwise_unary_sfpu_params_(
            table_derive_vectors<has_weight, has_bias>, slot_offset, VectorMode::None, nvec, eps_bits);
#else
        (void)i;
        (void)slot_offset;
#endif
    }
};

// Chain element: D1 <- rsqrt(D1 + eps) of staging tile i of a save window, staged vectors only.
struct SaveInvstdScoped : ckl_ts::UnaryOp<SaveInvstdScoped, ckl_ts::Dst::D1> {
    uint32_t n_slots;
    uint32_t slots_per_tile;
    uint32_t slot_elems;
    uint32_t eps_bits;
    constexpr SaveInvstdScoped(uint32_t n, uint32_t spt, uint32_t se, uint32_t eps) noexcept :
        n_slots(n), slots_per_tile(spt), slot_elems(se), eps_bits(eps) {}
    static ALWI void init() { ckernel::rsqrt_tile_init(); }
    ALWI void exec(uint32_t i, uint32_t slot_offset) const {
#ifdef TRISC_MATH
        const uint32_t nvec = staged_vectors(tile_slots(n_slots, i, slots_per_tile), slot_elems);
        const uint32_t idst = ckl_ts::to_u32(ckl_ts::Dst::D1) + slot_offset;
        ::ckernel::_sfpu_check_<DST_SYNC_MODE>(idst, VectorMode::None);
        _llk_math_eltwise_unary_sfpu_params_(save_invstd_vectors, idst, VectorMode::None, nvec, eps_bits);
#else
        (void)i;
        (void)slot_offset;
#endif
    }
};

}  // namespace bn
