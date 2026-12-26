// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "tensor_shape.h"

namespace ckernel
{

// Compile-time configuration NTTP for Blackhole specialized matmul LLKs.
// Carries block geometry, fidelity, sync mode, transpose, kernel-broadcast counts, tile shapes, and optional
// compile-time data formats so the Blackhole policy selector can resolve reuse direction, CFGSHIFTMASK,
// linear-Dest stepping, fidelity phase elision, and 32x16 row-group alternation at compile time.
struct MatmulConfig
{
    std::uint32_t ct_dim             = 1;
    std::uint32_t rt_dim             = 1;
    std::uint32_t kt_dim             = 1; // 0 = runtime kt_dim
    MathFidelity fidelity            = MathFidelity::LoFi;
    DstSync dst_sync                 = DstSync::SyncHalf;
    int throttle                     = 0;
    bool row_mop                     = false;
    bool k_gt_1                      = false; // true when multiple K steps accumulate before pack (no k==1 Float32 packer contention)
    bool transpose                   = false;
    bool runtime_transpose           = false; // true => transpose comes from init parameter
    std::uint32_t kernel_broadcast_a = 0;
    std::uint32_t kernel_broadcast_b = 0;
    TensorShape in0_shape            = DEFAULT_TENSOR_SHAPE;
    TensorShape in1_shape            = DEFAULT_TENSOR_SHAPE;
    bool runtime_shapes              = false;               // true => tile shapes come from init/execute parameters
    DataFormat in0_fmt               = DataFormat::Invalid; // Invalid => unknown at compile time
    DataFormat in1_fmt               = DataFormat::Invalid;
    DataFormat dst_fmt               = DataFormat::Invalid;
};

enum class BhCfgShiftMaskMode : std::uint8_t
{
    Disabled       = 0,
    Enabled        = 1,
    RuntimeFromFmt = 2,
};

struct BhMatmulStrategy
{
    bool is_1x1                          = false;
    bool reuse_a                         = true;
    std::uint32_t t_dim                  = 1;
    std::uint32_t rut_dim                = 1;
    std::uint32_t num_tiles              = 1;
    std::uint32_t dest_tile_stride       = 64;
    std::uint32_t effective_phases       = 1;
    std::uint32_t ctx1_zmask             = 0xffu;
    bool use_row_mop                     = false;
    bool use_linear_dst                  = false;
    bool use_in1_alt                     = true;
    bool use_hifi_end_fold               = true;
    bool strength_reduce_addrs           = false;
    BhCfgShiftMaskMode cfgshiftmask_mode = BhCfgShiftMaskMode::Disabled;
};

namespace detail
{

inline constexpr bool bh_fmt_is_bfp8(const DataFormat fmt)
{
    return (fmt == DataFormat::Bfp8_b) || (fmt == DataFormat::Bfp8);
}

inline constexpr bool bh_fmt_is_bfp4(const DataFormat fmt)
{
    return (fmt == DataFormat::Bfp4_b) || (fmt == DataFormat::Bfp4);
}

inline constexpr bool bh_fmt_is_16_or_32bit(const DataFormat fmt)
{
    return (fmt == DataFormat::Float16_b) || (fmt == DataFormat::Float16) || (fmt == DataFormat::Float32) || (fmt == DataFormat::Tf32);
}

inline constexpr bool bh_fmt_is_le_1byte(const DataFormat fmt)
{
    return (fmt != DataFormat::Invalid) && ((static_cast<std::uint32_t>(fmt) & 0x3u) >= 2u);
}

inline constexpr bool bh_fmt_is_le_2byte(const DataFormat fmt)
{
    return (fmt != DataFormat::Invalid) && ((static_cast<std::uint32_t>(fmt) & 0x3u) >= 1u);
}

inline constexpr std::uint32_t bh_effective_phases(const MatmulConfig& cfg)
{
    if (cfg.fidelity == MathFidelity::LoFi)
    {
        return 1;
    }
    std::uint32_t phases = to_underlying(cfg.fidelity);
    const bool is_1x1    = (cfg.ct_dim == 1) && (cfg.rt_dim == 1);
    const bool in0_bfp   = bh_fmt_is_bfp8(cfg.in0_fmt) || bh_fmt_is_bfp4(cfg.in0_fmt);
    const bool in1_bfp4  = bh_fmt_is_bfp4(cfg.in1_fmt);
    // Keep full phases on 1x1 block-float in0 x 16/32-bit in1 (silicon guardrail).
    if (is_1x1 && in0_bfp && bh_fmt_is_16_or_32bit(cfg.in1_fmt))
    {
        return phases;
    }
    // SrcB (in0) Bfp8/Bfp4 has zero lo slice => phases 2 and 3 add zero.
    if (in0_bfp)
    {
        phases = (phases > 2u) ? 2u : phases;
    }
    // SrcA (in1) Bfp4 has zero lo slice => phase 3 adds zero (HiFi4 -> 3).
    else if (in1_bfp4)
    {
        phases = (phases > 3u) ? 3u : phases;
    }
    // CRITICAL SILICON GUARDRAIL: never elide a high-fidelity matmul below HiFi2.
    return (phases < 2u) ? 2u : phases;
}

inline constexpr std::uint32_t bh_linear_dst_mask(const std::uint32_t t_dim, const std::uint32_t rut_dim)
{
    std::uint32_t mask = 0;
    if (t_dim > 1)
    {
        for (std::uint32_t r = 0; r < t_dim - 1; r++)
        {
            mask |= (1u << ((r + 1) * (rut_dim + 1) - 1));
        }
    }
    return mask;
}

} // namespace detail

template <MatmulConfig Cfg>
inline constexpr BhMatmulStrategy select_bh_matmul_strategy()
{
    static_assert(Cfg.ct_dim >= 1 && Cfg.rt_dim >= 1, "MatmulConfig: ct_dim and rt_dim must be >= 1");
    static_assert(Cfg.throttle >= 0 && Cfg.throttle <= 5, "MatmulConfig: throttle must be in [0, 5]");
    static_assert(!(Cfg.row_mop && Cfg.throttle != 0), "MatmulConfig: row_mop and throttle both own ADDR_MOD_6");

    BhMatmulStrategy s {};
    s.is_1x1           = (Cfg.ct_dim == 1) && (Cfg.rt_dim == 1);
    s.reuse_a          = Cfg.ct_dim >= Cfg.rt_dim;
    s.t_dim            = s.reuse_a ? Cfg.rt_dim : Cfg.ct_dim;
    s.rut_dim          = s.reuse_a ? Cfg.ct_dim : Cfg.rt_dim;
    s.num_tiles        = Cfg.ct_dim * Cfg.rt_dim;
    s.dest_tile_stride = (s.reuse_a ? 1u : Cfg.ct_dim) << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
    s.effective_phases = detail::bh_effective_phases(Cfg);
    // Context-1 zmask: 0xffff only when >8 tiles per reuse line (SyncFull 16-bit Dest), keeping 1-insn 0xff otherwise.
    s.ctx1_zmask = (s.rut_dim > 8u) ? 0xffffu : 0xffu;

    const bool is_in0_16x32  = !Cfg.runtime_shapes && (Cfg.in0_shape.total_row_dim() <= FACE_R_DIM) && (Cfg.in0_shape.total_col_dim() > FACE_C_DIM);
    const bool partial_math  = !Cfg.runtime_shapes && (Cfg.in0_shape.face_r_dim < FACE_R_DIM);
    const bool is_full_32x32 = !Cfg.runtime_shapes && (Cfg.in0_shape.total_row_dim() == TILE_R_DIM) && (Cfg.in0_shape.total_col_dim() == TILE_C_DIM) &&
                               (Cfg.in1_shape.total_row_dim() == TILE_R_DIM) && (Cfg.in1_shape.total_col_dim() == TILE_C_DIM) && !partial_math;

    s.use_row_mop       = Cfg.row_mop && (Cfg.throttle == 0) && !s.is_1x1 && (Cfg.runtime_shapes || is_full_32x32);
    s.use_in1_alt       = !s.use_row_mop;
    s.use_hifi_end_fold = (Cfg.throttle == 0) && !s.use_row_mop;

    // Linear DEST stepping:
    // With In1Alt=true, all legal tile shapes (including 32x32 x 32x16) keep dest.cr pinned to the active tile base.
    // Unlock SyncHalf ct==2 / HiFi2 wide SrcA / LoFi ct<=2 whenever k_gt_1 or dst_fmt != Float32 (no k==1 F32 pack contention).
    const bool stride_fits = s.dest_tile_stride <= DEST_INCR_MASK;
    if (!s.is_1x1 && !s.use_row_mop && (Cfg.throttle == 0) && stride_fits)
    {
        if (Cfg.dst_sync == DstSync::SyncFull || Cfg.k_gt_1 || (Cfg.dst_fmt != DataFormat::Invalid && Cfg.dst_fmt != DataFormat::Float32))
        {
            s.use_linear_dst = true;
        }
        else if (s.effective_phases >= 4u)
        {
            s.use_linear_dst = true;
        }
        else if (s.effective_phases == 3u)
        {
            s.use_linear_dst = !(is_in0_16x32 && !partial_math);
        }
        else if (s.effective_phases == 2u)
        {
            const bool narrow_srca = detail::bh_fmt_is_le_1byte(Cfg.in1_fmt);
            s.use_linear_dst       = (s.num_tiles > 8u) || is_in0_16x32 || ((Cfg.ct_dim >= 3u) && narrow_srca);
        }
        else
        {
            s.use_linear_dst = (Cfg.ct_dim >= 3u) || (s.num_tiles > 8u);
        }
    }

    // Strength-reduce per-t L1 address calculation when t_dim > 1 and no kernel broadcast.
    s.strength_reduce_addrs = (s.t_dim > 1u) && (Cfg.kernel_broadcast_a == 0) && (Cfg.kernel_broadcast_b == 0);

    // CFGSHIFTMASK unpack policy (compile-time when format & shape are known; zero InDataFormat MMIO read).
    const bool no_packer_contention =
        (Cfg.dst_sync == DstSync::SyncFull) || Cfg.k_gt_1 || (Cfg.dst_fmt != DataFormat::Invalid && Cfg.dst_fmt != DataFormat::Float32);
    const bool excluded_by_shape  = !Cfg.runtime_shapes && ((Cfg.in0_shape.face_r_dim == 8u) || ((Cfg.in0_shape.face_r_dim <= 4u) && (Cfg.ct_dim < 8u)));
    const bool excluded_lofi_1col = (Cfg.fidelity == MathFidelity::LoFi) && (Cfg.ct_dim == 1u) && (Cfg.rt_dim > 1u);

    if (s.is_1x1 || excluded_by_shape || excluded_lofi_1col)
    {
        s.cfgshiftmask_mode = BhCfgShiftMaskMode::Disabled;
    }
    else if (s.reuse_a)
    {
        const std::uint32_t min_ct = no_packer_contention ? 2u : 3u;
        if ((Cfg.kernel_broadcast_b == 1u) || (Cfg.ct_dim < min_ct))
        {
            s.cfgshiftmask_mode = BhCfgShiftMaskMode::Disabled;
        }
        else if (!Cfg.runtime_shapes && matmul_unpack_face_by_face(Cfg.in1_shape))
        {
            s.cfgshiftmask_mode = BhCfgShiftMaskMode::Enabled;
        }
        else if (Cfg.in1_fmt != DataFormat::Invalid)
        {
            const bool fmt_ok   = no_packer_contention ? detail::bh_fmt_is_le_2byte(Cfg.in1_fmt) : detail::bh_fmt_is_le_1byte(Cfg.in1_fmt);
            s.cfgshiftmask_mode = fmt_ok ? BhCfgShiftMaskMode::Enabled : BhCfgShiftMaskMode::Disabled;
        }
        else
        {
            s.cfgshiftmask_mode = BhCfgShiftMaskMode::RuntimeFromFmt;
        }
    }
    else
    {
        // !reuse_a streams in0 (SrcB) by kt_dim * tile_size_a.
        if ((Cfg.kernel_broadcast_a == 1u) || !no_packer_contention || (Cfg.rt_dim < 2u))
        {
            s.cfgshiftmask_mode = BhCfgShiftMaskMode::Disabled;
        }
        else if (!Cfg.runtime_shapes && matmul_unpack_face_by_face(Cfg.in0_shape))
        {
            s.cfgshiftmask_mode = BhCfgShiftMaskMode::Enabled;
        }
        else if (Cfg.in0_fmt != DataFormat::Invalid)
        {
            s.cfgshiftmask_mode = detail::bh_fmt_is_le_1byte(Cfg.in0_fmt) ? BhCfgShiftMaskMode::Enabled : BhCfgShiftMaskMode::Disabled;
        }
        else
        {
            s.cfgshiftmask_mode = BhCfgShiftMaskMode::RuntimeFromFmt;
        }
    }

    return s;
}

} // namespace ckernel
