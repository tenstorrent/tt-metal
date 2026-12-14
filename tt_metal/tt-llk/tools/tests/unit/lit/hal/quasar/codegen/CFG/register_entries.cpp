// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_tensix_diagnose} -DCOMPILE_FOR_TRISC=3 %t/thread3.cpp

//--- common.h
#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "hal/cfg.h"

namespace cfg = hal::cfg;

//--- codegen.cpp
#include "common.h"

static_assert(cfg::RiscDestAccessCtrl[hal::CurrentThread].Fmt.addr32() == RISC_DEST_ACCESS_CTRL_SEC1_fmt_ADDR32);
static_assert(cfg::AddrModAb[hal::CurrentThread][0].SrcAIncr.addr32() == ADDR_MOD_AB_SEC8_SrcAIncr_ADDR32);
static_assert(cfg::BufferDescriptorTable[31].TileYDim.addr32() == BUFFER_DESCRIPTOR_TABLE_REG31_TILE_Y_DIM_ADDR32);
static_assert(cfg::Scratch[hal::CurrentThread].addr32() == SCRATCH_SEC1_val_ADDR32);
static_assert(cfg::IntDescaleValues[15].addr32() == INT_DESCALE_VALUES_SEC15_Value_ADDR32);

constexpr bool same_field(const cfg::Field a, const cfg::Field b)
{
    return a.word == b.word && a.shamt == b.shamt && a.width == b.width;
}

template <std::uint32_t U>
constexpr bool check_unpacker_common()
{
    constexpr auto common = cfg::Unpacker[U];
    constexpr auto exact  = cfg::Unpacker[cfg::detail::CompileTimeIndex<U> {}];
    bool ok               = same_field(common.Reg0.Raw, exact.Reg0.Raw) && same_field(common.Reg0.OutDataFormat, exact.Reg0.OutDataFormat) &&
              same_field(common.Reg0.EnableArgFifo, exact.Reg0.EnableArgFifo) && same_field(common.Reg0.ArgFifoMode, exact.Reg0.ArgFifoMode) &&
              same_field(common.Reg0.WrapTileDim, exact.Reg0.WrapTileDim) && same_field(common.Reg0.UnpackStrideColMask, exact.Reg0.UnpackStrideColMask) &&
              same_field(common.Reg1.Raw, exact.Reg1.Raw) && same_field(common.Reg1.UnpackStrideValSource, exact.Reg1.UnpackStrideValSource) &&
              same_field(common.Reg1.UnpackStrideNoWrite, exact.Reg1.UnpackStrideNoWrite) &&
              same_field(common.Reg1.UnpackStrideMaskVal, exact.Reg1.UnpackStrideMaskVal) && same_field(common.Reg2.Raw, exact.Reg2.Raw);
    for (std::uint32_t i = 0; i < 8u; ++i)
    {
        ok &= same_field(common.Reg1.UnpackStrideRowMask[i], exact.Reg1.UnpackStrideRowMask[i]);
        ok &= same_field(common.Reg2.UnpackStrideOffset[i], exact.Reg2.UnpackStrideOffset[i]);
    }
    return ok;
}

template <std::uint32_t P>
constexpr bool check_packer_common()
{
    constexpr auto common = cfg::Packer[P];
    constexpr auto exact  = cfg::Packer[cfg::detail::CompileTimeIndex<P> {}];
    bool ok =
        same_field(common.Reg0.Raw, exact.Reg0.Raw) && same_field(common.Reg0.InDataFormat, exact.Reg0.InDataFormat) &&
        same_field(common.Reg0.L1Acc, exact.Reg0.L1Acc) && same_field(common.Reg0.ZeroWrite, exact.Reg0.ZeroWrite) &&
        same_field(common.Reg0.ExpThresholdEn, exact.Reg0.ExpThresholdEn) && same_field(common.Reg0.ExpThreshold, exact.Reg0.ExpThreshold) &&
        same_field(common.Reg0.IntDescaleEnable, exact.Reg0.IntDescaleEnable) && same_field(common.Reg0.IntDescaleMode, exact.Reg0.IntDescaleMode) &&
        same_field(common.Reg0.StochRndEn, exact.Reg0.StochRndEn) && same_field(common.Reg0.SrcAddrOffset, exact.Reg0.SrcAddrOffset) &&
        same_field(common.Reg0.WrapTileDim, exact.Reg0.WrapTileDim) && same_field(common.Reg1.Raw, exact.Reg1.Raw) &&
        same_field(common.Reg1.EdgeMaskMode, exact.Reg1.EdgeMaskMode) && same_field(common.Reg1.PackStrideOffset0, exact.Reg1.PackStrideOffset0) &&
        same_field(common.Reg1.PackStrideOffset1, exact.Reg1.PackStrideOffset1) && same_field(common.Reg2.Raw, exact.Reg2.Raw) &&
        same_field(common.Reg3.Raw, exact.Reg3.Raw) && same_field(common.Reg3.ReluMode, exact.Reg3.ReluMode) &&
        same_field(common.Reg3.PackStrideValSource, exact.Reg3.PackStrideValSource) &&
        same_field(common.Reg3.PackStrideNoWrite, exact.Reg3.PackStrideNoWrite) && same_field(common.Reg3.PackStrideRowMask, exact.Reg3.PackStrideRowMask) &&
        same_field(common.Reg3.PackStrideColMask, exact.Reg3.PackStrideColMask) && same_field(common.Reg3.ReluThreshold, exact.Reg3.ReluThreshold) &&
        same_field(common.Reg3.PackStrideMaskVal, exact.Reg3.PackStrideMaskVal) && same_field(common.Reg3.PackStrideOffset2, exact.Reg3.PackStrideOffset2) &&
        same_field(common.Reg3.PackStrideOffset3, exact.Reg3.PackStrideOffset3);
    for (std::uint32_t i = 0; i < 4u; ++i)
    {
        ok &= same_field(common.Reg1.EdgeMask[i], exact.Reg1.EdgeMask[i]);
        ok &= same_field(common.Reg2.EdgeMaskSelectFace[i], exact.Reg2.EdgeMaskSelectFace[i]);
    }
    return ok;
}

static_assert(check_unpacker_common<0>() && check_unpacker_common<1>() && check_unpacker_common<2>());
static_assert(check_packer_common<0>() && check_packer_common<1>());

extern "C" __attribute__((noinline, used)) void for_each_unpacker_formats(const std::uint32_t fmt)
{
    cfg::Unpacker.forEach([&](auto U) { cfg::write<cfg::Access::TensixCfgUnit, cfg::Unpacker[U].Reg0.OutDataFormat>(fmt); });
}

extern "C" __attribute__((noinline, used)) void reference_for_each_unpacker_formats(const std::uint32_t fmt)
{
    TT_RMWCIB0(THCON_UNPACKER0_REG0_OUT_DATA_FORMAT_ADDR32, 0xff, fmt & 0xffu);
    TT_RMWCIB0(THCON_UNPACKER1_REG0_OUT_DATA_FORMAT_ADDR32, 0xff, fmt & 0xffu);
    TT_RMWCIB0(THCON_UNPACKER2_REG0_OUT_DATA_FORMAT_ADDR32, 0xff, fmt & 0xffu);
}

extern "C" __attribute__((noinline, used)) void for_each_packer_formats(const std::uint32_t fmt)
{
    cfg::Packer.forEach([&](auto P) { cfg::write<cfg::Access::TensixCfgUnit, cfg::Packer[P].Reg0.InDataFormat>(fmt); });
}

extern "C" __attribute__((noinline, used)) void reference_for_each_packer_formats(const std::uint32_t fmt)
{
    TT_RMWCIB0(THCON_PACKER0_REG0_IN_DATA_FORMAT_ADDR32, 0xff, fmt & 0xffu);
    TT_RMWCIB0(THCON_PACKER1_REG0_IN_DATA_FORMAT_ADDR32, 0xff, fmt & 0xffu);
}

//--- thread3.cpp
#include "common.h"

// TRISC3 exercises the highest per-TRISC section and the RISC_DEST_ACCESS_CTRL SEC3_fmt wrap to word 7.
static_assert(cfg::RiscDestAccessCtrl[hal::CurrentThread].NoSwizzle.addr32() == RISC_DEST_ACCESS_CTRL_SEC3_no_swizzle_ADDR32);
static_assert(cfg::RiscDestAccessCtrl[hal::CurrentThread].NoSwizzle.shamt == RISC_DEST_ACCESS_CTRL_SEC3_no_swizzle_SHAMT);
static_assert(cfg::RiscDestAccessCtrl[hal::CurrentThread].Fmt.addr32() == RISC_DEST_ACCESS_CTRL_SEC3_fmt_ADDR32);
static_assert(cfg::RiscDestAccessCtrl[hal::CurrentThread].Fmt.shamt == RISC_DEST_ACCESS_CTRL_SEC3_fmt_SHAMT);
static_assert(cfg::AddrModAb[hal::CurrentThread][7].SrcBClear.addr32() == ADDR_MOD_AB_SEC31_SrcBClear_ADDR32);
static_assert(cfg::AddrModDst[hal::CurrentThread][7].FidelityClear.addr32() == ADDR_MOD_DST_SEC31_FidelityClear_ADDR32);
static_assert(cfg::Fp16aForce[hal::CurrentThread].addr32() == FP16A_FORCE_SEC3_Enable_ADDR32);
