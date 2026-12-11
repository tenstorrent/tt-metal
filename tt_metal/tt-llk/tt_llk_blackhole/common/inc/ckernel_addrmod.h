// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// MT: This should be dissolved and moved to the appropriate place
#include <cstdint>

#include "cfg_defines.h"
#include "ckernel_ops.h"
#include "llk_assert.h"

namespace ckernel
{

constexpr std::uint8_t ADDR_MOD_0 = 0;
constexpr std::uint8_t ADDR_MOD_1 = 1;
constexpr std::uint8_t ADDR_MOD_2 = 2;
constexpr std::uint8_t ADDR_MOD_3 = 3;
constexpr std::uint8_t ADDR_MOD_4 = 4;
constexpr std::uint8_t ADDR_MOD_5 = 5;
constexpr std::uint8_t ADDR_MOD_6 = 6;
constexpr std::uint8_t ADDR_MOD_7 = 7;

constexpr std::uint32_t SRC_INCR_MASK  = 0x3F;
constexpr std::uint32_t DEST_INCR_MASK = 0x3FF;

// FIXME: These should be updated from cfg_defines.h

struct addr_mod_t
{
    // CLR, CR, INCR(4 bits)
    struct addr_mod_src_t
    {
        std::uint8_t incr = 0;
        std::uint8_t clr  = 0;
        std::uint8_t cr   = 0;

        __attribute__((always_inline)) inline constexpr std::uint8_t val() const
        {
            return (incr & SRC_INCR_MASK) | ((cr & 0x1) << 6) | ((clr & 0x1) << 7);
        }
    };

    // CLR, CR, INCR(8 bits)
    struct addr_mod_dest_t
    {
        std::int16_t incr    = 0;
        std::uint8_t clr     = 0;
        std::uint8_t cr      = 0;
        std::uint8_t c_to_cr = 0;

        __attribute__((always_inline)) inline constexpr std::uint16_t val() const
        {
            return (incr & DEST_INCR_MASK) | ((cr & 0x1) << 10) | ((clr & 0x1) << 11) | ((c_to_cr & 0x1) << 12);
        }
    };

    // CLR, INCT (2 bits)
    struct addr_mod_fidelity_t
    {
        std::uint8_t incr = 0;
        std::uint8_t clr  = 0;

        __attribute__((always_inline)) inline constexpr std::uint16_t val() const
        {
            return (incr & 0x3) | ((clr & 0x1) << 2);
        }
    };

    // CLR, INCT (4 bits)
    struct addr_mod_bias_t
    {
        std::uint8_t incr = 0;
        std::uint8_t clr  = 0;

        __attribute__((always_inline)) inline constexpr std::uint16_t val() const
        {
            return (incr & 0xF) | ((clr & 0x1) << 4);
        }
    };

    // Set defaults so that we can skip unchanged in initialization list
    addr_mod_src_t srca          = {};
    addr_mod_src_t srcb          = {};
    addr_mod_dest_t dest         = {};
    addr_mod_fidelity_t fidelity = {};
    addr_mod_bias_t bias         = {};
    addr_mod_src_t pack_ysrc     = {};
    addr_mod_src_t pack_ydst     = {};

    // SrcA/B register is combination of A and B values
    __attribute__((always_inline)) inline constexpr std::uint16_t src_val() const
    {
        return srca.val() | (srcb.val() << 8);
    }

    __attribute__((always_inline)) inline constexpr std::uint16_t pack_val() const
    {
        return pack_ysrc.val() | (pack_ydst.val() << 6);
    }

    // List of addresses of src/dest registers
    constexpr static std::uint32_t addr_mod_src_reg_addr[] = {
        ADDR_MOD_AB_SEC0_SrcAIncr_ADDR32,
        ADDR_MOD_AB_SEC1_SrcAIncr_ADDR32,
        ADDR_MOD_AB_SEC2_SrcAIncr_ADDR32,
        ADDR_MOD_AB_SEC3_SrcAIncr_ADDR32,
        ADDR_MOD_AB_SEC4_SrcAIncr_ADDR32,
        ADDR_MOD_AB_SEC5_SrcAIncr_ADDR32,
        ADDR_MOD_AB_SEC6_SrcAIncr_ADDR32,
        ADDR_MOD_AB_SEC7_SrcAIncr_ADDR32};

    constexpr static std::uint32_t addr_mod_dest_reg_addr[] = {
        ADDR_MOD_DST_SEC0_DestIncr_ADDR32,
        ADDR_MOD_DST_SEC1_DestIncr_ADDR32,
        ADDR_MOD_DST_SEC2_DestIncr_ADDR32,
        ADDR_MOD_DST_SEC3_DestIncr_ADDR32,
        ADDR_MOD_DST_SEC4_DestIncr_ADDR32,
        ADDR_MOD_DST_SEC5_DestIncr_ADDR32,
        ADDR_MOD_DST_SEC6_DestIncr_ADDR32,
        ADDR_MOD_DST_SEC7_DestIncr_ADDR32};

    constexpr static std::uint32_t addr_mod_bias_reg_addr[] = {
        ADDR_MOD_BIAS_SEC0_BiasIncr_ADDR32,
        ADDR_MOD_BIAS_SEC1_BiasIncr_ADDR32,
        ADDR_MOD_BIAS_SEC2_BiasIncr_ADDR32,
        ADDR_MOD_BIAS_SEC3_BiasIncr_ADDR32,
        ADDR_MOD_BIAS_SEC4_BiasIncr_ADDR32,
        ADDR_MOD_BIAS_SEC5_BiasIncr_ADDR32,
        ADDR_MOD_BIAS_SEC6_BiasIncr_ADDR32,
        ADDR_MOD_BIAS_SEC7_BiasIncr_ADDR32};

    constexpr static std::uint32_t addr_mod_pack_reg_addr[] = {
        ADDR_MOD_PACK_SEC0_YsrcIncr_ADDR32, ADDR_MOD_PACK_SEC1_YsrcIncr_ADDR32, ADDR_MOD_PACK_SEC2_YsrcIncr_ADDR32, ADDR_MOD_PACK_SEC3_YsrcIncr_ADDR32};

    // Program source and dest registers
    __attribute__((always_inline)) inline void set(const std::uint8_t mod_index) const
    {
        // KCM - This gets around issue: error: impossible constraint in 'asm'
        // TTI_SETC16(addr_mod_src_reg_addr[mod_index], src_val());
        TTI_SETC16(addr_mod_src_reg_addr[mod_index], srca.val() | (srcb.val() << 8));
        TTI_SETC16(addr_mod_dest_reg_addr[mod_index], dest.val() | (fidelity.val() << 13));
        TTI_SETC16(addr_mod_bias_reg_addr[mod_index], bias.val());
    }

    // Program source and dest registers, not the bias register. Only valid for a mod whose bias increment is 0: no Blackhole code
    // sets a nonzero one (the only mention is the commented-out `.bias = {.incr = 1}` in llk_math_matmul_custom_no_mop.h), so set() only
    // ever writes 0 to the bias word. The register is not written here and keeps the value it has: the hardware reset value, or what
    // set() last wrote. cfg_defines.h gives only the address, shift and mask of the ADDR_MOD_BIAS_SEC fields, so the reset value of 0
    // that this relies on is not stated in this repository.
    __attribute__((always_inline)) inline void set_no_bias(const std::uint8_t mod_index) const
    {
        LLK_ASSERT(bias.val() == 0, "set_no_bias drops the bias increment, which must be 0");
        TTI_SETC16(addr_mod_src_reg_addr[mod_index], srca.val() | (srcb.val() << 8));
        TTI_SETC16(addr_mod_dest_reg_addr[mod_index], dest.val() | (fidelity.val() << 13));
    }

    // write_bias true is set(), which also writes the bias register; false is set_no_bias(), only valid while the mod's bias is 0.
    template <bool write_bias>
    __attribute__((always_inline)) inline void set_with_bias(const std::uint8_t mod_index) const
    {
        if constexpr (write_bias)
        {
            set(mod_index);
        }
        else
        {
            set_no_bias(mod_index);
        }
    }
};

struct addr_mod_pack_t
{
    // CLR, CR, INCR(4 bits)
    struct addr_mod_vals_t
    {
        std::uint8_t incr = 0;
        std::uint8_t clr  = 0;
        std::uint8_t cr   = 0;

        __attribute__((always_inline)) inline constexpr std::uint8_t val() const
        {
            return (incr & 0xF) | ((cr & 0x1) << 4) | ((clr & 0x1) << 5);
        }
    };

    struct addr_mod_reduced_t
    {
        std::uint8_t incr = 0;
        std::uint8_t clr  = 0;

        __attribute__((always_inline)) inline constexpr std::uint8_t val() const
        {
            return (incr & 0x1) | ((clr & 0x1) << 1);
        }
    };

    // Set defaults so that we can skip unchanged in initialization list
    addr_mod_vals_t y_src    = {};
    addr_mod_vals_t y_dst    = {};
    addr_mod_reduced_t z_src = {};
    addr_mod_reduced_t z_dst = {};

    __attribute__((always_inline)) inline constexpr std::uint16_t pack_val() const
    {
        return y_src.val() | (y_dst.val() << 6) | (z_src.val() << 12) | (z_dst.val() << 14);
    }

    // List of addresses of src/dest registers
    constexpr static std::uint32_t addr_mod_pack_reg_addr[] = {
        ADDR_MOD_PACK_SEC0_YsrcIncr_ADDR32, ADDR_MOD_PACK_SEC1_YsrcIncr_ADDR32, ADDR_MOD_PACK_SEC2_YsrcIncr_ADDR32, ADDR_MOD_PACK_SEC3_YsrcIncr_ADDR32};

    // Program source and dest registers
    __attribute__((always_inline)) inline void set(const std::uint8_t mod_index) const
    {
        TTI_SETC16(addr_mod_pack_reg_addr[mod_index], pack_val());
    }
};

} // namespace ckernel
