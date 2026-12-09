// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Packs the unified pass's block-float DFBs the way the standalone unified op does.
//
// bfp_pack_precision_mode is one setting per binary, and the merged binary takes the fused pass's: rounded bfp
// packing, from a Float16_b packer source. The unified pass alone packs truncated, from a Bfp8 source. The setting
// only decides that per-DFB source format, so naming the unified pass's DFBs (HYB_UNIFIED_DFBS, an X-list the host
// sets only when the two settings differ) is enough to give each pass the packing it has on its own.
//
// It renames the generated pack_src_format table, which every LLK pack configure and reconfigure path reads, so it
// has to be parsed before any LLK pack header: it comes FIRST in the merged compute kernel.
#pragma once

#if defined(UCK_CHLKC_PACK) && defined(HYB_UNIFIED_DFBS)
#include <cstdint>
#include "data_format_derive.h"

namespace hyb_pack {
#define HYB_DFB_BIT(name) | (std::uint64_t{1} << static_cast<std::uint32_t>(::dfb::name))
inline constexpr std::uint64_t kApproxPackMask = 0 HYB_UNIFIED_DFBS(HYB_DFB_BIT);
#undef HYB_DFB_BIT

struct SrcFormatTable {
    constexpr unsigned char operator[](std::uint32_t dfb) const {
        const auto dst = static_cast<DataFormat>(pack_dst_format[dfb]);
        if (((kApproxPackMask >> dfb) & 1u) && ckernel::df_is_bfp_format(dst)) {
            return static_cast<unsigned char>(ckernel::df_is_exp_b_format(dst) ? DataFormat::Bfp8_b : DataFormat::Bfp8);
        }
        return pack_src_format[dfb];
    }
};
}  // namespace hyb_pack

inline constexpr hyb_pack::SrcFormatTable hyb_pack_src_format{};
#define pack_src_format hyb_pack_src_format
#endif
