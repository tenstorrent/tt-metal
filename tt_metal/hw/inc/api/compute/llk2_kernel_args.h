// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// What an LLK 2.0 compute kernel (tt_metal/tt-llk/llk2/) takes from tt-metal's build, as compile-time values on all
// three TRISCs (llk-regen unit.U01_core). The LLK 2.0 Compute API does not name tt-metal; a kernel does, here.
//
//   LLK2_CB_ID_FORMAT(cb)   the L1 data format of circular buffer `cb` (a compile-time CB index, e.g. tt::CBIndex::c_0),
//                           as its CircularBufferConfig set it: tt-metal's generated unpack_src_format[] (every CB's L1
//                           format, input or output, on all three TRISCs). No named compile-time args needed:
//                             inline constexpr auto& x_spec = llk::l1_spec<32, 32, LLK2_CB_ID_FORMAT(tt::CBIndex::c_0)>;
//   LLK2_CB_FORMAT("cb")    the named compile-time arg "cb_format" (#66965's kernels/kernel_args.h form), for a factory
//                           that passes formats by name
//   LLK2_DEST_FP32 / LLK2_MATH_FIDELITY
//                           need no define: tt-metal passes the ComputeConfig's fp32_dest_acc_en and math_fidelity as
//                           LLK2_JIT_DEST_FP32 / LLK2_JIT_MATH_FIDELITY, and llk2's kernel_settings.h defaults to them
//                           (a define that disagrees fails to compile)
//   LLK2_DEST_SECTIONS      needs no define either: 1 when the ComputeConfig sets dst_full_sync_en, else 2, from
//                           tt-metal's generated DST_SYNC_MODE (llk-regen unit.U08: the 8 fp32 tiles of square's
//                           call sites fit one Dest section only with full sync). A kernel's own define wins

#pragma once

#include <cstdint>

#if __has_include("chlkc_descriptors.h")
#include "chlkc_descriptors.h"
#endif
#include "tensix_types.h"  // DataFormat

#if defined(DST_SYNC_MODE) && !defined(LLK2_DEST_SECTIONS)
#include "llk_defs.h"  // ckernel::DstSync, which DST_SYNC_MODE names
namespace llk2_jit {
inline constexpr std::uint32_t dest_sections = (::ckernel::DST_SYNC_MODE == ::ckernel::DstSync::SyncFull) ? 1u : 2u;
}  // namespace llk2_jit
#define LLK2_DEST_SECTIONS (::llk2_jit::dest_sections)
#endif

#define LLK2_CB_ID_FORMAT(cb) static_cast<DataFormat>(unpack_src_format[static_cast<std::uint32_t>(cb)])

#ifndef LLK2_CB_FORMAT
#define LLK2_CB_FORMAT(name) static_cast<DataFormat>(get_named_compile_time_arg_val(name "_format"))
#endif
