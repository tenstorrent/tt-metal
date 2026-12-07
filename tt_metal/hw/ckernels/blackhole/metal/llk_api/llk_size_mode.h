// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "llk_defs.h"

// Programs with this many circular buffers sit near the kernel config buffer limit (hybrid_routed_expert clears it by a few
// hundred bytes on main), so they take main's code size. Counted from unpack_src_format, and for the GDN kernels also
// MATH_FIDELITY, which every TRISC sees.
namespace ckernel {

inline constexpr std::uint32_t llk_size_mode_min_cbs = 36;  // hybrid_routed_expert has 37-39, no other kernel more than 33
// The chunk gated delta rule kernels (chunk_gdn_prep, chunk_gated_delta_rule) map CBs 0-31 at HiFi4 with a 32-bit DEST;
// with the device profiler on, chunk_gdn_prep clears the limit by 1 KB on main
inline constexpr std::uint32_t llk_size_mode_gdn_cbs = 32;

// Whether an entry of a format array holds the given DataFormat
template <typename T>
constexpr bool llk_format_is(const T format, const DataFormat expected) {
    return format == static_cast<T>(expected);
}

template <std::size_t n, typename T>
constexpr std::uint32_t llk_configured_cbs(const T (&formats)[n]) {
    std::uint32_t count = 0;
    for (std::size_t i = 0; i < n; i++) {
        count += !llk_format_is(formats[i], DataFormat::Invalid);
    }
    return count;
}

// Whether a format array entry is Int32 or UInt32
template <typename T>
constexpr bool llk_int32_format(const T format) {
    return llk_format_is(format, DataFormat::Int32) || llk_format_is(format, DataFormat::UInt32);
}

// Whether any CB of the kernel holds Int32 or UInt32 data
template <std::size_t n, typename T>
constexpr bool llk_int32_cbs(const T (&formats)[n]) {
    for (std::size_t i = 0; i < n; i++) {
        if (llk_int32_format(formats[i])) {
            return true;
        }
    }
    return false;
}
// Whether any CB of the kernel holds integer data: Int32, UInt32, UInt16, UInt8 or Int8
template <std::size_t n, typename T>
constexpr bool llk_int_cbs(const T (&formats)[n]) {
    for (std::size_t i = 0; i < n; i++) {
        if (llk_int32_format(formats[i]) || llk_format_is(formats[i], DataFormat::UInt16) ||
            llk_format_is(formats[i], DataFormat::UInt8) || llk_format_is(formats[i], DataFormat::Int8)) {
            return true;
        }
    }
    return false;
}
template <std::size_t n, typename T>
constexpr bool llk_gdn_kernel(const T (&formats)[n], const MathFidelity fidelity, const bool fp32_dest) {
    return llk_configured_cbs(formats) == llk_size_mode_gdn_cbs && fidelity == MathFidelity::HiFi4 && fp32_dest;
}

}  // namespace ckernel

// Use after the JIT descriptors (chlkc_descriptors.h), where unpack_src_format is defined. The ring SDPA kernels
// (ring_joint_sdpa, sliding_ring_sdpa: those given SLIDING_HALO_SLOT_COUNT) also sit 1 KB under the limit on main.
#define LLK_SIZE_MODE_GDN (::ckernel::llk_gdn_kernel(unpack_src_format, MATH_FIDELITY, DST_ACCUM_MODE))
#if defined(SLIDING_HALO_SLOT_COUNT)
#define LLK_SIZE_MODE true
#else
#define LLK_SIZE_MODE \
    (::ckernel::llk_configured_cbs(unpack_src_format) >= ::ckernel::llk_size_mode_min_cbs || LLK_SIZE_MODE_GDN)
#endif

// SDPA kernels whose program factory defines DHT_GRANULARITY (sdpa, joint, ring_distributed, ring_joint, exp_ring_joint, sliding_ring,
// sparse_ring, decode) keep main's per tile srcA Z stride rewrite; the others (sparse_sdpa, sparse_sdpa_msa) skip it.
#if defined(DHT_GRANULARITY)
#define LLK_DATACOPY_SIZE_MODE true
#else
#define LLK_DATACOPY_SIZE_MODE LLK_SIZE_MODE
#endif

// A kernel with a 32-bit DEST and an Int32 or UInt32 CB. unpack_src_format lists every CB, and the control CBs of the
// unary work queue are UInt32, so a Float32 kernel on that path reads true: it keeps main's unpack, losing only the early poll.
#define LLK_U2D_INT_KERNEL (DST_ACCUM_MODE && ::ckernel::llk_int32_cbs(unpack_src_format))
// Unpack to dest takes main's per-tile handshake (the math RISC takes its own post back) at 16-bit DEST, in a size-mode
// or DHT_GRANULARITY kernel and in a kernel with an integer CB (Int32, UInt32, UInt16, UInt8, Int8). Any other 32-bit
// DEST kernel takes the handshake where the unpack thread takes the math post.
#define LLK_U2D_MAIN_HANDSHAKE (LLK_DATACOPY_SIZE_MODE || !DST_ACCUM_MODE || ::ckernel::llk_int_cbs(unpack_src_format))
