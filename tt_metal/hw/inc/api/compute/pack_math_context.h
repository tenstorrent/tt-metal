// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The pack context records whether the last FPU op init was a matmul init and whether a pack-thread SFPU init ran, for the
// pack forms that pick their masks by it.
#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
#include "cpack_common.h"
#include "llk_kernel_flags.h"
namespace ckernel::packer {
template <int api>
struct llk_pack_matmul_api;
template <int api>
struct llk_pack_sfpu_api;
template <int api>
struct llk_pack_norm_api;
template <int api>
struct llk_pack_lofi_api;
template <int api>
struct llk_pack_sdpa_api;
template <>
struct llk_pack_lofi_api<1> {
    static constexpr bool value = MATH_FIDELITY == MathFidelity::LoFi;
};
}  // namespace ckernel::packer
#define PACK_MATH_CONTEXT(matmul) ckernel::packer::llk_pack_math_context<LLK_SIZE_MODE>(matmul)
#define PACK_SFPU_CONTEXT() ckernel::packer::llk_pack_sfpu_context<LLK_SIZE_MODE>()
// Marks the kernel as one of trait's ids, 1 to ids.
#define PACK_MARK_API(trait, id, ids)                                  \
    namespace ckernel::packer {                                        \
    static_assert((id) >= 1 && (id) <= (ids), #trait ": id out of range"); \
    template <>                                                        \
    struct trait<id> {                                                 \
        static constexpr bool value = true;                            \
    };                                                                 \
    }
// A matmul API header marks the kernel: only such a kernel can be in a matmul context.
#define PACK_MATMUL_API(api) PACK_MARK_API(llk_pack_matmul_api, api, ckernel::packer::llk_pack_matmul_api_ids)
// The norm API header marks the norm kernels, which include the matmul API without being bound by matmul.
#define PACK_NORM_API() PACK_MARK_API(llk_pack_norm_api, 1, 1)
// So does a header of a pack-thread SFPU init: only such a kernel can reach the pack-thread SFPU context.
#define PACK_SFPU_API(api) PACK_MARK_API(llk_pack_sfpu_api, api, ckernel::packer::llk_pack_sfpu_api_ids)
// The SDPA SFPU header marks the SDPA kernels.
#define PACK_SDPA_API() PACK_MARK_API(llk_pack_sdpa_api, 1, 1)
#else
#define PACK_MATH_CONTEXT(matmul)
#define PACK_SFPU_CONTEXT()
#define PACK_MATMUL_API(api)
#define PACK_SFPU_API(api)
#define PACK_NORM_API()
#define PACK_SDPA_API()
#endif
