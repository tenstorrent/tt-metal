// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Merged compute: both routed-expert implementations in ONE binary on the TRISC triple, run one after the other --
// the unified implementation for every expert above the token threshold, then moe_fused_swiglu for the rest; see
// hybrid_reader.cpp. Unified first because, overlapped with combine, combine still has the last expert to send after
// the routed expert ends, and ending on the small fused experts keeps that tail short.

// The merged binary only just fits the kernel-config buffer. Size-optimise the pack thread: it frees ~2.6 KB for
// ~0.2% device time. Unpack and math keep the kernel's O3 -- the unpacker feeds the matmul, and Os there measured up
// to 2.5x slower.
#if defined(TRISC_PACK)
#pragma GCC optimize("Os")
#endif

// Ahead of the LLK pack lib: it renames the pack source-format table that lib reads.
#include "hybrid_pack_precision.hpp"
// Both implementations name their bias DFBs alike, so the host binds the fused ones as fused_<name>
// (hybrid_program_factory.cpp); this maps the fused body's names back. Every other name it uses is the merged
// kernel's own, found through the using-directive.
#ifdef FUSE_BIAS
namespace hyb_fused::dfb {
using namespace ::dfb;
inline constexpr auto gate_bias = ::dfb::fused_gate_bias;
inline constexpr auto up_bias = ::dfb::fused_up_bias;
inline constexpr auto down_bias = ::dfb::fused_down_bias;
}  // namespace hyb_fused::dfb
#endif

#include "hybrid_dfb_shims.hpp"
#define HYB_NS hyb_fused
#include "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/moe_fused_swiglu/device/kernels/moe_fused_swiglu_compute.cpp"
#undef HYB_NS
// The namespace isolates symbols, not macros: the fused body's private macros must not reach the unified body.
// BINARY_ACT_TILE is the one that bites -- the two bodies define it with different arity, so a leak miscompiles.
// Host-supplied defines (FP32_DEST_ACC_EN, FUSE_BIAS, the activation selectors) stay: both passes see the one
// op-level choice.
#undef FUSED_BINARY_ACT
#undef BINARY_ACT_INIT
#undef BINARY_ACT_TILE
#undef MaybeDeviceZoneScope
#undef CT

#define HYB_NS hyb_unified
// The unified pass's unpack and math at O2, not the binary's O3, to give the kernel-config buffer the room the merged
// program needs: this pass's matmuls run on large M, where O2 measured within noise, while the fused pass is
// compute-bound from 64 tokens and loses up to 1.9x at O2. The pack thread keeps the file-wide Os above.
#if !defined(TRISC_PACK)
#pragma GCC push_options
#pragma GCC optimize("O2")
#endif
#include "compute/fused_swiglu.cpp"
#if !defined(TRISC_PACK)
#pragma GCC pop_options
#endif
#undef HYB_NS

void kernel_main() {
    // The one hardware startup, for the pass that runs first. It is MMIO against UNPACK/MATH/PACK and needs them
    // idle, so each body only points the configured units at its own operands.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0_x, dfb::in1_gate, dfb::mm_partials_gu);
    // Round FPU results into the bf16 DEST stochastically, for both passes, as the fused implementation does alone.
    // The PRNG is reseeded on every launch so the output is bitwise reproducible.
    UNPACK((_llk_unpack_configure_stoch_rnd_<ckernel::StochRndType::Fpu>()));
    MATH((ckernel::init_prng_seed(0x5EED1234u)));
    hyb_unified::kernel_main();
    hyb_fused::kernel_main();
}
