// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Merged reader: both routed-expert implementations in ONE binary, run one after the other on the whole grid -- the
// unified implementation for every expert above the token threshold, then moe_fused_swiglu for the rest. A program
// holds one kernel per processor per core, so the two passes share this binary; the host merges the two programs
// (hybrid_program_factory.cpp).

// Both implementations name their bias DFBs and bias tensor sequences alike, so the host binds the fused ones as
// fused_<name> (hybrid_program_factory.cpp); this maps the fused body's names back. Every other name it uses is the
// merged kernel's own, found through the using-directives.
#ifdef FUSE_BIAS
namespace hyb_fused::dfb {
using namespace ::dfb;
inline constexpr auto gate_bias = ::dfb::fused_gate_bias;
inline constexpr auto up_bias = ::dfb::fused_up_bias;
inline constexpr auto down_bias = ::dfb::fused_down_bias;
}  // namespace hyb_fused::dfb
namespace hyb_fused::tensor {
using namespace ::tensor;
inline constexpr auto gate_biases = ::tensor::fused_gate_biases;
inline constexpr auto up_biases = ::tensor::fused_up_biases;
inline constexpr auto down_biases = ::tensor::fused_down_biases;
}  // namespace hyb_fused::tensor
#endif

#include "hybrid_fused_semaphores.hpp"

#define HYB_NS hyb_fused
#include "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/moe_fused_swiglu/device/kernels/moe_fused_swiglu_reader.cpp"
#undef HYB_NS
// The namespace isolates symbols, not macros: the fused body's private macros must not reach the unified body.
#undef MaybeDeviceZoneScope
#undef CT

#define HYB_NS hyb_unified
#include "dataflow/unified_routed_expert_ffn_reader.cpp"
#undef HYB_NS

#include "hybrid_pass_barrier.hpp"

void kernel_main() {
    hyb_unified::kernel_main();
    // Both passes' DFBs and semaphores share this core's L1, so the second pass cannot start anywhere until the first
    // has finished everywhere.
    hybrid_pass_barrier();
    hyb_fused::kernel_main();
}
