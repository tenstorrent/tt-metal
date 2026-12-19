// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Merged writer: both routed-expert implementations in ONE binary, run one after the other on the whole grid -- the
// unified implementation for every expert above the token threshold, then moe_fused_swiglu for the rest. A program
// holds one kernel per processor per core, so the two passes share this binary; the host merges the two programs
// (hybrid_program_factory.cpp).
#include "hybrid_dfb_shims.hpp"
// The fused body reads the unified pass's weight sequences, which the host binds once for both
// (hybrid_program_factory.cpp).
namespace hyb_fused::tensor {
using namespace ::tensor;
inline constexpr auto w_ups = ::tensor::up_projs;
inline constexpr auto w_downs = ::tensor::down_projs;
}  // namespace hyb_fused::tensor
#include "hybrid_fused_semaphores.hpp"

#define HYB_NS hyb_fused
#include "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/moe_fused_swiglu/device/kernels/moe_fused_swiglu_writer.cpp"
#undef HYB_NS
// The namespace isolates symbols, not macros: the fused body's private macros must not reach the unified body.
#undef MaybeDeviceZoneScope
#undef CT

#define HYB_NS hyb_unified
#include "dataflow/unified_routed_expert_ffn_writer.cpp"
#undef HYB_NS

#include "hybrid_pass_barrier.hpp"

void kernel_main() {
    hyb_unified::kernel_main();
    // Both passes' DFBs and semaphores share this core's L1, so the second pass cannot start anywhere until the first
    // has finished everywhere.
    hybrid_pass_barrier();
    hyb_fused::kernel_main();
}
