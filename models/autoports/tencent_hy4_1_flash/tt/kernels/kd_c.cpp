// attention core of the decode program, compute: k_compute.cpp for the sliding-window layers, d_c.hpp for the sparse ones
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_c.hpp"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/eltwise_unary/exp.h"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_common.h"
#ifndef KD_SPARSE_ONLY
namespace kd { inline void back(); }
#define KD_AFTER kd::back()
#endif
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/kd_items.hpp"
#ifdef KD_SPARSE_ONLY
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(dsa::C_L, dsa::C_P, dsa::C_P);
    kd::for_items(WHO_C, 0, [] { ckernel::invalidate_data_cache(); }, [](const Layer&) {});
}
#else
namespace kd {
inline void back() {  // the formats and the replay buffer as k_compute.cpp sets them once
    reconfig_full_operand<SrcOrder::Reverse>(CB_IN0, CB_IN1);
    pack_reconfig_data_format<true>(CB_OUT);
    sfpu_row_sum_init();
}
}  // namespace kd
#define for_layers kd::for_items
#define now k_now
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_compute.cpp"
#endif
