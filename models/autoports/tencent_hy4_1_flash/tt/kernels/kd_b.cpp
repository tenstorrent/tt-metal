// attention core of the decode program, data movement B: k_b.cpp for the sliding-window layers, d_b.hpp for the sparse ones
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_dm.h"
#if defined(DSA_FAST) || defined(DSA_LISTS) || defined(KV_LATE) || defined(DSA_COUNT)
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_b1.hpp"
#else
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_b.hpp"
#endif
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/kd_items.hpp"
#ifdef KD_SPARSE_ONLY
void kernel_main() {
    kd::for_items(WHO, 0, refresh, [](const Layer&) {});
    noc_async_full_barrier();
}
#else
#define for_layers kd::for_items
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_b.cpp"
#endif
