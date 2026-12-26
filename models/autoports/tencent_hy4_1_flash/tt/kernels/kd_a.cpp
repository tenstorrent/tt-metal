// attention core of the decode program, data movement A: k_a.cpp for the sliding-window layers, d_a.hpp for the sparse ones
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_dm.h"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_a.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/kd_items.hpp"
#ifdef KD_SPARSE_ONLY
void kernel_main() {
    kd::for_items(WHO, 0, refresh, [](const Layer&) {});
    noc_async_full_barrier();
}
#else
#define for_layers kd::for_items
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_a.cpp"
#endif
