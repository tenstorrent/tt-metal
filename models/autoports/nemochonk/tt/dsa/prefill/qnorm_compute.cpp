// SPDX-License-Identifier: Apache-2.0
#include "norm.hpp"

void kernel_main() {
#ifdef NEMO_LOCAL_QNORM
    using Norm = index_norm::LayerNorm<24, 3, 52>;
#else
    using Norm = index_norm::LayerNorm<24, 3>;
#endif
    compute_kernel_hw_startup(Norm::x, Norm::one, Norm::mean);
    Norm::parameters();
    const uint32_t count = get_arg_val<uint32_t>(0);
    for (uint32_t i = 0; i < count; ++i) {
        Norm::row();
    }
}
