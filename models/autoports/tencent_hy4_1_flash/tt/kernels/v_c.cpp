// standalone (tests/test_v_sel.py)
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_c.hpp"
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(vs::C_Q, vs::C_KEY, vs::C_S);
    for (uint32_t i = 0, n = get_common_arg_val<uint32_t>(vs::A_END + 1); i < n; ++i) vs::item(i + 1);
}
