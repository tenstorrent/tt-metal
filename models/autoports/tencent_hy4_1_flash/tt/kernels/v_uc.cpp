// standalone (tests/test_v_sel.py)
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_uc.hpp"
void kernel_main() {
    compute_kernel_hw_startup(vs::C_INT, vs::C_INTO);
    const volatile uint32_t* t = reinterpret_cast<const volatile uint32_t*>(get_common_arg_val<uint32_t>(vs::A_END));
    const uint32_t me = get_arg_val<uint32_t>(0);
    for (uint32_t i = 0, n = get_common_arg_val<uint32_t>(vs::A_END + 1); i < n; ++i) {
        if (vs::batches_of(t[i * 32 + me], 0)) vs::sums(get_common_arg_val<uint32_t>(vs::A_END + 3) + i + 1);
    }
}
