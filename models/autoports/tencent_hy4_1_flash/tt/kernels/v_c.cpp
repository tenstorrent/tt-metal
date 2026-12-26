// standalone (tests/test_v_sel.py)
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_kc.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_table.hpp"
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(vs::C_Q, vs::C_KEY, vs::C_S);
    v_items([](const vs::Job& j) {
        UNPACK((v_slow(2, j.seq, now)));
        vs::item(j.seq);
        if (get_compile_time_arg_val(0)) vs::keys(j);
    });
}
