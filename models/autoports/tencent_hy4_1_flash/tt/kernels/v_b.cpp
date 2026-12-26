// standalone (tests/test_v_sel.py): the items of the test's table
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_b.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_kb.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_table.hpp"
void kernel_main() {
    v_items([](const vs::Job& j) {
        v_slow(1, j.seq, vs::clock);
        vs::item(j);
        if (get_compile_time_arg_val(0)) vs::keys(j);
    });
    noc_async_full_barrier();
}
