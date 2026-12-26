// standalone (tests/test_v_sel.py): the items of the test's table
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_u.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_table.hpp"
void kernel_main() {
    v_items([](const vs::Job& j) { vs::item(j); });
    noc_async_full_barrier();
}
