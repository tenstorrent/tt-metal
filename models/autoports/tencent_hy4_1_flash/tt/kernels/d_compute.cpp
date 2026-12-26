// standalone (tests/test_dsa.py): the items of the test's table
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_c.hpp"
#define D_STARTUP compute_kernel_hw_startup<SrcOrder::Reverse>(dsa::C_L, dsa::C_P, dsa::C_P)
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_table.hpp"
