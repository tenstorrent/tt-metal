// standalone (tests/test_dsa.py): the items of the test's table
#if defined(DSA_FAST) || defined(DSA_LISTS) || defined(KV_LATE) || defined(DSA_COUNT)
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_b1.hpp"
#else
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_b.hpp"
#endif
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_table.hpp"
