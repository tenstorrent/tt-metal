// Prefill, start, compute: BN tiles from rows, bf16 -> fp32
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"
void kernel_main() {
    constexpr uint32_t RM = 0, OUT = 1;
    compute_kernel_hw_startup(RM, OUT);
    tilize_init(RM, BN, OUT);
    cb_wait_front(RM, BN);
    cb_reserve_back(OUT, BN);
    tilize_block(RM, BN, OUT);
    cb_push_back(OUT, BN);
}
