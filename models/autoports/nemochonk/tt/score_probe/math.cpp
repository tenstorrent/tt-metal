// SPDX-License-Identifier: Apache-2.0
// Exercise the production tilizer, SFPU blend, rejection bounds and packer.
#define kernel_main full_prefill_attention
#include "../dsa/prefill/compute.cpp"
#undef kernel_main

void kernel_main() {
    using namespace pf;
    compute_kernel_hw_startup(Q_RM, Q);
    rank_scores(32 * get_compile_time_arg_val(11), true);
}
