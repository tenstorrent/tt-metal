#include "bnd_compute.hpp"
void kernel_main() {
    using namespace bnd;
    const uint32_t B = get_common_arg_val<uint32_t>(0), gen0 = get_common_arg_val<uint32_t>(3), iters = get_common_arg_val<uint32_t>(4);
    compute_kernel_hw_startup(C_DST, C_O32);
    for (uint32_t gen = gen0; gen < gen0 + iters; ++gen) {
    cb_wait_front(H_P, 1);
    cb_pop_front(H_P, 1);
    begin_sfpu();
    tile_regs_acquire();
    load(B + IN, 0);
    load(B + IN + T32, 1);
    BSFPU(owner_sum);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format<true>(C_P);
    wr_at(C_P, B + PO);
    pack_tile<true>(2, C_P, 0);
    tile_regs_release();
    cb_reserve_back(H_STATS, 1);
    cb_push_back(H_STATS, 1);

    cb_wait_front(H_P, 1);
    cb_pop_front(H_P, 1);
    pack_reconfig_data_format<true>(C_O32);
    for (uint32_t j = 0; j < 2; ++j) {
        tile_regs_acquire();
        begin_sfpu(C_P);
        rd_at(C_P, B + P + (gen & 1) * 512);
        copy_tile(C_P, 0, 1);
        begin_sfpu();
        load(B + V + j * T32, 0);
        load(B + N + j * T32, 2);
        if (j) BSFPU(owner_a<1>) else BSFPU(owner_a<0>)
        tile_regs_commit();
        tile_regs_wait();
        wr_at(C_O32, B + V + j * T32);
        pack_tile<true>(0, C_O32, 0);
        wr_at(C_O32, B + VR + j * T32);
        pack_tile<true>(1, C_O32, 0);
        tile_regs_release();
    }
    PACK((ckernel::tensix_sync()));  // VR is read back by the unpacker below
    cb_reserve_back(H_X, 1);
    cb_push_back(H_X, 1);
    cb_wait_front(H_X, 1);
    cb_pop_front(H_X, 1);
    reconfig_full_operand<SrcOrder::Reverse>(C_16, C_32);
    pack_reconfig_data_format<true>(C_O16);
    matmul_block_init(C_16, C_32, 1, 1, 1, 2);
    rd_at(C_16, B + VR);
    tile_regs_acquire();
    rd_at(C_32, B + VR);
    for (uint32_t j = 0; j < 2; ++j) matmul_block(C_16, C_32, 2 * j, j, 0, 1, 1, 1, 2);
    rd_at(C_32, B + F);
    for (uint32_t j = 0; j < 2; ++j) matmul_block(C_16, C_32, 2 * j, j, 1, 1, 1, 1, 2);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    BSFPU(owner_f);
    tile_regs_commit();
    tile_regs_wait();
    wr_at(C_O16, B + G);
    pack_tile<true>(0, C_O16, 0);
    wr_at(C_O16, B + FO);
    pack_tile<true>(1, C_O16, 0);
    tile_regs_release();
    cb_reserve_back(H_STATS, 1);
    cb_push_back(H_STATS, 1);

    begin_sfpu();
    cb_wait_front(H_K, 1);
    cb_pop_front(H_K, 1);
    for (uint32_t j = 0; j < 2; ++j) {
        tile_regs_acquire();
        load(B + V + j * T32, 0);
        load(B + K, 1);
        load(B + N + j * T32, 2);
        BSFPU(owner_b);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format<true>(C_OX);
        wr_at(C_OX, B + X + j * 64);
        pack_tile<true>(3, C_OX, 0);
        cb_reserve_back(H_STATS, 1);
        cb_push_back(H_STATS, 1);
        pack_reconfig_data_format<true>(C_O32);
        wr_at(C_O32, B + V + j * T32);
        pack_tile<true>(0, C_O32, 0);
        tile_regs_release();
    }
    }
}
