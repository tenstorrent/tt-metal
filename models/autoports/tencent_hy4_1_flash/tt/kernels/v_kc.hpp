// K core of the layer, compute, behind the selection: norm of the new tokens' keys, pooled keys of finished groups (d_c.hpp: keys)
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_c.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_c.hpp"
namespace vs {
void keys(const Job& J) {
    if (get_arg_val<uint32_t>(0) != key_core(J.sub)) return;
    const uint32_t B = get_common_arg_val<uint32_t>(V_ARG0 + A_VK), chip = get_common_arg_val<uint32_t>(V_ARG0 + A_CHIP), C = B + (J.sub >> 3 & 1) * KCS;
    dsa::B = B + KW_TKS - dsa::TKS;  // key_product() takes the tokens from there
    auto go = [] { UNPACK((cb_wait_front(VGO, 1), cb_pop_front(VGO, 1), ckernel::invalidate_data_cache())); };
    auto done = [](uint32_t cb, uint32_t to) {
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format<true>(cb);
        dsa::put(cb, to, 0);
        tile_regs_release();
        PACK((ckernel::tensix_sync()));
    };
    for (uint32_t u = 0; u < U; ++u) {
        const uint32_t pos = J.pos[u], in = B + KIN + u * KINS;
        if ((int32_t)pos < 0 || (pos >> 2 & 3) != chip) continue;
        go();
        begin_sfpu(C_F32);
        tile_regs_acquire();
        dsa::get(C_F32, in, 0);
        dsa::get(C_F32, C + KC_NT, 1);
        BSFPU(rms_norm<128>);
        done(dsa::C_B16, B + KW_OUT);
        dsa::tell(VSB);
        if ((pos & 3) != 3) continue;
        go();
        dsa::key_product(C + KC_G - dsa::B, B + KW_G);
        dsa::key_product(C + KC_V - dsa::B, B + KW_V);
        dsa::packed();
        begin_sfpu(C_F32);
        for (uint32_t j = 0; j < 2; ++j) {
            tile_regs_acquire();
            dsa::get(C_F32, B + KW_G + j * 4096, 0);
            dsa::get(C_F32, B + KW_V + j * 4096, 1);
            dsa::get(C_F32, C + KC_APE + j * 4096, 2);
            BSFPU(pool);
            done(dsa::C_O32, B + KW_PO + j * 4096);
        }
        dsa::packed();
#ifdef TRISC_UNPACK
        ckernel::invalidate_data_cache();
        for (uint32_t g = 0; g < 8; ++g) {  // row 0 of the eight faces, one after the other
            for (uint32_t w = 0; w < 16; ++w) W(B + KW_LIN + g * 64)[w] = W(B + KW_PO + g * 1024)[w];
        }
        (void)*W(B + KW_LIN + 508);
#endif
        tile_regs_acquire();
        dsa::get(C_F32, B + KW_LIN, 0);
        dsa::get(C_F32, C + KC_NK, 1);
        BSFPU(rms_norm<128>);
        dsa::get(C_F32, in + 512, 2);
        dsa::get(C_F32, C + KC_R3, 3);
        BSFPU(rope_key);
        done(dsa::C_F16, B + KW_KEY);
        dsa::tell(VSB);
    }
}
}  // namespace vs
