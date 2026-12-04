// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Standalone GDN stage program (tt/mk/gdn_stage.py GdnStage.__call__ / time_us): the stage config from compile-time
// args, shared by the three kernels. CT: 0..8 CB_VEC, CB_CONV, CB_HC, CB_S, CB_VEC2, CB_DELTA, CB_ST, CB_ON, CB_SCR;
// 9 IN_FP32, 10 IN_DRAM, 11 OUT_DRAM, 12 SCALE_BITS, 13 EPS_BITS, 14 INV_V_BITS, 15 REPS (timing: the stage looped).
// RT: head, b0, bstep, nb, in, conv, hc, state, out addresses.
#pragma once

#include <cstdint>

struct GdnStandaloneCfg {
    static constexpr uint32_t CB_VEC = get_compile_time_arg_val(0);
    static constexpr uint32_t CB_CONV = get_compile_time_arg_val(1);
    static constexpr uint32_t CB_HC = get_compile_time_arg_val(2);
    static constexpr uint32_t CB_S = get_compile_time_arg_val(3);
    static constexpr uint32_t CB_VEC2 = get_compile_time_arg_val(4);
    static constexpr uint32_t CB_DELTA = get_compile_time_arg_val(5);
    static constexpr uint32_t CB_ST = get_compile_time_arg_val(6);
    static constexpr uint32_t CB_ON = get_compile_time_arg_val(7);
    static constexpr uint32_t CB_SCR = get_compile_time_arg_val(8);
    static constexpr bool IN_FP32 = get_compile_time_arg_val(9) != 0;
    static constexpr bool IN_DRAM = get_compile_time_arg_val(10) != 0;
    static constexpr bool OUT_DRAM = get_compile_time_arg_val(11) != 0;
    static constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(12);
    static constexpr uint32_t EPS_BITS = get_compile_time_arg_val(13);
    static constexpr uint32_t INV_V_BITS = get_compile_time_arg_val(14);
    static constexpr uint32_t CB_TS = 9;
    static constexpr int WAIT_SEM = -1;
    static constexpr int SIGNAL_SEM = -1;
};
constexpr uint32_t GDN_REPS = get_compile_time_arg_val(15);

inline GdnRt gdn_standalone_rt() {
    GdnRt a{};
    a.head = get_arg_val<uint32_t>(0);
    a.b0 = get_arg_val<uint32_t>(1);
    a.bstep = get_arg_val<uint32_t>(2);
    a.nb = get_arg_val<uint32_t>(3);
    a.in_addr = get_arg_val<uint32_t>(4);
    a.conv_addr = get_arg_val<uint32_t>(5);
    a.hc_addr = get_arg_val<uint32_t>(6);
    a.s_addr = get_arg_val<uint32_t>(7);
    a.out_addr = get_arg_val<uint32_t>(8);
    return a;
}
