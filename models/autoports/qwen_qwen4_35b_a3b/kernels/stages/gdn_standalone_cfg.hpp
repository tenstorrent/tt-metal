// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Standalone GDN stage program (tt/mk/gdn_stage.py GdnStage.__call__ / time_us): the stage config from compile-time
// args, shared by the three kernels. CT: 0..8 CB_VEC, CB_CONV, CB_HC, CB_S, CB_VEC2, CB_DELTA, CB_ST, CB_ON, CB_SCR;
// 9 IN_FP32, 10 IN_DRAM, 11 OUT_DRAM, 12 SCALE_BITS, 13 EPS_BITS, 14 INV_V_BITS, 15 REPS (timing: the stage looped),
// 16 SPLIT, 17 IN_TR, 18 OUT_TR, 19 CB_RECW, 20 CB_PSUM, 21 CB_PIN, 22 XSEM (semaphore id), 23 IN_PERM, 24 CH (chain
// length, 1 = off), 25 CB_CHR, 26 CHSEM (semaphore id), 27 SEL_DRAM, 28 SEL.
// RT: 0 head, 1 blk, 2 b0, 3 bstep, 4 nb, 5..9 in, conv, hc, state, out addresses, 10..11 timeline probe (address,
// row), 12 sel address (SEL), 13.. the peers' NoC (x, y).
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
    static constexpr uint32_t SPLIT = get_compile_time_arg_val(16);
    static constexpr uint32_t IN_TR = get_compile_time_arg_val(17);
    static constexpr uint32_t OUT_TR = get_compile_time_arg_val(18);
    static constexpr uint32_t CB_RECW = get_compile_time_arg_val(19);
    static constexpr uint32_t CB_PSUM = get_compile_time_arg_val(20);
    static constexpr uint32_t CB_PIN = get_compile_time_arg_val(21);
    static constexpr uint32_t XSEM = get_compile_time_arg_val(22);
    static constexpr bool IN_PERM = get_compile_time_arg_val(23) != 0;
    static constexpr uint32_t CH = get_compile_time_arg_val(24);
    static constexpr uint32_t CB_CHR = get_compile_time_arg_val(25);
    static constexpr uint32_t CHSEM = get_compile_time_arg_val(26);
    static constexpr uint32_t SEL_DRAM = get_compile_time_arg_val(27);
    static constexpr bool SEL = get_compile_time_arg_val(28) != 0;
    static constexpr uint32_t IN_MODE = 0, OUT_MODE = 0, IN_P = 1, IN_H = 1;
    static constexpr uint32_t POLL = 32;
    static constexpr uint32_t ABL = GDN_ABL;  // gdn.hpp (defines GDN_ABL 0 unless set)
    static constexpr uint32_t POS = 0, POS_DRAM = 0, CB_POS = 0;
    static constexpr uint32_t CB_TS = 9;
    static constexpr int WAIT_SEM = -1;
    static constexpr int SIGNAL_SEM = -1;
};
constexpr uint32_t GDN_REPS = get_compile_time_arg_val(15);

inline GdnRt gdn_standalone_rt() {
    GdnRt a{};
    a.head = get_arg_val<uint32_t>(0);
    a.blk = get_arg_val<uint32_t>(1);
    a.b0 = get_arg_val<uint32_t>(2);
    a.bstep = get_arg_val<uint32_t>(3);
    a.nb = get_arg_val<uint32_t>(4);
    a.in_addr = get_arg_val<uint32_t>(5);
    a.conv_addr = get_arg_val<uint32_t>(6);
    a.hc_addr = get_arg_val<uint32_t>(7);
    a.s_addr = get_arg_val<uint32_t>(8);
    a.out_addr = get_arg_val<uint32_t>(9);
    a.sel_addr = get_arg_val<uint32_t>(12);
    a.peers_arg0 = 13;
    a.xbase = 0;
    return a;
}
