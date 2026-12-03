// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Hardware register map for the DRISC-visible Blackhole GDDR Memory Controller (MC) — do not include directly.
// The activity monitor block at the end is host-visible and not guarded.

#ifdef COMPILE_FOR_DRISC

// GDDR Memory Controller Multi-Port Front End (MPFE) priority fields.
// The MC register names P1/P2/P3 correspond to the Blackhole DRAM tile names D0/D1/D2.
#define GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_P1_REG_ADDR (0xFC105830u)
#define GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_P2_REG_ADDR (0xFC105834u)
#define GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_P3_REG_ADDR (0xFC105838u)

#define GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_MASK (0x7u)
#define GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT (0x0u)

#endif  // COMPILE_FOR_DRISC

// Activity monitor of the Blackhole GDDR controller, read by the host (tt_metal/impl/profiler/dram_controller.hpp).
// Every address is a DRAM tile register address; a host reads it at (GDDR_MC_HOST_REGISTER_WINDOW | address) through a
// DRAM tile. The monitor counts what the controller does over one interval and holds the counts of the last interval.
#define GDDR_MC_HOST_REGISTER_WINDOW (1ull << 40)
// Interval length in memory clocks; writing 0 stops counting and latches the counts.
#define GDDR_MC_ACTIVITY_MONITOR_INTERVAL_REG_ADDR (0xFC104A30u)
// AXI port resets (bits 2:0, all set on a controller that answers through this tile) and clock gating (bits 18:16).
#define GDDR_AXI_CTRL_REG_ADDR (0xFC200004u)
#define GDDR_AXI_CTRL_RESET_BITS (0x7u)
#define GDDR_AXI_CTRL_DYNAMIC_GATE_BITS (0x7u << 16)
// Bytes a full read or write command moves.
#define GDDR_MC_COMMAND_BYTES (64u)

// {name, address} of the 32-bit counters of the last interval; AXI ports are numbered 1 to 3.
#define GDDR_MC_ACTIVITY_MONITOR_COUNTERS(X) \
    X(RD_CMD, 0xFC10AC08u)                   \
    X(RD_AP_CMD, 0xFC10AC0Cu)                \
    X(WR_CMD, 0xFC10AC00u)                   \
    X(WR_AP_CMD, 0xFC10AC04u)                \
    X(ACT_CMD, 0xFC10AC14u)                  \
    X(PRECHARGE_CMD, 0xFC10AC18u)            \
    X(PRECHARGE_ALL_CMD, 0xFC10AC1Cu)        \
    X(REFRESH_CMD, 0xFC10AC10u)              \
    X(POWER_DOWN_CYCLES, 0xFC10AC20u)        \
    X(SELF_REFRESH_CYCLES, 0xFC10AC24u)      \
    X(RD_TO_WR_SWITCH, 0xFC10AC28u)          \
    X(REORDER_AGE_LIMIT, 0xFC10AC2Cu)        \
    X(RMW_CYCLE, 0xFC10AC30u)                \
    X(QUEUE_SUM_LO, 0xFC10ACA0u)             \
    X(QUEUE_SUM_HI, 0xFC10ACA4u)             \
    X(AXI1_CLOCKS, 0xFC10AC34u)              \
    X(AXI2_CLOCKS, 0xFC10AC38u)              \
    X(AXI3_CLOCKS, 0xFC10AC3Cu)              \
    X(AXI1_AW, 0xFC10AC40u)                  \
    X(AXI2_AW, 0xFC10AC44u)                  \
    X(AXI3_AW, 0xFC10AC48u)                  \
    X(AXI1_AW_STALL, 0xFC10AC4Cu)            \
    X(AXI2_AW_STALL, 0xFC10AC50u)            \
    X(AXI3_AW_STALL, 0xFC10AC54u)            \
    X(AXI1_AR, 0xFC10AC58u)                  \
    X(AXI2_AR, 0xFC10AC5Cu)                  \
    X(AXI3_AR, 0xFC10AC60u)                  \
    X(AXI1_AR_STALL, 0xFC10AC64u)            \
    X(AXI2_AR_STALL, 0xFC10AC68u)            \
    X(AXI3_AR_STALL, 0xFC10AC6Cu)            \
    X(AXI1_W, 0xFC10AC70u)                   \
    X(AXI2_W, 0xFC10AC74u)                   \
    X(AXI3_W, 0xFC10AC78u)                   \
    X(AXI1_W_STALL, 0xFC10AC7Cu)             \
    X(AXI2_W_STALL, 0xFC10AC80u)             \
    X(AXI3_W_STALL, 0xFC10AC84u)             \
    X(AXI1_R, 0xFC10AC88u)                   \
    X(AXI2_R, 0xFC10AC8Cu)                   \
    X(AXI3_R, 0xFC10AC90u)                   \
    X(AXI1_R_STALL, 0xFC10AC94u)             \
    X(AXI2_R_STALL, 0xFC10AC98u)             \
    X(AXI3_R_STALL, 0xFC10AC9Cu)
