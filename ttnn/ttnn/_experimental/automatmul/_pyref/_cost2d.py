# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""First-principles time model of the 2D multicast program (program_2d, plan2d chunks) and the shared AICLK model.

Port of qwen38-mm-bw/fp_model/model2d.py v2 (REPORT_2D.md "v2") + v3 (2026-11-17: measured writer table and the
all-NoC1 writer, paced read-ahead issue in the in1 sender, measured 1x1-subblock cycles; see fp_model/ab2d.py) + v4 (W4,
2026-11-17 afternoon, REPORT_2D.md "v4", MEAS_dm s10 / MEAS_cp s7-9: sender issue time, Q_RD 48, measured column / row
multicast costs, per-reader in1 cap, L1 page rate, 80-core writer points, in0 east / two-sender pricing options; the
fp_model's model2d.py now loads this file). Pure Python, no ttnn, no file reads: every constant is
embedded with its source tag ([M] measured, [B] borrowed, [D] derived, [A] assumed; CATALOG ids, MEAS_dm / MEAS_cp
sections, raw files). The program is simulated block by block over K with the CB slot counts program_2d allocates:

  per grid row     in0 sender (NCRISC, NoC1, grid column 0 = the far end of NoC1's route: wrong-corner path
                   reservation): page reads, wait for the row's receivers, linked multicast along the row, flag
                   - "tt"  (tt-metal's sender): read, barrier, multicast, in turn
                   - "amm" (kernels/mm2d_in0_sender.cpp, 3 slots): after reserving block k it issues block k + 1's reads
                     when that slot is free; noc_async_read stalls on the full request queue, so the issue is paced by
                     the responses and block k's multicast waits for it (MEAS_cp s6)
  per grid column  in1 sender (BRISC, NoC0, start corner): strip-row requests, busiest bank, row-0 aggregate cap; stock
                   or read-ahead (IN1_NSLOT = 3)
  every core       compute: kernel cycles per pair + fixed cost per K block + incoming NoC writes per block; the last
                   block reloads the partials; writer: one subblock in flight per core
  program          period = max(dispatch floor of program_2d's shape, kernel span + per-op overhead)
AICLK: the die's per-precision TDP contour of busy core-cycles per second (default: qb2-120-p03t08, amm10 tdp_probe x
cyc_probe), busy cycles = compute + 0.022 per DRAM byte + 0.011 per NoC-only byte (MEAS_cp s2, s3).

Speed (the planner prices every candidate): the AICLK fixed point is solved by regula falsi from a lower bracket (3-6
simulations instead of 14 bisection steps), and choose() visits candidates in order of a valid lower bound on their
time (compute, in0 and in1 streams at F_MAX) and stops once the bound exceeds the best time found: the same pick as an
exhaustive search.
"""
import math
import os
from functools import lru_cache

TB = {"bf16": 2048, "bf8": 1088, "bf4": 576}
JUMP = True  # steady-state extrapolation in simulate() (exact for the max-plus recursion; False: block by block)
TB_NAME = {2048: "bf16", 1088: "bf8", 576: "bf4"}
PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}

CONST = {
    "F_MAX": (1.35, "GHz AICLK cap [M+B] CLK-1"),
    "F_MIN": (0.800, "GHz AICLK floor: p300c firmware asic_fmin (fw_table.txt P300C_L / _R, 800 MHz in every bundle "
                     "19.2-19.17; aiclk_ppm.c clamps the target to >= fmin and caps fmin at 800): a load still above the "
                     "125 W TDP there stays at 0.800 GHz above TDP (no kernel NOPs: kernel_throttler_at_floor_en false) "
                     "[D] tt-zephyr-platforms; tt-regen-spec hw/blackhole/perf.yaml; DESIGN 2.10 (CLK)"),
    "F_CENSOR": (0.02, "a probe point within 2 % of F_MIN is on the clamp, not a TDP equilibrium (the 1 ms DVFS loop "
                       "dithers above the floor: a deeply clamped load reads 0.800, MEAS_cp s12; p01t01 0.806-0.815) [M] CLK"),
    # program period (MEAS_dm section 6)
    "FLOOR_A": (3.23, "us dispatch floor of an empty program_2d-shaped program, + FLOOR_B x cores [M] MEAS_dm s6"),
    "FLOOR_B": (0.0384, "us per core [M] MEAS_dm s6"),
    "OVH_A": (1.5, "us per op above the kernel span, + OVH_B x cores [M] MEAS_dm s6 (4x8: 1.49-1.50, 11x10: 1.65-1.67)"),
    "OVH_B": (0.0016, "us per core [M] MEAS_dm s6"),
    # activation page reads (in0 senders)
    "L_PAGE_DRAM": (0.43, "us first response of a 2 KB DRAM page [M] MEAS_dm s4 (0.43 idle, 0.47-0.55 under load)"),
    "L_PAGE_L1": (0.37, "us first response + barrier of an L1 page block [M] MEAS_dm s10 (500 cycles at 1.35 GHz; s4: "
                        "first response alone 0.21-0.27)"),
    "C_PG_DRAM_1": (70.0, "cycles per 2 KB DRAM page per reader, 1-4 readers [M] MEAS_dm s4 (69-71)"),
    "C_PG_DRAM_8": (84.0, "cycles per 2 KB DRAM page per reader, 8 readers [M] MEAS_dm s4"),
    "C_PG_L1": (34.0, "cycles per 2 KB L1 page per in0 reader, 8 grid-row readers at once, the sender's own page order [M] "
                      "MEAS_dm s10 (w4 pg probe: block = 500 + 34 x pages, 8-64 pages; MEAS_dm s4's 72-77 was a 16-page "
                      "barrier loop)"),
    "C1_BCLK": (180.0, "B/AICLK all column-0 NoC1 page readers together [M] MEAS_dm s5 (177-182)"),
    "C1_BCLK_8": (164.0, "B/AICLK the column-0 NoC1 page readers of 8 grid rows together [M] MEAS_dm s5 (W7: used with IN0_CONC, "
                         "c1_bclk)"),
    "CH_PG_GBPS": (54.5, "GB/s per DRAM channel for 2 KB page requests (bank-balance cap of the in0 column) [M] MEAS_dm s2 run A"),
    # weight strip reads (in1 senders, row 0, NoC0)
    "L_RD_IN1": (0.32, "us first response + barrier of a strip-row block [M] MEAS_dm s2 run B"),
    "C_REQ_IN1": (66.0, "cycles per read request per row-0 reader [M] W4d in situ (job 219989): 1088 B strip-row requests "
                        "(1-tile strips) issue start -> data, k16k 64 requests 4824 - L 432 = 69 per request, mtp_fc 16 "
                        "requests 64; was 50 (MEAS_dm s2 run B, alone)"),
    "IN1_CH_SHARE": (int(os.environ.get("AMM_2D_IN1_CH_SHARE", "1")), "W11: 2D in1 strip-row requests cost "
                     "C_REQ1_ALONE each plus the wait for an in0 page in service at the DRAM channel: u0 x S0 / 2 (u0 = "
                     "the channel's in0 occupancy, S0 = one 2 KB page at CH_PG_GBPS, the mean residual service of a "
                     "busy channel); 0 = C_REQ_IN1 for every 2D config (W4d)"),
    "C_REQ1_ALONE": (52.8, "cycles per in1 strip-row request with no in0 DRAM stream [M] W8 job 221532 (k16k M=1024 8x8 "
                           "ibw16, activation in L1): I1_RD 2535 + I1_BAR 1276 - L 432 = 3379 / 64 = 52.8; W8c job 221738 "
                           "same config 2542 + 1280 -> 53.0. With in0 from DRAM: p0 61.7, PFCAP 32 58.6 (W8c)"),
    "AGG_IN1_GBPS": (0.0, "GB/s all row-0 strip readers together; 0 = no aggregate cap (W4: the cap is per reader, RD1_GBPS). "
                          "Was 308 [M] MEAS_dm s2 run B (218-238 B/clk at 1.35 GHz, 11 readers, bf8); refuted as an aggregate "
                          "by MEAS_dm s10 in situ: 346 GB/s from 11 bf16 readers without binding (bf16_hifi2 M=256), and 10 "
                          "readers bind 10 % below 11 (gdn_inproj bf16 M=256)"),
    "RD1_GBPS": (30.0, "GB/s per row-0 strip reader (the cap is per reader: 11 readers 308 GB/s, 10 readers ~10 % less) [M] "
                       "MEAS_dm s2 run B (20-22 B/clk per reader at 1.35 GHz = 27-30 GB/s) and s10 in situ (gdn_inproj bf16 "
                       "M=256: 23-24 B/clk per reader with 10 and 11 columns; 11x8 85.5 us vs 10x8 93.7 us measured)"),
    "AGG_IN1_BCLK": (0.0, "B/AICLK all row-0 strip readers together, if a NoC-cycle limit (0 = use AGG_IN1_GBPS) [A] MEAS_dm "
                          "s2 run B 218-238 at 1.35 GHz; in situ (MEAS_dm s10) 231-262 B/clk, ~23-24 B/clk per reader"),
    "IN1_R0AGG": (1, "PF (TT1-4): the untransposed in1 senders (row-0 NoC0 strip readers) are priced by the row-0 aggregate "
                     "cap r0_bclk(readers) x AICLK (the door-row / reader-column link sharing of _noc.Sim, pf/simtab.py) and "
                     "their request issue / busiest bank / link, not by RD1_GBPS per reader. [M] in situ: gdn_inproj bf16 M=256 "
                     "10x8 (MEAS_dm s10C) period 8996 cycles for 10 x 208 KB = 2.08 MB: r0_bclk(10) 232 B/clk -> 8960; router "
                     "M=128 2D 8x4 L1 15.62 / DRAM 15.84 us measured (TT1), priced 17.58 / 17.59 with RD1, see DESIGN 2.4 (PF); "
                     "0 = RD1_GBPS per reader (W4)"),
    "IN1_EARLY": (int(os.environ.get("AMM_2D_IN1_EARLY", "1") == "1"), "PF: the read-ahead in1 sender (IN1_NSLOT 3) issues block "
                  "k + 1's strip reads before block k's barrier when k + 1's slot is free (per-block trids; kernel define "
                  "AMM_IN1_EARLY, program_2d reads the same env var); 0 = after the barrier (one first response per block "
                  "in the stream)"),
    "CH0_GBPS": (65.6, "GB/s per DRAM channel, request bytes (busiest-bank rate) [M] MEAS_dm s2 run B"),
    "REQ_A_NS": (5.0, "ns fixed cost per DRAM request [M] MEAS_dm s2 run A (3-7 ns)"),
    "LINK_B_CLK": (64.0, "B/AICLK NoC link / core port [B] NOC-1"),
    # multicast (linked data packets + flag)
    "MC_PR_CYC": (270.0, "cycles first packet: 256 + 14 + 16.06 x H [M] NOC-19, MEAS_dm s3"),
    "MC_PR_HOP": (16.06, "cycles per hop of the path reservation [M] NOC-19, MEAS_dm s3"),
    "H_WRONG": (27, "hops reserved from the wrong corner (program_2d's in0 sender) [M] MEAS_dm s3 (705-714 cycles)"),
    "IN0_OWNSLOT": (1, "the amm in0 sender's CB slots are freed by its own core's compute, which starts when the multicast "
                        "has left (not when the flag reaches the receivers) [M] MEAS_dm s12; 0 = v4 (receivers' compute)"),
    "H_EAST": (17, "effective hops of the east-end in0 sender's first row-multicast packet [M] W4 in situ (MEAS_dm s11): qsa_kv "
                   "M=1024 8x8 I0_MCAST 967 -> 816 cycles west -> east (the start-corner span formula, 7 hops, gives 655)"),
    "MC_PKT_CYC": (267.0, "cycles per further 16 KB linked packet [M] NOC-21"),
    "MC_PKT_DEST": (0.9, "cycles per destination per linked packet [M] NOC-21"),
    "Q_RD": (48, "read requests outstanding per reader before noc_async_read stalls (a count, not bytes) [M] MEAS_dm s10: "
                 "alone no stall up to 128 requests (1088 B .. 8704 B, 1.1 MB in flight to one bank); stall only when the "
                 "path is saturated, at 35-66 outstanding (11 row-0 readers, 8704 B); MEAS_cp s6 router in situ ~44"),
    "MC_RESP_SLOW": (1.0, "multicast slowdown while the sender's own read responses arrive [M] MEAS_dm s10 in situ: in0 row "
                          "multicasts after a 16-32-page prefetch run at the unslowed cost (qsa_kv 950 / 1560 cycles vs model "
                          "977 / 1523); the column multicast's cost is measured with responses landing (MC_COL_*)"),
    "C_ISS0_BLK": (106.0, "cycles per issued in0 page segment on the sender RISC (trid, flush, loop, zone) [M] W4d2 in situ "
                          "(job 220284, MEAS_dm s16): I0_ISS and I0_REST for 16 / 32 / 48 / 64 pages 653 / 1210 / 1759 / 2294 "
                          "and 655 / 1206 / 1750 / 2292 = 106 + 34 per page; was 180 + 28 (MEAS_dm s10, 16-32 pages)"),
    "C_ISS0_PG": (34.0, "cycles per in0 page read issued [M] W4d2 in situ (see C_ISS0_BLK); MEAS_dm s10D L1 page loop 34"),
    "IN0_CONC": (int(os.environ.get("AMM_2D_IN0_CONC", "1")), "W7: in0 page rate = the column cap shared by the senders "
                 "whose read windows are open at once, 1 + (n - 1) x read duty (simulate); 0 = v5 (nby x rho and the "
                 "per-reader C_PG_DRAM)"),
    "MC_2S_OV": (int(os.environ.get("AMM_2D_MC_2S_OV", "1")), "W7 receiver-port sharing: the in0 row multicast runs "
                 "MC_RX_S slower over the share of it overlapped by in1 column multicasts into the same receivers, taken as "
                 "the in1 multicast's DUTY (in-situ overlap follows the duty, w7_mcov.py; REPORT_2D W7 item 3), and MC_2S is "
                 "not applied. NOT the refuted 'MC_2S x the simulated lockstep overlap' (DESIGN §3: that overlap was 0 where "
                 "0.5-0.7 is measured). 0 = the W4 form MC_2S x min(1, B1 / B0)"),
    "C_LOOP0": (200.0, "cycles per K block of the in0 sender loop outside read_pages and the multicast (flag, push, reserve, "
                       "barrier and semaphore checks) [M] W4d2 in situ (job 220284, no split): MCAST end -> next ISS 149, ISS "
                       "-> READ 38, READ 52, RECV 43, RECV -> MCAST 36 = 318 with 4 profiler zones of 20-40 each (MEAS_dm s10B) "
                       "-> ~200 without them; with the split the flag + flush before the rest (PKT_CYC) is part of it"),
    "IN0_WARM": (0.05, "estimate(): the duty iteration at a later clock of the clock solve starts this far above the "
                       "previous clock's duty (1.0 = always from 1.0); a speed setting, not a model term"),
    "C_LOOP0": (200.0, "cycles per K block of the in0 sender loop outside read_pages and the multicast (flag, push, reserve, "
                       "barrier and semaphore checks) [M] W4d2 in situ (job 220284, no split): MCAST end -> next ISS 149, ISS "
                       "-> READ 38, READ 52, RECV 43, RECV -> MCAST 36 = 318 with 4 profiler zones of 20-40 each (MEAS_dm s10B) "
                       "-> ~200 without them; with the split the flag + flush before the rest (PKT_CYC) is part of it"),
    "IN0_WARM": (0.05, "estimate(): the duty iteration at a later clock of the clock solve starts this far above the "
                       "previous clock's duty (1.0 = always from 1.0); a speed setting, not a model term"),
    "IN0_FIRST_ALL": (int(os.environ.get("AMM_2D_IN0_FIRST_ALL", "1")), "W8: the first block's in0 reads share the column "
                      "cap among all senders (every row starts reading at the launch) [M] job 220433 tt_router zones; 0 = "
                      "the steady 1 + (n - 1) rho"),
    "MC_RESP_Q": (32.0, "pages a sender may have in flight at its multicast's start without slowing it; MC_RESP_PG prices "
                        "only those beyond (and landing in the data phase) [M] job 220433 (W7b): k16k PFCAP 32 with block "
                        "k + 1's pages waited for before the multicast (zone I0_PRE 1516) I0_MCAST 2637, without 2702 (32 "
                        "pages landing: 2 cycles each); 48 / 64 pages first +660 / +820. W8 (job 221532, the in-flight count "
                        "read from NIU_MST_RD_RESP_RECEIVED at I0_MCAST start): NO threshold exists. At PFCAP 24-56 only 4-22 "
                        "pages are still in flight at the multicast (35 at no split), all land in it, each costing 21-49 "
                        "cycles (median 30 ~ 2048 B / LINK_B_CLK = 32, the page's flits on the sender's link). The 32 is an "
                        "artifact of the model's in-flight count (23 at PFCAP 32 where 5 are measured: its uniform tpg0 lands "
                        "a sender's pages too slowly before its multicast). Kept until that count is fixed: Q=0, PG=32 with "
                        "the present count gives k16k PFCAP +2.6 %"),
    "MC_RX_S": (0.13, "slowdown of an in0 row multicast per unit of its time during which an in1 column multicast lands "
                      "in the same receivers [M] W4 / W4d / W4d2 zones (w7_mcov.py overlap shares): I0_MCAST over the "
                      "landing-free base (MC_PR + NOC-21 packets) / (overlap x base): k16k late / p32 0.11 / 0.11, ff1_70b "
                      "ibw 8 0.125, bf16_hifi2 ibw 8 0.13, qkv4k ibw 8 0.23, lmh_odd ibw 8 0.24 (median 0.13); W4d's "
                      "MC_COL_RX, the mirror (in1 slowed by the in0 stream), is +18 per 270-cycle packet = 0.07"),
    "MC_RESP_PG": (52.0, "cycles the in0 row multicast loses per page of the sender's own reads in flight beyond MC_RESP_Q "
                         "at its start, landing in its data phase [M] jobs 220284 / 220433: I0_MCAST over the no-landing base "
                         "(I0_PRE runs: k16k 2628-2637, mtp_fc 3908) / pages beyond 32: k16k 48 / 64 first 660 / ~13 = 52, "
                         "822 / 13 = 63, mtp_fc no split 648 / 16 = 40 (median 52); W4d2's 22 was per landing page, which "
                         "the 32-page probe refutes"),
    "C_ISS1_BLK": (270.0, "cycles per issued in1 strip block on the sender RISC [M] MEAS_dm s10 in situ I1_ISS"),
    "C_ISS1_REQ": (30.0, "cycles per in1 strip-row read request issued [M] MEAS_dm s10 in situ I1_ISS (12-48 requests per "
                         "block: 554-1753 cycles; 22-40 per request)"),
    "MC_COL_A": (265.0, "cycles per in1 column multicast (data + flag + push), the receivers' ready wait excluded (priced "
                        "by the recursion) [M] W5 in situ, linked: 470 + 270 per 16 KB, ~205 of the 470 the ready wait "
                        "(fp_model/results/w5, w5_an.py); was 230 + 390 from MEAS_dm s10 (an unlinked probe slope)"),
    "MC_COL_PKT": (270.0, "cycles per 16 KB of an in1 column multicast, linked [M] W5 in situ (NOC-21: 267)"),
    "MC_2S": (160.0, "extra cycles per 16 KB in0 row-multicast packet when the receivers take an in1 column stream at least "
                     "as large at the same time [M] MEAS_dm s10 in situ I0_MCAST (268-305 per packet with pcn = 1, 418-459 "
                     "with pcn >= 6; MEAS_dm s4: +19-24 % with NoC0 traffic into the receivers)"),
    "PKT_CYC": (104.0, "cycles per small packet (semaphore inc / flag) [M] NOC-29"),
    # compute
    "C_BLK_1": (150.0, "cycles per K block per core, 1-tile subblocks [M] MEAS_cp s4 (137-163)"),
    "C_BLK_2": (330.0, "cycles per K block per core, 2-tile subblocks [M] MEAS_cp s4 (320-340)"),
    "C_BLK_4": (390.0, "cycles per K block per core, 4-tile subblocks [M] MEAS_cp s4 (385-396); 3 tiles interpolated"),
    "FASTBLK": (int(os.environ.get("AMM_2D_FASTBLK", "1") == "1"), "mm2d_compute.cpp built with AMM_FASTBLK (program_2d "
                "reads the same env var): no per-K-block partials wait / pop on the L1-accumulation path"),
    "IN0_PFCAP": (int(os.environ.get("AMM_IN0_PFCAP", "32")), "pages of a prefetched in0 block issued before the multicast "
                  "(W5, default 32; 0 = release) [M] W5 A/B: router M=2048 ibw16 -3.4 %, mtp_fc ibw8 -1.7..-2.8 %"),
    "IN0_PFMIN": (int(os.environ.get("AMM_IN0_PFMIN", "48")), "only DRAM blocks of more pages are split (W5)"),
    "CH_GBPS_EP": (63.3, "GB/s DRAM channel limit (unshared response routes reach it) [M] MEAS_dm s2 (61-64), W2 w2_1d rows 44-50 B/clk"),
    "CH_UNSHARED_RATIO": (257.0 / 223.0, "in1 strip readers next to their bank's endpoint vs the row-0 readers [M] W5 row-0 cap "
                                         "probe (strip pattern, 11 readers: 257 vs 223 B/clk, +15 %; W2's 1D 47 / 30.6 does not "
                                         "transfer to the 2D strip pattern)"),
    "UNEVEN_SPLIT": ({"0": 0, "M": 1, "1": 2, "MN": 2}.get(os.environ.get("AMM_2D_UNEVEN", "M"), 1), "1 (default, AMM_2D_UNEVEN=M): "
                     "uneven M splits only, measured -0.2..-8.3 % on 5 points (MEAS_dm s13); 2 (=1 / MN): also N splits "
                     "(lmh_odd M=1024 N split +4.4 % measured); 0 off. plan(): also two-way uneven M or N chunk splits aligned to whole grid rows / columns (W4b item 1)"),
    "REM_SUB": (int(os.environ.get("AMM_2D_REM", "1") == "1"), "(default on since 2026-11-25: the 9 test files pass with it, "
                "exabox job 233620; F3 A/B traced, PCC equal: qkv M=1024 -6.3 %, gate|up bf4 M=256 -18.8 %, M=1024 -8.9 %, "
                "F3_HANDOVER.md item 4; AMM_2D_REM=0 restores the divisor-only space; _ccl's residual-adding FusedRS / "
                "FusedRS1 plan with candidates(rem=False)) candidates: also "
                "one-row subblocks of the widest width <= 4 with a remainder subblock of pcn % sw columns "
                "(mm2d_compute.cpp AMM_REM_W; mm_fast.h row loop only), where today's divisor width is narrower"),
    "C_REM_SWITCH": (60.0, "[NM] cycles per subblock row and K block of the remainder's two row-MOP tile-count re-programs "
                     "(amm::row_mop_set_ct: ckernel_template::program = mop_sync drain + 9 MOP config writes, ~30 each; "
                     "prediction, to be replaced by the AMM_2D_REM A/B)"),
    "PCN_WIDEN": (int(os.environ.get("AMM_2D_PCN_WIDEN", "0") == "1"), "(default off: no modelled gain) candidates: also pcn + 1..3 on the same grid when that allows a wider output subblock (W4b item 1)"),
    "OUT_IN_PARTIALS": (int(os.environ.get("AMM_2D_OUT_IN_PARTIALS", "0") == "1"), "price the output CB sharing the fp32 "
                        "partials' L1 (candidate, needs mm2d_compute.cpp + program_2d; W4b item 1): 4 KB per output tile, not 6"),
    "DUTY_POWER": (int(os.environ.get("AMM_2D_DUTY_POWER", "1") == "1"), "TDP activity = cycles x power per cycle by FPU duty "
                   "(DUTY_K, MEAS_cp s9 / s12; W4b U1: compute-bound prefill clocks 4.5-8.6 % below the busy-cycle model); "
                   "replaces PR_SUB / PR_LOFI_1x1 / FB_POWER_SAME"),
    "FB_POWER_SAME": (1, "FASTBLK leaves the TDP activity per K block unchanged (the drain it removes becomes a wait at the "
                          "same power) [M] MEAS_cp s11: with 1 the 18 A/B points' modelled gains match the measured; 0 lets "
                          "the clock rise and overstates sender-bound gains 4-5 x"),
    "C_BLK_FB_1": (60.0, "cycles per K block, 1-tile subblocks, AMM_FASTBLK, nb > 2 [M] MEAS_cp s10 (bf8 LoFi 55-70; bf16 "
                         "HiFi2 257-263, whose baseline is 534, not the model's 150: the saving is what transfers)"),
    "C_BLK_FB_2": (130.0, "cycles per K block, 2-tile subblocks, AMM_FASTBLK [M] MEAS_cp s10 (127-141; baseline 435-439)"),
    "C_BLK_FB_4": (75.0, "cycles per K block, 4-tile subblocks, AMM_FASTBLK [M] MEAS_cp s10 (63-86; baseline 450-462)"),
    "C_NOCW": (100.0, "cycles per K block per core while NoC writes land in its L1 [M] MEAS_cp s4"),
    "C_POP": (20.5, "CMO (DESIGN.md 2.32): cycles of one partials handshake on the unpack thread (cb_wait_front + "
                    "cb_pop_front of one subblock) at the end of a K block without AMM_FASTBLK [M] exabox 267377 / 267397: "
                    "the slope of the block period over subblocks per block where the pops are exposed (1x1 kd 1 / 2: "
                    "20.5 / 20.8)"),
    "PR_LOFI_1x1": ({"bf8": 0.75, "bf4": 0.91}, "power per busy cycle of LoFi 1x1 vs 1x4 subblocks [M] MEAS_cp s2"),
    "PR_SUB_ON": (0, "1: power per busy cycle by subblock size and precision (PR_SUB, MEAS_cp s9); 0 (default) = v3, LoFi 1x1 only (the "
                     "HiFi / 1x2 values, 0.94-0.98, are within the 4 % session-to-session clock shift measured on the same die)"),
    "DRAM_CYC_PER_B": (0.022, "busy core-cycle equivalents per DRAM byte [M] MEAS_cp s3 (0.0214-0.0230)"),
    "NOC_CYC_PER_B": (0.011, "busy core-cycle equivalents per NoC-only byte [M] MEAS_cp s3; multicast once per injection [A]"),
    # output writer
    "RTT_W_DRAM_CYC": (389.0, "cycles write round trip of a subblock to interleaved DRAM, + C_WPG x pages [M] MEAS_dm s1"),
    "RTT_W_L1_CYC": (373.0, "cycles, L1 output [M] MEAS_dm s1"),
    "C_WPG": (48.0, "cycles per 2 KB output page issued [M] MEAS_dm s1 (47.4 DRAM, 50.1 L1)"),
    "WRITER": ("noc1", "output writer NoC assignment: 'noc1' = interior cores write on NoC1 (program_2d default from "
                       "2026-11-17, AMM_2D_WR1), 'split' = left half NoC0 / right half NoC1 (AMM_2D_WR1=0; every 2D "
                       "measurement before 2026-11-17)"),
    "IN1_PACED": (1, "the read-ahead in1 sender's next-block issue stalls on the request queue (Q_RD requests) before "
                     "block k's multicast, which then runs MC_RESP_SLOW slower [M] MEAS_cp s6 mechanism (measured on the "
                     "in0 sender), applied to in1 [A]; p03t06 old-vs-new pick sweep: 29 -> 15 wrong orders of 42"),
    "MC_COL": (1, "price the in1 column multicast with the in-situ measured form (MC_COL_A, MC_COL_PKT); 0 = the v3 NOC-21 "
                   "linked-packet form"),
    "MC_COL_X": (int(os.environ.get("AMM_2D_MC_COL_X", "1")), "price what shares the in1 column multicast in situ (W4d): "
                 "(a) the receivers take the in0 row multicast at the same time (MC_2S per 16 KB, scaled by B0 / B1, the "
                 "mirror of the in0 term); (b) with read-ahead, the sender's own next-block responses run down the same "
                 "NoC0 column links (MC_COL_RESP); 0 = the uncontended W5 form"),
    "MC_COL_RESP": (((4352, 90.0), (8704, 125.0)), "(PF4: superseded by resp_overlap / the sender's period, kept as the W4d "
                    "record; not read) extra cycles per 16 KB of a column multicast while its sender's own strip "
                    "responses of that request size arrive (they enter the column at the bank's endpoint row and run "
                    "down the same NoC0 links, x-first routing) [M] W4d in situ (job 219989, the kernel's linked multicast "
                    "and issue order): I1_MC with block k+1's reads issued before vs after block k's multicast, per 16 KB: "
                    "4096-4352 B requests +66..+115 (median 90; bf16_hifi2, sq4k, ff1_70b), 8704 B +125 (lm_head); the "
                    "unlinked q2 probe gave 53 / 165. Linear through 0 below, clamped above 8704 B"),
    "MC_COL_RX": (18.0, "extra cycles per 16 KB of a column multicast while the in0 row multicast lands in the same receivers "
                        "[M] W4d in situ, late-issue runs (no own responses in flight): I1_MC = 265 + 274..312 per 16 KB "
                        "(median +18 over the 270 alone); replaces MC_2S x B0 / B1 (+12..+53 priced)"),
    "W_NOC1_MAX": (0, "1: all-NoC1 writer at the slowest NoC1 core of the writer-alone probe (W_NOC1_SLOW x the half median) [M] "
                      "MEAS_dm s10; 0 (default): the half median (in the program the writes are spread over the last K block; "
                      "1 mis-orders 3 release-vs-previous pairs)"),
    "BW_W_DRAM_BCLK": (236.0, "B/AICLK all cores writing to interleaved DRAM [M] MEAS_dm s1 (236-243)"),
    "BW_W_L1_BCLK": (700.0, "B/AICLK all cores writing to interleaved L1 [M] MEAS_dm s1 (680-722)"),
    "WR_DOOR_CYC": (45.8, "ISR-7: AICLK cycles per 2 KB write page a DRAM door (and every link of a backed-up write path) "
                          "passes [M] CLK / N14 W1 (one door alone 45.6-46.0 at 1.35 GHz, a NoC-side pace in cycles): "
                          "_mode1d.WR_DOOR_CYC / _cost_bands WR_DOOR_CYC, the same measurement"),
    "WR_FLIT_CYC": (2048 / 64 + 1, "ISR-7d: AICLK cycles a 2 KB write page passing through a NoC link takes: 32 flits of 64 B + "
                                   "the header flit, one flit per cycle [B] NOC-1 (LINK_B_CLK 64 B/clk). The busiest "
                                   "link's eject pages take WR_DOOR_CYC each (out_write_cycles). [M] per-core stamps of the "
                                   "link-bound output phases (exabox 258161 a08u02, 257713 a07u08): gdn_out M=2048 43.6 k "
                                   "cycles measured vs 43.2 k (640 eject + 420 pass-through pages), lm_head M=1024 70.4 "
                                   "vs 69.1 k (1024 + 672), qsa_merged M=1024 32.1 vs 32.4 k (480 + 315), l70_ff1_p2k "
                                   "47.9 vs 47.1 k (741 + 399); door-bound ff2 M=4096 (exabox 257781 a09u08, in place, "
                                   "out_perm 8; 230 eject + 920 pass-through = 40.9 k < its doors' 920 x 45.8 = 42.1 k): "
                                   "the bf16-Dst write phase ends <= 43.5 k cycles after the last block's first "
                                   "subblock"),
    "RELOAD_D16_SAVE": (113.0, "ISR-7: cycles per reloaded partials tile the last K block saves with a bf16 Dst and bf16 "
                               "partials (copy_block from 2 KB bf16 tiles) instead of the fp32 ones (4 KB tiles, "
                               "UnpackToDestFp32) [M] exabox 257781 bh-glx-110-a09u08, per-block compute stamps, fp32 vs bf16 "
                               "of the same plans: every other K block equal in cycles, the last one 2.72 k (Llama-70B wo, 24 "
                               "tiles) / 7.93 k (ff1, 70) / 8.49 k (ff2, 78) cycles shorter = 113 / 113 / 109 per tile; the "
                               "calibrate_clock probe's cycles per pair (32 tiles reloaded per 2048 pairs) 1.72-1.91 lower = "
                               "110-122 per tile"),
    "OUT_LINKS": (int(os.environ.get("AMM_2D_OUT_LINKS", "1")), "ISR-7: a DRAM output's write phase priced on its routes "
                  "(out_write_pages x WR_DOOR_CYC from the first packed subblock; the writer's own round trip per "
                  "subblock) where the plan knows the die's columns (cfg out_px); 0 = the writer table (W_TAB)"),
}
C = {k: v[0] for k, v in CONST.items()}

# N1 (2026-11-24): data-movement terms priced from _noc's mechanisms (AMM_2D_NOC=0 restores the constants above).
# - multicast packets: flits + per-packet gap + path reservation (16.06 / hop) or acks (0.9 / destination);
# - the in0 row multicast's own landing pages: a 2 KB page's 33 flits share the multicast's NoC1 row links (the west
#   doors' responses run north then west round the sender's row, the links its wrong-corner multicast uses), so every
#   page landing during the data phase costs its flits; there is no 32-page threshold (W8: none measured; _noc.Sim
#   gives 29.9 / page vs the W8 median 30). Replaces MC_RESP_Q 32 / MC_RESP_PG 52 (EFFECTIVE).
# - issue: the compiled in0 page loop (C_ISS0_PG 34, N1 disassembly).
try:
    from . import _noc  # noqa: E402
except ImportError:  # loaded as a standalone module (fp_model tools): _noc sits next to this file
    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("_noc", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_noc.py"))
    _noc = _ilu.module_from_spec(_sp)
    _sp.loader.exec_module(_noc)

NOC2D = int(os.environ.get("AMM_2D_NOC", "1"))
if NOC2D:
    C["MC_PR_CYC"] = _noc.mc_packet(16384, 0, 1)                      # 270 = 257 flits + 11 gap + 2
    C["MC_PR_HOP"] = _noc.PR_HOP                                       # 16.06
    C["MC_PKT_CYC"] = float(_noc.flits(16384) + _noc.PKT_GAP)          # 268 (NOC-21's fit: 267)
    C["MC_PKT_DEST"] = _noc.ACK                                        # 0.9
    C["PKT_CYC"] = _noc.SMALL_PKT                                      # 104
    C["LINK_B_CLK"] = _noc.LINK_B
    C["C_ISS0_PG"] = _noc.C_ISS["in0_amm"]                             # 34
    C["MC_RESP_Q"] = 0.0
    C["MC_RESP_PG"] = float(_noc.flits(2048))                          # 33: the page's flits on the shared row links

# reload of the fp32 partials at the last K block, cycles vs tiles per core [M] MEAS_cp s4 (758 / 1730 / 4725 at 8 / 16 /
# 32 tiles); beyond 32 tiles at the 32-tile rate (148 cycles per tile) [A]
RELOAD_PTS = ((0, 0.0), (8, 758.0), (16, 1730.0), (32, 4725.0))

# ------------------------------------------------------------------------------------------------- AICLK (TDP contour)
# [M] die qb2-120-p03t08: TFLOPS of tt-metal's L1-resident 2D matmul on 32 / 55 / 88 / 110 cores under the 125 W TDP
# (perf-data/raw/ttop_same/amm10/tdp_probe.jsonl), and cycles per tile pair of the same program on 8 cores at 1.35 GHz
# (amm10/cyc_probe.jsonl, min over subblocks). Busy core-cycles per second G = TFLOPS x 1e3 x cyc / 65536.
TDP_PROBE_P03T08 = {
    ("bf8", "LoFi"): ((32, 109.88), (55, 166.13), (88, 221.74), (110, 247.65)),
    ("bf8", "HiFi2"): ((32, 66.3), (55, 102.11), (88, 137.72), (110, 154.42)),
    ("bf8", "HiFi4"): ((32, 37.84), (55, 59.25), (88, 79.56), (110, 88.87)),
    ("bf16", "HiFi2"): ((32, 65.42), (55, 97.12), (88, 128.69), (110, 142.63)),
    ("bf16", "HiFi4"): ((32, 37.6), (55, 56.86), (88, 75.86), (110, 84.18)),
    ("bf4", "LoFi"): ((32, 111.64), (55, 174.0), (88, 236.88), (110, 265.35)),
}
CYC_PROBE_P03T08 = {("bf8", "LoFi"): 25.35, ("bf8", "HiFi2"): 42.29, ("bf8", "HiFi4"): 74.29, ("bf16", "LoFi"): 30.63,
                    ("bf16", "HiFi2"): 42.7, ("bf16", "HiFi4"): 74.79, ("bf4", "LoFi"): 24.9, ("bf4", "HiFi2"): 41.88}


def contour_from_probe(tflops, cyc):
    """{(dtype, fid): ((AICLK GHz, G busy core-cycles / s), ...)} from a die's TDP probe and cycle probe."""
    out = {}
    for k, pts in tflops.items():
        g = [(n, t * 1e3 * cyc[k] / 65536) for n, t in pts]
        out[k] = tuple(sorted(((G / n, G) for n, G in g), key=lambda p: p[1]))
    return out


TDP_P03T08 = contour_from_probe(TDP_PROBE_P03T08, CYC_PROBE_P03T08)
TDP = dict(TDP_P03T08)  # the contour in use (per die: replace with contour_from_probe of that die's probes)


def contour_from_mb1a(points):
    """W8: a die's contour from automatmul's own L1-resident compute kernel (fp probes cp_lab mm2d / w8b_contour.py: AICLK
    from the RISC-V wall clock over host time, randn operands, sub 1x4). points: {(dtype, fid): ((cores, f_GHz, cyc_pair),
    ...)} -> {(dtype, fid): ((f, G), ...)} with G = cores x f x duty_k(FPU duty of the probe), i.e. in the busy-cycle units
    clock() reads (the probe kernel's power per cycle relative to the contour's reference)."""
    out = {}
    for (dt, fid), pts in points.items():
        fb = fid.split("|")[0]  # ISR-7: "fid|d16" (the bf16-Dst probe): its fidelity's phases and duty table
        g = [(f, n * f * duty_k(dt, fb, 16 * PHASES[fb] / cyc)) for n, f, cyc in pts]
        out[(dt, fid)] = censor(g)
    return out


def censor(pts):
    """CLK: a contour point within F_CENSOR of F_MIN sits on the firmware clamp: there the load's power is at or above
    TDP, so the TDP contour reaches F_MIN at or before that activity. It becomes (F_MIN, G x F_MIN / f) (the probe's
    activity at the clamp clock: an upper bound on the contour's clock there, exact beyond it since clock() never goes
    below F_MIN); points past the first censored one are dropped. pts: [(f, G)] -> sorted tuple."""
    lim = C["F_MIN"] * (1 + C["F_CENSOR"])
    out = []
    for f, g in sorted(pts, key=lambda p: p[1]):
        if f <= lim:
            out.append((C["F_MIN"], g * C["F_MIN"] / f))
            break
        out.append((f, g))
    return tuple(out)


def use_contour(tdp):
    """W8: switch the AICLK model (2D and BANDS: _cost_bands calls clock()) to another die's contour, e.g. from
    contour_from_mb1a or a per-die cache (W7_HANDOVER "Per-die clock"); precisions it lacks keep the current points.
    Clears the planner caches that hold priced candidates."""
    TDP.update(tdp)
    _BC.clear()


def clock(dtype, fid, gcyc, dst16=False):
    """AICLK (GHz) at gcyc G busy core-cycles per second (busy-cycle model on the per-precision contour, MEAS_cp s2:
    automatmul's kernel draws the probe kernel's power per busy cycle, 1.00 +- 0.03). Never below F_MIN: the firmware
    holds AICLK at asic_fmin when the load is still above TDP there (CLK)."""
    # ISR-7: a bf16 Dst reads its own contour (calibrate_clock's "fid|d16" points); without them the fp32 one
    pts = ((TDP.get((dtype, fid + "|d16")) or TDP.get(("bf8", fid + "|d16"))) if dst16 else None) or \
        TDP.get((dtype, fid)) or TDP.get(("bf8", fid)) or TDP[("bf8", "HiFi2")]
    f0, g0 = pts[0]
    if gcyc <= g0:  # 1.35 below half the 32-core activity, linear to the 32-core point
        return C["F_MAX"] if gcyc <= g0 / 2 else C["F_MAX"] + (f0 - C["F_MAX"]) * (gcyc - g0 / 2) / (g0 / 2)
    for (f0, g0), (f1, g1) in zip(pts, pts[1:]):
        if gcyc <= g1:
            return max(C["F_MIN"], f0 + (f1 - f0) * (gcyc - g0) / (g1 - g0))
    (f0, g0), (f1, g1) = pts[-2:]
    return max(C["F_MIN"], f1 + (f1 - f0) * (gcyc - g1) / (g1 - g0))  # [A] beyond the last point: last segment


def solve_clock(run, act, f_max=None, tol=5e-4, iters=10, f_lo=None):
    """Fixed point f = clock(activity(T(f))). run(f) -> (T_us, state); act(T, state, f) -> clock at that activity.
    g(f) = act - f decreases with f. g(F_MAX) >= 0: F_MAX. Else the clock at F_MAX's activity is a lower bracket
    (activity is highest at F_MAX), and regula falsi (Illinois) closes the bracket. -> (f, T, state)."""
    fh = f_max or C["F_MAX"]
    Th, sh = run(fh)
    gh = act(Th, sh, fh) - fh
    if gh >= 0:
        return fh, Th, sh
    fl = max(C["F_MIN"], min(fh, max(act(Th, sh, fh), f_lo or 0.0)))
    Tl, sl = run(fl)
    gl = act(Tl, sl, fl) - fl
    if gl <= 0:
        return fl, Tl, sl
    side = 0
    for _ in range(iters):
        if fh - fl < tol:
            break
        fm = (fl * gh - fh * gl) / (gh - gl)
        fm = min(max(fm, fl + 0.1 * tol), fh - 0.1 * tol)
        Tm, sm = run(fm)
        gm = act(Tm, sm, fm) - fm
        if gm >= 0:
            fl, Tl, sl, gl = fm, Tm, sm, gm
            if side == -1:
                gh *= 0.5
            side = -1
        else:
            fh, Th, sh, gh = fm, Tm, sm, gm
            if side == 1:
                gl *= 0.5
            side = 1
    return fl, Tl, sl


# ----------------------------------------------------------------------------------------------- compute cycles / pair
def reload_cycles(tiles, dst16=False):
    """the last K block's reload of the fp32 partials (RELOAD_PTS); ISR-7 dst16: bf16 partials, RELOAD_D16_SAVE less
    per tile (not below 0)"""
    if dst16:
        return max(0.0, reload_cycles(tiles) - C["RELOAD_D16_SAVE"] * tiles)
    if tiles >= 32:
        return 4725.0 + 148.0 * (tiles - 32)
    for (t0, r0), (t1, r1) in zip(RELOAD_PTS, RELOAD_PTS[1:]):
        if tiles <= t1:
            return r0 + (r1 - r0) * (tiles - t0) / (t1 - t0)


def c_blk(tiles_per_sub, nb=0, power=False):
    """fixed cycles per K block per core by subblock size; with AMM_2D_FASTBLK the L1-accumulation path (nb > 2) has no
    per-block partials handshake (MEAS_cp s8 / s10). power=True: the cycles that count as TDP activity, which FASTBLK
    does not change when C["FB_POWER_SAME"] (the removed handshake drain and the wait it becomes draw alike)."""
    t = max(1, min(4, tiles_per_sub))
    if C["FASTBLK"] and nb > 2 and not (power and C["FB_POWER_SAME"]):
        return {1: C["C_BLK_FB_1"], 2: C["C_BLK_FB_2"], 3: (C["C_BLK_FB_2"] + C["C_BLK_FB_4"]) / 2, 4: C["C_BLK_FB_4"]}[t]
    return {1: C["C_BLK_1"], 2: C["C_BLK_2"], 3: (C["C_BLK_2"] + C["C_BLK_4"]) / 2, 4: C["C_BLK_4"]}[t]


# power per busy cycle of our 2D kernel with 1 / 2 / 3-tile subblocks relative to 1x4, by precision [M] MEAS_cp s9 (W4:
# pcm 4, pcn 12, ibw 8, 110 vs 88 cores on p03t06, k = contour(G) at the measured clock / (cores x clock)); LoFi 1x1 agrees
# with MEAS_cp s2 (bf8 0.75, bf4 0.81-0.91)
PR_SUB = {("bf8", "LoFi"): {1: 0.73, 2: 0.95, 3: 1.0}, ("bf4", "LoFi"): {1: 0.86, 2: 0.97, 3: 1.0},
          ("bf8", "HiFi2"): {1: 0.947, 2: 0.975, 3: 1.0}, ("bf16", "HiFi4"): {1: 0.944, 2: 0.965, 3: 0.983}}
PR_SUB_FID = {"LoFi": ("bf8", "LoFi"), "HiFi2": ("bf8", "HiFi2"), "HiFi3": ("bf16", "HiFi4"), "HiFi4": ("bf16", "HiFi4")}


# power per busy cycle of our 2D kernel vs its FPU (MVMUL) duty d = MVMUL cycles / kernel cycles per pair (per-block and
# reload cycles included), relative to the 1x4 configuration the TDP contour matches (k = 1) [M] MEAS_cp s9 (subblock
# widths 1x1 / 1x2 / 1x3 / 1x4, 110 vs 88 cores) and MEAS_cp s12 (AMM_FASTBLK at pcm 4 pcn 12, 110 cores: bf8 LoFi 0.800
# GHz at 17.9 cycles per pair vs 0.858 at 19.9; bf4 0.871 vs 0.920; bf16 HiFi4 0.883 vs 0.882); piecewise linear,
# extrapolated with the last segment's slope above the measured range.
# CLK (2026-11-26): the points above d = 0.89 re-measured on one die, same session, above the 0.800 GHz clamp
# (fp_model/clk/hw/clk_probe.py, duty_fit.py; TTOP qb2-120-p03t08 fw 19.8.1): the FASTBLK kernel at duty 0.894-0.946
# (LoFi) / 0.945-0.972 (HiFi2) / 0.972 (HiFi4) on 55-99 cores against the die's own contour-kernel points at the same
# clock (r within +-0.5 % over 55-99 cores; p01t01 fw 19.6 and p04t04 fw 19.17, exabox 236980 / 236981, within 1 %). s12's bf8 LoFi 110-core point (0.800 GHz) was on the clamp (censored); its
# k 1.134 equals the uncensored 1.135, so the table below stays. Measured, NOT landed: bf8 LoFi k(0.944) 1.154 (this
# table extrapolates 1.208), bf4 LoFi k(0.896) 1.130 / k(0.946) 1.150, bf8 HiFi2 k(0.945) 1.067 / k(0.972) 1.076, bf16
# HiFi4 k(0.972) 1.018. With them the priced prefill error improves (p01t01 mean |log err| 0.0480 -> 0.0454) but 26
# rc7b picks move between 2D near-ties and measure 1.3 % slower (geomean of 18 off-step pairs, p03t08), k512 M=512
# DRAM ibw 16 -> 8 +10.5 %, gdn_inproj bf16 M=4096 DRAM +9.1 %: in situ those pairs run at the same AICLK (1.288 / 1.301,
# 0.866 / 0.865 GHz) while the model's duty splits their clocks, so the in-situ duty kernel_busy derives is the missing
# piece (DESIGN.md 4 CLK-5); the table lands with it.
DUTY_K = {("bf8", "LoFi"): ((0.515, 0.73), (0.742, 0.95), (0.806, 1.0), (0.895, 1.134)),
          ("bf4", "LoFi"): ((0.602, 0.86), (0.760, 0.97), (0.807, 1.0), (0.897, 1.108)),
          ("bf8", "HiFi2"): ((0.802, 0.947), (0.865, 0.975), (0.892, 1.0), (0.96, 1.04)),
          ("bf16", "HiFi4"): ((0.894, 0.944), (0.930, 0.965), (0.944, 1.0), (0.973, 1.0))}
DUTY_K_FID = {"LoFi": ("bf8", "LoFi"), "HiFi2": ("bf8", "HiFi2"), "HiFi3": ("bf16", "HiFi4"), "HiFi4": ("bf16", "HiFi4")}
# NTP (DESIGN.md 2.30): the 1D in-place interleaved read's TDP activity reads DUTY_K with ACT's points below the 2D
# range (DESIGN.md 2.28, measured, not landed for the other 1D plans: bf8 HiFi2 HRV job J 263352 and DRM job 263485,
# LoFi and bf16 HiFi4 263485) [M]; the il_q27 clocks it predicts are checked in 2.30 (exabox 266863)
DUTY_K_IL = {("bf8", "LoFi"): ((0.441, 0.573), (0.475, 0.714)) + DUTY_K[("bf8", "LoFi")],
             ("bf4", "LoFi"): DUTY_K[("bf4", "LoFi")],
             ("bf8", "HiFi2"): ((0.494, 0.585), (0.570, 0.657), (0.618, 0.69), (0.755, 0.94)) + DUTY_K[("bf8", "HiFi2")],
             ("bf16", "HiFi4"): ((0.768, 0.79), (0.862, 0.945)) + DUTY_K[("bf16", "HiFi4")]}


def duty_k(dtype, fid, d, il=False):
    tab = DUTY_K_IL if il else DUTY_K
    pts = tab.get((dtype, fid)) or tab[DUTY_K_FID.get(fid, ("bf8", "HiFi2"))]
    if d <= pts[0][0]:
        (d0, k0), (d1, k1) = pts[0], pts[1]
    elif d >= pts[-1][0]:
        (d0, k0), (d1, k1) = pts[-2], pts[-1]
    else:
        (d0, k0), (d1, k1) = next((a, b) for a, b in zip(pts, pts[1:]) if d <= b[0])
    return max(0.5, k0 + (k1 - k0) * (d - d0) / (d1 - d0))


def kernel_busy(dtype, fid, sh, sw, pcm, pcn, Kt, nb, cyc, rl_cyc, cores):
    """busy core-cycle equivalents of the compute (TDP activity, before traffic power): cycles spent x power per cycle"""
    if C["DUTY_POWER"]:
        cyc_blk = c_blk(sh * sw, nb) + C["C_NOCW"]
        per_core = pcm * pcn * Kt * cyc + nb * cyc_blk + rl_cyc
        d = 16 * PHASES[fid] * pcm * pcn * Kt / per_core
        return cores * per_core * duty_k(dtype, fid, d)
    return cores * (pcm * pcn * Kt * cyc + nb * (c_blk(sh * sw, nb, power=True) + C["C_NOCW"]) + rl_cyc) * \
        power_ratio(dtype, fid, sh, sw)


def power_ratio(dtype, fid, sh, sw):
    t = sh * sw
    if t >= 4:
        return 1.0
    if not C["PR_SUB_ON"]:  # v3: LoFi 1x1 only
        return C["PR_LOFI_1x1"].get(dtype, 1.0) if fid == "LoFi" and t == 1 else 1.0
    tab = PR_SUB.get((dtype, fid)) or PR_SUB.get(PR_SUB_FID.get(fid, ("bf8", "HiFi2")))
    return tab.get(t, 1.0)


def mm_pair_cycles(sh, sw, fidelity, w_tb, kdepth, fast=True):
    """kernels/mm_fast.h (matmul_block for tall subblocks), one core, operands in L1, fp32 Dst, half sync.
    [M] exabox_llk p5.jsonl (= _hw.mm_pair_cycles at 32-row tiles): max(unpack, MVMUL) + per-call cost."""
    mv = 4 * 4 * PHASES[fidelity]
    ua = 17.0 if w_tb >= 2048 else 16.0
    fast = fast and sw >= sh
    if fast:
        un = ua + (9.0 if sw == 1 else 0.0)
        return max(un, mv) + 0.1 + (4.0 / kdepth) * (4.0 / sw)
    un = (ua + (9.0 if sw == 1 else 0.0)) if sw >= sh else 16.0 + 10.0 / sh
    return max(un, mv) + 2.2 + (3.5 / kdepth) * (4.0 / max(sw, 1))


# one-column subblocks in place: automatmul's kernel at pcm 4, pcn 8, ibw 8, sub 1x1 minus sub 1x4, cycles per pair
# [M] MEAS_cp s2 (MB-1a); the one-core per-call model gives ~0.6 at HiFi (measured 3.1-3.5) and 9.6 at LoFi
CYC_1x1_MINUS_1x4 = {("bf8", "LoFi"): 10.69, ("bf4", "LoFi"): 6.26, ("bf8", "HiFi2"): 3.46, ("bf16", "HiFi2"): 3.32,
                     ("bf16", "HiFi4"): 3.14, ("bf8", "HiFi4"): 3.27}


def pair_cycles(dtype, sh, sw, fid, w_tb, kdepth):
    """cycles per pair in place: mm_pair_cycles, except 1x1 subblocks = the 1x4 model + the measured 1x1 - 1x4 step
    (per-block costs moved out as in simulate: c_blk per 32 pairs of a block row)."""
    if sh * sw == 1 and (dtype, fid) in CYC_1x1_MINUS_1x4:
        base = mm_pair_cycles(1, 4, fid, w_tb, kdepth) + c_blk(4) / (32 * kdepth)
        return base + CYC_1x1_MINUS_1x4[(dtype, fid)] - c_blk(1) / (32 * kdepth)
    return mm_pair_cycles(sh, sw, fid, w_tb, kdepth)


# CMO (DESIGN.md 2.32): the pack thread's time per Dst section (one subblock) in the matmul kernel, by tiles per
# subblock: the empty section handoff (acquire / commit / wait / release / CB push, 67 cycles) plus the packer per
# tile; fp32 partials (FP32_DEST_ACC_EN, L1 accumulation on or off within 2 cycles) and bf16 partials (a bf16 Dst)
# [M] exabox 267377 (one core, operands resident, no unpack / math: AMM_SKIP_MM; 1 tile 86 both formats, then ~40
# cycles per fp32 tile, ~20 per bf16 tile)
PACK_SUB_D32 = {1: 86.0, 2: 111.0, 3: 151.0, 4: 192.0}
PACK_SUB_D16 = {1: 86.0, 2: 103.0, 3: 126.0, 4: 143.0, 5: 163.0, 6: 183.0, 7: 207.5, 8: 232.0}


def pack_sub_cycles(tiles, dst16=False):
    """CMO: the pack thread's cycles per subblock (PACK_SUB_D32 / PACK_SUB_D16); 7 bf16 tiles midway 6 / 8."""
    tab = PACK_SUB_D16 if dst16 else PACK_SUB_D32
    return tab[max(1, min(max(tab), tiles))]


def cmo_enabled():
    """CMO debug hook AMM_DEBUG=CMO=0 (C++ and _pyref): the price before CMO, A / B only."""
    from . import _debug
    return _debug.get("CMO") != "0"


def sub_cycles(dtype, sh, sw, fid, w_tb, kdepth, dst16=False):
    """CMO (DESIGN.md 2.32): one subblock's period in the kernel's steady state. Math and pack overlap through the two
    Dst halves (half sync), so the period is the slower of the math (sh sw kdepth pairs at pair_cycles: unpack or
    MVMUL bound, plus its per-call cost) and the pack thread (pack_sub_cycles). At few K tiles per block the pack
    binds: 1x2 at 1 K tile 111 vs 80 math, 1x3 151 vs 112, 1x4 192 vs 144."""
    m = sh * sw * kdepth * pair_cycles(dtype, sh, sw, fid, w_tb, kdepth)
    return max(m, pack_sub_cycles(sh * sw, dst16)) if cmo_enabled() else m


def eff_pair_cycles(dtype, sh, sw, fid, w_tb, kdepth, dst16=False):
    """CMO: sub_cycles per tile pair (what pair_cycles was in the block prices)."""
    return sub_cycles(dtype, sh, sw, fid, w_tb, kdepth, dst16) / (sh * sw * kdepth)


def handshake_cycles(dtype, sh, sw, fid, w_tb, kdepth, nsub, dst16=False):
    """CMO (DESIGN.md 2.32): without AMM_FASTBLK (1D) and with L1 accumulation (nb > 2), the unpack thread waits for and
    pops each of the block's nsub partial subblocks after it issued the block's last unpack (C_POP each), then starts
    the next block. The pops run while the subblocks still in flight drain: 2 periods when the math binds (the math's
    current subblock and the unpacker's queued one), 4 when the pack binds (also the two committed Dst halves);
    only the pops beyond that window delay the next block. c_blk keeps the drain-and-restart itself."""
    if not cmo_enabled():
        return 0.0
    M = sh * sw * kdepth * pair_cycles(dtype, sh, sw, fid, w_tb, kdepth)
    P = pack_sub_cycles(sh * sw, dst16)
    T = max(M, P)
    return max(0.0, (nsub - 1) * C["C_POP"] - (4 if P > M else 2) * T)


def cfg_pair_cycles(dtype, cfg, fid, w_tb, kdepth):
    """Cycles per tile pair of a 2D config, averaged over the core's block: eff_pair_cycles of its subblock (CMO: the
    slower of math and pack per subblock), or with a
    remainder subblock (cfg["rem"] = r, F2): (pcn - r) columns at the sw-wide subblock's cost, r at the r-wide one's,
    plus the two row-MOP re-programs per subblock row (C_REM_SWITCH) spread over the block's pairs."""
    sh, sw = cfg["sub"]
    r = cfg.get("rem", 0) or 0
    d16 = bool(cfg.get("dst16"))
    cyc = eff_pair_cycles(dtype, sh, sw, fid, w_tb, kdepth, d16)  # CMO: the pack thread's bound per subblock
    if not r:
        return cyc
    pcm, pcn = cfg["pcm"], cfg["pcn"]
    cyc_r = eff_pair_cycles(dtype, sh, r, fid, w_tb, kdepth, d16)
    return ((pcn - r) * cyc + r * cyc_r) / pcn + C["C_REM_SWITCH"] * (pcm // sh) / (pcm * pcn * kdepth)


def n_subblocks(cfg):
    """Output subblocks per core: a remainder subblock counts as one (F2)."""
    sh, sw = cfg["sub"]
    return (cfg["pcm"] // sh) * -(-cfg["pcn"] // sw)


def subblock_pass_cycles(dtype, fid, w_tb, kdepth, sh, sw, nb=0):
    """N2 (F1 hook b): compute cycles of one subblock call per K block, its fixed costs included: sh x sw x kdepth pairs
    at pair_cycles (whose per-call part, mm_fast.h, is (4 / kdepth)(4 / sw) per pair = 16 sh per call) plus this
    subblock's share of the per-K-block cost c_blk (pack + handshake drain, MEAS_cp s4 / s10), split per subblock."""
    return sh * sw * kdepth * pair_cycles(dtype, sh, sw, fid, w_tb, kdepth) + c_blk(sh * sw, nb)


def remainder_gain(dtype, fid, w_tb, kdepth, pcn, sw, sh=1, nb=0):
    """N2 (F1 hook b): per K block and core, cycles saved by covering pcn columns with full sw-wide subblocks plus one
    remainder subblock of pcn % sw (a second subblock shape) instead of padding pcn up to a multiple of sw.
    > 0: the remainder pass is cheaper. Relative to the padded block's compute: gain / padded."""
    r = pcn % sw
    if r == 0:
        return 0.0, 0.0
    full = pcn // sw
    padded = (full + 1) * subblock_pass_cycles(dtype, fid, w_tb, kdepth, sh, sw, nb)
    split = full * subblock_pass_cycles(dtype, fid, w_tb, kdepth, sh, sw, nb) + \
        subblock_pass_cycles(dtype, fid, w_tb, kdepth, sh, r, nb)
    return padded - split, (padded - split) / padded


def remainder_vs_divisor(dtype, fid, w_tb, kdepth, pcn, sw=4, sh=1, nb=0):
    """N2 (F1 hook b): what the planner does today (no padding: a subblock width dividing pcn, at most sw) against full
    sw-wide subblocks plus one remainder subblock. -> (cycles saved per K block and core by the remainder pass, as a
    fraction of today's block compute); <= 0: the remainder pass does not pay."""
    best = min(pcn // d * subblock_pass_cycles(dtype, fid, w_tb, kdepth, sh, d, nb)
               for d in range(1, min(sw, pcn) + 1) if pcn % d == 0)
    r = pcn % sw
    if r == 0:
        return 0.0, 0.0
    split = pcn // sw * subblock_pass_cycles(dtype, fid, w_tb, kdepth, sh, sw, nb) + \
        subblock_pass_cycles(dtype, fid, w_tb, kdepth, sh, r, nb)
    return best - split, (best - split) / best


# ---- output writer: cycles per subblock, program_2d's writer loop on 22 / 44 / 88 / 110 cores (whole logical rows,
# x <= 5 on NoC0, x >= 6 on NoC1), one subblock of st pages in flight [M] MEAS_dm s1 (results/dm_t2.jsonl: "max" =
# the slowest core, "n0" / "n1" = each half's median core)
# + the 80-core point (10x8, 104 subblocks per core; W4, MEAS_dm s10, results/w4_wr.log): the slowest core at 80 cores is
# as slow as at 88 (the rows, not the core count, set it)
W_CORES = (1, 22, 44, 80, 88, 110)
W_TAB = {
    ("dram", 1): dict(max=(432, 446.5, 478.8, 873.2, 870.3, 1032.4), n0=(432, 443.8, 473.8, 634.6, 658.5, 745.9), n1=(432, 444.2, 451.6, 477.9, 493.3, 552.1)),
    ("dram", 2): dict(max=(484, 539.8, 883.9, 1580.2, 1614.9, 1923.9), n0=(484, 529.0, 773.5, 1122.0, 1152.7, 1326.7), n1=(484, 497.2, 535.2, 676.7, 788.6, 908.1)),
    ("dram", 4): dict(max=(586, 1025.9, 1753.9, 3172.6, 3198.0, 3819.9), n0=(586, 909.6, 1381.0, 2164.0, 2187.1, 2526.3), n1=(586, 636.0, 818.8, 1163.7, 1329.6, 1563.0)),
    ("l1", 1): dict(max=(414, 422.7, 426.1, 434.2, 436.7, 448.7), n0=(414, 413.3, 416.0, 421.2, 422.7, 427.2), n1=(414, 409.6, 411.6, 421.7, 424.2, 435.6)),
    ("l1", 2): dict(max=(480, 513.7, 524.0, 560.0, 576.8, 656.9), n0=(480, 502.8, 508.4, 522.0, 531.8, 547.0), n1=(480, 484.5, 493.6, 530.5, 544.4, 599.6)),
    ("l1", 4): dict(max=(576, 767.9, 807.6, 1052.8, 1059.3, 1332.8), n0=(576, 703.8, 752.9, 792.5, 824.3, 875.7), n1=(576, 601.0, 633.4, 859.4, 886.8, 984.8)),
}
# all-NoC1 writer (row 0 and column 0 on NoC0, interior on NoC1), 10x8, 104 subblocks per core: the slowest NoC1 core over
# that half's median (DRAM 618 / 550, 1334 / 983, 2546 / 1798 cycles at st = 1 / 2 / 4; L1 444 / 429, 597 / 553, 1169 / 912)
# [M] MEAS_dm s10 (w4_wr)
W_NOC1_SLOW = {("dram", 1): 1.12, ("dram", 2): 1.36, ("dram", 4): 1.42, ("l1", 1): 1.03, ("l1", 2): 1.08, ("l1", 4): 1.28}


def _w_interp(ys, x):
    if x >= W_CORES[-1]:  # more writers than measured: bandwidth-bound rows grow with the writers [A]
        return ys[-1] * max(1.0, x / W_CORES[-1]) if ys[-1] > 1.5 * ys[0] else ys[-1]
    for x0, y0, x1, y1 in zip(W_CORES, ys, W_CORES[1:], ys[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


@lru_cache(maxsize=4096)
def writer_cycles(mem, st, col, writers):
    """cycles per subblock of st pages; col "max" with writers = all cores (split halves, as measured), or "n0" / "n1"
    with writers = the cores writing on that NoC (the measurement had half of its cores on each NoC)."""
    def at(stv):
        x = writers if col == "max" else 2 * writers
        return _w_interp(W_TAB[(mem, stv)][col], max(1, x))
    if st in (1, 2, 4):
        y = at(st)
    elif st == 3:
        y = (at(2) + at(4)) / 2
    else:
        y = at(4) * st / 4
    x = writers if col == "max" else 2 * writers
    if x > W_CORES[-1]:
        # PF2 (MAIN-2): more writers than the probe had: the table's latency-bound rows (small subblocks) do not grow, but
        # the writers still share what that column's path delivered at the probe's size, its largest aggregate over the
        # subblock sizes (DRAM n1: 55 NoC1 writers x 8 KB / 1563 cycles = 288 B/clk). The transposed orientation writes on
        # NoC1 from all 110 cores ("all1": 220 table writers): flat 552 cycles per 2 KB subblock was 408 B/clk on the
        # NoC1 doors. [M] k512 M=2048 (MAIN-2, p11t03): transposed 11x10 sub 1x1 priced 63.4 us vs 79.2 measured
        y = max(y, writers * st * 2048 / _w_cap(mem, col))
    return y


@lru_cache(maxsize=64)
def _w_cap(mem, col):
    """the largest aggregate (B/clk) the writer probe measured on column col (its writers: all cores for "max", half
    of them for "n0" / "n1"), over the subblock sizes 1 / 2 / 4"""
    n = W_CORES[-1] if col == "max" else W_CORES[-1] / 2
    return max(n * stv * 2048 / W_TAB[(mem, stv)][col][-1] for stv in (1, 2, 4))


@lru_cache(maxsize=8192)
def out_write_loads(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x):
    """ISR-7 / ISR-7d: (pages of the busiest DRAM door, ((eject pages, pass-through pages) of every NoC link)) of one 2D
    program's DRAM output writes. Core (bx, by) writes output rows by pcm .. and columns nt0 + bx pcn .. (transposed:
    on logical core (by, bx)); page m Nt_out + c, bank (m Nt_out + c) % 8, or with an in-place interleaved weight's
    column permutation (AMM_OPAGE: computed column c is output column (c % perm) 8 + c / perm) bank
    (m Nt_out + c / perm) % 8. Untransposed, grid row 0 and column 0 write on NoC0 (program_2d keeps K1 there), the
    interior on NoC1; transposed every core on NoC1. Each page runs the dimension-order route from its core (physical
    column phys_x[logical x], row y + 2) to its bank's door on that NoC (_noc.EP_NOC0 / EP_NOC1); the door counts it,
    and every router link on the way counts it as an eject page (the link ends at the page's door node) or a
    pass-through page."""
    door, ej, ps = {}, {}, {}
    nbx, nby = -(-Nt // pcn), -(-Mt // pcm)
    for by in range(nby):
        for bx in range(nbx):
            if tr:
                src, noc = (phys_x[by], bx + 2), 1
            else:
                src, noc = (phys_x[bx], by + 2), (0 if (bx == 0 or by == 0) else 1)
            EP = _noc.EP_NOC0 if noc == 0 else _noc.EP_NOC1
            hist = [0] * 8
            for m in range(by * pcm, min(Mt, (by + 1) * pcm)):
                base = m * Nt_out
                for n in range(nt0 + bx * pcn, nt0 + min(Nt, (bx + 1) * pcn)):
                    hist[(base + (n // perm if perm else n)) % 8] += 1
            for b in range(8):
                if not hist[b]:
                    continue
                d = tuple(EP[b])
                door[(noc, d)] = door.get((noc, d), 0) + hist[b]
                for l in _noc.route(noc, src, d):
                    if l[0] == noc:
                        tgt = ej if tuple(l[2]) == d else ps
                        tgt[l] = tgt.get(l, 0) + hist[b]
    links = tuple((ej.get(l, 0), ps.get(l, 0)) for l in sorted(set(ej) | set(ps)))
    return max(door.values(), default=0), links


def out_write_pages(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x):
    """ISR-7: pages of the busiest resource (a NoC link or a DRAM door) of one 2D program's DRAM output writes."""
    d, links = out_write_loads(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x)
    return max([d] + [e + p for e, p in links])


def out_write_cycles(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x):
    """ISR-7d: AICLK cycles of the write phase's pacing resource (2 KB pages): the busiest door, WR_DOOR_CYC per page, or
    the busiest link. A page that leaves a link into its door is held by the door, WR_DOOR_CYC; a page passing through
    takes its WR_FLIT_CYC flit cycles; on a door-ended link the pass-through pages queue behind the eject pages (a
    writer's next pages wait for its previous ones: tt-metal's barrier per subblock, and the single request queue of
    a writer's NoC), so the link's time is eject x WR_DOOR_CYC + pass-through x WR_FLIT_CYC."""
    d, links = out_write_loads(Mt, Nt, pcm, pcn, tr, nt0, Nt_out, perm, phys_x)
    dc, fc = C["WR_DOOR_CYC"], C["WR_FLIT_CYC"]
    return max(d * dc, max([e * dc + p * fc for e, p in links], default=0.0))


def writer_subblock_cycles(mem, st, cores, nbx, nby, writer=None):
    """cycles per output subblock of the slowest writer."""
    if (writer or C["WRITER"]) == "split":
        return writer_cycles(mem, st, "max", cores)
    if writer == "all1":  # PF: the transposed orientation writes on NoC1 from every core (K1: row 0's in0 senders and
        # column 0's in1 senders hold NoC0 / NoC1 on their other RISC); the "n1" column of the table at that many writers
        return writer_cycles(mem, st, "n1", cores)
    n0w = min(cores, nbx + nby - 1)  # grid row 0 (in1 senders) and column 0 write on NoC0, the interior on NoC1
    w = writer_cycles(mem, st, "n0", n0w)
    if cores > n0w:
        slow = W_NOC1_SLOW.get((mem, min(4, st)), 1.0) if C["W_NOC1_MAX"] else 1.0
        w = max(w, writer_cycles(mem, st, "n1", cores - n0w) * slow)
    return w


# --------------------------------------------------------------------------------------------------------- NoC costs
def mcast_us(nbytes, dests, hops, f, extra=0.0):
    """Linked multicast of nbytes in 16 KB packets: the first pays the path reservation over `hops`, the rest stream.
    extra: cycles per further packet when the receivers take another multicast stream at the same time (MC_2S)."""
    if dests <= 0:
        return 0.0
    npkt = max(1, -(-nbytes // 16384))
    cyc = C["MC_PR_CYC"] + C["MC_PR_HOP"] * hops + (npkt - 1) * (C["MC_PKT_CYC"] + C["MC_PKT_DEST"] * dests + extra)
    if nbytes < npkt * 16384 and npkt > 1:
        cyc -= (npkt * 16384 - nbytes) / C["LINK_B_CLK"]
    return cyc / (f * 1e3)


def flag_us(hops, f):
    return (C["PKT_CYC"] + C["MC_PR_HOP"] * hops) / (f * 1e3)


def mcast_col_us(nbytes, dests, f):
    """in1 column multicast down nby - 1 rows from row 0 (NoC0 start corner), data + flag + push, as measured in situ
    (MEAS_dm s10): MC_COL_A + MC_COL_PKT per 16 KB (+ MC_PKT_DEST per destination beyond the measured 7)."""
    if dests <= 0:
        return 0.0
    return (C["MC_COL_A"] + nbytes / 16384 * (C["MC_COL_PKT"] + C["MC_PKT_DEST"] * (dests - 7))) / (f * 1e3)


def mc_col_resp(req):
    """extra cycles per 16 KB of a column multicast with its own responses of `req` bytes landing (MC_COL_RESP)"""
    pts = ((0, 0.0),) + tuple(C["MC_COL_RESP"])
    req = min(req, pts[-1][0])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if req <= x1:
            return y0 + (y1 - y0) * (req - x0) / (x1 - x0)
    return pts[-1][1]


def c1_bclk(rows):
    """column-0 NoC1 page-read cap (B/AICLK) of a grid with `rows` sender rows [M] MEAS_dm s5 (probe_row pattern, all rows
    reading): 10 rows 177-182, 8 rows 164 (4 rows 111-114, per-reader-limited in that probe: no cap below 8 is measured,
    taken as the 8-row one). W7 (IN0_CONC): the in-situ zones of job 220284 with first-response-to-landing windows give
    159-173 B/clk on the 8-row k16k and 178-190 on the 10-row mtp_fc (w7_overlap3.py NOL=1)"""
    if not C["IN0_CONC"] or rows >= 10:
        return C["C1_BCLK"]
    return C["C1_BCLK_8"] + (C["C1_BCLK"] - C["C1_BCLK_8"]) * max(0.0, rows - 8) / 2


# PF (TT1-5): aggregate 2 KB page rate of n row-0 readers on NoC0 (the transposed orientation's in0 senders), B/AICLK,
# by n = 1..14 (12-14: CMO round 5, the same Sim on the die of the first n columns of PHYS_TENSIX_COLS, as
# the default 11-column die is for n <= 11: 241.0 / 238.2 / 249.8; it reproduces 1..11 exactly). [D] _noc.Sim (fp_model/pf/simtab.py: mm2d_in0_sender's page order, C_ISS in0_amm, 48 outstanding, block
# 96 pages, f-independent within 2 % between 0.9 and 1.35 GHz). Mechanism: a row-0 NoC0 reader's responses run east
# along their door's own row and south down the reader's own column, so no link is shared by more than one door's
# stream (except row 11, banks 0 and 4); column 0's NoC1 readers share the DRAM columns' northbound rings (c1_bclk). The
# same Sim gives 156 / 171 for column 0's NoC1 readers at 8 / 10 rows (measured 164 / 177-182, MEAS_dm s5: -5 %) and
# 240 at 11 row-0 readers (MEAS_dm s2 run B, the 2D in1 senders' row-0 strip readers on NoC0, 11 cores: 218-238).
R0_BCLK = (51.3, 102.4, 153.6, 183.7, 192.3, 202.0, 209.4, 208.1, 231.2, 231.9, 240.2, 241.0, 238.2, 249.8)


def r0_bclk(n):
    return R0_BCLK[min(max(int(n), 1), len(R0_BCLK)) - 1]


def in0_cap_bclk(n, tr=False):
    """the in0 senders' shared page cap (B/AICLK): column 0 on NoC1 (c1_bclk) or, transposed, row 0 on NoC0 (r0_bclk)"""
    return r0_bclk(n) if tr else c1_bclk(n)


def c_pg_dram(readers):
    """cycles per 2 KB page per reader with `readers` concurrent page readers (MEAS_dm s4: 70 up to 4, 84 at 8)."""
    if readers <= 4:
        return C["C_PG_DRAM_1"]
    return C["C_PG_DRAM_1"] + (C["C_PG_DRAM_8"] - C["C_PG_DRAM_1"]) * min(1.0, (readers - 4) / 4)


def in1_slots(nb):
    return 3 if nb >= 3 else min(nb, 2)


@lru_cache(maxsize=4096)
def strip_segments(Nt_full):
    """[(c0, width, bank)] in column order (the strip layout of _hw.strip_widths, bank-interleaved columns)."""
    q, r = divmod(Nt_full, 32)
    extra = [r // 8 + (1 if b < r % 8 else 0) for b in range(8)]
    w = [[q + (1 if j < extra[b] else 0) for j in range(4)] for b in range(8)]
    segs, c0 = [], 0
    for j in range(4):
        for b in range(8):
            if w[b][j]:
                segs.append((c0, w[b][j], b))
            c0 += w[b][j]
    return tuple(segs)


@lru_cache(maxsize=4096)
def segments_2d(Nt_full, perm=0):
    """CMO-3 (DESIGN.md 2.32): the weight's strips as the 2D in1 readers see them. An in-place DRAM-interleaved (or
    DRAM-sharded) weight read with the output column permutation (cfg out_perm = Wb, the kernel's AMM_OUT_PERM_WB) has
    ONE strip of Wb columns per bank, bank b holding columns [b Wb, (b + 1) Wb) of the permuted order (page k Nt + n
    is in bank n % 8 when Nt % 8 == 0: n = b + 8 j sits at b Wb + j); prepared strips are strip_segments' 32 strips,
    4 rounds over the 8 banks. A 2D program over a column range (an N chunk, nt0) of an in-place weight reads only
    the banks of that range."""
    if perm:
        return tuple((b * perm, perm, b) for b in range(8))
    return strip_segments(Nt_full)


@lru_cache(maxsize=65536)
def _in1_shape(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, perm=0):
    """(bytes on the busiest column link, requests of the busiest column, total bytes, busiest bank occupancy us)."""
    occ = [0.0] * 8
    segs = segments_2d(Nt_full, perm)
    nreq_max, tot, link = 0, 0, 0
    for x in range(nbx):
        n0, n1 = nt0 + x * pcn, nt0 + min(Nt, (x + 1) * pcn)
        nreq, b = 0, 0
        for c0, w, bank in segs:
            lo, hi = max(n0, c0), min(n1, c0 + w)
            if lo < hi:
                sz = (hi - lo) * w_tb
                occ[bank] += ibw * (C["REQ_A_NS"] + sz / C["CH0_GBPS"]) * 1e-3
                nreq += ibw
                b += ibw * sz
        nreq_max = max(nreq_max, nreq)
        tot += b
        link = max(link, b)
    return link, nreq_max, tot, max(occ)


# NoC0 endpoint rows of the 8 DRAM banks (logical grid row = NoC0 y - 2) [B] _cost_bands.EP_NOC0 (blackhole_140_arch)
EP_ROW = (9, 0, 7, 3, 9, 1, 6, 4)


@lru_cache(maxsize=65536)
@lru_cache(maxsize=65536)
def _in1_door_us(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, f, perm=0):
    """CMO-3 round 4: the busiest DRAM door's time for one K block of strip reads (every column reader's strip-row
    requests, one per strip segment and K row), each priced by the shared door model (_noc.door_read_cycles: the GDDR
    channel behind its column's request FIFO, k = that column's doors with reads in the block)."""
    reqs = [[] for _ in range(8)]
    for x in range(nbx):
        n0, n1 = nt0 + x * pcn, nt0 + min(Nt, (x + 1) * pcn)
        for c0, w, bank in segments_2d(Nt_full, perm):
            lo, hi = max(n0, c0), min(n1, c0 + w)
            if lo < hi:
                reqs[bank].append((hi - lo) * w_tb)
    t = 0.0
    for col in _noc.DOOR_COLS:
        k = sum(1 for b in col if reqs[b])
        for b in col:
            t = max(t, ibw * sum(_noc.door_read_cycles(sz, f, k) for sz in reqs[b]))
    return t / (f * 1e3)


def resp_overlap(pcn, nbx, nby, nt0, Nt, Nt_full, ibw, w_tb, perm=0):
    """PF4 (N16-1): what a row-0 in1 sender's own next-block strip responses put on the NoC0 column links its block
    multicast runs (down its column from row 0 to row nby - 1). A response turns south into the reader's column at its
    bank's endpoint row r (x-first routing) and runs down to row 0 through the torus wrap, so it shares the multicast's
    links r -> nby - 1 when 1 <= r <= nby - 2 (banks 5 / 3 / 7 / 6 at rows 1 / 3 / 4 / 6 for 8 rows; banks 1 at row 0,
    2 at 7, 0 / 4 at 9 never). -> (bytes per block, bytes of one request per such bank summed) of the worst column."""
    segs = segments_2d(Nt_full, perm)
    worst = (0, 0)
    for x in range(nbx):
        n0, n1 = nt0 + x * pcn, nt0 + min(Nt, (x + 1) * pcn)
        b = r = 0
        for c0, w, bank in segs:
            lo, hi = max(n0, c0), min(n1, c0 + w)
            if lo < hi and 1 <= EP_ROW[bank] <= nby - 2:
                b += (hi - lo) * ibw * w_tb
                r += (hi - lo) * w_tb
        worst = max(worst, (b, r))
    return worst


@lru_cache(maxsize=65536)
def _in1_banks(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb):
    """per column: (bytes per block by bank, the bank with the most bytes)"""
    segs = strip_segments(Nt_full)
    cols = []
    for x in range(nbx):
        n0, n1 = nt0 + x * pcn, nt0 + min(Nt, (x + 1) * pcn)
        by = [0] * 8
        for c0, w, bank in segs:
            lo, hi = max(n0, c0), min(n1, c0 + w)
            if lo < hi:
                by[bank] += ibw * (hi - lo) * w_tb
        cols.append((tuple(by), max(range(8), key=lambda b: by[b])))
    return tuple(cols)


def in1_place_terms(cfg, Nt, nby, ibw, w_tb, f):
    """in1 weight-read placement variants (W4b, priced, not built), W2's 1D read measurement (fp_model/results/w2_1d,
    _mode1d): a DRAM channel whose responses share a NoC0 link with another channel's delivers ~30-35 B/clk, one whose
    readers sit in its endpoint row on its side of the DRAM column (no shared link) 44-50 B/clk, i.e. the channel limit.
    The release's row-0 senders share links: their calibrated rate is RD1_GBPS per reader (= RD1 x 11 / 8 per channel).
      "ep"    each column's sender in the endpoint row of its majority bank: that bank's bytes unshared, the rest shared;
              the column multicast starts mid-column, from NoC0's wrong corner (27-hop reservation, MEAS_dm s3)
      "split" as "ep", but two multicasts: rows below the sender from its start corner, rows above from the wrong corner
    -> (block read us, first-response us, sender issue us or None, multicast us, extra NoC bytes per block) or None."""
    v = cfg.get("in1_place")  # ("fwd", forwarding readers off the grid, was built and removed: REPORT_2D, W4c)
    if v not in ("ep", "split"):
        return None
    pcn, nbx = cfg["pcn"], -(-Nt // cfg["pcn"])
    fk = f * 1e3
    cols = _in1_banks(pcn, nbx, cfg.get("nt0", 0), Nt, cfg.get("Nt_full") or Nt, ibw, w_tb)
    rs = C["RD1_GBPS"] * 11 / 8                       # shared, per channel (calibrated row-0 rate)
    ru = min(C["CH_GBPS_EP"], rs * C["CH_UNSHARED_RATIO"])  # unshared: the channel limit
    B1 = ibw * pcn * w_tb
    t_b = [0.0] * 8
    rows = []
    for by, maj in cols:
        r = min(EP_ROW[maj], nby - 1)
        unshared = r == EP_ROW[maj]
        rows.append(r)
        for b in range(8):
            if by[b]:
                t_b[b] += by[b] / ((ru if (b == maj and unshared) else rs) * 1e3)
    rd = max(t_b)
    r = max(rows)                                     # the slowest column: the sender furthest from row 0
    wrong = (C["H_WRONG"] - (nby - 1)) * C["MC_PR_HOP"] / fk if r > 0 else 0.0
    if v == "ep":
        mc = mcast_col_us(B1, nby - 1, f) + wrong
    else:
        below, above = nby - 1 - r, r
        mc = (mcast_col_us(B1, below, f) if below else 0.0) + (mcast_col_us(B1, above, f) + wrong if above else 0.0)
    return rd, C["L_RD_IN1"], None, mc, 0


def in1_block_us(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, f, req_us=None, tr=False, perm=0):
    """us to stream one K-block of strip rows to the slowest column sender (after the first response): the max of its
    link (64 B/clk), its request issue (C_REQ_IN1 per request, or req_us: in1_req_us), the row-0 aggregate cap and the
    busiest DRAM bank."""
    link, nreq_max, tot, occ = _in1_shape(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, perm)
    req = req_us if req_us is not None else C["C_REQ_IN1"] / (f * 1e3)
    agg = C["AGG_IN1_BCLK"] * f if C["AGG_IN1_BCLK"] else C["AGG_IN1_GBPS"]  # GB/s; 0: no aggregate cap
    per = link / (C["RD1_GBPS"] * 1e3) if C["RD1_GBPS"] else 0.0  # the busiest column's reader at its own cap
    if C["IN1_R0AGG"] and not tr:  # PF (TT1-4): the row-0 NoC0 strip readers share the row-0 cap r0_bclk (the mechanism
        # of the in0 cap of the transposed orientation): no per-reader GB/s cap
        agg, per = r0_bclk(nbx) * f, 0.0
    if tr:  # PF: transposed, the in1 senders are column 0's NoC1 readers: they share column 0's cap (c1_bclk, MEAS_dm s5:
        # 177-182 B/clk at 10 rows, 164 at 8; the same 2 KB-page form holds for strip rows, MEAS_dm s2 run A: NoC1 readers
        # 19-26 B/clk per channel whatever the request size), all nbx of them reading every block
        agg = c1_bclk(nbx) * f
        per = link / (agg / nbx * 1e3)
    # CMO-3 round 4 (DESIGN.md 2.32): the banks through the shared door model (_noc.door_read_cycles, the one the 1D il
    # read uses) in place of the bank occupancy at CH0_GBPS + REQ_A_NS; binds where few banks hold a block's strips (an
    # in-place weight's N chunk: 4 of 8); AMM_DEBUG=CMO=0 keeps the occupancy
    if cmo_enabled():
        occ = _in1_door_us(pcn, nbx, nt0, Nt, Nt_full, ibw, w_tb, f, perm)
    return max(link / (C["LINK_B_CLK"] * f * 1e3), nreq_max * req, tot / (agg * 1e3) if agg else 0.0, occ, per)


def in1_req_us(f, in0_gbps=0.0, atb=2048):
    """us per in1 strip-row request (IN1_CH_SHARE): C_REQ1_ALONE + u0 x S0 / 2, the mean residual service of an in0 page
    at the request's DRAM channel, busy with in0 a fraction u0 = in0_gbps / 8 / CH_PG_GBPS of the time (in0 pages are
    spread evenly over the 8 channels: in0_bank_balance). [M] W8c (k16k M=1024 8x8 ibw16, 1.35 GHz): in0 at the column
    cap 164 B/clk -> u0 0.51, S0 / 2 = 25 cycles -> 52.8 + 12.8 = 65.6 per request vs 61.7 (no split) / 58.6 (PFCAP 32)
    measured; activation in L1: 52.8 vs 53.0. Without IN1_CH_SHARE: C_REQ_IN1."""
    if not C["IN1_CH_SHARE"]:
        return C["C_REQ_IN1"] / (f * 1e3)
    u0 = min(1.0, in0_gbps / (8 * C["CH_PG_GBPS"]))
    return C["C_REQ1_ALONE"] / (f * 1e3) + u0 * atb / (C["CH_PG_GBPS"] * 1e3) / 2


@lru_cache(maxsize=65536)
def in0_bank_balance(Mt, Kt, ibw, nb):
    """mean / max DRAM-bank load of one K-block's activation pages over every grid row's sender: page (r, k) of the
    interleaved [M, K] activation lives in bank (r Kt + k) mod 8 (DRM-16). Averaged over the first 8 blocks."""
    bal = []
    for blk in range(min(nb, 8)):
        load = [0] * 8
        for r in range(Mt):
            base = r * Kt
            for k in range(blk * ibw, (blk + 1) * ibw):
                load[(base + k) % 8] += 1
        bal.append(sum(load) / 8 / max(load))
    return sum(bal) / len(bal)


def _io(io):
    """'dram' | 'l1' | (in_l1, out_l1) | (in_l1, out_l1, (in_mh, in_kw)) -> (input in DRAM, output in DRAM)."""
    if isinstance(io, str):
        return (io == "dram", io == "dram")
    return (not io[0], not io[1])


def in0_shard_cap(r0, io, pcm, ibw, nby, f):
    """NAT: an in0 sender's page rate from an L1-sharded input read in place (io's third item: the shard's tile rows /
    columns): the senders whose pcm rows share one shard (ceil(in_mh / pcm), at most nby) read the same K block from its
    core at the same time, so their responses share that core's NoC port at LINK_B_CLK bytes per cycle; a K block
    spanning ceil(ibw / in_kw) shard columns spreads over that many cores. r0: the interleaved-L1 rate (GB/s)."""
    if isinstance(io, str) or len(io) < 3 or not io[2] or not io[0]:
        return r0
    mh, kw = io[2]
    if not mh:
        return r0
    share = min(max(-(-mh // pcm), 1), max(1, nby))
    spans = max(1, -(-ibw // kw) if kw else 1)
    return min(r0, C["LINK_B_CLK"] * f * min(spans, share) / share)


def simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype=None, rho=1.0, act_cyc=0.0):
    """Kernel span (us) of one 2D program at AICLK f, and its terms. act_cyc: SFPU cycles per output tile of a fused
    activation (mm2d_compute.cpp runs it on the pack thread, subblock by subblock in the last K block: with half-sync
    Dst it overlaps the next subblock's math, so each subblock is ready max(its math, the previous one's SFPU) later)."""
    pcm, pcn, ibw = cfg["pcm"], cfg["pcn"], cfg["ibw"]
    sh, sw = cfg["sub"]
    # PF (AMM_NOB): nob output blocks of pcm rows per core, one after the other in the program (K loop nob times); each
    # block's writes overlap the next block's K loop (kernels/amm_ob_wr.h)
    nobm, nobw = int(cfg.get("nob", 1) or 1), int(cfg.get("nobw", 1) or 1)  # M / N blocks per core (AMM_NOBW)
    nob = nobm * nobw
    nbx, nby = -(-Nt // (pcn * nobw)), -(-Mt // (pcm * nobm))
    cores = nbx * nby
    nb = Kt // ibw
    dbuf = 2 if nb > 1 else 1
    ra = bool(cfg.get("read_ahead"))
    in0 = cfg.get("in0", "tt")
    order = cfg.get("in0_order", "kernel")
    nslot1 = in1_slots(nb) if ra else dbuf
    nslot0 = in1_slots(nb) if in0 == "amm" else dbuf
    pcn_cb = -(-pcn // cfg["sub"][1]) * cfg["sub"][1]  # the output CB's padded width (program_2d pcno_cb; VOC)
    if nslot0 > dbuf and pcm * ibw * nslot0 * cfg.get("atb", 2048) + pcn * ibw * nslot1 * w_tb + pcm * pcn * out_l1(cfg.get("ocb", 2048)) \
            + pcm * (pcn_cb - pcn) * cfg.get("ocb", 2048) > cfg.get("budget", 1400 * 1024):
        nslot0 = dbuf
    din, dout = _io(io)
    dtype = dtype or TB_NAME.get(w_tb, "bf8")
    fk = f * 1e3
    # PF (TT1-5): the transposed orientation (cfg["tr"], program_2d tr): the in0 senders are row-0 NoC0 readers that
    # multicast down their column from NoC0's start corner; the in1 senders column-0 NoC1 readers that multicast along
    # their row from NoC1's far corner; every core writes on NoC1. The recursion is the same (the kernels are)
    tr = bool(cfg.get("tr"))

    # ---- in0: 2 KB pages per grid-row sender (NoC1), multicast along the row from the wrong corner
    n0 = pcm * ibw
    atb = cfg.get("atb", 2048)  # activation bytes per page (NAT: the input's dtype)
    B0 = n0 * atb
    # in0 sender placement (pricing options for W1's builders; program_2d today: one sender per row at the west end):
    # cfg["in0_pos"] = "east": one sender at the row's east end, NoC1's start corner (multicast cost follows the span);
    # cfg["in0_n"] = 2: two senders per row (west + east end) taking alternate K blocks, each with its own RISC; their
    # reads share the NoC1 page-read cap (MEAS_dm s5: two reader columns x 10 rows on NoC1 174 B/clk, one column 177-181)
    n0s = 2 if cfg.get("in0_n", 1) == 2 and nbx > 1 else 1
    east = cfg.get("in0_pos") == "east"
    conc0 = bool(C["IN0_CONC"])
    if din:
        bal = in0_bank_balance(Mt, Kt, ibw, nb)
        # L1 (2026-11-25): the column-0 cap is the 8 DRAM doors' NoC1 page rate (C1 / 8 each, ~22.5 B/clk: MEAS_dm s5,
        # the same 174-182 B/clk from one or two reader columns, constant in B/clk across AICLK), not a column link. All
        # rows read the same K block (the in1 column multicast keeps them within a block), so a block whose pages load
        # the banks unevenly (Kt % 8 == 0: bank = k mod 8) drains at the busiest door: the cap scales by the balance
        # (mean / max bank load). [M] exabox 234434 (p01t01) router M=2048 DRAM ibw 4 / 5 / 8 / 10 / 16 / 20: 99.7 /
        # 95.9 / 88.1 / 93.1 / 90.7 / 94.5 us (balance 0.5 / 0.625 / 1 / 0.625 / 1 / 0.83); L1 input ibw 5 = ibw 8
        agg = min(in0_cap_bclk(nby, tr) * f, 8 * C["CH_PG_GBPS"]) * bal  # GB/s (shared by n0s senders per row)
        if conc0:
            # W7: the column-0 NoC1 cap is shared by the senders whose read windows are open at the same instant. The
            # rows drift against each other (W4 / W7: not synchronized), so another sender is reading with probability
            # its read duty rho (window time per unit time, window = first issue -> last landing): expected readers
            # 1 + (n - 1) rho [M] job 220284 zones (w7_overlap3.py): k16k no split / late 7.86 / 5.55 measured vs 7.85 /
            # 5.27 by this formula, mtp_fc 9.88 / 7.11 vs 10.0 / 6.94; cap x f / readers gives 89 / 63 / 113 / 81
            # cycles per page against 89 / 61 / 109 / 72 measured. No per-reader limit beyond the core's 64 B/clk port:
            # the in-situ after-flag rate (61 cycles per page) is faster than MEAS_dm s4's 70-84, a 16-page barrier
            # loop (the L1 figure of the same probe was refuted the same way, MEAS_dm s10D); the issue loop bounds the
            # landings (C_ISS0_PG per page, below)
            conc = 1.0 + (n0s * nby - 1) * min(1.0, rho)
            r0 = min(C["LINK_B_CLK"] * f, agg / conc)
        else:
            r0 = min(atb * f / c_pg_dram(nby), agg / max(1.0, n0s * nby * rho))
        L0 = C["L_PAGE_DRAM"]
    else:
        r0 = atb * f / C["C_PG_L1"]  # one request per page: issue-bound, the page's bytes per C_PG_L1 cycles
        r0 = in0_shard_cap(r0, io, pcm, ibw, nby, f)
        L0 = C["L_PAGE_L1"]
    rd0 = B0 / (r0 * 1e3)
    tpg0 = atb / (r0 * 1e3)  # us per page of one sender's read stream
    # W8: the first block's reads start at the kernel launch on every row at once (the rows have not drifted yet), so
    # they share the column cap among all n0s x nby senders, not 1 + (n - 1) rho [M] job 220433 zones (tt_router1k /
    # 512: read-window concurrency 7.26 / 7.72 of 8 at block 0, 5.4 / 7.4 at block 1, 4.5 / 4.9 by block 4)
    tpg_first = tpg_ = tpg0
    if din and conc0 and C["IN0_FIRST_ALL"]:
        tpg_first = atb / (min(C["LINK_B_CLK"] * f, agg / (n0s * nby)) * 1e3)
    B1 = ibw * pcn * w_tb
    x2s = C["MC_2S"] * min(1.0, B1 / B0) if nby > 1 else 0.0
    rx_s = 0.0
    if C["MC_2S_OV"] and conc0:
        # W7: receiver-port sharing. While an in1 column multicast lands in the same receivers the in0 row multicast
        # runs MC_RX_S slower; the columns drift against the rows (as the rows against each other), so the share of
        # the in0 multicast so overlapped is the in1 multicast's duty at the receivers, its time over its period (from
        # the loop) [M] w7_mcov.py: in-situ overlap share vs that duty, k16k 0.11-0.32 / ~0.23, mtp_fc 0.00-0.05 /
        # 0.05, bf16_hifi2 / qkv4k / sq4k / lm_head / ff1_70b 0.44-0.73 / 0.5-0.65; replaces MC_2S x min(1, B1 / B0)
        rx_s = C["MC_RX_S"] if (nby > 1 and nbx > 1) else 0.0
        x2s = 0.0
    he = max(nbx - 1, C["H_EAST"])
    h0 = [C["H_WRONG"], he] if n0s == 2 else [he if east else C["H_WRONG"]]
    if tr:  # down the column from NoC0's start corner: the reservation spans the column (nbx - 1 hops, _noc.mc_hops)
        n0s, h0 = 1, [max(1, nbx - 1)]
    mc0v = [mcast_us(B0, nbx - 1, h, f, x2s) for h in h0]
    # the flag costs the same from either end (in situ the east sender saved only on the data multicast, MEAS_dm s11)
    fl0v = [flag_us(h0[0] if tr else C["H_WRONG"], f) if nbx > 1 else 0.0 for h in h0]
    rx_s0, rx_s1 = (0.0, rx_s) if tr else (rx_s, 0.0)  # receiver-port sharing slows the NoC1 row multicast (W7)
    if tr and C["MC_COL_X"] and nby > 1 and nbx > 1:  # ... and the NoC0 column multicast by MC_COL_RX per 16 KB (W4d)
        mc0v = [m + B0 / 16384 * C["MC_COL_RX"] / fk for m in mc0v]
    mc0, fl0 = mc0v[0], fl0v[0]
    iss0 = (C["C_ISS0_BLK"] + n0 * C["C_ISS0_PG"]) / fk  # the sender RISC issuing one block's page reads
    q0 = min(1.0, C["Q_RD"] / max(1, n0))

    # ---- in1: strip rows per grid-column sender (NoC0), multicast down the column from the start corner
    # W11 (IN1_CH_SHARE): the in0 DRAM stream the in1 requests meet at the channels: every sender's block per compute
    # block, at most the column cap
    in0_gbps = 0.0
    if din:
        tb_ = (pcm * pcn * ibw * cfg_pair_cycles(dtype, cfg, fid, w_tb, ibw) + c_blk(sh * sw, nb)) / fk
        in0_gbps = min(agg, n0s * nby * B0 / (tb_ * 1e3))
    req1 = in1_req_us(f, in0_gbps, atb)
    perm = int(cfg.get("out_perm", 0) or 0)  # CMO-3: an in-place weight's one strip per bank
    rd1 = in1_block_us(pcn, nbx, cfg.get("nt0", 0), Nt, cfg.get("Nt_full") or Nt, ibw, w_tb, f, req1, tr, perm)
    # PF4 (N16-1): one reader's own floor for a block (its column link, its request issue); the aggregate share rd1
    # binds only while the other readers keep the doors busy, which they do through this reader's issue gap
    lk1, nrq1_ = _in1_shape(pcn, nbx, cfg.get("nt0", 0), Nt, cfg.get("Nt_full") or Nt, ibw, w_tb, perm)[:2]
    rd1_own = max(lk1 / (C["LINK_B_CLK"] * f * 1e3), nrq1_ * req1)
    nreq1 = _in1_shape(pcn, nbx, cfg.get("nt0", 0), Nt, cfg.get("Nt_full") or Nt, ibw, w_tb, perm)[1]
    q1 = min(1.0, C["Q_RD"] / max(1, nreq1))
    paced1 = bool(C["IN1_PACED"])
    L1 = C["L_RD_IN1"]
    iss1 = (C["C_ISS1_BLK"] + nreq1 * C["C_ISS1_REQ"]) / fk  # the sender RISC issuing one block's strip-row reads
    if tr:  # along the row from NoC1's far corner, as the untransposed in0 multicast (H_WRONG)
        mc1 = mcast_us(B1, nby - 1, C["H_WRONG"], f)
        fl1 = flag_us(C["H_WRONG"], f) if nby > 1 else 0.0
    elif C["MC_COL"]:
        mc1, fl1 = mcast_col_us(B1, nby - 1, f), 0.0
    else:
        mc1 = mcast_us(B1, nby - 1, nby - 1, f)
        fl1 = flag_us(nby - 1, f) if nby > 1 else 0.0
    sem = C["PKT_CYC"] / fk
    pl = in1_place_terms(cfg, Nt, nby, ibw, w_tb, f)
    if pl is not None:
        rd1, L1, iss_, mc1, _xb = pl
        fl1 = 0.0
        if iss_ is not None:
            iss1 = iss_
    # W4d: what shares the column multicast in situ (MC_COL_X). (a) the in0 row multicast lands in the same receivers
    # (receiver-port contention, the mirror of MC_2S on the in0 multicast); (b) with read-ahead the sender's own
    # responses for block k + 1 run down the column links during block k's multicast
    npk1 = B1 / 16384
    x1c = resp1 = 0.0
    if C["MC_COL_X"] and nby > 1 and not tr:
        if nbx > 1:
            x1c = npk1 * C["MC_COL_RX"] / fk
            mc1 += x1c
        if nslot1 > 2:
            # PF4 (N16-1): the worst column's next-block responses on its multicast links (resp_overlap): their link
            # time ovL, and at most one response packet per entering router per 16 KB multicast packet (ovP: per-packet
            # round robin at the router where the response turns into the column)
            ovb, ovr = resp_overlap(pcn, nbx, nby, cfg.get("nt0", 0), Nt, cfg.get("Nt_full") or Nt, ibw, w_tb, perm)
            ovL = ovb / C["LINK_B_CLK"] / fk
            ovP = npk1 * ovr / C["LINK_B_CLK"] / fk
            resp1 = ovL

    # ---- compute
    cyc = cfg_pair_cycles(dtype, cfg, fid, w_tb, ibw)
    blk_cyc = pcm * pcn * ibw * cyc + c_blk(sh * sw, nb) + (C["C_NOCW"] if cores > 1 else 0.0)
    t_blk = blk_cyc / fk
    nsub = n_subblocks(cfg)
    rl_cyc = reload_cycles(pcm * pcn, bool(cfg.get("dst16"))) if nb >= 2 else 0.0
    reload = rl_cyc / fk
    # cfg["first_split"] = s (W4b item 2, a candidate needing kernel work in every 2D kernel): the first K block runs as
    # s blocks of ibw / s, so compute starts after a fraction of the first block's reads and multicasts
    fs = int(cfg.get("first_split", 1) or 1)
    if fs > 1 and (nb < 2 or ibw % fs):
        fs = 1
    if fs > 1:
        sc = 1.0 / fs
        n0s_ = n0 // fs
        BV = (rd0, iss0, list(mc0v), rd1, iss1, mc1, t_blk)
        nreq1s = _in1_shape(pcn, nbx, cfg.get("nt0", 0), Nt, cfg.get("Nt_full") or Nt, ibw // fs, w_tb, perm)[1]
        SV = (rd0 * sc, (C["C_ISS0_BLK"] + n0s_ * C["C_ISS0_PG"]) / fk,
              [mcast_us(B0 // fs, nbx - 1, h, f, x2s) for h in h0],
              in1_block_us(pcn, nbx, cfg.get("nt0", 0), Nt, cfg.get("Nt_full") or Nt, ibw // fs, w_tb, f, req1, False, perm),
              (C["C_ISS1_BLK"] + nreq1s * C["C_ISS1_REQ"]) / fk,
              mcast_col_us(B1 // fs, nby - 1, f) if C["MC_COL"] else mcast_us(B1 // fs, nby - 1, nby - 1, f),
              (pcm * pcn * (ibw // fs) * cyc + c_blk(sh * sw, nb) + (C["C_NOCW"] if cores > 1 else 0.0)) / fk)
        nb = nb - 1 + fs

    NEG = -float("inf")
    nbt = nob * nb  # K blocks of the whole program (nb per output block)
    # the output: the slowest core's write of one subblock (all cores write at once: the measured writer table)
    tiles = sh * sw
    osc = cfg.get("oscale", 1.0)  # epilogue hook (_hw.out_scale): output bytes per computed tile vs bf16
    w = writer_subblock_cycles("dram" if dout else "l1", tiles * osc, cores, nbx, nby, "all1" if tr else cfg.get("writer")) / fk
    # ISR-7: a DRAM output on its routes (cfg out_px: the die's columns): each subblock costs its writer the issue of its
    # pages and, with tt-metal's ack barrier per subblock, one round trip (MEAS_dm s1 alone: 389 + 48 per page); the
    # doors and links pace the phase (out_door below). AMM_OUT_PERM_WB's writer flushes: issue only
    out_door = 0.0
    if dout and nob == 1 and C["OUT_LINKS"] and cfg.get("out_px"):
        perm = int(cfg.get("out_perm", 0) or 0)
        w = (C["C_WPG"] * tiles * osc + (0.0 if perm else C["RTT_W_DRAM_CYC"])) / fk
        out_door = out_write_cycles(Mt, Nt, pcm, pcn, tr, cfg.get("nt0", 0), cfg.get("Nt_full") or Nt, perm,
                                    tuple(cfg["out_px"])) * osc / fk
    wdone = []  # nob > 1: when each output block's writes end (they free the output CB for the next block's packs)
    C_end = [0.0] * nbt

    def seg0(t, n, stream, tpg=None):
        """one call of the kernel's read_pages: n pages issued from t by the sender RISC (C_ISS0_BLK, then C_ISS0_PG
        per page; noc_async_read stalls while Q_RD are outstanding), landing FIFO behind the stream's earlier pages at
        tpg0 each, never sooner than one first response after their issue -> (stream's last landing, RISC free, window
        time added, this segment's last landing). The window (what shares the column cap) runs from the first response
        to the last landing, union with the stream's earlier window [M] w7_overlap3.py NOL=1: with windows from the
        first response the zones give an implied cap of 159-173 B/clk on 8 rows and 178-190 on 10 (MEAS_dm s5 164 / 180);
        from the first issue 182-215"""
        s0 = t + (C["C_ISS0_BLK"] / fk if din else 0.0)  # (L1: L_PAGE_L1 is measured from the call, MEAS_dm s10D)
        tpg0 = tpg or tpg_
        done = max(max(s0 + L0, stream) + n * tpg0, s0 + n * C["C_ISS0_PG"] / fk + L0)
        t_end = max(t + (C["C_ISS0_BLK"] + n * C["C_ISS0_PG"]) / fk, done - min(n, C["Q_RD"]) * tpg0)
        return done, t_end, max(0.0, done - max(s0 + L0, stream)), done


    segs0 = [[] for _ in range(n0s)]  # per sender: (last landing, pages) of its recent read segments
    # the in0 sender core's own compute: its data is local, so it starts when the multicast has left (before the flag
    # reaches the receivers); its pops free the sender's CB slots (cb_reserve_back and the prefetch check), while the
    # receivers' pops gate the semaphore (MEAS_dm s12: in situ the amm sender prefetched on every block)
    Cs_end = [0.0] * nbt
    risc1 = stream1 = rd_busy0 = 0.0
    mcds = []
    mc1w = []  # in1 column multicast intervals (the receivers' other incoming stream)
    mc0w = []  # in0 multicast intervals (transposed: the in1 row multicast's other incoming stream)
    risc0v, stream0v = [0.0] * n0s, [0.0] * n0s
    rd_end0, rd_end1 = {}, {}
    q_frac = q0
    exp0 = exp1 = 0.0
    A0 = B0_ = None
    prev_vec = prev_d = None
    k = 0
    while k < nbt:
        if fs > 1:
            rd0, iss0, mc0v, rd1, iss1, mc1, t_blk = SV if k < fs else BV
        # ---- in1 sender iteration k
        slot_free1 = C_end[k - nslot1] if k >= nslot1 else NEG
        t = risc1 if risc1 > slot_free1 else slot_free1
        if k not in rd_end1:
            stream1 = rd_end1[k] = max(t + L1, stream1) + rd1
            t += iss1
        slow1 = 1.0
        rw = None
        early = False
        if C["IN1_EARLY"] and nslot1 > 2 and k + 1 < nbt and k + 1 not in rd_end1:
            # PF (AMM_IN1_EARLY, mm2d_in1_sender_writer.cpp): block k + 1's strip reads go out before block k's barrier
            # (per-block trids) when its slot is already free, so the stream has no first-response gap per block
            nxt = k + 1 - nslot1
            if (C_end[nxt] if nxt >= 0 else NEG) <= t:
                early = True
                # PF4 (N16-1): the doors serve the other readers through this reader's gap: the block ends one
                # aggregate share after the previous one, or at its own floor after its first response
                stream1 = rd_end1[k + 1] = max(stream1 + rd1, t + L1 + rd1_own)
                rs1 = stream1 - rd1
                rw = (rs1, stream1)
                t += iss1
                if paced1:
                    t = max(t, stream1 - q1 * rd1)
                    slow1 = C["MC_RESP_SLOW"]
        t = max(t, rd_end1[k])
        if nslot1 > 2 and k + 1 < nbt and not early:
            nxt = k + 1 - nslot1
            t = max(t, C_end[nxt] if nxt >= 0 else NEG)
            stream1 = rd_end1[k + 1] = max(stream1 + rd1, t + L1 + rd1_own)  # (as the early issue above)
            rs1 = stream1 - rd1
            rw = (rs1, stream1)
            t += iss1  # block k's multicast waits while k + 1's reads are issued
            if paced1:  # ... and, past Q_RD outstanding requests, until all but Q_RD of them are answered
                t = max(t, stream1 - q1 * rd1)
                slow1 = C["MC_RESP_SLOW"]
        t = max(t, slot_free1 + sem)
        if resp1 and rw is not None:
            # PF4 (N16-1): the doors serve every reader all the time, so this sender's next-block responses arrive
            # spread over its period T (the previous multicast-to-multicast interval): a share (d + x) / T of them
            # crosses the multicast's links during it, one link cycle per 64 B: x = ovL d / (T - ovL), at most every
            # overlapping byte (ovL) and one response packet per router per multicast packet (ovP). [M] p04t03 zones
            # (fp_model/pf4/out_z1_prof.jsonl, pf4/mcgeo.py): per-core I1_MC = clean + the core's overlapping bytes /
            # 64 x ~0.4-0.8; the worst column sets the program end (sq4k M=512 ibw 8: core (11, 2) 4700 vs 4410-4440
            # cycles per block on the others)
            d1 = mc1 * slow1
            T_ = (mc1w[-1][0] - mc1w[-2][0]) if len(mc1w) >= 2 and mc1w[-1][0] > mc1w[-2][0] else \
                iss1 + d1 + C["C_LOOP0"] / fk
            t += min(resp1 * d1 / (T_ - resp1) if T_ > 1.25 * resp1 else resp1, resp1, ovP)
        d1x = 0.0
        if rx_s1 and len(mc0w) >= 2 and mc0w[-1][0] > mc0w[-2][0]:  # transposed: the in0 column multicast's duty
            d1x = rx_s1 * min(1.0, (mc0w[-1][1] - mc0w[-1][0]) / (mc0w[-1][0] - mc0w[-2][0])) * mc1
        mc1w.append((t, t + mc1 * slow1 + d1x))
        t += mc1 * slow1 + d1x
        B = t + fl1
        risc1 = t
        if tr:  # PF2 (PF-1): the transposed in1 sender's own RISC loop outside its strip reads and its multicast (flag
            # issue, flush, push, reserve, loop: the in0 loop's operations, C_LOOP0). The untransposed in1 multicast is the
            # in-situ MC_COL_A, which holds them. [M] exabox 237696 zones, k16k M=2048 transposed: in1 sender multicast end
            # -> next strip-read barrier p10 1465 cycles = issue 270 + 32 x 30 + 235 (two zone marks inside)
            risc1 += C["C_LOOP0"] / fk
        # ---- in0 sender iteration k (sender si = k mod n0s; its next block is k + n0s)
        si = k % n0s
        risc0, stream0 = risc0v[si], stream0v[si]
        slot_free = C_end[k - nslot0] if k >= nslot0 else NEG  # the receivers' slot (semaphore)
        own_free = (Cs_end if C["IN0_OWNSLOT"] else C_end)[k - nslot0] if k >= nslot0 else NEG  # the sender's own CB
        t = risc0 if risc0 > own_free else own_free
        if conc0:
            npk = n0 // fs if (fs > 1 and k < fs) else n0
            segs = segs0[si]
            if k not in rd_end0:  # issue k
                stream0, t, w_, e_ = seg0(t, npk, stream0, tpg_first if k < n0s else None)
                rd_busy0 += w_
                rd_end0[k] = stream0
                segs.append((e_, npk))
            kn = k + n0s
            nxt = kn - nslot0
            Cown = Cs_end if C["IN0_OWNSLOT"] else C_end
            prefetch = nslot0 > 2 and kn < nbt and kn not in rd_end0 and (Cown[nxt] if 0 <= nxt < k else (NEG if nxt < 0 else float("inf"))) <= t
            nkn = (n0 // fs if (fs > 1 and kn < fs) else n0) if prefetch else 0
            npre = 0
            if prefetch and order == "kernel":  # block k + 1's reads (the first PFCAP of a split block) before k's multicast
                npre = C["IN0_PFCAP"] if (din and 0 < C["IN0_PFCAP"] < nkn and nkn > C["IN0_PFMIN"]) else nkn
                stream0, t, w_, e_ = seg0(t, npre, stream0)
                rd_busy0 += w_
                rd_end0[kn] = e_
                segs.append((e_, npre))
            t = max(t, rd_end0[k], slot_free + sem)
            # the multicast leaves slower while the sender's own responses still land in its L1 (MC_RESP_PG per page):
            # pages land FIFO at tpg0 each; k of them during the multicast of d = d0 + MC_RESP_PG x k
            # only the data phase is slowed: during the first packet's path reservation (MC_PR_CYC + MC_PR_HOP x hops)
            # no data leaves the sender [M] qsa_kv (16-32 pages landing right after the issue, inside the 27-hop
            # reservation) shows none of it (MEAS_dm s10B: I0_MCAST 950 / 1560 vs 977 / 1523 unslowed)
            d = mc0v[si]
            res = min(d, (C["MC_PR_CYC"] + C["MC_PR_HOP"] * h0[si]) / fk) if nbx > 1 else 0.0
            pend = sum(min(n_, (e_ - t - res) / tpg0) for e_, n_ in segs if e_ > t + res)
            if C["MC_RESP_Q"]:  # W7b trial: only pages outstanding beyond MC_RESP_Q at the multicast start count
                out0 = sum(min(n_, (e_ - t) / tpg0) for e_, n_ in segs if e_ > t)
                pend = min(pend, max(0.0, out0 - C["MC_RESP_Q"]))
            if pend > 0 and C["MC_RESP_PG"]:
                p_ = float(_noc.flits(atb)) / fk  # MC_RESP_PG: the page's flits on the shared row links
                dd = d - res
                dd = dd + p_ * pend if pend * tpg0 <= dd + p_ * pend else dd / (1.0 - min(0.9, p_ / tpg0))
                d = res + dd
            del segs[:-2]
            ovf = 0.0
            if rx_s0 and len(mc1w) >= 2 and mc1w[-1][0] > mc1w[-2][0]:
                ovf = min(1.0, (mc1w[-1][1] - mc1w[-1][0]) / (mc1w[-1][0] - mc1w[-2][0]))
                d += rx_s0 * ovf * mc0v[si]
            mcds.append((d, pend, ovf))
            mc0w.append((t, t + d))
            t += d
            A_own = t
            A = t + fl0v[si]
            loop = C["C_LOOP0"]  # the sender loop's own RISC time outside read_pages and the multicast
            if prefetch and nkn > npre:  # the rest of block k + 1 (all of it in the late order) once the flag has left
                stream0, t, w_, e_ = seg0(t + C["PKT_CYC"] / fk, nkn - npre, stream0)
                rd_busy0 += w_
                rd_end0[kn] = max(rd_end0.get(kn, e_), e_)
                segs.append((e_, nkn - npre))
                loop = max(0.0, loop - C["PKT_CYC"])
            t += loop / fk
            risc0v[si], stream0v[si] = t, stream0
        else:  # v5 (IN0_CONC = 0): one block-read time per block
            if k not in rd_end0:  # issue k: the RISC issues (iss0); noc_async_read stalls once Q_RD requests are outstanding
                done = max(t + L0, stream0) + rd0
                rd_busy0 += rd0
                stream0 = rd_end0[k] = done
                t = max(t + iss0, done - q_frac * rd0)
            slow = 1.0
            kn = k + n0s
            nxt = kn - nslot0
            Cown = Cs_end if C["IN0_OWNSLOT"] else C_end
            prefetch = nslot0 > 2 and kn < nbt and kn not in rd_end0 and (Cown[nxt] if 0 <= nxt < k else (NEG if nxt < 0 else float("inf"))) <= t
            pf_split = False
            if prefetch and order == "kernel":  # the ready block k waits while k + 1's reads are issued
                # AMM_IN0_PFCAP (W5, mm2d_in0_sender.cpp IN0_PFCAP / IN0_PFMIN): of a DRAM block of more than PFMIN pages
                # only the first PFCAP are issued before block k's multicast (below Q_RD: no stall), the rest after its flag
                pf_split = din and 0 < C["IN0_PFCAP"] < n0 and n0 > C["IN0_PFMIN"]
                done = max(t + L0, stream0) + rd0
                rd_busy0 += rd0
                stream0 = rd_end0[kn] = done
                if pf_split:
                    t += (C["C_ISS0_BLK"] + C["IN0_PFCAP"] * C["C_ISS0_PG"]) / fk
                else:
                    t = max(t + iss0, done - q_frac * rd0)
                slow = C["MC_RESP_SLOW"]
            t = max(t, rd_end0[k], slot_free + sem)
            t += mc0v[si] * slow
            A_own = t  # the sender core pushes its own copy once the multicast has left
            A = t + fl0v[si]
            if pf_split:  # the rest of block k + 1 once the flag has left (stalls as the whole block did)
                rest = (n0 - C["IN0_PFCAP"]) / n0
                done = max(done, t + C["PKT_CYC"] / fk + L0 + rest * rd0)
                stream0 = rd_end0[kn] = done
                t = max(t + C["PKT_CYC"] / fk + rest * n0 * C["C_ISS0_PG"] / fk, done - q_frac * rd0)
            if prefetch and order == "mc_first":
                done = max(t + L0, stream0) + rd0
                rd_busy0 += rd0
                stream0 = rd_end0[kn] = done
                t = max(t + iss0, done - q_frac * rd0)
            risc0v[si], stream0v[si] = t, stream0
        # ---- compute
        prev = C_end[k - 1] if k > 0 else 0.0
        start = max(prev, A, B)
        if k > 0 and start > prev:
            if A >= B:
                exp0 += start - prev
            else:
                exp1 += start - prev
        lastk = k % nb == nb - 1
        if lastk and wdone and nob > 1:  # this block packs its output block into the output CB the previous one held
            start = max(start, wdone[-1] - t_blk)
        C_end[k] = start + t_blk + (reload if lastk else 0.0)
        Cs_end[k] = max(Cs_end[k - 1] if k > 0 else 0.0, A_own, B) + t_blk + (reload if lastk else 0.0)
        if lastk and nob > 1 and k + 1 < nbt:  # its subblocks are written during the next block's K loop
            wdone.append(C_end[k] - t_blk - reload + (t_blk + reload) / nsub + nsub * w)
        if k == 0:
            A0, B0_ = A, B
        # ---- steady state: the recursion is max-plus, so once every time in the state (sender RISCs, read streams,
        # the last three compute ends, the next block's pending reads) has advanced by one common delta for two
        # blocks in a row, every later regular block repeats it exactly: jump to block nb - 2 (the last two blocks
        # are simulated, the last one carries the reload)
        ob0 = k - k % nb  # the output block's first K block (nob > 1: the steady state is found within each block)
        if JUMP and n0s == 1 and max(4, fs + 2) <= k - ob0 and k < ob0 + nb - 4:  # (fs: the split first block's small blocks precede)
            risc0, stream0 = risc0v[0], stream0v[0]
            n0n, n1n = rd_end0.get(k + 1), rd_end1.get(k + 1)
            vec = (risc0, stream0, risc1, stream1, C_end[k], C_end[k - 1], C_end[k - 2],
                   n0n if n0n is not None else 0.0, n1n if n1n is not None else 0.0,
                   rd_busy0, exp0, exp1, n0n is None, n1n is None, Cs_end[k], Cs_end[k - 1], Cs_end[k - 2])
            if prev_vec is not None and vec[12:14] == prev_vec[12:14]:
                d = tuple(a - b for a, b in zip(vec[:12] + vec[14:], prev_vec[:12] + prev_vec[14:]))
                dt = d[4]
                tol = 1e-9 * max(1.0, abs(C_end[k]))
                same = all(abs(x - dt) <= tol for i, x in enumerate(d) if (i < 9 or i >= 12) and not (i == 7 and n0n is None)
                           and not (i == 8 and n1n is None))
                if same and prev_d is not None and all(abs(a - b) <= tol for a, b in zip(d, prev_d)):
                    m = ob0 + nb - 3 - k
                    for j in range(1, m + 1):
                        C_end[k + j] = C_end[k] + j * dt
                        Cs_end[k + j] = Cs_end[k] + j * dt
                    sh_ = m * dt
                    risc0v[0] += sh_
                    stream0v[0] += sh_
                    segs0[0][:] = [(e_ + sh_, n_) for e_, n_ in segs0[0]]
                    risc1 += sh_
                    stream1 += sh_
                    rd_busy0 += m * d[9]
                    exp0 += m * d[10]
                    exp1 += m * d[11]
                    if n0n is not None:
                        rd_end0[k + 1 + m] = n0n + sh_
                    if n1n is not None:
                        rd_end1[k + 1 + m] = n1n + sh_
                    k += m + 1
                    prev_vec = prev_d = None
                    continue
                prev_d = d if same else None
            prev_vec = vec
        k += 1
    t_first = max(A0, B0_)

    # ---- output: subblock j of the last block is packed after the reload + its share of the block; one subblock in
    # flight per core; w = max(round trip + page issue, share of the write cap) (the slowest core, MEAS_dm s1)
    last_start = C_end[-1] - t_blk - reload
    per_sub = (t_blk + reload) / nsub
    wr = max(risc1, last_start)
    p_act = tiles * act_cyc / fk  # pack-thread SFPU per subblock (0 without an activation)
    avail = last_start
    for j in range(nsub):
        avail = max(avail, last_start + (j + 1) * per_sub) + p_act
        wr = max(wr, avail) + w
    span = max(wr, C_end[-1], avail)
    if out_door:  # ISR-7: from the first packed subblock the busiest door or link paces the writes (out_write_cycles,
        # ISR-7d; the kernel writes banks 4-7 on VC 3 on NoC1, AMM_OUT_WVC, so a door row's doors do not block each
        # other's queues)
        span = max(span, last_start + per_sub + p_act + out_door)
    rho_new = min(1.0, rd_busy0 / max(1e-9, sum(stream0v)))

    # ---- activity for the TDP: compute busy cycles + DRAM bytes + NoC-only bytes
    busy = nob * kernel_busy(dtype, fid, sh, sw, pcm, pcn, Kt, nb, cyc, rl_cyc, cores)
    # the activation's SFPU cycles are not TDP activity: the contour is of matmul (FPU) busy cycles and the SFPU draws far
    # less. [M] Counted at matmul weight they dropped the modelled clock and doubled the activation's price (2560 x 4096
    # M=512 bf8 HiFi2: +32 / +58 us silu / gelu against +17 / +33 measured; left out: +15 / +32).
    # the weight once per M block, the activation once per N block
    A_bytes, W_bytes, O_bytes = nobw * Mt * Kt * atb, nobm * Kt * Nt * w_tb, Mt * Nt * 2048 * osc
    dram_bytes = W_bytes + (A_bytes if din else 0) + (O_bytes if dout else 0)
    noc_bytes = (A_bytes if nbx > 1 else 0) + (W_bytes if nby > 1 else 0) + (0 if din else A_bytes) + (0 if dout else O_bytes)
    busy += C["DRAM_CYC_PER_B"] * dram_bytes + C["NOC_CYC_PER_B"] * noc_bytes
    mid = [C_end[j] - C_end[j - 1] for j in range(2, nb - 1)]
    terms = dict(f=f, cores=cores, nb=nb, nslot0=nslot0, nslot1=nslot1, rho=rho_new, fill=t_first,
                 period=(sorted(mid)[len(mid) // 2] if mid else 0.0), tpg0=tpg0, blk_in0_mcd=sorted(mcds)[len(mcds) // 2][0] if mcds else 0.0, dbg_mc=sorted(mcds)[len(mcds) // 2] if mcds else None, conc0=(1.0 + (n0s * nby - 1) * min(1.0, rho)) if (conc0 and din) else 0.0,
                 compute=nbt * t_blk, reload=reload, nob=nob, blk_c=t_blk, blk_in0_rd=rd0, blk_in0_mc=mc0 + fl0,
                 blk_in1_rd=rd1, blk_in1_mc=mc1 + fl1, exp_in0=exp0, exp_in1=exp1, out_w=w,
                 out_tail=span - C_end[-1], cyc=cyc, busy=busy)
    return span, terms


def period(span, cores):
    """Traced period of one program: the dispatch floor of program_2d's shape, or the kernel span + per-op overhead."""
    return max(C["FLOOR_A"] + C["FLOOR_B"] * cores, span + C["OVH_A"] + C["OVH_B"] * cores)


# ---- TRC (2026-11-27, DESIGN.md 2.18 TRC): one launch's dispatcher work and the trace replay boundary, all modes.
# tt-metal (aa12bcf / 27250736 / main 21a3626 identical): dispatch_d writes a program as SET_WRITE_OFFSET, [stall],
# CBS_SEMS_CRTAS (one multicast chain per destination rectangle: the CB / semaphore rectangle and every kernel group's
# rectangle for its common args), [PROGRAM_BINARIES: one linked chain of the group's RISC binaries per kernel-group
# rectangle], LAUNCH (one multicast per kernel-group rectangle), NOTIFY dispatch_s. Every multicast that is not linked to
# the previous one waits for a full write barrier first (cq_dispatch.cpp: "workaround mcast path reservation hangs"),
# so each further destination rectangle costs one multicast round trip from the dispatch core. Inside a replay the
# binaries are cached in the 69 KB kernel-config ring (SimpleTraceAllocator: send_binary only where a program's binary
# is not resident) and its dispatch runs while the previous program runs. The first program of every replay is written
# after the replay's reset handshake (RUN_MSG_REPLAY_TRACE to every worker, wait for all of them) and with its
# binaries, serially: E = DISP_RST + dispatch(binaries) per replay. Cycles are AICLK (the dispatch cores' clock), from
# the dispatch-core profiler zones of traced replays (fp_model/trc/out/prof*, trc/blocks.py), less ~80 cycles of
# profiler markers per zone; validated against E of the 10/40-call split with no adjustment (DESIGN.md 2.18 TRC).
DISP_RST_CYC = 1400.0   # [M] replay header: dispatch_d's wait for every worker's reset ack (zone 1098) + its notify
                        #     and the gaps around it (~300), 1D trace's first replay (trc/out/prof/an_1d64)
DISP_ONE_CYC = 2080.0   # [M] one launch of a one-rectangle program (BANDS 110 cores), binaries cached: SET_WRITE_OFFSET
                        #     210 + config chain 310 + barrier 740 (full-grid multicast round trip) + launch 280 + notify
                        #     770, in-replay zones 2444-2601 less 5 x 80
DISP_ONE_BIN_CYC = 3070.0  # [M] the same with its binaries: stall 126 + config 339 + binaries 1020 (barrier + ~13 KB
                        #     chain) + launch 645 + notify 766 + SWO 237 + gaps, the replay's first program less 6 x 80
DISP_CFG_CYC = 640.0    # [M] each further config destination rectangle (multicast + barrier round trip): config zones
                        #     611-730 per extra destination (1D near / rows, 2D 10x1 / 10x4)
DISP_LCH_CYC = 550.0    # [M] each further kernel-group rectangle's launch message: launch zones 520-573 per extra rect
DISP_BIN_CYC = 800.0    # [M] each further kernel-group rectangle's binaries (~10-14 KB linked chain + barrier): binary
                        #     zones 780-827 per extra rect


def dispatch_cyc(n_cfg, n_kg, binaries=False):
    """dispatch_d cycles of one program launch: n_cfg config destination rectangles, n_kg kernel-group rectangles.
    binaries=False: cached (every call of a program inside a replay but its first); True: sent with its binaries."""
    if binaries:
        return DISP_ONE_BIN_CYC + (n_cfg - 1) * DISP_CFG_CYC + (n_kg - 1) * (DISP_LCH_CYC + DISP_BIN_CYC)
    return DISP_ONE_CYC + (n_cfg - 1) * DISP_CFG_CYC + (n_kg - 1) * DISP_LCH_CYC


def replay_cyc(n_cfg, n_kg):
    """Extra cycles of a trace replay whose first program has this shape: the reset handshake + that program's whole
    dispatch with its binaries, serially after the previous replay's last call (E of the 10/40-call split)."""
    return DISP_RST_CYC + dispatch_cyc(n_cfg, n_kg, True)


def dispatch_rects_2d(Mt, Nt, cfg):
    """(config destination rectangles, kernel-group rectangles) of program_2d: kernel groups corner / sender column /
    sender row / interior (4 when both grid sides exceed 1, 2 when one does, 1 for one core); CBs and semaphores on the
    whole grid (one more destination unless the grid is one kernel group)."""
    nbx = -(-Nt // (cfg["pcn"] * int(cfg.get("nobw", 1) or 1)))
    nby = -(-Mt // (cfg["pcm"] * int(cfg.get("nob", 1) or 1)))
    n_kg = (2 if nbx > 1 else 1) * (2 if nby > 1 else 1)
    return n_kg + (1 if n_kg > 1 else 0), n_kg


def dispatch_terms_2d(Mt, Nt, cfg, f, calls=10):
    """TRC terms of a 2D program at AICLK f (us): the in-replay dispatch (cached binaries), the same with binaries (what
    a model's trace pays per call when its binaries are evicted from the config ring, hidden behind the previous
    program's run), and the replay boundary's share per call in a trace of `calls` calls of this program (the
    contract's 10-call protocol). The planner prices the model-like context: none of these is in t_us."""
    n_cfg, n_kg = dispatch_rects_2d(Mt, Nt, cfg)
    fk = f * 1e3
    return dict(disp=dispatch_cyc(n_cfg, n_kg) / fk, disp_bin=dispatch_cyc(n_cfg, n_kg, True) / fk,
                replay10=replay_cyc(n_cfg, n_kg) / fk / calls, n_kg=n_kg)


def estimate(Mt, Kt, Nt, dtype, fid, cfg, io="dram", w_tb=None, f_lo=None, act_cyc=0.0, f_at=None):
    """t_us of one 2D program (traced, sustained clock) and its terms; AICLK self-consistent with the TDP contour.
    The in0 time-sharing fraction rho (DRAM input: the share of time a grid row has reads in flight) is iterated from
    1.0 at every clock (as model2d.simulate_rho, up to 4 damped steps). f_at (X9): price at this AICLK instead of the
    program's own clock fixed point (a program that runs inside a longer call whose activity sets the clock: _ccl's
    fused RS phases, the split's matmul; the caller solves that call's clock)."""
    w_tb = w_tb or TB[dtype]
    din = _io(io)[0]
    nby = -(-Mt // (cfg["pcm"] * int(cfg.get("nob", 1) or 1)))
    nbx_ = -(-Nt // (cfg["pcn"] * int(cfg.get("nobw", 1) or 1)))

    if din:
        bal = in0_bank_balance(Mt, Kt, cfg["ibw"], Kt // cfg["ibw"])

    n0s = 2 if cfg.get("in0_n", 1) == 2 and -(-Nt // cfg["pcn"]) > 1 else 1

    def r0(f, rho):  # the in0 per-row page rate simulate() uses (rho only enters here)
        agg = min(in0_cap_bclk(nby, cfg.get("tr")) * f, 8 * C["CH_PG_GBPS"]) * bal  # the busiest door (see simulate)
        if C["IN0_CONC"]:
            return min(C["LINK_B_CLK"] * f, agg / (1.0 + (n0s * nby - 1) * min(1.0, rho)))
        return min(cfg.get("atb", 2048) * f / c_pg_dram(nby), agg / max(1.0, n0s * nby * rho))

    warm = [1.0]  # the duty found at the previous clock of this solve
    n_cfg_, n_kg_ = dispatch_rects_2d(Mt, Nt, cfg)
    # FLR (DESIGN.md 2.27): the period's floor is the launch's dispatch with binaries (a model's trace re-sends them)
    disp_bin = lambda f: dispatch_cyc(n_cfg_, n_kg_, True) / (f * 1e3)

    def run(f):
        rho = 1.0
        if din and C["IN0_CONC"]:
            # W7: rho = a sender's read duty. More readers -> slower pages -> longer windows -> more readers: the map is
            # increasing, so the iteration falls monotonically to its largest fixed point (undamped) from any start
            # above it. Later clocks of the clock solve start just above the previous duty (the fixed point moves
            # little with the clock) instead of at 1.0: fewer simulations
            rho = min(1.0, warm[0] + C["IN0_WARM"])
            span, tm = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, rho, act_cyc)
            if tm["rho"] > rho + 0.01 and rho < 1.0:  # started below the fixed point: restart from 1.0
                rho = 1.0
                span, tm = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, rho, act_cyc)
            for _ in range(8):
                r = tm["rho"]
                if abs(r - rho) < 0.01 or r0(f, r) == r0(f, rho):
                    break
                rho = r
                span, tm = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, rho, act_cyc)
            warm[0] = rho
            return max(period(span, tm["cores"]), disp_bin(f)), tm
        span, tm = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, rho, act_cyc)
        if din:
            for _ in range(4):
                r = max(1.0 / nby, tm["rho"])
                if abs(r - rho) < 0.01:
                    break
                new = 0.5 * (rho + r)
                if r0(f, new) != r0(f, rho):  # same rate: the same simulation
                    span, tm = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, new, act_cyc)
                rho = new
        return max(period(span, tm["cores"]), disp_bin(f)), tm

    if f_at is not None:
        T, tm = run(f_at)
        tm.update(dispatch_terms_2d(Mt, Nt, cfg, f_at))  # TRC: reported (disp_bin: the period's floor, FLR)
        return T, tm
    d16 = bool(cfg.get("dst16"))  # ISR-7: a bf16 Dst's own contour
    f, T, tm = solve_clock(run, lambda T, tm, f: clock(dtype, fid, tm["busy"] / (T * 1e3), d16), f_lo=f_lo)
    tm.update(dispatch_terms_2d(Mt, Nt, cfg, f))  # TRC: reported (disp_bin: the period's floor, FLR)
    return T, tm


def lower_bound(Mt, Kt, Nt, fid, cfg, io, w_tb, dtype=None, clocked=True, with_clock=False):
    """A valid lower bound on estimate(). At a clock f the kernel span is at least each of: the compute chain (every
    block's compute + the reload), the in0 page stream of a row (its fastest rate: rho is iterated from 1.0 in at most
    4 halving steps towards >= 1 / nby, so nby * rho >= nby / 16 + 15 / 16) + one block, and the in1 stream + one
    block; all fall as f rises. The busy cycles do not depend on the clock, so T >= h(T) = period(span bound at
    clock(busy / T)), and h falls as T grows: its fixed point is the bound (bisection between T(F_MAX) and h of it)."""
    pcm, pcn, ibw = cfg["pcm"], cfg["pcn"], cfg["ibw"]
    sh, sw = cfg["sub"]
    nobm, nobw = int(cfg.get("nob", 1) or 1), int(cfg.get("nobw", 1) or 1)  # PF: output blocks per core (as simulate)
    nob = nobm * nobw
    nbx, nby = -(-Nt // (pcn * nobw)), -(-Mt // (pcm * nobm))
    cores = nbx * nby
    nb = Kt // ibw
    nbt = nob * nb
    dtype = dtype or TB_NAME.get(w_tb, "bf8")
    din, dout = _io(io)
    cyc = cfg_pair_cycles(dtype, cfg, fid, w_tb, ibw)
    blk_cyc = pcm * pcn * ibw * cyc + c_blk(sh * sw, nb) + (C["C_NOCW"] if cores > 1 else 0.0)
    rl_cyc = reload_cycles(pcm * pcn, bool(cfg.get("dst16"))) if nb >= 2 else 0.0
    comp_cyc = nob * (nb * blk_cyc + rl_cyc)
    atb = cfg.get("atb", 2048)
    B0 = pcm * ibw * atb
    nrho = max(1.0, nby / 16.0 + 15.0 / 16.0)
    bal = in0_bank_balance(Mt, Kt, ibw, nb) if din else 1.0
    seg = (pcn, nbx, cfg.get("nt0", 0), Nt, cfg.get("Nt_full") or Nt, ibw, w_tb)
    # slot counts as simulate(): with <= 2 slots a sender reads, waits and multicasts in turn, so its RISC spends at
    # least first response + read + multicast per block; with 3 it still multicasts every block
    dbuf = 2 if nb > 1 else 1
    nslot1 = in1_slots(nb) if cfg.get("read_ahead") else dbuf
    nslot0 = in1_slots(nb) if cfg.get("in0", "tt") == "amm" else dbuf
    pcn_cb = -(-pcn // cfg["sub"][1]) * cfg["sub"][1]  # the output CB's padded width (program_2d pcno_cb; VOC)
    if nslot0 > dbuf and pcm * ibw * nslot0 * atb + pcn * ibw * nslot1 * w_tb + pcm * pcn * out_l1(cfg.get("ocb", 2048)) \
            + pcm * (pcn_cb - pcn) * cfg.get("ocb", 2048) > cfg.get("budget", 1400 * 1024):
        nslot0 = dbuf
    B1 = ibw * pcn * w_tb
    L0 = C["L_PAGE_DRAM"] if din else C["L_PAGE_L1"]
    # the writer starts after the last block's start (>= the compute chain of the other blocks) and spends at least
    # one subblock write per subblock
    nsub = n_subblocks(cfg)
    osc = cfg.get("oscale", 1.0)  # epilogue hook (_hw.out_scale)
    tr = bool(cfg.get("tr"))  # PF: the transposed orientation (as simulate)
    w_cyc = writer_subblock_cycles("dram" if dout else "l1", sh * sw * osc, cores, nbx, nby, "all1" if tr else cfg.get("writer"))
    out_cyc = (nbt - 1) * blk_cyc + nsub * w_cyc
    if dout and nob == 1 and C["OUT_LINKS"] and cfg.get("out_px"):  # ISR-7 (as simulate): own round trip + the routes
        perm = int(cfg.get("out_perm", 0) or 0)
        w_cyc = C["C_WPG"] * sh * sw * osc + (0.0 if perm else C["RTT_W_DRAM_CYC"])
        door = out_write_cycles(Mt, Nt, pcm, pcn, tr, cfg.get("nt0", 0), cfg.get("Nt_full") or Nt, perm,
                                tuple(cfg["out_px"])) * osc
        out_cyc = (nbt - 1) * blk_cyc + max(nsub * w_cyc, (blk_cyc + rl_cyc) / nsub + door)

    def span_at(f):
        fk = f * 1e3
        if din:
            agg = min(in0_cap_bclk(nby, tr) * f, 8 * C["CH_PG_GBPS"]) * bal  # the busiest door (see simulate)
            if C["IN0_CONC"]:  # (simulate: the duty can fall to any value, so one reader; the issue loop bounds the pages)
                r0 = min(C["LINK_B_CLK"] * f, agg, atb * f / C["C_ISS0_PG"])
            else:
                r0 = min(atb * f / c_pg_dram(nby), agg / nrho)
        else:
            r0 = in0_shard_cap(atb * f / C["C_PG_L1"], io, pcm, ibw, nby, f)
        rd0 = B0 / (r0 * 1e3)
        mc0 = mcast_us(B0, nbx - 1, max(1, nbx - 1) if tr else (max(nbx - 1, C["H_EAST"]) if cfg.get("in0_pos") == "east"
                                                               else C["H_WRONG"]), f)
        s0 = L0 + nbt * rd0 if nslot0 > 2 else nbt * (L0 + rd0 + mc0)
        s0 = max(s0, nbt * mc0)
        if din and C["IN0_CONC"]:  # every sender's pages pass the column cap: in simulate the readers share it (duty <= 1)
            s0 = max(s0, L0 + nby * nbt * B0 / (agg * 1e3))
        rd1 = in1_block_us(*seg, f, in1_req_us(f), tr, int(cfg.get("out_perm", 0) or 0))  # W11: the in0 channel wait only adds
        mc1 = (mcast_us(B1, nby - 1, C["H_WRONG"], f) if tr else
               mcast_col_us(B1, nby - 1, f) if C["MC_COL"] else mcast_us(B1, nby - 1, nby - 1, f))  # as simulate()
        L1b = C["L_RD_IN1"]
        pl = in1_place_terms(cfg, Nt, nby, ibw, w_tb, f)
        if pl is not None:
            rd1, L1b, _, mc1, _ = pl
            rd1 = min(rd1, in1_block_us(*seg, f, in1_req_us(f), False, int(cfg.get("out_perm", 0) or 0)))
        s1 = L1b + nbt * rd1 if nslot1 > 2 else nbt * (L1b + rd1 + mc1)
        s1 = max(s1, nbt * mc1)
        first = 0.0
        if din and C["IN0_CONC"] and C["IN0_FIRST_ALL"]:  # W8: block 0 of every row through the cap before any compute
            first = L0 + nby * B0 / (agg * 1e3)
        return max(first + comp_cyc / fk, out_cyc / fk, max(s0, s1) + blk_cyc / fk)

    T0 = period(span_at(C["F_MAX"]), cores)
    if not clocked:
        return T0
    busy = nob * kernel_busy(dtype, fid, sh, sw, pcm, pcn, Kt, nb, cyc, rl_cyc, cores)
    A_b, W_b, O_b = nobw * Mt * Kt * atb, nobm * Kt * Nt * w_tb, Mt * Nt * 2048 * osc
    busy += C["DRAM_CYC_PER_B"] * (W_b + (A_b if din else 0) + (O_b if dout else 0))
    busy += C["NOC_CYC_PER_B"] * ((A_b if nbx > 1 else 0) + (W_b if nby > 1 else 0) + (0 if din else A_b) + (0 if dout else O_b))
    d16 = bool(cfg.get("dst16"))
    h = lambda T: period(span_at(clock(dtype, fid, busy / (T * 1e3), d16)), cores)
    hi = h(T0)
    lo = T0
    if hi > T0:
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if h(mid) > mid:
                lo = mid
            else:
                hi = mid
    # with_clock: also the clock at the bound's activity, a lower bracket of the estimate's clock (T >= lo)
    return (lo, clock(dtype, fid, busy / (lo * 1e3), d16)) if with_clock else lo


# ------------------------------------------------------------------------------------------------------------ chooser
def _divs(x):
    return [d for d in range(1, x + 1) if x % d == 0]


def in0_positions(gx):
    """in0 sender placements the planner prices: west (column 0) only. program_2d builds no east sender (W1's
    AMM_2D_IN0_EAST, removed: DESIGN.md 3); cfg["in0_pos"] = "east" stays priceable for old sweeps."""
    return ("west",)


def out_l1(ocb=2048):
    """L1 bytes per output tile of a core's block: the fp32 partials CB (4 KB) + the output CB (ocb), or, with
    OUT_IN_PARTIALS (a candidate kernel / builder change: the last K block packs each output subblock into its own
    partials' L1 after reloading them), the larger of the two."""
    return max(ocb, 4096) if C["OUT_IN_PARTIALS"] else ocb + 4096


def candidates(Mt, Kt, Nt, fid, w_tb, grid=(11, 10), budget=1400 * 1024, in0s=("tt", "amm"), ibw_only=None, sub_only=None,
               pair=False, oscale=1.0, ocb=2048, rem=True, tr=False, tr_only=False, nob=1, nob_min=1, nobw=1, atb=2048):
    """program_2d's configuration space as the planner enumerates it: every distinct grid split; output subblock one
    row of the widest width <= 4 that divides the last grid column too (taller only for one column per core), plus
    below HiFi4 the widest dividing pcn with the last column padded; every K block dividing Kt up to the cap (40 for
    one column and pcm <= 2, max(16, Kt / 16) for pcm >= 2, else 16) whose CBs fit L1 as program_2d allocates them;
    both in0 senders, and both in1 senders where program_2d allows the read-ahead one (pcm <= 2, pcn > 1, Mt >= 4).
    Epilogue (AutoMatmulWeight.epi_kw): pair (SwiGLU) keeps every core's columns and subblock widths even (whole gate /
    up pairs); ocb = output CB bytes per computed tile, oscale = output bytes vs bf16 (cfg keys read by simulate).
    tr (PF, TT1-5; program_2d's tr, which only the automatmul 2D path builds, not _ccl's fused programs): also the
    transposed orientation, M over the grid's columns (up to grid[0]) and N over its rows (up to grid[1]); cfg["grid"]
    is then the physical (columns, rows) used = (M blocks, N blocks), cfg["tr"] True; no read-ahead in1 sender (the
    in1 multicast runs from NoC1's far corner, where W4d's read-ahead terms are not measured).
    nob (PF, AMM_NOB; program_2d's nob, automatmul's 2D path only): also 2..nob output blocks of pcm rows per core along M,
    computed one after the other (each block's writes overlap the next one's K loop); automatmul's in0 sender, >= 3 K
    blocks, >= 2 grid rows; cfg["nob"]. nobw: also 1..nobw output blocks of pcn columns per core along N (cfg["nobw"]);
    nob_min: the fewest output blocks per core (M x N) enumerated."""
    out = []
    for orient in (True,) if tr_only else (False, True) if tr else (False,):
        for nb_ in range(1, max(1, int(nob)) + 1):
            for nw_ in range(1, max(1, int(nobw)) + 1):
                if nb_ * nw_ < max(1, int(nob_min)):
                    continue
                out += _candidates(Mt, Kt, Nt, fid, w_tb, (grid[1], grid[0]) if orient else grid, budget, in0s,
                                   ibw_only, sub_only, pair, oscale, ocb, rem, orient, nb_, nw_, atb)
    return out


def _candidates(Mt, Kt, Nt, fid, w_tb, grid, budget, in0s, ibw_only, sub_only, pair, oscale, ocb, rem, tr, nob=1,
                nobw=1, atb=2048):
    """candidates() for one orientation and output blocks per core; grid = (N blocks max, M blocks max)."""
    out = []
    # (atb: the activation's bytes per page, NAT: bf8 / bf4 / fp32 inputs; a cfg key only when not 2048)
    epi = {k: v for k, v in (("oscale", oscale), ("ocb", ocb), ("atb", atb))
           if v != {"oscale": 1.0, "ocb": 2048, "atb": 2048}[k]}
    ev = (lambda d: d % 2 == 0) if pair else (lambda d: True)
    if nob * nobw > 1:
        in0s = tuple(i for i in in0s if i == "amm")
    for gy in range(1, grid[1] + 1):
        pcm = -(-Mt // (gy * nob))
        if -(-Mt // (pcm * nob)) != gy or (nob > 1 and (gy < 2 or -(-Mt // pcm) <= (gy - 1) * nob)):
            continue
        for gx in range(1, grid[0] + 1):
          pcn0 = -(-Nt // (gx * nobw))
          if -(-Nt // (pcn0 * nobw)) != gx or gx * gy < 2 or (nobw > 1 and -(-Nt // pcn0) <= (gx - 1) * nobw):
              continue
          sw_of = lambda p: max([d for d in _divs(p) if d <= 4 and ev(d)] or [0])  # 0: an odd p under SwiGLU pairs
          pcns = [pcn0]
          # W4b: also a wider per-core block on the same grid when it allows a wider output subblock (a prime / odd
          # pcn otherwise forces 1-wide subblocks); the last column runs narrower, padded as the planner's pad case
          if C["PCN_WIDEN"] and fid != "HiFi4" and gx > 1:
              for p_ in range(pcn0 + 1, pcn0 + 4):
                  if -(-Nt // p_) == gx and sw_of(p_) > max(sw_of(q) for q in pcns):
                      pcns.append(p_)
          for pcn in pcns:
            last = Nt - (-(-Nt // pcn) - 1) * pcn  # the last block's columns (= Nt - (gx - 1) pcn with one N block)
            if pair and (pcn % 2 or last % 2):
                continue
            sh = max(d for d in _divs(pcm) if d <= 4) if pcn == 1 else 1
            sw0 = max(d for d in _divs(math.gcd(pcn, last)) if d <= 4 and ev(d))
            swp = max(d for d in _divs(pcn) if d <= 4 and ev(d))
            subs = {(sh, sw0, False)}
            if swp > sw0 and fid != "HiFi4":
                subs.add((sh, swp, True))
            if sub_only:
                subs = {(sub_only[0], sub_only[1], False)} if pcm % sub_only[0] == 0 and pcn % sub_only[1] == 0 \
                    and ev(sub_only[1]) else set()
            # F2 (AMM_2D_REM): one-row subblocks of the widest width <= 4 (even under SwiGLU pairs) plus a remainder
            # subblock of pcn % sw columns, where the divisor width is narrower (mm2d_compute.cpp AMM_REM_W)
            rem_subs = set()
            # rem=False: callers whose kernels cannot take a remainder subblock (_ccl's residual-adding FusedRS / FusedRS1:
            # mm2d_compute.cpp rejects AMM_REM_W with AMM_RESID)
            if rem and C["REM_SUB"] and sh == 1 and not sub_only:
                swr = 4 if not pair else (4 if pcn >= 4 else 2)
                swr = min(swr, pcn)
                r = pcn % swr
                if r and swr > max(sw0, swp if fid != "HiFi4" else sw0) and ev(r):
                    rem_subs.add((1, swr, r))
            cap = 40 if pcn == 1 and pcm <= 2 else (max(16, Kt // 16) if pcm >= 2 else 16)
            ras = (False, True) if (pcm <= 2 and pcn > 1 and Mt >= 4 and not tr and nob == 1) else (False,)
            for sh_, sw_, pad in sorted(subs) + [(1, w_, ("rem", r_)) for _, w_, r_ in sorted(rem_subs)]:
                # (rw, not rem: the parameter must survive the loop. PF: reassigning `rem` here dropped the remainder
                # candidates of every grid after the first one without one: none were enumerated on qkv4k / gdn_inproj
                # M=1024, lmh_odd M=2048, mtp_fc M=4096)
                rw = pad[1] if isinstance(pad, tuple) else 0
                pad = False if rw else pad
                for ra in ras:
                    for in0 in in0s:
                        for ibw in _divs(Kt):
                            if (ibw > cap and ibw != ibw_only) or (ibw_only and ibw != ibw_only):
                                continue
                            nb = Kt // ibw
                            if nob * nobw > 1 and nb < 3:
                                continue
                            s1 = in1_slots(nb) if ra else min(nb, 2)
                            # the output CB keeps one full sw-wide slot per subblock (program_2d pcno_cb = nsw x sw):
                            # a remainder's or a padded last subblock's slot is sw wide (VOC: the vocabulary head's tr
                            # plan pcn 49 / sw 4 allocated 52-wide output rows, 18 KB over the CB room, and clashed)
                            pcn_o = -(-pcn // sw_) * sw_
                            if pcm * ibw * 2 * atb + s1 * pcn * ibw * w_tb + pcm * pcn * out_l1(ocb) \
                                    + pcm * (pcn_o - pcn) * ocb > budget:
                                continue
                            for pos in in0_positions(gx):
                                out.append(dict(grid=(gy, gx) if tr else (gx, gy), pcm=pcm, pcn=pcn, ibw=ibw,
                                                sub=(sh_, sw_), pad=pad, read_ahead=ra, in0=in0, Mt=Mt, Nt=Nt,
                                                budget=budget, cores=gx * gy, l1acc=nb > 2, in0_pos=pos, **epi,
                                                **({"rem": rw} if rw else {}), **({"tr": True} if tr else {}),
                                                **({"nob": nob} if nob > 1 else {}),
                                                **({"nobw": nobw} if nobw > 1 else {})))
    return out


# Model ties: configs within TIE (relative; the clock solve resolves ~5e-4 GHz) are the same to the model, and go to the
# in0 sender that measured faster where it was compared (automatmul's below HiFi4 with <= 8 M tiles per core: mtp_fc
# M=512 25.4 -> 21.1 us, tiny M=1024 26.8 -> 25.0; tt-metal's at HiFi4: router M=2048 85.9 vs 93.2), then to fewer cores.
# A tie-break only: wherever the model separates the two senders, its price decides.
TIE = 5e-4


def _pref(c, fid):
    measured_in0 = "amm" if c["pcm"] <= 8 and fid != "HiFi4" else "tt"
    return (c.get("in0") == measured_in0, -c["cores"])


_BC = {}
OUT_KW = ("out_px", "out_perm", "dst16")


def _split_kw(cand_kw):
    """(candidates() filters, ISR-7 output keys set on every cfg: out_px = the die's physical column of each logical
    grid column, out_perm = the in-place interleaved weight's output column permutation)"""
    return ({k: v for k, v in cand_kw.items() if k not in OUT_KW},
            {k: (tuple(v) if k == "out_px" else (bool(v) if k == "dst16" else int(v))) for k, v in cand_kw.items()
             if k in OUT_KW and v})


def bounded_candidates(Mt, Kt, Nt, dtype, fid, io, grid, budget, w_tb, Nt_full, nt0, **cand_kw):
    """[(lower bound at F_MAX, cfg)] sorted by the bound (memoised: plan() and choose() share it)."""
    key = (Mt, Kt, Nt, dtype, fid, io if isinstance(io, str) else tuple(io), grid, budget, w_tb, Nt_full or Nt, nt0,
           tuple(sorted(cand_kw.items())))
    r = _BC.get(key)
    if r is None:
        r = []
        ckw, okw = _split_kw(cand_kw)
        for c in candidates(Mt, Kt, Nt, fid, w_tb, grid, budget, **ckw):
            c.update(Nt_full=Nt_full or Nt, nt0=nt0, **okw)
            r.append((lower_bound(Mt, Kt, Nt, fid, c, io, w_tb, dtype, clocked=False), c))
        r.sort(key=lambda p: p[0])
        if len(_BC) > 512:
            _BC.clear()
        _BC[key] = r
    return r


def choose(Mt, Kt, Nt, dtype, fid, io="dram", grid=(11, 10), budget=1400 * 1024, w_tb=None, Nt_full=None, nt0=0,
           bound=None, act_cyc=0.0, **cand_kw):
    """Best (t_us, cfg, terms) over the candidate space (branch and bound on lower_bound: exhaustive result), or None.
    bound: skip everything not faster than this (returns None if nothing is). act_cyc: fused activation, SFPU cycles
    per output tile (priced in simulate; lower_bound leaves it out, so it stays a valid bound)."""
    w_tb = w_tb or TB[dtype]
    cands = bounded_candidates(Mt, Kt, Nt, dtype, fid, io, grid, budget, w_tb, Nt_full, nt0, **cand_kw)
    best = None
    lim = bound if bound is not None else float("inf")
    tie = 1.0 + TIE
    for lb, c in cands:
        if lb >= (best[0] * tie if best else lim):
            break
        lbc, f_lo = lower_bound(Mt, Kt, Nt, fid, c, io, w_tb, dtype, with_clock=True)
        if lbc >= (best[0] * tie if best else lim):
            continue
        t, tm = estimate(Mt, Kt, Nt, dtype, fid, c, io, w_tb, f_lo=f_lo, act_cyc=act_cyc)
        if best is None or t < best[0] / tie or (t <= best[0] * tie and _pref(c, fid) > _pref(best[1], fid)):
            best = (t, c, tm)
    if best is not None and bound is not None and best[0] >= bound:
        return None
    return best


def plan(K, N, M, dtype, fid, io="dram", grid=(11, 10), budget=1400 * 1024, w_tb=None, bound=None, act_cyc=0.0,
         m_mult=1, **cand_kw):
    """_plan with one output block per core, and (cand_kw nob > 1, PF) again with up to nob blocks per core, whose fewest
    fitting M chunks are then fewer (usually one): the cheaper of the two."""
    nob = cand_kw.pop("nob", 1)
    nobw = cand_kw.pop("nobw", 1)
    cand_kw.pop("nob_min", None)
    best = _plan(K, N, M, dtype, fid, io, grid, budget, w_tb, bound, act_cyc, m_mult, **cand_kw)
    # the second pass (2..nob blocks per core) only where one block per core needed several M chunks: there it merges
    # them into one program (a planning-time restriction; one-chunk plans keep their single block)
    if (nob > 1 or nobw > 1) and best is not None and len(best[1]) > 1:
        r = _plan(K, N, M, dtype, fid, io, grid, budget, w_tb, best[0], act_cyc, m_mult, nob=nob, nobw=nobw, nob_min=2,
                  **cand_kw)
        if r is not None and (best is None or r[0] < best[0]):
            best = r
    return best


def _plan(K, N, M, dtype, fid, io="dram", grid=(11, 10), budget=1400 * 1024, w_tb=None, bound=None, act_cyc=0.0,
          m_mult=1, **cand_kw):
    """plan2d with this model: M chunks (the fewest that fit L1) x N chunks 1-4, every chunk chosen by choose(); the
    cheapest total wins. Chunks of one split differ only in nt0 (the strip segments), so each distinct chunk is priced
    once. bound: only plans faster than this (None if there is none). m_mult: every M chunk's rows a multiple of it
    (X5: the decoupled RS's bank pairs need even chunk rows). -> (t_us, [cfg per chunk with mt0 / nt0 / Mt / Nt / t_us /
    terms]) or None."""
    Mt, Nt, Kt = -(-M // 32), -(-N // 32), K // 32
    if Mt % m_mult:
        return None
    w_tb = w_tb or TB[dtype]
    memo = {}

    def pick(mt, nt, n0, bound):
        key = (mt, nt, n0)
        if key not in memo or (memo[key] is None and memo[key + ("b",)] is not None
                               and (bound is None or bound > memo[key + ("b",)])):
            memo[key] = choose(mt, Kt, nt, dtype, fid, io, grid, budget, w_tb, Nt, n0, bound=bound, act_cyc=act_cyc,
                               **cand_kw)
            memo[key + ("b",)] = bound
        return memo[key]

    def feasible(mt, nt):
        return any(True for _ in candidates(mt, Kt, nt, fid, w_tb, grid, budget, **_split_kw(cand_kw)[0]))

    lbmin = {}

    def min_lb(mt, nt, n0):
        key = (mt, nt, n0)
        if key not in lbmin:
            bc = bounded_candidates(mt, Kt, nt, dtype, fid, io, grid, budget, w_tb, Nt, n0, **cand_kw)
            lbmin[key] = bc[0][0]
        return lbmin[key]

    best = None

    def try_split(mch, nch):
        """price one chunking (bounded by the best so far); False when its lower bound cannot win"""
        nonlocal best
        chunks = [(m0, mt, n0, nt) for m0, mt in mch for n0, nt in nch]
        rest = [min_lb(mt, nt, n0) for _, mt, n0, nt in chunks]
        cap = best[0] if best is not None else bound
        if cap is not None and sum(rest) >= cap:
            return False
        tot, cfgs = 0.0, []
        for i, (m0, mt, n0, nt) in enumerate(chunks):
            lim = None if cap is None else cap - tot - sum(rest[i + 1:])
            r = pick(mt, nt, n0, lim)
            if r is None:  # nothing under the bound: this split cannot win
                return True
            tot += r[0]
            cfgs.append(dict(r[1], mt0=m0, nt0=n0, Mt=mt, Nt=nt, t_us=r[0], terms=r[2]))
        if best is None or tot < best[0]:
            best = (tot, cfgs)
        return True

    fewest = {}
    for nn in (1, 2, 3, 4):
        Ntc = -(-Nt // nn)
        if nn > 1 and -(-Nt // Ntc) != nn:
            continue
        if cand_kw.get("pair") and Ntc % 2:
            continue  # SwiGLU: every N chunk starts and ends on a gate / up pair
        for nm in range(1, 9):
            Mtc = -(-Mt // nm)
            Mtc = -(-Mtc // m_mult) * m_mult
            if nm > 1 and -(-Mt // Mtc) != nm:
                continue
            mch = [(m0, min(Mtc, Mt - m0)) for m0 in range(0, Mt, Mtc)]
            nch = [(n0, min(Ntc, Nt - n0)) for n0 in range(0, Nt, Ntc)]
            if not all(feasible(mt, nt) for _, mt in mch for _, nt in nch):
                continue
            fewest[nn] = (mch, nch)
            if not try_split(mch, nch):
                break
            break  # the fewest M chunks that fit
    # W4b: two-way uneven splits whose first part tiles 6..10 grid rows (M) or 6..11 columns (N) exactly, so the padding
    # of an equal split goes away (Qwen prefill DRAM -1.6 % by the model, lmh_odd M=4096 -5.4 %); chunks are separate
    # programs exactly as the equal splits (program_2d takes mt0 / Mt / nt0 / Nt per chunk)
    if C["UNEVEN_SPLIT"]:
        def parts(total, gmax, mult):
            out_ = set()
            for g in range(6, gmax + 1):
                for p_ in range(1, total // g + 1):
                    a = g * p_
                    if total // 4 <= a <= total - total // 4 and a < total and a % mult == 0 and (total - a) % mult == 0:
                        out_.add(a)
            return sorted(out_)
        for nn, (mch0, nch0) in fewest.items():
            if len(mch0) <= 2 and nn <= 2:
                for a in parts(Mt, grid[1], m_mult):
                    mch = [(0, a), (a, Mt - a)]
                    if all(feasible(mt, nt) for _, mt in mch for _, nt in nch0):
                        try_split(mch, nch0)
        if C["UNEVEN_SPLIT"] >= 2 and 1 in fewest and len(fewest[1][0]) <= 2:
            mch0 = fewest[1][0]
            for a in parts(Nt, grid[0], 2 if cand_kw.get("pair") else 1):
                nch = [(0, a), (a, Nt - a)]
                if all(feasible(mt, nt) for _, mt in mch0 for _, nt in nch):
                    try_split(mch0, nch)
    return best
