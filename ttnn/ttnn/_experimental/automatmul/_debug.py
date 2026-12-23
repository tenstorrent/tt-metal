# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Experiment hooks: internal, not part of the public API (README does not list them).

The hook table of the C++ op (handed over by automatmul_debug_set; device/amm_debug.hpp). Every hook forces a choice
the planner already prices, adds profiling, or turns off a fast path so it can be checked against the slow one. No hook
is needed for speed or correctness. Names (values are strings); "C++" marks the hooks the C++ op reads, "package" the
ones this package applies (the ops' arguments):
  ARGTAB=0|alt        C++: per-core runtime args instead of the argument tables; alt: every other table placement
                      refused (tables and per-core args mixed in one program)
  ACT_FAST=0|3|4      C++: bf16-output epilogue form (hw::act_variant): 4 (default) form H with SFPLOADMACRO co-issue,
                      3 form H (its bit reference), 0 tt-metal's fp32-accurate forms (the accuracy reference)
  ACT_ROWS=0          C++: the faces 0-1 epilogue instead of the rows form (the rows form's bit reference)
  AG_PATH=fused|split package: force all_gather_matmul's path (priced otherwise)
  RS_PATH=split|fused|decoupled  package: force matmul_reduce_scatter's path (priced otherwise)
  XRD_PLACE=row|rows, XRD_NOC=0|1  C++: force the decoupled RS workers' placement / sender NoC
  XRD_FIN=0           C++: the decoupled RS without finisher cores (the workers run stage 3 themselves)
  CCL_SWAP=0|1        C++: the gather workers' RISCs swapped (fabric sender on NoC0 / NoC1): the gate-race test
  CCL_LINE=1          C++ (GCL): a collective weight prepared under it runs its axis' groups as lines even where the
                      fabric closes them into rings (the line schedule's test on a torus-cabled Galaxy)
  CCL_MC=0|1          C++ (GCL / GCL7): FusedAG's gather kind on a Galaxy group: 0 store-and-forward only, 1 fabric
                      multicast wherever the general gather runs (rings too); unset: priced (multicast offered on lines)
  CCL_F2D=0           C++ (GCL9): under a 2D fabric config every group takes GCL2's route (ttnn.all_gather, then the
                      matmul) instead of automatmul's gather on the 2D header (the pre-GCL9 programs, A / B)
  CCL_OCHUNK=1        C++ (GCL4): all_gather_matmul chunks written natively by the 2D program (off: wrong data on QB2
                      291947, diagnosis only); chunked calls slice the one output otherwise
  CCL_OCHUNK_FUSED=1  C++ (GCL4): the fused AG program writes all_gather_matmul chunks natively (unchecked: diagnosis only)
  CCL_XCONV=1         C++ (GCL4 C1): an all-gather x not in DRAM interleaved copied to DRAM for automatmul's gather
                      (default: tt-metal's all_gather reads it in place, then the matmul; A / B only)
  SWIGLU_BIAS=0       C++ (GCL4 F22): a bias with SwiGLU refused (default: the 2D program adds it before the pair fold
                      on tt-metal's fuse_swiglu weight read in place; A / B only)
  2D_TR=0             C++ (GCL4): no transposed 2D grid (A / B only)
  CCL_MM_PLAN=ROWS|2D|BANDS|1D  C++ (GCL4): the collectives' split-path matmul forced to that plan (through matmul_io,
                      as amm.matmul's plan=; the bias / activation check of every plan kind; A / B only)
  FABRIC_BIT=1        C++: plan and build every call under the fabric bit (DESIGN.md 2.41 item 4: NoC1 DRAM reads
                      <= 1 KiB per command) also on one die or with fabric off (A / B only; it only adds splits)
  1D_DED=0            C++: under the fabric bit, the 1D dedicated in0 sender (in0d_rd.cpp / in0d_mc.cpp) not offered
                      (A / B only)
  1D_ILQ=0            C++: the in-place interleaved weight's 1D read priced at CH_MED on one core's timeline (the price
                      before NTP, DESIGN.md 2.30) instead of the row groups and the request-merge rule (A / B only)
  1D_ILR=0            C++: the 1D il candidates priced by the fluid il read only, not refined by the request-level
                      read and its branch and bound (DESIGN.md 2.33, §4 IBW-1 round 11) (A / B only)
  1D_ILNOC1=0         C++: the 1D in-place interleaved read all on NoC0 (the earlier program and price) instead of each
                      receiver core reading the cross-door bank on NoC1 (in0r_il.cpp; DESIGN.md 2.33 round 12; the
                      default since INT4; A / B only)
  1D_ILCRED=1         C++: in0r_il.cpp's next in0 credit before the cross reads' barrier instead of round 12's order
                      (DESIGN.md 2.33 round 17, order 1; an A / B arm, not the default)
  1D_ILPOLL=1         C++: in0r_il.cpp posts its count and the next credit from one polling loop, so the in1 block no
                      longer waits for the in0 data (round 17; an A / B arm, not the default)
  1D_ILEVT=1          C++: in0r_il.cpp's event loop (round 17, order 3): no blocking wait for RISCV_0's block address,
                      so the next credit does not wait for this core's NoC0 reads (an A / B arm, not the default)
  1D_ILA=0            C++: the 1D il price without round 17's edge (a) (in1 block k + 1 after in0 block k; A / B only)
  WRDOOR=1            C++: the DRAM write door's probe form (PWR, DESIGN.md 2.33 round 16: WR_DOOR_PKT plus
                      WR_DOOR_FLIT per flit) instead of N14's 45.8 cycles per 2 KB page (the default; the probe form
                      is held; A / B only)
  FENCE_EARLY=0|all   C++: 0: the 1D writer's flush-first fence of 22c9168b6ff (kernels and prices) instead of fence-early
                      (the default fences early in the 1D writer only); all: fence-early in the BANDS / ROWS writer too
                      (092b064748b; measured slower, exabox 287787) (DESIGN.md 2.41 "The fence's cost"; A / B only)
  OW_A64=0            C++: [32, 16] bf8 / bf4 outputs without the fence's 64 B-aligned reads (AMM_OW_A64; NAT15, DESIGN.md
                      2.75: the cause of section 4 NAT8-2; A / B only, wrong data)
  TR_TDIM=0           C++: transpose_a with 32x16 weight tiles without the packer's tile-dimension reconfig (AMM_TR_TDIM;
                      NAT15, DESIGN.md 2.75: the cause of section 4 NAT8-3; A / B only, wrong data)
  1D_ILCAP=N          C++ (DOOR5, DESIGN.md 2.94): the 1D il tile read's in-flight cap per RISC within a block (a read
                      barrier every N reads; default 0: the whole block in flight; A / B only, DESIGN 2.94)
  1D_ILTAIL=0         C++: the 1D il price without round 19's barrier tail (the laggards' share of each block past the
                      chain the next block pays; DESIGN.md 2.33 round 19; A / B only)
  1D_ILCF=0           C++: the 1D il price by the fluid il read and the request-level refine (1D_ILR) instead of ILCF2's
                      closed form (DESIGN.md 2.33 round 13; A / B only)
  1D_SIM=1            C++: the 1D strip estimate by the block loop instead of the closed form (DESIGN.md 2.39;
                      A / B only)
  1D_ILR_THREADS=n    C++: the request-level refine's worker count under 1D_ILCF=0 (measurement only; default
                      min(16, cores))
  1D_ILDOOR=0         C++: ILCF2's door bound from the unloaded slot loop at DOOR_LAT 162 instead of the measured door
                      (285773: per-read floor, DOOR_LAT 144; default since PRVA, DESIGN.md 2.42 PRV-10, 2.44; A / B only)
  1D_ILLATE=0         C++: DBK (a)'s in1 block = one unloaded reader block (T1) instead of the later of T1 and the latest
                      row's landing behind the busiest door's block (DESIGN.md 2.44; A / B only)
  TINY_SPILL=16|refuse  C++ (TINY, DESIGN.md 2.71): BANDS shapes of 8-row input tiles that spill or split K: 16 builds
                      the old 16-row program over the 8-row pages (the wrong-result reproduction), refuse drops them;
                      default: the input's own 8-row tiles (A / B only)
  TINY_PAIR=0         C++ (TINY10, DESIGN.md 2.97): the 8 / 16-row tile pair, pack and TDP duty priced as before 2.97
                      (max(unpack, th / 8 x 4 x phases) per pair, the 32-row pack, every cycle at duty_k; A / B only)
  TINY_1D=0|16        C++ (TINY10, DESIGN.md 2.97): 0 = no 1D plan on 8-row activation tiles (BANDS only, as before);
                      16 = the 1D on 16-row tiles offered too (default: 8-row only; A / B only)
  TINY_PK=0|force     C++ (PK, DESIGN.md 2.103): 0 = no 1D on 8 / 16-row activation tiles computed on 32-row tiles (the
                      th-row program only, as before); force = that program alone where it applies (device checks);
                      default: both priced, the cheaper taken
  TINY_PKK=p|s|ps      C++ (TINY15, DESIGN.md 2.97 TINY15): PK's in0 sender: p = the next block's prefetch with two slots
                      (AMM_IN0_PF2), s = the bank-major stateful page issue (AMM_IN0_PKST); A / B only
  PK_DOOR=0           C++ (TINY15 / TINY16, DESIGN.md 2.97 TINY16): default on: PK's (amm) sender priced with TINY13's door
                      share (its block lands no earlier than its share of the busiest door's il block); 0 = off (A / B only)
  PK_D8=0             C++ (TINY16): default on: PK candidates bounded by IL_D_TINY (d = ibw x cdiv(pcn, 8) <= 8) as the
                      th-row 1D; 0 = off (A / B only)
  PK_NBMIN=N          C++ (TINY15): PK candidates with at least N K blocks only (A / B)
  PK_CB=0|s|c         C++ (TINY16): default on: PK only where its compute block, taken at the finest slice width the grid
                      allows, is at least the sender's serial chain (issue + multicast + flag) and the il weight read of its
                      block; s = the sender's chain only; c = the candidate's own block; 0 = off (A / B only)
  PK_REP=0            C++ (TINY17, DESIGN.md 2.97 TINY17): default on: where the 1D on th-row tiles takes the call (it beats
                      the other modes' price), PK replaces it below its price without PK_CB's test (the terms they share:
                      sender pages, il read, writer pages); 0 = PK_CB's test always (TINY16; A / B only)
  TH_P1=0             C++ (TINY17): the 1D on th-row tiles not offered at one slice per core (pcn 1; rule B; A / B only)
  PK_CALL=0|glx|free  C++ (TINY18, DESIGN.md 2.97 TINY18): default on (on a Galaxy only with a pinned clock, section 4
                      TINY18-1): PK_CB's test is the call's in the block depth: where a PK candidate passes it, every block
                      depth of that pick's slice (pcn, subblock) is priced without it and the cheaper taken; 0 = the test
                      per candidate (TINY16-17); glx = on a Galaxy unpinned too; free = every slice too, everywhere (A / B)
  BANDS_PO=0          C++ (TINY16, DESIGN.md 2.97 TINY16): the BANDS spill pack priced serially after the math (default: overlapped
                      with the next subblock's math, + C_PACK_HO a subblock; cross re-price on th-row tiles only; A / B only)
  XP_KEEP=1           C++ (TINY15): the chosen BANDS plan keeps its BANDS-scope price in the cross-mode comparison (no TINY12
                      re-price; A / B only)
  TINY_K=0            C++ (TINY10 from TINY4, DESIGN.md 2.97): the tiny pair's power per busy cycle read from duty_k
                      instead of its measured duty_k_th points (A / B only)
  1D_TRB8=0           C++: an in-place [N, K] weight (transpose_b) read tile by tile in 1D (the earlier program and price)
                      instead of BLK's K strips (8 reads of ibw / 8 tiles per column and block; DESIGN.md 2.46)
  1D_ILSTV=0          C++: an in-place [N, K] weight's (trb) 1D read priced with DBK-1's barrier tail instead of
                      BLK-1b's share starvation (il_starve; DESIGN.md 2.46; A / B only)
  1D_KGRID=0          C++: a 1D strip read's door factor between door_kresp's 0.1 GHz grid points from the nearest grid
                      point (the saw of up to +7 % in cycles at each half step) instead of the grid point below's,
                      capped by the door time of the grid point above (DESIGN.md 2.54, 2.61; A / B only)
  1D_STRAD=0          C++: a 1D strip read whose busiest straddled bank (every reader also reads another bank's segment)
                      priced without its block boundary (L_RD_IN1 per block; DESIGN.md 2.61 PLN3; A / B only)
  1D_HMARGIN=0|5|7    C++: a sub-device 1D candidate priced on the column model only (0), or with one west-count variant
                      (5 / 7) instead of the largest over the 5- and 7-west variants (DESIGN.md 2.48 FIT2 piece 9; A / B only)
  1D_DUTY=0           C++: the 1D TDP activity before FIT2c: il plans at their FPU duty, every other plan at full activity
                      x power_ratio (PR_LOFI_1x1) instead of clk::duty_k for every plan (DESIGN.md 2.48 FIT2 piece 10; A / B only)
  CAL2=1              C++: the TDP activity with CAL2's role terms (DESIGN.md 2.72): compute busy x in0_k of the
                      activation's format, the role probes' DRAM / NoC per-byte constants; default off (held, A / B)
  1D_SDOY=0           C++: a sub-device view's 1D response routes and near hops on die row y + 2 instead of
                      y + 2 + oy (the view's origin row; DESIGN.md 2.68 HANG1-1; A / B only)
  2D_CBLK=1|old       C++: FASTBLK's per-block cost and the remainder switch: 1 = FIT2c's stamped 95 / 97 / 79 / 80 and 0;
                      old = MEAS_cp s10's 60 / 130 / 75 and the [NM] 60; default = the stamped 95 at 1 tile, the rest old
                      (DESIGN.md 2.48 FIT2 pieces 7 / 11 / 13; A / B only)
  PIN1=1              C++: the µs latencies and launch floors measured at 1.35 GHz priced at the call's clock (their
                      AICLK part scaled, a DRAM access's GDDR part fixed; DESIGN.md 2.48 PIN-1; held off)
  1D_SDDOOR=1         C++: a sub-device's interleaved 1D weight read priced through the door model (door_read_cycles)
                      instead of CH_MED (DESIGN.md 2.48 FIT-3; held off until its pick moves are measured)
  1D_TRAOV=1          C++: the 1D price with transpose_a's pass before the in1 wait (FIT4, DESIGN 2.48 piece 1; held,
                      A / B only)
  2D_TRAOV=0          C++: the 2D price without it (a block from the later of in0 and in1; A / B only)
  2D_BLKMAX=1         C++: a 2D K block = max(math chain, unpack chain + the per-block fixed work) where the math binds
                      (FIT4, DESIGN 2.48 piece 2; held until its exposed misses land, section 4 FIT4-1)
  1D_BLKMAX=1         C++: the same for the 1D price (held)
  2D_I0STEP=1         C++: the no-prefetch in0 senders with equal pages read in step at the all-rows rate every block,
                      not the duty-averaged one (FIT7, DESIGN 2.92; held: its move measured a close call)
  1D_FIT3=0           C++: the 1D price without FIT-3's mechanisms (the reader's preamble, the last-served reader on a
                      binding response link, the serial writer tail; DESIGN.md 2.48 FIT-3; A / B only)
  1D_OVH=1            C++: the 1D period with the per-op overhead lump OVH_A + OVH_B x cores instead of FIT-3b's parts
                      (the 1D launch gap + the replay boundary's share; DESIGN.md 2.48 FIT-3b; A / B only)
  1D_DEDPUB=0         C++: the dedicated in0 sender (fabric bit) priced with each block landing at its own read, without
                      the strip block queued ahead of it at the NoC0 doors (DESIGN.md 2.48 FIT6; A / B only)
  1D_I0ISS=1|line     C++: the tt in0 sender's DRAM page issue at C_I0TT_PG 44.4 at every page size (1, TINY14), or TINY13's
                      line by page bytes (line), instead of noc::C_ISS in0_tt 36 (default, held: DESIGN.md 2.97 TINY15)
  1D_I0BLK=N          C++: N cycles per block (0: none) for both in0 senders' per-block steps (slot reserve, credit check)
                      instead of C_I0_BLK 15 (DESIGN.md 2.97 TINY14; TINY13's zone reading was 128 on the tt sender; A / B)
  1D_I0DOOR=0|2       C++: the tt in0 sender's block lands at its own read (0), or after its share of the il block by the
                      door's rounds (2: cdiv(Mt ibw, 8) / (ibw cdiv(pcn, 8))), not by p / q (DESIGN.md 2.97 TINY13 /
                      TINY14; A / B only)
  OUT_POSTED=0        C++ (offline audit only): the acked DRAM output writes of the tree before the KRN hang fix; the
                      launch check refuses every such program, so none reaches a device (DESIGN.md 2.41)
  RD1_SPLIT=1|2       C++ (KRN pricing study, DESIGN.md 2.41 item 4): every NoC1 DRAM read <= 1 KiB per command (1);
                      2 also re-orients the transposed 2D (weight strips on NoC0). With it: RD1_WS=<cycles> (each
                      further 1 KiB piece's issue, stateful), RD1_IL=1 (il cross-door tiles split on NoC1, else read
                      on NoC0), RD1_ILX=0 (RD1_IL without the split cross-door term), RD1_ILH=1 (RD1_IL in two
                      halves), RD1_IN0N0=1|2 (the 1D in0 pages on NoC0; 2: bound only)
  2D_NOB=m[:w[:min]]  C++ (HANG2 / NOB1, DESIGN.md 2.108 / 2.110): offer up to m output blocks per core along M, w
                      along N (the nob pass of a multi-chunk plan; 2:1 = PF's nob-2 plan); default 2:3 since NOB1, where
                      the clock is at the floor or pinned; set, the pass runs on any die (A / B on QB2); 1 = off (the
                      planner before NOB1)
  CCL_RD1=bytes       C++ (HANG2, X9-4 A / B only): every NoC1 DRAM read of a collective call's kernels in commands of
                      this size (65536: unsplit, as before the KRN fix); refused at launch unless DRAMCHK=0
  CCL_ACKED=1         C++ (HANG2, X9-4 A / B only): the collectives' DRAM writes acked, as before the KRN fix; refused
                      at launch unless DRAMCHK=0
  XRD_RDVC=v          C++ (HANG2, X9-4 A / B only): the decoupled RS readers' requests on static VC v (2: the fabric
                      routers' write class)
  DRAMCHK=0           C++ (HANG2, A / B of a known hang only): skip the DRAM door / response-VC lock / fence launch check
                      (with OUT_POSTED=0 or XRD_RD1): a reproduction under the hang rules (watchdog, kill, reset), never
                      otherwise
  CCL_DEPTH=n         C++: the gathers' packets of reads in flight per worker (default 8, <= 15; A / B only)
  CCL_ROW4=0          C++: the 4-tile gather reader without its row form (per-tile cursor; A / B, priced as such)
  CCL_SEGK=0|1        C++: the gathers forward per K block (0) or per row chunk (1) (A / B only)
  CCL_SEG1D=0         C++: the forwarding granularity priced on 2D torus rings only, not on a Galaxy's 1D ring of 4
                      (GCL16, DESIGN.md 2.117; A / B only: the head's 48-packet rule there)
  CCL_PLRD=1          C++: the fused gather's placement ranked by the packet time it is priced at: the 2-tile reader
                      with its NoC1 split, NoC1 senders with the incoming payload writes (DESIGN.md 2.80; A / B only)
  CCL_M1R=0           C++: drop the Galaxy rule that keeps the fused gather off NoC1 senders on shared routes (M1;
                      DESIGN.md 2.80 GCL8; A / B only: the GCL6 picks)
  CCL_TR=0            C++: the fused all_gather_matmul's 2D plan untransposed only (GCL6's transposed plans off;
                      priced as such; DESIGN.md 2.80; A / B only)
  CCL_TRS=0           C++ (GCL15, DESIGN.md 2.114): QB2's 4-die ring fused all_gather_matmul with S > N without its
                      transposed-first rule (the untransposed plans priced too, as before; A / B only)
  CCL_KFIX=0          C++ (GCL15, DESIGN.md 2.114): QB2 ring fused AG under kbw_free searches every in0 K block (ibw) even
                      where the head-ibw plan is matmul-bound (A / B only)
  CCL_TPP=2           C++: the gathers keep 2-tile packets for a bf8_b / bf4_b x (GCL3's 4-tile packets off; priced as
                      such; DESIGN.md 2.55; A / B only)
  IL_DOORSLOT=1       C++ (KRN study): the 1D il door slots counted per door, not pooled per bank
  2D_RESP=1           C++: the 2D in1 block read also bounded by its busiest response link's flits on the die's
                      routes (DESIGN.md 2.45 PRV-2; held off until its pick moves are measured)
  2D_QPATH=1          C++: the 2D in1 issue pacing (IN1_PACED) from each request path's queue, NIU_Q + (DOOR_RD +
                      REQ_VC_BUF x hops) / senders, instead of Q_RD 48 (DESIGN.md 2.45 PRV-3; held off likewise)
  2D_OWL1=1           C++: an L1-sharded 2D output's writes priced on their routes (the busiest write link / ejection
                      port to the shard cores, the in-place column permutation included; DESIGN.md 2.45 PRVB2; held
                      off until its pick moves are measured)
  2D_SHN=1            C++: 2D subblocks taller than one row at pcn > 1 (sh x sw <= 4; sw < sh runs matmul_block, the
                      weight tile reused down the rows) added to the candidates (DESIGN.md 2.46 W32; experiment)
  2D_RAPCM=0          C++: the 2D read-ahead in1 sender (strips) a candidate only at pcm <= 2, as before W32 (DESIGN.md
                      2.46; A / B only)
  2D_I1CONC=0         C++: every 2D in1 strip reader's block read priced with all the row-0 readers reading at once, as
                      before W32B, instead of at its read duty's concurrency (DESIGN.md 2.46 W32B; A / B only)
  2D_RA0=1            C++: the 2D read-ahead in1 sender's block 0 also priced as overtaken by the readers downstream of
                      it on row 0 (their early block 1, less the door column's queue; DESIGN.md 2.46 W32B; held off: alone
                      it over-prices the read-ahead fill against the device)
  2D_NATW=0           C++: an in-place interleaved weight with an L1-sharded output planned with its strips only, as
                      before R2D3 (default on: also planned read in natural column order, the il read with no output
                      permutation, the cheaper plan wins; it moves no pick without 2D_OWL1; DESIGN.md 2.49, 2.60; A / B)
  2D_RXLAW=1          C++: MC_RX_S / MC_COL_RX (fitted) replaced by FIT2's receiver-port law (a multicast at 1 + 0.5 f
                      of its data time, f the other flow's duty at the receivers; DESIGN.md 2.49 R2D; held off until
                      its pick moves are measured)
  2D_I0RT=1           C++: the 2D tt in0 senders' reads of an L1-sharded input priced on their routes (the busiest
                      link or port of every sender's shard pages of a K block bounds the block's read; default off:
                      the shard core's port alone; its QB2 move measured slower prepared; DESIGN.md 2.56 R2D2, 2.60
                      R2D3, 2.62 R2D4; A / B only)
  2D_I1VC=0|1|2|3|4   C++ program: the 2D strip readers' requests on per-door static VCs (AMM_IN1_VCMAP from
                      cost::door_vcs over the program's request routes: no request queues behind another door's
                      unaccepted requests on a shared VC). Default 4: transposed programs with an in-place weight;
                      0 off, 1 every transposed program, 2 every strip program, 3 every in-place weight (A / B;
                      DESIGN.md 2.67 R2D6)
  CMO=0               C++: the compute priced as before CMO (math only per subblock, no 1D partials handshake;
                      DESIGN.md 2.32): the old pick on any die (A / B only)
  2D_SIM=1            C++: the 2D estimate by the block simulation (simulate, its rho loop and clock solve) instead of
                      the closed form (DESIGN.md 2.37; A / B only: the simulation is an offline analysis tool)
  BANDS_SIM=1         C++: the BANDS estimate by the block simulation instead of the closed form (DESIGN.md 2.38; A / B only)
  BANDS_GSND=1        C++: a BANDS plan over an L1-sharded input (GATHER) priced with the GATHER program's own senders
                      (one per band at P <= 2, 32-row tiles) and that sender's chunk landing serial with its multicast
                      (DESIGN.md 2.62 R2D3; held off: it moves GATHER variants on L1-sharded decode calls, unmeasured)
  BANDS_GPROG=1       C++: a GATHER plan priced as program_gather runs it: the band's own rectangles multicast in turn (no
                      onerect / aside regrouping), one read per shard-row run, and the single-sender variant at P >= 3
                      (s_force 1; DESIGN.md 2.66 R2D5; held off: it exposes P = 2's own under-price)
  IN0_PFWAIT=0        C++: the 2D in0 sender checks its own slot for the next block's prefetch at one instant (the earlier
                      kernel) instead of polling it through block k's read barrier and the receivers' wait (the default
                      since INT4; DESIGN.md 2.37; A / B only)
  K6=0                C++: the K5 / K6 / K7 broadcast checks off (BANDS candidate filter and launch check): only to
                      measure a plan the rule refuses (DESIGN.md §1.2 K6); such a plan can hang the NoC
  UNARY_BOUND=1       C++ (NAT12): a UNARY activation (any ttnn unary op, math-thread epilogue) whose op the measured
                      table (amm_hw.cpp unary_table) does not hold is priced at an upper bound (2830.98 cycles per tile,
                      200 per application) instead of being refused: for the probe job that measures the table.
  BIAS_NOFUSE=1       C++: every plan runs without its bias and activation and matmul_io adds both after (one ttnn.add,
                      into an output_tensor in place): exercises the unfused-bias paths on plans that fuse (NAT6, tests)
  RM_ROT=0            C++ (NAT19, DESIGN.md 2.82): a row-major output's writers take the banks in the same order on
                      every core (no per-block rotation; amm_rm.h AMM_RM_NOROT): the probe's A / B only
  WREQ=0              C++ (NAT25, DESIGN.md 2.99.4): the TDP activity without the DRAM write requests' term
                      (clk::k_wreq): the A / B only
  RM_GD0=0            C++ (NAT27, DESIGN.md 2.111): a 2D row-major output's NoC0 row writers (untransposed) priced with
                      NAT21's busiest-GDDR-bank door term again, as before NAT27 (default: their own door issue only;
                      the term stays for NoC1 writers and 64 B column-map writes) (A / B only)
  2D_RMBLK=1          C++ (NAT27, DESIGN.md 2.111, held): the 2D row-major last block at its measured rates (the fp32
                      partials' reload per subblock 130 + 197 per tile, serial with the pairs; the fast untilize's
                      share of a row 420 + 43 per tile) instead of reload_cycles / RM_U_* (default off) (A / B only)
  2D_ILREQ=0          C++ (NAT23, DESIGN.md 2.99.3): a 2D weight read tile by tile (il, natural-order natw) priced with
                      the strip request chain (C_REQ1_ALONE per request) instead of its issue chain (A / B only)
  2D_RMU=A:B          C++ (NAT23 probe, DESIGN.md 2.99.3): a 2D row-major output's untilize per subblock row priced as A
                      + B cycles per tile instead of the BANDS-measured RM_U_* constants (A / B only)
  SKIPMM=1            C++: the 1D compute without the matmul (data movement and packing only; an experiment)
  TOUT=raw|reconf     C++: BANDS output slots unaligned / the packer reconfigured before the final pack (the
                      block-float tiny-output probe)
  SP_FORCE=pcn:G:ibw:res:mc:s1:vc  C++: sparse_matmul's plan_sparse keeps only the candidates matching each given
                      field ("*" or empty: any): column parts' width, groups, K block, resident activation, activation
                      multicast, weight read-ahead slots, static VC bank & 3 for the weight reads (SPM2 / SPM4 sweeps)
  SP_DOOR=1           C++: plan_sparse adds the per-(source, door) read term (SPM4; A / B until validated)
  SP_SPLIT_IN0=1      C++: sparse_matmul's multicast receivers in their own kernel (amm_sp_in0r.cpp, two kernel
                      groups) instead of the in0 sender kernel's receiver role (SPM10, DESIGN 2.93; A / B only)
  SP_FASTRD=1         C++: sparse_matmul's weight reads grouped by bank, stateful (amm_sp_in1rw AMM_SP_FASTRD; A / B)
  GCB_SWAP=1          C++ (GCB, DESIGN.md 2.64): the global_cb program's RISCs swapped (activation gather on NoC0, the
                      global CB consumer on NoC1): the race test's second arm
  GCB_PLANT=1         C++ (GCB): the planted race: every global CB page acked to the prefetcher before compute has read
                      it (the race test must fail with it; never for use)
  GCB_KCB2=1          C++ (GCBFIX, DESIGN.md 2.64 "KCB"): the old spill pair pick (two GCB pages per partials pass),
                      which reads past the ring when a pair starts on its last page (the A/B test; never for use)
  PIPE_SWAP=1         C++ (GCB3, DESIGN.md 2.74): the prefetcher_pipes program's RISCs swapped (activation reads on NoC0,
                      the pipe consumer and output writer on NoC1): the race test's second arm
  PIPE_PLANT=1        C++ (GCB3): the planted race: compute pops each weight block (its pipe entry handed back) before
                      the unpacker reads it (unspilled blocks only; the race test must fail with it; never for use)
  PIPE_STREAM=1       C++ (GCB4): mcast_in0 over pipes streams the activation (a two-block ring, every worker reads
                      every block) at any size, as it does when M x K does not fit L1 (the test of that path)
  PIPE_IN0W=n         C++ (GCB5, DESIGN.md 2.74): the pipe programs' activation reads in flight (gcb_in0 / pipe_in0
                      IN0_WIN, 1..15; default 8): the A/B of the activation gather's NoC load against the stream
  PIPE_B0FIRST=1      C++ (GCB5): mcast_in0 DIRECT reads block 0 alone before the others go in flight (the A/B of
                      block 0's bank contention)
  PIPE_IN0MODE=m      C++ (GCB6, DESIGN.md 2.88): mcast_in0's interleaved resident activation path forced: peer, direct
                      or mcast (the sender's multicast; one rectangle of workers, else direct); the A/B of the price's pick
  PIPE_MCPLANT=1      C++ (GCB6): the planted race of the activation multicast: the landed counts multicast before the
                      blocks (the race test must fail with it; never for use)
  PIPE_GKORD=1        C++ (GCB6): gather_in0 K order (stream_in1=False): every ring core reads shard 0 first (K-order
                      reads) instead of its own neighbour first (the A/B of the ring cores' first block)
  PIPE_GMC=0|1        C++ (GCB6, DESIGN.md 2.88): gather_in0 K order's activation: 1 the sender's multicast of the shards
                      (GMC; the ring one rectangle), 0 the direct gather; default by price (the A/B)
  PIPE_WIN=1|2|all    C++ (GCB6): pipe_in1's window forced (the A/B of the price's pick; GCB5's window, DESIGN.md 2.74;
                      all: a whole-layer ring held and acked at the end, as tt-metal's K-order gather consumer)
  PIPE_ZACK=1         C++ (GCB6): pipe_in1 timestamps every entry's landing and hand-back (profiler data, the probe of the
                      DRAM sender's turn; profiling only)
  PIPE_NOBLKZ=1       C++ (GCB6): the pipe programs' compute without its per-block profiler zones (C_W0 / C_W1), so a
                      profiled run's kernel spans compare with tt-metal's (profiling only)
  PIPE_AVO=0|1|ring|k C++ (GCB10, DESIGN.md 2.95 round 5): gather_in0 K order's availability order: 0 never (K order, the
                      head's form), 1 where it applies, ring / k every core in that order (the A/B; default by price)
  PIPE_AVOG=0|1       C++ (GCB10): availability order's activation gather: 0 the direct reads, 1 the neighbour ring
                      (default by price)
  PIPE_OWN=0|1        C++ (GCB10): availability order's own activation shard read in place (a DFB borrowed from the
                      activation tensor, as tt-metal's ring gather) instead of the gather's NoC copy (default by price)
  PIPE_AVOPLANT=w|a   C++ (GCB10): availability order's planted races (the race test must fail with them; never for use):
                      w (with PIPE_AVO=ring) each weight block published before it lands; a compute waits for the
                      first activation shard only
(The hooks only the removed Python planner read, MEMO, NOCSWAP, ASIDE, COMPACT, IN0_SENDER, 2D_*, WDIST_RA, ROWS_RA,
1D_WVC, 1D_WFLUSH, 1D_WNOC, BANDS_SKIP, MLP_*, XRD_ACCT / _*_DELAY / _DEPTH / _NSP / _DBG*, XRS_*, are refused as
unknown since DESIGN.md §2.34.)

Set them for a process with AMM_DEBUG="ACT_FAST=3,ARGTAB=0" (read once, at import), or inside one process with
`with _debug.force(ACT_FAST=3): ...` (None unsets a name; nests). force() starts a new plan / call-cache generation on
entry and exit (C++: automatmul_bump_generation), so forced and unforced calls never share a plan.

The AMM_1D* process-environment switches (AMM_1D, AMM_1D_IN0, _CORNER, _IBW, _PLACE, _NS1, _SUB) are read by the C++
planner when a call signature is planned: set them with os.environ (or `with _debug.switches(AMM_1D_IN0="amm"): ...`)
and call reset_caches() after changing one in a running process (a newly prepared weight plans afresh anyway).
"""
import os

KNOWN = frozenset({"SP_FORCE", "SP_SPLIT_IN0", "SP_DOOR", "SP_FASTRD", "ARGTAB", "FP32_TINY", "ACT_FAST", "ACT_ROWS", "AG_PATH", "RS_PATH", "XRD_PLACE", "XRD_NOC", "XRD_FIN",
                   "CCL_SWAP", "CCL_LINE", "CCL_MC", "CCL_ROW2", "CCL_KBWF", "CCL_RDLY", "CCL_SDLY", "CCL_XNOC", "CCL_FSPLIT", "CCL_XMIX", "CCL_F2D", "CCL_PACE", "CCL_CH", "CCL_PK4", "CCL_MM_PLAN", "CCL_OCHUNK", "CCL_OCHUNK_FUSED", "CCL_XCONV", "SWIGLU_BIAS", "2D_TR", "K6", "SKIPMM", "TOUT", "1D_ILQ", "1D_ILR", "1D_ILNOC1", "WRDOOR", "CMO",
                   "2D_SIM", "BANDS_SIM", "IN0_PFWAIT", "1D_IL0",
                   "1D_ILCRED", "1D_ILPOLL", "1D_ILA", "1D_ILEVT", "1D_ILTAIL", "1D_ILCAP", "1D_ILCF", "1D_SIM",
                   "1D_ILR_THREADS", "1D_ILDOOR", "2D_RESP", "2D_QPATH", "2D_OWL1", "2D_NATW", "2D_RXLAW", "2D_I0RT", "2D_I1VC", "BANDS_GSND", "BANDS_GPROG", "FENCE_EARLY", "1D_TRB8", "1D_ILSTV", "1D_KGRID", "1D_STRAD", "1D_SDDOOR", "1D_FIT3", "1D_OVH", "1D_DEDPUB", "1D_TRAOV", "2D_TRAOV", "2D_BLKMAX", "1D_BLKMAX", "2D_I0STEP", "PIN1", "2D_CBLK", "1D_HMARGIN", "1D_DUTY", "1D_SDOY", "CAL2",
                   "1D_ILLATE", "OUT_POSTED", "RD1_SPLIT", "RD1_WS", "RD1_IL", "RD1_ILX", "RD1_IN0N0", "RD1_ILH",
                   "IL_DOORSLOT", "FABRIC_BIT", "1D_DED", "2D_SHN", "2D_RAPCM", "2D_I1CONC", "2D_RA0", "CCL_TPP",
                   "GCB_PLANT", "GCB_SWAP", "GCB_KCB2", "BIAS_NOFUSE", "TINY_SPILL", "PIPE_PLANT", "PIPE_SWAP",
                   "PIPE_STREAM", "PIPE_IN0W", "PIPE_B0FIRST", "PIPE_IN0MODE", "PIPE_MCPLANT", "PIPE_GKORD", "PIPE_GMC", "PIPE_WIN", "PIPE_ZACK", "PIPE_PACE", "PIPE_RING", "PIPE_RPLANT", "PIPE_RKO", "PIPE_SKIPMM", "PIPE_FASTMM", "PIPE_PACEPOST", "PIPE_NOBLKZ", "PIPE_HOLD", "PIPE_HOLDR", "PIPE_OWN", "PIPE_AVO", "PIPE_AVOG", "PIPE_AVOPLANT", "OW_A64", "TR_TDIM", "CCL_DEPTH", "CCL_SEGK",
                   "CCL_ROW4", "UNARY_BOUND", "RM_ROT", "WREQ", "2D_ILREQ", "2D_RMU", "RM_GD0", "2D_RMBLK", "CCL_TR", "CCL_TRS", "CCL_KFIX", "CCL_SEG1D", "CCL_PLRD", "CCL_M1R", "TINY_PAIR", "TINY_K",
                   "TINY_1D", "BANDS_LCORE", "BANDS_NOC1L", "BANDS_SWAP", "TINY_KB", "BANDS_XP", "TINY_PK", "TINY_PKK", "PK_DOOR", "PK_D8", "PK_NBMIN", "PK_CB", "PK_REP", "PK_CALL", "TH_P1", "BANDS_PO", "XP_KEEP", "1D_I0ISS",
                   "1D_I0BLK", "1D_I0DOOR", "2D_NOB", "CCL_RD1", "CCL_ACKED", "XRD_RDVC", "DRAMCHK"})


def _check(names, where):
    bad = sorted(set(names) - KNOWN)
    if bad:
        raise ValueError(f"automatmul {where}: unknown debug hook(s) {bad}; known: {sorted(KNOWN)}")


def _parse(text):
    out = {}
    for kv in filter(None, (x.strip() for x in text.split(","))):
        k, sep, v = kv.partition("=")
        if not sep:
            raise ValueError(f"AMM_DEBUG entry {kv!r} is not NAME=value")
        out[k.strip()] = v.strip()
    _check(out, "AMM_DEBUG")
    return out


_BASE = _parse(os.environ.get("AMM_DEBUG", ""))
_STACK = []
_CUR = dict(_BASE)
_NATIVE = [None]  # the C++ module (set by the package's __init__); None: no op built


def _push():
    """Hand the hook table to the C++ op and start a new generation there (plans and call caches re-derive)."""
    n = _NATIVE[0]
    if n is not None:
        n.automatmul_debug_set(dict(_CUR))
        n.automatmul_bump_generation()


def get(name, default=None):
    """The hook's value (a string) or default."""
    return _CUR.get(name, default)


def _update():
    cur = dict(_BASE)
    for d in _STACK:
        for k, v in d.items():
            if v is None:
                cur.pop(k, None)
            else:
                cur[k] = v
    _CUR.clear()
    _CUR.update(cur)


def reset_caches():
    """Forget every memoized call and plan of the C++ op. Call it after changing an AMM_* environment switch in a
    running process."""
    _push()


class force:
    """with _debug.force(ACT_FAST=3, **{"2D_IBW": 8}): ... sets debug hooks for the block (None: unset), with
    reset_caches() on entry and exit."""

    def __init__(self, **kv):
        _check(kv, "force()")
        self.kv = {k: (None if v is None else str(v)) for k, v in kv.items()}

    def __enter__(self):
        _STACK.append(self.kv)
        _update()
        reset_caches()
        return self

    def __exit__(self, *exc):
        for i in range(len(_STACK) - 1, -1, -1):
            if _STACK[i] is self.kv:
                del _STACK[i]
                break
        _update()
        reset_caches()


class switches:
    """with _debug.switches(AMM_1D_IN0="amm", AMM_1D=None): ... sets (None: unsets) process-environment AMM_*
    switches for the block, with reset_caches() on entry and exit."""

    def __init__(self, **kv):
        self.kv = kv

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        for k, v in self.kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        reset_caches()
        return self

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        reset_caches()
