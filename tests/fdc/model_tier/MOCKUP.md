# FDC model tier: run mockup

> **Mockup: example output; no run has happened. Numbers are illustrative.**
> Host `bh-glx-999-z01u01` is a fake name. Commit `d5fc245c609`.
> - Printed times are CET; run-dir names are UTC (CET minus 1 h); status.json `start`/`end` are epoch seconds.
> - Section totals run from the runner's first line to the last step end (collect gate included).
> - `bit-exact N/N`: N = iterations - 1 (iteration 0 is the reference).
> - Traced: an eager warm-up forward and trace capture run before iteration 0 (the first replay).
> - PCC vs CPU only for Kimi-K3.1-L1; the prefix tests have no CPU reference (`PCC -`).
> - Chip identities (BDF, asic_id) are made up but follow the real format and the measured UBB map of one galaxy.

Galaxy Field Diagnostic Coverage, model tier: 4 model-layer tests x 3 modes (collect, smoke, soak) on one BH galaxy.
Script dir: `tests/fdc/model_tier/`. Below, `R` stands for
`python tests/fdc/model_tier/fdc_model_runner.py`, run from the repo root with
`python_env` active, inside tmux (or in an sbatch job).

The chip map this mockup uses (8x4 mesh, one galaxy; tray 1 is fixed, trays 2/3 swap per galaxy):

```
mesh col:     0      1      2      3        dev = BDF rank on the host:
row 0       T1A1   T1A5   T3A5   T3A1         tray 1 bus 0x01-0x08 -> dev 0-7
row 1       T1A2   T1A6   T3A6   T3A2         tray 2 bus 0x41-0x48 -> dev 8-15
row 2       T1A3   T1A7   T3A7   T3A3         tray 4 bus 0x81-0x88 -> dev 16-23
row 3       T1A4   T1A8   T3A8   T3A4         tray 3 bus 0xc1-0xc8 -> dev 24-31
row 4       T2A4   T2A8   T4A8   T4A4       UBB u = (row // 4) + 2 * (col // 2):
row 5       T2A3   T2A7   T4A7   T4A3         U0 rows 0-3 cols 0-1 (always tray 1)
row 6       T2A2   T2A6   T4A6   T4A2         U1 rows 4-7 cols 0-1 (tray 2 here)
row 7       T2A1   T2A5   T4A5   T4A1         U2 rows 0-3 cols 2-3 (tray 3 here)
                                              U3 rows 4-7 cols 2-3 (tray 4 here)
```

## 1. `--list`

```
$ R --list
config  tests/fdc/model_tier/config.json  sha256 e3eff9c0cf44  ok
T = tests/fdc/model_tier/test_fdc_model_layers.py

step key              mode     duration  timeout  node id
glm-5.3-l6:collect    collect  -           300 s  T::<node id TBD: glm-5.3-l6>
glm-5.3-l6:smoke      smoke      300 s    1200 s  T::<node id TBD: glm-5.3-l6>
glm-5.3-l6:soak       soak      3600 s    4800 s  T::<node id TBD: glm-5.3-l6>
glm-5.3-l7:collect    collect  -           300 s  T::<node id TBD: glm-5.3-l7>
glm-5.3-l7:smoke      smoke      300 s    1200 s  T::<node id TBD: glm-5.3-l7>
glm-5.3-l7:soak       soak      3600 s    4800 s  T::<node id TBD: glm-5.3-l7>
kimi-k3.1-l1:collect  collect  -           300 s  T::<node id TBD: kimi-k3.1-l1>
kimi-k3.1-l1:smoke    smoke      300 s    1200 s  T::<node id TBD: kimi-k3.1-l1>
kimi-k3.1-l1:soak     soak      3600 s    4800 s  T::<node id TBD: kimi-k3.1-l1>
kimi-k3.1-l3:collect  collect  -           300 s  T::<node id TBD: kimi-k3.1-l3>
kimi-k3.1-l3:smoke    smoke      300 s    1200 s  T::<node id TBD: kimi-k3.1-l3>
kimi-k3.1-l3:soak     soak      3600 s    4800 s  T::<node id TBD: kimi-k3.1-l3>

12 steps. Default: --mode smoke (4 steps), --load average, --stage 8x4.
smoke: determinism_reps 3. soak: progress_s 600. hang_secs 300.
Thresholds: pcc_min 0.99, hot_share_min 0.99, avg_max_over_mean 1.5.
prefix_tokens: glm-5.3-l6 527360, glm-5.3-l7 527360, kimi-k3.1-l3 527360, kimi-k3.1-l1 none. kv_cache_rows 532480.
```

## 2. collect-only (`--mode collect`)

Chip snapshot from sysfs; no device opened. Seconds to about a minute.

```
$ R --mode collect
fdc_model_runner  host bh-glx-999-z01u01  commit d5fc245c609  2026-12-22 08:50:02 CET
config   tests/fdc/model_tier/config.json  sha256 e3eff9c0cf44
         version 1, 4 tests, 3 modes, thresholds ok                                    ok
mode     collect   load average (seed 1234)   stage 8x4 (32 chips, chunk 5120)
run dir  generated/fdc_model/LOG_2026_12_22_07_50_bh-glx-999-z01u01_d5fc245c609
chips    32/32 from sysfs, asic_id 32/32, kmd = (tray-1)*8 + (asic-1) 32/32
         dev  0-7   bdf 0000:01:00.0-0000:08:00.0  tray 1  asic 1-8  kmd 0-7
         dev  8-15  bdf 0000:41:00.0-0000:48:00.0  tray 2  asic 1-8  kmd 8-15
         dev 16-23  bdf 0000:81:00.0-0000:88:00.0  tray 4  asic 1-8  kmd 24-31
         dev 24-31  bdf 0000:c1:00.0-0000:c8:00.0  tray 3  asic 1-8  kmd 16-23

08:50:03 collect gate (pytest --collect-only -q '<id>')   log collect_gate.log
08:50:14   glm-5.3-l6     collected 1   ok
08:50:22   glm-5.3-l7     collected 1   ok
08:50:31   kimi-k3.1-l1   collected 1   ok
08:50:39   kimi-k3.1-l3   collected 1   ok
08:50:39 collect gate 4/4

08:50:39 load plan (CPU, no device): average = zero bias, seeded random router weight (seed 1234);
         expected max/mean: seed-dependent, CPU estimate (replay of the router)
         bias: state_dict["gate_weights"]["e_score_correction_bias"] overridden before the first MoE head build
         placement: e//epc -> mesh (n//4, n%4), sp_axis 0 (row-major)
  test           E    top-k  experts/chip  rows/chunk  mean rows/chip  expected max/mean  indexer
  GLM-5.3-L6     256  8      8             40,960      1,280           1.07               natural/random init
  GLM-5.3-L7     256  8      8             40,960      1,280           1.07               injected, even
  Kimi-K3.1-L1   896  16     28            81,920      2,560           1.06               none
  Kimi-K3.1-L3   896  16     28            81,920      2,560           1.06               natural/random init
  prefix (synthesized seeded random KV + index-K prefix, no prefill; chunk starts at prefix_tokens; cache 532,480 rows):
  GLM-5.3-L6     prefix_tokens 527,360 >= GLM-5.3 cutoff 168,960 (165 x 1024): indexer dispatch path on
  GLM-5.3-L7     prefix_tokens 527,360; shared layer: dispatch path always on
  Kimi-K3.1-L1   no prefix (no indexer)
  Kimi-K3.1-L3   prefix_tokens 527,360 >= Kimi-K3.1 cutoff 256,000: indexer dispatch path on
08:50:41 all expected max/mean <= avg_max_over_mean 1.5
08:50:41 wrote <test>_collect/load_plan.json x4

step                  status  time
glm-5.3-l6:collect    PASS    11 s
glm-5.3-l7:collect    PASS     8 s
kimi-k3.1-l1:collect  PASS     9 s
kimi-k3.1-l3:collect  PASS     8 s
4 PASS, 0 FAIL   39 s
exit 0
```

## 3. smoke, average, 8x4 (default, no args)

```
$ R
fdc_model_runner  host bh-glx-999-z01u01  commit d5fc245c609  2026-12-22 09:00:04 CET
config   tests/fdc/model_tier/config.json  sha256 e3eff9c0cf44  ok
mode     smoke (duration 300 s, timeout 1200 s, determinism_reps 3)
load     average (seed 1234)   stage 8x4 (32 chips, chunk 5120)
run dir  generated/fdc_model/LOG_2026_12_22_08_00_bh-glx-999-z01u01_d5fc245c609
chips    32/32 from sysfs, asic_id 32/32
09:00:38 collect gate 4/4

09:00:38 [1/4] glm-5.3-l6:smoke
09:00:38   reset   tt-smi -glx_reset_auto                                     ok  64 s
09:01:42   pytest  log glm-5.3-l6_smoke/pytest.log
09:01:42   KV prefix  synthesized, seeded random, 527,360 positions; chunk start 527,360 (no prefix prefill)
09:02:40   chip map 32/32 mesh chips = stage size, joined on bdf               ok
09:02:40   warm-up (eager) + trace capture                                    ok
09:02:52   iter 0 start = first replay (duration_s clock starts)
09:02:52   iter 0  PCC -  (prefix: no CPU reference; bit-exact only)
09:02:57   reps 1-3 bit-exact vs iter 0                                       ok
09:02:57   load    iter 0 max/mean 1.07 (plan 1.07) <= 1.5                    ok
                   indexer max/min 1.02 (info only, no threshold)
09:07:42   loop    302 s since iter 0 start, 118 iterations, 117/117 bit-exact vs iter 0
09:07:46   PASS    7m08s
09:07:46 [2/4] glm-5.3-l7:smoke
09:07:46   reset   ok  63 s
09:08:49   KV prefix  synthesized, seeded random, 527,360 positions; chunk start 527,360
09:10:04   iter 0  PCC -   reps 1-3 bit-exact   load max/mean 1.08 (plan 1.07)   ok
09:14:56   loop    301 s since iter 0 start (09:09:55), 122 iterations, 121/121 bit-exact
09:15:00   PASS    7m14s
09:15:00 [3/4] kimi-k3.1-l1:smoke
09:15:00   reset   ok  65 s
09:17:38   iter 0  PCC 0.9991   reps 1-3 bit-exact   load max/mean 1.06 (plan 1.06)   ok
09:22:32   loop    302 s since iter 0 start (09:17:30), 97 iterations, 96/96 bit-exact
09:22:36   PASS    7m36s
09:22:36 [4/4] kimi-k3.1-l3:smoke
09:22:36   reset   ok  64 s
09:23:40   KV prefix  synthesized, seeded random, 527,360 positions; chunk start 527,360 (no prefix prefill)
09:25:40   iter 0  PCC -   reps 1-3 bit-exact   load max/mean 1.05 (plan 1.06)   ok
09:30:23   loop    303 s since iter 0 start (09:25:20), 75 iterations, 74/74 bit-exact
09:30:27   PASS    7m51s

step                  status  iter  PCC     bit-exact  load (max/mean)  time
glm-5.3-l6:smoke      PASS     118  -       117/117    1.07             7m08s
glm-5.3-l7:smoke      PASS     122  -       121/121    1.08             7m14s
kimi-k3.1-l1:smoke    PASS      97  0.9991  96/96      1.06             7m36s
kimi-k3.1-l3:smoke    PASS      75  -       74/74      1.05             7m51s
4 PASS, 0 WARN, 0 FAIL, 0 HANG   30m23s   status.json written
exit 0
```

## 4. smoke, hot-chip `--hot-chip 0,0`

```
$ R --load hot-chip --hot-chip 0,0
fdc_model_runner  host bh-glx-999-z01u01  commit d5fc245c609  2026-12-22 10:30:04 CET
mode     smoke   stage 8x4 (32 chips, chunk 5120)
load     hot-chip mesh (0,0), bias 2.0 on its experts, 0 elsewhere
         expected (8x4 descriptor pins mesh (0,0) to tray 1 asic 1):
         dev 0  bdf 0000:01:00.0  tray 1  asic 1  asic_id 0xf2a74de452e6b438  kmd 0
         hot experts: GLM-5.3 0-7 (8 of 256), Kimi-K3.1 0-27 (28 of 896)
         placement: e//epc -> mesh (n//4, n%4), sp_axis 0
run dir  generated/fdc_model/LOG_2026_12_22_09_30_bh-glx-999-z01u01_d5fc245c609
chips    32/32 from sysfs
10:30:41 collect gate 4/4

10:30:41 [1/4] glm-5.3-l6:smoke
10:30:41   reset   tt-smi -glx_reset_auto   ok  66 s
10:31:52   chip map 32/32; mesh (0,0) = dev 0 bdf 0000:01:00.0 tray 1 asic 1 asic_id 0xf2a74de452e6b438 kmd 0   matches
10:31:52   KV prefix  synthesized, seeded random, 527,360 positions; hot chip's index-K rows marked
10:32:50   iter 0 start (duration_s clock starts)
10:32:58   iter 0  PCC -   reps 1-3 bit-exact                                    ok
10:32:58   load    MoE: experts 0-7, 40,960 / 40,960 rows on mesh (0,0), share 1.000 (each expert 5120 = capacity)
                   indexer (crafted inputs): share 0.970 < hot_share_min 0.99       MISS
10:37:53   loop    303 s since iter 0 start, 88 iterations, 87/87 bit-exact (slower: one chip computes every expert row)
10:37:57   WARN    load: indexer hot share 0.970 < 0.99   7m16s
10:37:57 [2/4] glm-5.3-l7:smoke
10:37:57   reset   ok  65 s
10:39:02   KV prefix  synthesized, seeded random, 527,360 positions; chunk start 527,360
10:40:14   iter 0  PCC -   reps 1-3 bit-exact
10:40:14   load    MoE experts 0-7 share 1.000; indexer (injected picks) share 1.000  ok
10:45:08   loop    302 s since iter 0 start (10:40:06), 91 iterations, 90/90 bit-exact
10:45:12   PASS    7m15s
10:45:12 [3/4] kimi-k3.1-l1:smoke
10:45:12   reset   ok  67 s
10:47:58   iter 0  PCC 0.9990   reps 1-3 bit-exact
10:47:58   load    MoE experts 0-27, 81,920 / 81,920 rows on mesh (0,0), share 1.000
                   (busiest expert 3,012 / 5,120); no indexer                        ok
10:52:54   loop    304 s since iter 0 start (10:47:50), 64 iterations, 63/63 bit-exact
10:52:58   PASS    7m46s
10:52:58 [4/4] kimi-k3.1-l3:smoke
10:52:58   reset   ok  66 s
10:54:04   KV prefix  synthesized, seeded random, 527,360 positions; chunk start 527,360
10:56:30   iter 0  PCC -   reps 1-3 bit-exact
10:56:30   load    MoE experts 0-27 share 1.000; indexer (crafted inputs) share 0.996   ok
11:01:15   loop    305 s since iter 0 start (10:56:10), 52 iterations, 51/51 bit-exact
11:01:19   PASS    8m21s

step                  status  iter  PCC     bit-exact  MoE share  idx share  time
glm-5.3-l6:smoke      WARN      88  -       87/87      1.000      0.970      7m16s
glm-5.3-l7:smoke      PASS      91  -       90/90      1.000      1.000      7m15s
kimi-k3.1-l1:smoke    PASS      64  0.9990  63/63      1.000      -          7m46s
kimi-k3.1-l3:smoke    PASS      52  -       51/51      1.000      0.996      8m21s
hot chip: mesh (0,0) dev 0 bdf 0000:01:00.0 tray 1 asic 1 asic_id 0xf2a74de452e6b438 kmd 0
3 PASS, 1 WARN, 0 FAIL, 0 HANG   31m15s
exit 0
```

- Load miss only -> WARN, exit 0.
- Crafted indexer steering is proven on CPU only.

## 5. smoke, hot-ubb `--hot-ubb 2` on 8x4

U2 = mesh rows 0-3, cols 2-3. The runner never assumes the tray: it reads it from the chip map. On this galaxy U2 is
tray 3; on another galaxy it can be tray 2.

```
$ R --load hot-ubb --hot-ubb 2
fdc_model_runner  host bh-glx-999-z01u01  commit d5fc245c609  2026-12-22 11:20:03 CET
mode     smoke   stage 8x4 (32 chips, chunk 5120)
load     hot-ubb U2 = mesh rows 0-3, cols 2-3 (block chips n 2,3,6,7,10,11,14,15), bias 2.0 on its experts
         placement: e//epc -> mesh (n//4, n%4), sp_axis 0
         hot experts: GLM-5.3 16-31, 48-63, 80-95, 112-127 (64 of 256);
                      Kimi-K3.1 56-111, 168-223, 280-335, 392-447 (224 of 896)
         indexer: all picks from KV on U2's 8 chips (GLM-5.3-L7 injected; GLM-5.3-L6, Kimi-K3.1-L3 crafted,
                  hot-ubb steering not yet proven on CPU)
run dir  generated/fdc_model/LOG_2026_12_22_10_20_bh-glx-999-z01u01_d5fc245c609
chips    32/32 from sysfs
11:20:39 collect gate 4/4

11:20:39 [1/4] glm-5.3-l6:smoke
11:20:39   reset   tt-smi -glx_reset_auto   ok  65 s
11:21:50   chip map 32/32; U2 = tray 3, asic 1-8, kmd 16-23 (8/8 chips agree)   tray read from the galaxy, not assumed
11:22:47   iter 0 start (duration_s clock starts)
11:22:55   iter 0  PCC -   reps 1-3 bit-exact                       ok
11:22:55   load    MoE: 40,960 / 40,960 rows on U2, share 1.000; per chip max/mean 1.02
                   indexer (crafted inputs): share 0.994 >= 0.99                       ok
```

Per-chip share inside U2, GLM-5.3-L6, iteration 0 (written to `glm-5.3-l6_smoke/load.json`):

```
mesh   dev  bdf           tray  asic  asic_id             kmd  experts   rows   share
(0,2)  28   0000:c5:00.0  3     5     0x1818e811892f902b  20   16-23     5,079  0.124
(1,2)  29   0000:c6:00.0  3     6     0x73ab48767734d7c1  21   48-55     5,202  0.127
(2,2)  30   0000:c7:00.0  3     7     0xdae445508201e2bd  22   80-87     5,038  0.123
(3,2)  31   0000:c8:00.0  3     8     0x309d6b79965eda32  23   112-119   5,161  0.126
(0,3)  24   0000:c1:00.0  3     1     0x0c5c7fd0a6a3a450  16   24-31     5,120  0.125
(1,3)  25   0000:c2:00.0  3     2     0xdda1494c73cf256d  17   56-63     4,997  0.122
(2,3)  26   0000:c3:00.0  3     3     0xdb5b5fab8f4d3e27  18   88-95     5,243  0.128
(3,3)  27   0000:c4:00.0  3     4     0xc7fde805ec99108d  19   120-127   5,120  0.125
U2 total                                                                40,960  1.000   max/mean 1.02
other 24 chips                                                               0  0.000
```

- Experts follow the random-init placement rule for `sp_axis` 0: mesh (r,c) holds block chip n = 4r + c, experts
  8n..8n+7 (milestone 5 confirms it on device).
- Indexer picks count by KV owner (8x4: mesh (r,c) holds KV stripe r*4 + c of each chunk), not by expert placement: 0.994
  of GLM-5.3-L6 picks came from KV on U2's 8 chips.

```
11:27:49   loop    302 s since iter 0 start, 109 iterations, 108/108 bit-exact
11:27:53   PASS    7m14s
...        glm-5.3-l7:smoke    PASS   U2 share 1.000, per chip max/mean 1.03; indexer (injected) share 1.000
...        kimi-k3.1-l1:smoke  PASS   U2 share 1.000, 81,920 rows, ~10,240 per chip, max/mean 1.02; no indexer
...        kimi-k3.1-l3:smoke  PASS   U2 share 1.000, per chip max/mean 1.04; indexer (crafted) share 0.992

step                  status  iter  PCC     bit-exact  MoE U2 share  idx U2 share  max/mean in U2  time
glm-5.3-l6:smoke      PASS     109  -       108/108    1.000         0.994         1.02            7m14s
glm-5.3-l7:smoke      PASS     112  -       111/111    1.000         1.000         1.03            7m19s
kimi-k3.1-l1:smoke    PASS      88  0.9991  87/87      1.000         -             1.02            7m47s
kimi-k3.1-l3:smoke    PASS      69  -       68/68      1.000         0.992         1.04            8m12s
hot UBB: U2 = tray 3 (dev 24-31, bdf 0000:c1:00.0-0000:c8:00.0, kmd 16-23)
4 PASS, 0 WARN, 0 FAIL, 0 HANG   31m08s
exit 0
```

## 6. soak, average, 60 min

A full soak is 4 x 3600 s (worst case 4 x 4800 s), so each test gets its own sbatch job (galaxy-sbatch, every job
with `--exclude=bh-glx-110-a01u02`), one run dir each. The 4 jobs ran back to back on the same galaxy:

```
job  command                          run dir (generated/fdc_model/...)                        result
1    R --only glm-5.3-l6:soak         LOG_2026_12_22_12_00_bh-glx-999-z01u01_d5fc245c609       PASS  exit 0
2    R --only glm-5.3-l7:soak         LOG_2026_12_22_13_03_bh-glx-999-z01u01_d5fc245c609       PASS  exit 0
3    R --only kimi-k3.1-l1:soak       LOG_2026_12_22_14_06_bh-glx-999-z01u01_d5fc245c609       HANG  exit 1
4    R --only kimi-k3.1-l3:soak       LOG_2026_12_22_14_58_bh-glx-999-z01u01_d5fc245c609       PASS  exit 0
```

Job 3 output:

```
$ R --only kimi-k3.1-l1:soak
fdc_model_runner  host bh-glx-999-z01u01  commit d5fc245c609  2026-12-22 15:06:02 CET
mode     soak (duration 3600 s, timeout 4800 s, hang_secs 300)
load     average (seed 1234)   stage 8x4 (32 chips, chunk 5120)
run dir  generated/fdc_model/LOG_2026_12_22_14_06_bh-glx-999-z01u01_d5fc245c609
chips    32/32 from sysfs
15:06:12 collect gate 1/1

15:06:12 [1/1] kimi-k3.1-l1:soak
15:06:12   reset   tt-smi -glx_reset_auto   ok  66 s
15:08:10   warm-up (eager) + trace capture   ok
15:08:22   iter 0 start = first replay (duration_s clock starts)
15:08:30   iter 0  PCC 0.9991   load max/mean 1.06   ok
15:18:22   10 min   iterations  193   bit-exact 192/192 vs iter 0
15:28:22   20 min   iterations  387   bit-exact 386/386
15:38:22   30 min   iterations  580   bit-exact 579/579
15:48:22   40 min   iterations  774   bit-exact 773/773
15:50:30   iter 813 started; no dispatch progress
15:55:30   dispatch timeout 300 s (hang_secs) -> tt-triage
15:57:00   triage  kimi-k3.1-l1_soak/crash_triage.csv  (non-empty: 1 chip stuck)
15:57:00   hung    dev 19  bdf 0000:84:00.0  tray 4  asic 4  asic_id 0xd23f0824128b2f33  kmd 27  mesh (4,3)
15:57:05   kill -9 pytest
15:57:05   HANG    dispatch timeout at iteration 813   50m53s
           load    last finished iter (812) max/mean 1.06   ok

step                  status  iter  PCC     bit-exact  load (0 / last)  time
kimi-k3.1-l1:soak     HANG     813  0.9991  812/812    1.06 / 1.06      50m53s
HANG kimi-k3.1-l1:soak: dev 19 bdf 0000:84:00.0 tray 4 asic 4 asic_id 0xd23f0824128b2f33 kmd 27 mesh (4,3)
     triage generated/fdc_model/LOG_2026_12_22_14_06_bh-glx-999-z01u01_d5fc245c609/kimi-k3.1-l1_soak/crash_triage.csv
0 PASS, 0 WARN, 0 FAIL, 1 HANG   51m03s
exit 1
```

Had the triage CSV been empty or missing, the step would be FAIL, reason `timeout, no triage data`.
A PASS soak job (job 1, abbreviated):

```
13:02:47   iter 0 start
13:02:55   iter 0  PCC -  (GLM-5.3-L6, prefix)   load max/mean 1.07   ok
13:12:47   10 min   iterations  241   bit-exact 240/240
  ...
14:02:47   60 min   iterations 1445   bit-exact 1444/1444
14:02:58   load    last iter (1444) max/mean 1.07   ok
14:03:01   PASS    62m21s
exit 0
```

The HANG step in job 3's `status.json` (`metrics.iterations` = 813 finished iterations 0-812, so 812 bit-exact
comparisons; iteration 0 is the reference; the load check ran on iteration 0 and the last finished one):

```json
{
  "key": "kimi-k3.1-l1:soak",
  "status": "HANG",
  "reason": "dispatch timeout 300 s at iteration 813; triage CSV non-empty",
  "details": ["dev 19 bdf 0000:84:00.0 tray 4 asic 4 asic_id 0xd23f0824128b2f33 kmd 27 mesh (4,3): hung"],
  "log": "kimi-k3.1-l1_soak/pytest.log",
  "start": 1797948372.0,
  "end": 1797951425.0,
  "devices": [
    {"dev": 19, "bdf": "0000:84:00.0", "tray": 4, "asic": 4, "asic_id": "0xd23f0824128b2f33", "kmd": 27,
     "mesh": [4, 3], "hung": true}
  ],
  "fallbacks": [],
  "metrics": {"iterations": 813, "duration_s": 2528.0, "pcc": 0.9991, "deterministic": true,
              "load_check": {"result": "ok", "max_over_mean": 1.06, "limit": 1.5}}
}
```

## 7. 4x4 example

`chips[]` stays the 32-chip host snapshot; the step's chip map names the 16 mesh chips.

```
$ R --stage 4x4 --half top --load hot-ubb --hot-ubb 1
fdc_model_runner  host bh-glx-999-z01u01  commit d5fc245c609  2026-12-22 17:20:04 CET
mode     smoke   stage 4x4 half top: 16 chips, chunk 2560, [LINE, RING] mesh
         TT_VISIBLE_DEVICES "0,4,28,24,1,5,29,25,2,6,30,26,3,7,31,27" = rank 0 (top, 8x4 rows 0-3) of
           <run dir>/pipeline_prefill_request_intragalaxy_2rank_4x4.bh-glx-999-z01u01.yaml
           (gen_pipeline_binding.py --layout 4x4 --out <run dir>; nothing written under models/)
           = dev 0-7 (tray 1, kmd 0-7) + dev 24-31 (tray 3, kmd 16-23)
         TT_MESH_GRAPH_DESC_PATH .../topology_configuration/single_4x4_sp1_mgd.textproto
load     hot-ubb U1 = 4x4 mesh cols 2-3 (block chips n 2,3,6,7,10,11,14,15), bias 2.0 on its experts
         placement: e//epc -> mesh (n//4, n%4), sp_axis 0 (row-major)
         KV stripes: mesh (r,c) -> stripe r*4 + c
         experts per chip: GLM-5.3 16, Kimi-K3.1 56
         hot experts: GLM-5.3 32-63, 96-127, 160-191, 224-255 (128 of 256);
                      Kimi-K3.1 112-223, 336-447, 560-671, 784-895 (448 of 896)
run dir  generated/fdc_model/LOG_2026_12_22_16_20_bh-glx-999-z01u01_d5fc245c609
chips    32/32 from sysfs
17:20:37 collect gate 4/4
17:21:45 chip map 16/16 = stage size; U1 = tray 3, asic 1-8, kmd 16-23 (8/8 chips agree; joined on bdf, not on the
         test's device ids)

step                  status  iter  PCC     bit-exact  U1 rows / chunk  MoE U1 share  idx U1 share  max/mean in U1  time
glm-5.3-l6:smoke      PASS     164  -       163/163    20,480           1.000         0.993         1.04            6m48s
glm-5.3-l7:smoke      PASS     170  -       169/169    20,480           1.000         1.000         1.05            6m45s
kimi-k3.1-l1:smoke    PASS     131  0.9991  130/130    40,960           1.000         -             1.03            7m02s
kimi-k3.1-l3:smoke    PASS     102  -       101/101    40,960           1.000         0.991         1.06            7m20s
synthesized KV prefix, indexer dispatch path on: glm-5.3-l6 / glm-5.3-l7 / kimi-k3.1-l3 chunk start 527,360
(= 206 chunks of 2560); cache 532,480 rows
4 PASS, 0 WARN, 0 FAIL, 0 HANG   28m28s
exit 0
```

`--load hot-chip` on 4x4 works the same way, but the physical chip behind mesh (0,0) is read from the chip map: the
tray 1 asic 1 pin holds on 8x4 only.

## 7a. sub-torus, physical hot chip

```
$ R --stage 4x4-subtorus --load hot-chip --hot-asic 3,7
fdc_model_runner  host bh-glx-999-z01u01  commit d5fc245c609  2026-12-22 18:00:03 CET
mode     smoke   stage 4x4-subtorus: 16 chips, chunk 2560, [RING, RING] mesh
         TT_VISIBLE_DEVICES "2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31" (SUBTORUS_4X4_ENV)
         TT_MESH_GRAPH_DESC_PATH .../single_bh_galaxy_subtorus_xy4_graph_descriptor.textproto
load     hot-chip, physical: tray 3 asic 7 -> resolved in the test from its chip map
         placement: e//epc -> mesh (n//4, n%4), sp_axis 0 (row-major, set by the test)
18:01:12 chip map 16/16 = stage size; tray 3 asic 7 = dev 30 bdf 0000:c7:00.0 = mesh (1,2)   resolved
         hot experts: GLM-5.3 96-111 (n = 6); Kimi-K3.1 336-391
...
4 PASS, 0 WARN, 0 FAIL, 0 HANG
```

- `status.json` `load`: `"hot_from": "physical", "hot_asic": [3, 7], "hot_mesh": [[1, 2]]`.
- `--hot-ubb` is refused on the sub-torus (no whole UBB in it); use `--hot-tray`.

## 8. Run dir tree

Hot-chip smoke run (section 4) and soak job 3 (section 6):

```
generated/fdc_model/LOG_2026_12_22_09_30_bh-glx-999-z01u01_d5fc245c609/
├── status.json                 atomic rewrite after every change
├── collect_gate.log            pytest --collect-only of every selected id
├── glm-5.3-l6_smoke/
│   ├── pytest.log
│   └── load.json               requested vs achieved per chip
├── glm-5.3-l7_smoke/
│   ├── pytest.log
│   └── load.json
├── kimi-k3.1-l1_smoke/
│   ├── pytest.log
│   └── load.json
└── kimi-k3.1-l3_smoke/
    ├── pytest.log
    └── load.json

generated/fdc_model/LOG_2026_12_22_14_06_bh-glx-999-z01u01_d5fc245c609/
├── status.json
├── collect_gate.log
└── kimi-k3.1-l1_soak/
    ├── pytest.log
    ├── load.json               iteration 0 and last finished iteration
    └── crash_triage.csv        HANG only; non-empty
```

A `--mode collect` run has `collect_gate.log` at the top and `<test>_collect/` dirs with `pytest.log` (collect
output) and `load_plan.json` (plan only, no `achieved`). Device steps write `<test>_<mode>/load.json`.

## 9. status.json: hot-chip smoke run (section 4)

`chips[]` has 32 entries; 3 are shown here to keep the block short. Key order follows `tests/didt/runner/status.py`;
`load` is the model-tier block. `half` is written only for `--stage 4x4`. Indexer tests carry no `pcc` (no CPU
reference with a prefix): the field is left out.

```json
{
  "tool": "fdc_model_runner",
  "host": "bh-glx-999-z01u01",
  "run": "LOG_2026_12_22_09_30_bh-glx-999-z01u01_d5fc245c609",
  "mode": "smoke",
  "commit": "d5fc245c609",
  "run_dir": "generated/fdc_model/LOG_2026_12_22_09_30_bh-glx-999-z01u01_d5fc245c609",
  "config": {
    "path": "tests/fdc/model_tier/config.json",
    "sha256": "e3eff9c0cf44dd3f89e7d15f17362f25244caf9c4dabb4817253edc618187993"
  },
  "chips": [
    {"dev": 0, "bdf": "0000:01:00.0", "tray": 1, "asic": 1, "asic_id": "0xf2a74de452e6b438", "kmd": 0},
    {"dev": 1, "bdf": "0000:02:00.0", "tray": 1, "asic": 2, "asic_id": "0x6513270e269e0d37", "kmd": 1},
    {"dev": 2, "bdf": "0000:03:00.0", "tray": 1, "asic": 3, "asic_id": "0xcdcc69292f45e678", "kmd": 2}
  ],
  "load": {"pattern": "hot-chip", "hot_from": "mesh", "hot_chip": [0, 0], "hot_mesh": [[0, 0]], "stage": "8x4", "sp_axis": 0,
           "placement": "e//epc -> mesh (n//4, n%4), sp_axis 0"},
  "current": null,
  "steps": [
    {
      "key": "glm-5.3-l6:smoke",
      "status": "WARN",
      "reason": "load: indexer hot share 0.970 < hot_share_min 0.99",
      "details": ["hot chip mesh (0,0) dev 0 bdf 0000:01:00.0 tray 1 asic 1 asic_id 0xf2a74de452e6b438 kmd 0: indexer share 0.970, MoE share 1.000"],
      "log": "glm-5.3-l6_smoke/pytest.log",
      "start": 1797931841.0,
      "end": 1797932277.0,
      "devices": [],
      "fallbacks": [],
      "metrics": {"iterations": 88, "duration_s": 302.8, "deterministic": true,
                  "load_check": {"result": "miss", "moe_hot_share": 1.0, "idx_hot_share": 0.97, "limit": 0.99}}
    },
    {"key": "glm-5.3-l7:smoke", "status": "PASS", "reason": "", "details": [], "log": "glm-5.3-l7_smoke/pytest.log",
     "start": 1797932277.0, "end": 1797932712.0, "devices": [], "fallbacks": [],
     "metrics": {"iterations": 91, "duration_s": 301.9, "deterministic": true, "load_check": {"result": "ok", "moe_hot_share": 1.0, "idx_hot_share": 1.0, "limit": 0.99}}},
    {"key": "kimi-k3.1-l1:smoke", "status": "PASS", "reason": "", "details": [], "log": "kimi-k3.1-l1_smoke/pytest.log",
     "start": 1797932712.0, "end": 1797933178.0, "devices": [], "fallbacks": [],
     "metrics": {"iterations": 64, "duration_s": 303.6, "pcc": 0.999, "deterministic": true, "load_check": {"result": "ok", "moe_hot_share": 1.0, "limit": 0.99}}},
    {"key": "kimi-k3.1-l3:smoke", "status": "PASS", "reason": "", "details": [], "log": "kimi-k3.1-l3_smoke/pytest.log",
     "start": 1797933178.0, "end": 1797933679.0, "devices": [], "fallbacks": [],
     "metrics": {"iterations": 52, "duration_s": 304.7, "deterministic": true, "load_check": {"result": "ok", "moe_hot_share": 1.0, "idx_hot_share": 0.996, "limit": 0.99}}}
  ]
}
```

Kimi-K3.1-L1 has no indexer, so `idx_hot_share` is left out, not written as 0.

## 10. load.json: `glm-5.3-l6:smoke`, hot-chip run

Per-chip rows list only chips with a requested or achieved share; the other chips are summed in `rest`.

```json
{
  "step": "glm-5.3-l6:smoke",
  "pattern": "hot-chip",
  "stage": "8x4",
  "mesh_shape": [8, 4],
  "chunk": 5120,
  "experts": 256,
  "top_k": 8,
  "experts_per_chip": 8,
  "sp_axis": 0,
  "placement": "e//epc -> mesh (n//4, n%4), sp_axis 0",
  "prefix_tokens": 527360,
  "kv_cache_rows": 532480,
  "bias": {"hot": 2.0, "cold": 0.0, "hot_experts": [[0, 7]]},
  "indexer": "crafted",
  "hot_chips": [
    {"mesh": [0, 0], "dev": 0, "bdf": "0000:01:00.0", "tray": 1, "asic": 1, "asic_id": "0xf2a74de452e6b438", "kmd": 0}
  ],
  "requested": {"moe_hot_share": 1.0, "idx_hot_share": 1.0},
  "achieved": [
    {
      "iteration": 0,
      "moe_rows": 40960,
      "moe_hot_share": 1.0,
      "idx_hot_share": 0.97,
      "per_chip": [
        {"mesh": [0, 0], "dev": 0, "bdf": "0000:01:00.0", "tray": 1, "asic": 1, "asic_id": "0xf2a74de452e6b438",
         "kmd": 0, "moe_rows": 40960, "idx_share": 0.97},
        {"mesh": [1, 0], "dev": 1, "bdf": "0000:02:00.0", "tray": 1, "asic": 2, "asic_id": "0x6513270e269e0d37",
         "kmd": 1, "moe_rows": 0, "idx_share": 0.011},
        {"mesh": [0, 1], "dev": 4, "bdf": "0000:05:00.0", "tray": 1, "asic": 5, "asic_id": "0x5be0a1c3f7d29e64",
         "kmd": 4, "moe_rows": 0, "idx_share": 0.008}
      ],
      "rest": {"chips": 29, "moe_rows": 0, "idx_share": 0.011}
    }
  ],
  "check": {"result": "miss", "limit": 0.99, "failed": ["idx_hot_share"]}
}
```

Shares sum to 1.000.

## 11. Results table (terminal summary / results page)

One galaxy, stage 8x4, runs of sections 2-6 (soak = 4 jobs). `-` = not run.

```
bh-glx-999-z01u01  commit d5fc245c609  2026-12-22 (CET)
             |  collect                    |  smoke                       |  soak
test         |  average  hot-chip  hot-ubb |  average  hot-chip   hot-ubb |  average          hot-chip  hot-ubb
-------------+-----------------------------+------------------------------+--------------------------------------
GLM-5.3-L6   |  PASS     -         -       |  PASS     WARN .970  PASS    |  PASS             -         -
GLM-5.3-L7   |  PASS     -         -       |  PASS     PASS       PASS    |  PASS             -         -
Kimi-K3.1-L1 |  PASS     -         -       |  PASS     PASS       PASS    |  HANG dev19 T4A4  -         -
Kimi-K3.1-L3 |  PASS     -         -       |  PASS     PASS       PASS    |  PASS             -         -

hot-chip = mesh (0,0) dev 0 bdf 0000:01:00.0 tray 1 asic 1 asic_id 0xf2a74de452e6b438 kmd 0
hot-ubb  = U2, tray 3 on this galaxy (dev 24-31, bdf 0000:c1:00.0-0000:c8:00.0, kmd 16-23)
WARN .970        GLM-5.3-L6 smoke hot-chip: indexer hot share 0.970 < 0.99
HANG dev19 T4A4  Kimi-K3.1-L1 soak average: dev 19 bdf 0000:84:00.0 tray 4 asic 4 asic_id 0xd23f0824128b2f33 kmd 27 mesh (4,3)
```

The results page (a new page) shows the same cells; a HANG/FAIL/WARN cell links to the step's `pytest.log` and, for HANG, its
`crash_triage.csv`.

## Numbers used, for cross-checking

| item | 8x4 | 4x4 (tray half; sub-torus same unless noted) |
|---|---|---|
| chips[] (host snapshot) / step chip map | 32 / 32 | 32 / 16 |
| chunk | 5120 | 2560 |
| experts per chip GLM-5.3 / Kimi-K3.1 | 8 / 28 | 16 / 56 |
| routed rows per chunk GLM-5.3 (x8) / Kimi-K3.1 (x16) | 40,960 / 81,920 | 20,480 / 40,960 |
| hot-chip mesh (0,0) experts | GLM-5.3 0-7, Kimi-K3.1 0-27 | GLM-5.3 0-15, Kimi-K3.1 0-55 |
| placement (random init) | `sp_axis` 0: e//epc -> mesh (n//4, n%4), row-major | same: tray half and sub-torus `sp_axis` 0, row-major |
| hot-ubb experts | U2: GLM-5.3 16-31, 48-63, 80-95, 112-127; Kimi-K3.1 56-111, 168-223, 280-335, 392-447 | U1: GLM-5.3 32-63, 96-127, 160-191, 224-255; Kimi-K3.1 112-223, 336-447, 560-671, 784-895 |
| chunk start = `prefix_tokens` (synthesized KV prefix) GLM-5.3-L6, GLM-5.3-L7, Kimi-K3.1-L3 | 527,360 = 103 chunks | 527,360 = 206 chunks |
| KV cache rows (`kv_cache_rows`) | 532,480 | 532,480 |
| indexer dispatch cutoff GLM-5.3 / Kimi-K3.1 | 168,960 / 256,000 | same |
| durations (config defaults) | smoke 300 s, soak 3600 s | same |
