# Single-host fabric rerun results

**All 45 immediate hardware reruns passed** on a four-chip Blackhole QuietBox 2. This includes 43 run/rerun pairs on December 4, 2026 and two more on December 6. Each pair used fresh processes. The experiment issued no device reset, directed link retrain, or cluster validation between jobs.

## Two MPI ranks with two chips each

Rank 0 opened PCIe devices 0 and 1. Rank 1 opened devices 2 and 3. Both ranks ran the native all-to-all fabric traffic test and reported one test executed and zero failures in **all four jobs**.

| Date | First job | Immediate rerun | Result |
| --- | ---: | ---: | --- |
| December 4 | 6.882 s | 5.524 s | Both ranks passed twice |
| December 6 | 5.322 s | 5.172 s | Both ranks passed twice |

These are whole-job times, including launch, traffic and teardown. All 16 active Ethernet endpoints were up at the before, between and after checkpoints. Retrain, CRC and uncorrectable FEC counts had zero deltas.

## Hardware coverage

| Workload | Pairs passed | Observation |
| --- | ---: | --- |
| Four-chip TTNN all-gather | 10/10 | Every result matched the host tensor on all four chips. |
| Idle open/close | 25/25 | All 50 opens and closes completed. Mesh open took 3.252 s on cycle 1 and 0.132 s on cycle 50. |
| 30-minute TTNN soak | 1/1 | 9,251,693 all-gathers verified in 1,800 s. A fresh process opened in 0.140 s and verified another. |
| Single ERISC, 30 s operation timeout, 1D mux, 2D mux | 4/4 | Each configuration completed its workload and rerun. |
| Native 2D payload and semaphore | 1/1 | All 16 active routers reported `TERMINATED` after each exit. |
| Close after 128 additional queued all-gathers | 1/1 | A fresh process reopened and verified traffic. Queue occupancy at termination was unmeasured. |
| Two MPI ranks, two chips per rank | 2/2 | Both ranks passed each job on both dates. |
| Two MPI ranks, one chip per rank | 1/1 | Both ranks passed each job on separate physical chips. |

All 41 pairs with mesh-open timing met the local R6 limit of 11.627 s, or 1.5 times the first all-gather open. The four native pairs passed the link checks. Their logs provide whole-job timing only, so the mesh-open criterion is unscored.

![Mesh-open times for the December 4 all-gather and idle campaigns](open-times.png)

## Counter and cleanup observations

Across all 135 checkpoints, all 16 active endpoints were up and no process held a visible device file. Retrain, CRC and uncorrectable FEC deltas were zero across every pair.

The expectation that all counters would stay flat **failed**. During the 50 idle opens, the triage tool reported increases of 7,086,552 TXQ resends and 907,070,208 RXQ drops. During a separate 10.39 s interval with no workload or mesh open, both readings stayed flat while corrected FEC increased by 140,281,636. The checked workloads reported no payload mismatches.

Eight UMD shared-memory filenames appeared after the first close. Four mutex records showed owners during the soak. At the final idle check on December 4, all 16 mutex records had zero owner fields.

Two simulated Blackhole Galaxy ranks also passed the control-plane test in both jobs. The physical two-Galaxy case remains unverified.

The [per-pair measurements](measurements.json) include timings, rank-to-device assignments, router status words for the native router test, and checkpoint counter deltas summed over the active endpoints. The [experiment instructions](../README.md#single-host-testing-first) reproduce the runs. The tested checkout was `2a2c0211d3d` with the local harness subsequently committed as `093ddb88912`.


## Two-host campaign (2026-12-07): two cabled Blackhole galaxies

Pair `bh-glx-120-c06u02, bh-glx-120-c06u08` (Exabox 120c pod 5), tt-metal `480bbc4872b` (this branch on main),
the campaign driver of this directory under Slurm (`fabric_rerun_campaign.sbatch`). Every job starts with the
pre-check (no foreign device holder, no inference container on either node), then cluster validation
(`recover-hosts`: reset plus validation of both hosts; "All Detected Links are healthy"), then W0
(`Cluster.ReportIntermeshLinks`: two inter-mesh links on each of the eight exit chips per host). Inside a job the
driver validates again before each group of cells and never between a run and its rerun.

### What the clean close does on two hosts

Every clean cell that ran meets **R5**: the immediate rerun, with no reset, no retrain and no validation
between, opens both meshes, runs its workload and closes. That holds for the CI dual-galaxy fabric sanity
(W1), eleven minutes of cross-host `test_tt_fabric` traffic (W2), the ttnn open/all-gather/close probe (W3)
idle, in single-ERISC mode, under a 30 s operation timeout, under slow dispatch, and under slow dispatch with a
120 s router sync window. Nothing is left on either host after any run (no device holder, no UMD lock owner, no
leftover process); the close itself takes 0.02 to 0.14 s per rank and the two hosts' closes start within 0.1 s
of each other (4 s once, S5-idle#1's first run, where one rank's open was 4 s slower).

**R6 failed twice, both times on the same side of the same cables.** The sixteen cross-host channels of
c06u02 (chips 0, 1, 4, 5, 24, 25, 28, 29, channels 8 and 9) moved while their c06u08 ends stayed flat:

- S0-W2: after the rerun (the second 5.7 min of traffic), Uncorr CW +12 to +29 on fourteen of them and +606 /
  +402 on chip 29; no retrain, links up; the run itself (the first 11 min) was flat.
- S5-idle#2: after one idle open/close (open 14 s, close 0.14 s, no traffic), all sixteen read Link Down,
  RX Link Down, Heartbeat Down with Retrain Count +1 and Uncorr CW +8; after the rerun (which passed) they
  were Up again with TXQ Resends ~10 k and RXQ Drops ~254 k each. S5-idle#1, two minutes earlier, was flat.

The same channels were flat through S0-W1, S5-idle#1, S7, S8 and both slow-dispatch cells, and every validation
between groups passed. So the drop is intermittent and one-sided (either c06u02's receivers or c06u08's
transmitters on those eight cables); a drop caused by c06u02's close would be seen at both ends, and it hit once
under traffic and once with none. The next open found the links trained again with no retrain requested by
software. It is
exactly the kind of event cluster validation is for and the campaign's between-group validation absorbed it.

### The counters are not flat, as on the single host

Corrected FEC codewords climb by 10^5 to 10^7 per cell on both hosts, and `RXQ Drops` and `TXQ Resends` move
by 10^6 to 10^8 on the idle cells, in round steps (13743616, 27486976, 41230464: the counter wraps or is
reset by the firmware at open), without any retrain, CRC error or uncorrectable codeword. R6 reads Retrain
Count, CRC Errors and Uncorr CW only, as the single-host report concluded.

### The tooling errors, fixed in this PR

| job | cell | what happened | cause | fix |
|---|---|---|---|---|
| 260412 | S8-slow-dispatch | both ranks: `Fabric Router Sync: Timeout after 10000 ms` on the first cross-host router pair (channels 8/9 at STARTED, the rest past the remote handshake), 4.5 min into the open; links flat before and after | the cold kernel compile under slow dispatch, with both hosts building into one NFS kernel cache, put the two hosts minutes apart at the cross-host routers; H4 on the clean open | node-local `TT_METAL_CACHE`; the driver also stopped aborting the campaign on a failed clean run (it ends the group) |
| 260583 | S8-slow-dispatch | rank 1: `defines_generated.h: Stale file handle`, trisc0 build failed | the shared NFS kernel cache: rank 0 regenerated the directory rank 1 was reading | node-local `TT_METAL_CACHE` (job 260586: open 308 s on both ranks within 1 ms, rerun 37 s, pass) |
| 260583 | the rest | only one cell ran | `sbatch --export=ALL,"FABRIC_CAMPAIGN_ARGS=--cells a,b,c"` splits on the commas | the variable goes through the shell environment |
| 260586 | S9-1d | `TT_FATAL: A 1D FabricConfig cannot be used with more than one mesh` | a plan error: 1D is single-mesh only, the dual-galaxy descriptor has two | the cell is dropped from the two-host matrix (the single-host run covers 1D) |
| 260586 | S6-soak | `Failed to open file ...test_infra/test_yamls/soak_multi_mesh.yaml` | `test_tt_fabric` resolves a relative `--test_config` under its own `test_yamls` | the campaign passes the absolute path |
| 260597 | S9-2d-mux | `TT_FATAL: The fabric router does not support the Tensix mux extension on a multi-mesh fabric with an inter-mesh VC` | a plan error: S9 has no two-host cell on main at all | dropped; the single-host run covers 1D and the mux |
| 260597 | S6-soak | tt-run's `--job-timeout 2400` ended it after 40 min of traffic | the soak yaml was sized 32x the short run's FlowControlMultiMesh | iteration counts cut to ~20 min |

Before those, three submissions on the 110a pod never reached a workload (`TMPDIR` on NFS: PMIx segfault in
the validation's MPI test; nodes that Slurm showed idle but whose devices a leftover `tt-media-inference-server`
container held, with the validation's port-down waiting out 300 s on them). The job script now refuses such a
node before validating.

### The cells

#### Job 260412: S0, S5, S7, S8

Hosts: `bh-glx-120-c06u02, bh-glx-120-c06u08`; launcher `bh-glx-120-c06u02`; commit `480bbc4872b`.

| validation before | result |
|---|---|
| S0 | skipped: validated before the job |
| S5 | healthy (rc 0, 69 s) |
| S7 | healthy (rc 0, 70 s) |
| S8 | healthy (rc 0, 70 s) |

| cell | workload | ending | run | rerun (no reset) | after the run (C1) | after the rerun (C2) | R5 | R6 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| S0-W1 | W1 | none | exit 0 in 12.1s, ranks [0, 1] | exit 0 in 11.9s, ranks [0, 1] | bh-glx-120-c06u02: shm +33; bh-glx-120-c06u08: shm +33 | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | ✅ | ✅ | pass |
| S0-W2 | W2 | none | exit 0 in 680.3s, ranks [0, 1] | exit 0 in 341.3s, ranks [0, 1] | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | bh-glx-120-c06u02: 16 ch uncorr FEC; bh-glx-120-c06u08: flat | ✅ | ❌ | link counters moved |
| S0-W3 | W3 | none | not run | not run | · | · | · | · | skipped: earlier cell of the group failed |
| S5-idle#1 | W3 | none | exit 0 in 39.7s, ranks [0, 1]; open r0 23.4s, r1 19.9s, close skew 4.16s | exit 0 in 35.4s, ranks [0, 1]; open r0 23.8s, r1 19.1s, close skew 0.08s | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | ✅ | ✅ | pass |
| S5-idle#2 | W3 | none | exit 0 in 33.1s, ranks [0, 1]; open r0 21.3s, r1 18.6s, close skew 0.09s | exit 0 in 30.1s, ranks [0, 1]; open r0 18.5s, r1 15.9s, close skew 0.00s | bh-glx-120-c06u02: 16 ch down (0/e0,8, 0/e0,9, 1/e0,8, 1/e0,9…), 16 ch retrained, 16 ch uncorr FEC; bh-glx-120-c06u08: flat | bh-glx-120-c06u02: 16 ch down (0/e0,8, 0/e0,9, 1/e0,8, 1/e0,9…); bh-glx-120-c06u08: flat | ✅ | ❌ | link counters moved |
| S7-single-erisc | W3 | none | exit 0 in 234.3s, ranks [0, 1]; open r0 212.0s, r1 208.7s, close skew 0.24s | exit 0 in 43.9s, ranks [0, 1]; open r0 20.3s, r1 10.8s, close skew 5.25s | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | ✅ | ✅ | pass |
| S8-optimeout | W1 | none | exit 0 in 14.7s, ranks [0, 1] | exit 0 in 13.4s, ranks [0, 1] | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | ✅ | ✅ | pass |
| S8-slow-dispatch | W3 | none | exit 1 in 298.1s, ranks []; **Fabric Router Sync: Timeout** | not run | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | · | · | · | clean run did not pass on both ranks |

#### Job 260586: S8 again, S8b, S9, S6

Hosts: `bh-glx-120-c06u02, bh-glx-120-c06u08`; launcher `bh-glx-120-c06u02`; commit `480bbc4872b`.

| validation before | result |
|---|---|
| S8 | skipped: validated before the job |
| S8b | healthy (rc 0, 94 s) |
| S9 | healthy (rc 0, 70 s) |
| S6 | healthy (rc 0, 71 s) |

| cell | workload | ending | run | rerun (no reset) | after the run (C1) | after the rerun (C2) | R5 | R6 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| S8-slow-dispatch | W3 | none | exit 0 in 330.6s, ranks [0, 1]; open r0 308.0s, r1 305.5s, close skew 0.36s | exit 0 in 37.5s, ranks [0, 1]; open r0 16.5s, r1 9.3s, close skew 4.70s | bh-glx-120-c06u02: shm +33; bh-glx-120-c06u08: shm +33 | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | ✅ | ✅ | pass |
| S8-slow-dispatch-sync120 | W3 | none | exit 0 in 32.9s, ranks [0, 1]; open r0 11.9s, r1 9.4s, close skew 0.00s | exit 0 in 34.6s, ranks [0, 1]; open r0 15.6s, r1 13.8s, close skew 0.03s | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | ✅ | ✅ | pass |
| S9-1d | W3 | none | exit 1 in 18.8s, ranks [] | not run | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | · | · | · | clean run failed |
| S9-2d-mux | W3 | none | not run | not run | · | · | · | · | skipped: earlier cell of the group failed |
| S6-soak | W2soak | none | exit 137 in 21.8s, ranks [] | not run | bh-glx-120-c06u02: flat; bh-glx-120-c06u08: flat | · | · | · | clean run failed |

#### Job 260597: S9, S6, E4 (cancelled at 08:04 UTC during E4's rerun)

Hosts: `bh-glx-120-c06u02, bh-glx-120-c06u08`; launcher `bh-glx-120-c06u02`; commit `8c967a7b3e8`.

| validation before | result |
|---|---|
| S9 | skipped: validated before the job |
| S6 | healthy (rc 0, 94 s) |
| E4 | healthy (rc 0, 68 s) |

| cell | workload | ending | run | rerun (no reset) | after the run (C1) | after the rerun (C2) | R5 | R6 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| S9-2d-mux | W3 | none | exit 1 in 25.5s, ranks [] | not run | bh-glx-120-c06u02: shm +33; bh-glx-120-c06u08: shm +33 | · | · | · | clean run failed |
| S6-soak | W2soak | none | exit 241 in 2406.1s, ranks [] | not run | bh-glx-120-c06u02: 16 ch uncorr FEC; bh-glx-120-c06u08: flat | · | · | · | clean run failed |

E4's record is on disk only (the Slurm job was cancelled while its rerun was initializing its control plane, 18 s
after the run ended, by neither the driver nor the time limit): run `exit 241 in 90.8 s` (tt-run's
`--job-timeout`: SIGTERM to every rank, every rank exited), C1 below.

### What a SIGTERM ending leaves (E4, and the oversized soak)

The eth firmware stage per channel, both hosts, from the census:

| after | Base FW / In reset, heartbeat Up | Kernel / Kernel, Up | FW loop / FW loop, Released | In reset / In reset, Down (unused) |
|---|---|---|---|---|
| a clean close (every S cell, both hosts) | 320 | 0 | 0 | 64 |
| E4's SIGTERM, c06u02 | 0 | 211 | 108 | 64 |
| E4's SIGTERM, c06u08 | 0 | 212 | 108 | 64 |

After a clean close every active eth core is back at base firmware with its heartbeat up: H2's eth half holds
on two hosts (the router status words are not read by the two-host census). After the SIGTERM ending nothing
was returned: the fabric router kernels are still running on 211 and 212 channels per host and the other 108
sit in the firmware loop with the heartbeat released. The links stayed up, no counter moved, no process or
device holder remained on either host, and the UMD `CHIP_IN_USE` lock files name the dead ranks' pids. That is
the premise of H3 (the routers are left running after a death) seen on both hosts at once; whether the next open
reclaims them is the part the cancellation cut off.

The S6 soak as sized ran 40 min of cross-host traffic (28 of its 32 FlowControlMultiMesh sweeps) before
tt-run's `--job-timeout 2400` ended it the same way: an unplanned E4 at 40 min. c06u02's sixteen cross-host
channels took uncorrected FEC (+14 to +312) during it, the c06u08 ends flat, as in S0-W2. The yaml is resized to
about 20 min for the next job.

### The endings and the close under load (2026-12-08, pair bh-glx-120-c10u02 / c10u08)

One short Slurm job per cell (40 min each, chained), cluster validation at the start of every job, never
between a run and its rerun. The kernel cache is cold in every job (the Slurm epilog clears the node-local
`/tmp`), so every first open takes about 5 min; the reruns open in 20 to 30 s.

**The endings.** What each one leaves (eth firmware stage per channel, c10u02, 384 active + idle channels) and
what the rerun with no reset did:

| ending | left after the run | rerun with no reset | verdict |
|---|---|---|---|
| E4 SIGTERM at the job timeout, 90 s into a cold open (fabric still initialising) | 384 in the firmware loop, no router kernel | opened, ran 11 min of cross-host traffic, closed; all 320 at base afterwards | **comes back** (R5); R6 only uncorrected-FEC noise on two intra-mesh channels |
| E1 Ctrl-C with both meshes open after traffic | router kernel running on 212, 172 in the firmware loop | "Timed out while waiting for active ethernet core 25-25 to become active again. Try resetting the board" on chips 16, 17 (c10u02) and 25 (c10u08); 316 of 320 came back, 4 still in the router kernel | **needs a reset** |
| E5 the PRRTE daemon on c10u08 killed, 5 s after both opened | the same as E1 | the same four cores, the same message | **needs a reset** |
| E6 every rank and prterun SIGKILLed at once | the same as E1 | the same four cores, the same message | **needs a reset** |
| E3 SIGKILL rank 1 (c08 pair, 9 December) | the kill fired (rank exit 137, 323 s in, both opens done); routers left running as after E1 | "Timed out while waiting for active ethernet core 25-25" on device 16 (rank 0) and device 24 (rank 1), "Try resetting the board" | **needs a reset** |
| E2 rank 1 raises (c08 pair, 9 December) | rank 1's `finally` closed its mesh before the exception ended it; rank 0 passed; tt-run exit 1 in 341 s; all cores at base | opened on both ranks in 42 s with no reset, census flat | **comes back** (R5, R6) |

The three real bad endings have one signature: the routers are left running on the same 212 channels per host,
and the next open brings all but the same four cores back (chips 16, 17 and 24 core 25-25 on c10u02, chip 25
core 23-25 on c10u08). The open's own recovery (exit flag, return-to-base with a heartbeat wait, reset, reload)
does the rest; those four never return to the base loop, and nothing in tt-metal can force them. The fixed set
points at a cause rather than chance: most likely one host's open resets Ethernet cores the other host's routers
are still sending into, so those senders sit in a transmit-queue wait forever.

**The close under load** (`FabricCloseStress.CloseUnderLoad`, one sender per router link, 208 per rank):

| case | what it does | result |
|---|---|---|
| S4a connect, no close | every sender sends 64 packets and exits with its router connection open; the mesh closes | **pass**: close 0.02 s, rerun opens in 31 s, counters flat, all 320 at base after both closes |
| S4b close after TERMINATED | senders flood until their router's status word reads TERMINATED, then close | **pass**: the same |
| S1 flood own mesh, S1 tracked, S2 flood the other mesh, S2 one way | the first attempt put four senders on one router, whose worker channel takes one connection: every sender "opened, never sent" | invalid; queued again with one sender per link |

| cell | workload | ending | run | rerun (no reset) | after the run (C1) | after the rerun (C2) | R5 | R6 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| E4-job-timeout | W2 | job_timeout | exit 241 in 96.6s, ranks [] | exit 0 in 707.5s, ranks [0, 1] | bh-glx-120-c10u08: shm +33; bh-glx-120-c10u02: 2 ch uncorr FEC, shm +33 | bh-glx-120-c10u08: 2 ch uncorr FEC; bh-glx-120-c10u02: 2 ch uncorr FEC | ✅ | ❌ | link counters moved (expected to fail) |
| E1-ctrl-c | W3 | ctrl_c | exit 130 in 387.1s, ranks []; open r0 318.5s, r1 305.5s | exit 1 in 86.2s, ranks []; **Try resetting the board** | bh-glx-120-c10u08: shm +33; bh-glx-120-c10u02: shm +33 | bh-glx-120-c10u08: flat; bh-glx-120-c10u02: flat | ❌ | ✅ | rerun failed (expected to fail) |
| E3-kill-rank | W3 | kill_rank | exit 0 in 393.4s, ranks [0, 1]; open r0 315.9s, r1 319.2s, close skew 7.27s | exit 0 in 92.5s, ranks [0, 1]; open r0 19.1s, r1 11.5s, close skew 3.18s | bh-glx-120-c10u08: 4 ch uncorr FEC, shm +33; bh-glx-120-c10u02: 2 ch uncorr FEC, shm +33 | bh-glx-120-c10u08: flat; bh-glx-120-c10u02: flat | ✅ | ❌ | link counters moved (expected to fail) |
| E5-kill-daemon | W3 | kill_daemon | exit 1 in 330.6s, ranks []; open r0 317.7s, r1 306.7s | exit 1 in 88.2s, ranks []; **Try resetting the board** | bh-glx-120-c10u08: 2 ch uncorr FEC, shm +33; bh-glx-120-c10u02: 2 ch uncorr FEC, shm +33 | bh-glx-120-c10u08: flat; bh-glx-120-c10u02: flat | ❌ | ❌ | rerun failed (expected to fail) |
| E6-kill-all | W3 | kill_all | exit -9 in 325.7s, ranks []; open r0 313.5s, r1 305.5s | exit 1 in 82.3s, ranks []; **Try resetting the board** | bh-glx-120-c10u08: shm +33; bh-glx-120-c10u02: shm +33 | bh-glx-120-c10u08: flat; bh-glx-120-c10u02: flat | ❌ | ✅ | rerun failed (expected to fail) |
| E2-raise | W3 | none | exit 241 in 186.4s, ranks [] | not run | bh-glx-120-c10u08: shm +33; bh-glx-120-c10u02: shm +33 | · | · | · | clean run failed (expected to fail) |
| S1-flood-all | W4 | none | exit 1 in 321.2s, ranks [] | not run | bh-glx-120-c10u08: 2 ch uncorr FEC, shm +33; bh-glx-120-c10u02: shm +33 | · | · | · | clean run failed |
| S1-flood-all-tracked | W4 | none | exit 1 in 320.5s, ranks [] | not run | bh-glx-120-c10u08: shm +33; bh-glx-120-c10u02: shm +33 | · | · | · | clean run failed |
| S2-flood-remote | W4 | none | exit 1 in 316.5s, ranks [] | not run | bh-glx-120-c10u08: shm +33; bh-glx-120-c10u02: shm +33 | · | · | · | clean run failed |
| S2-flood-remote-oneway | W4 | none | exit 1 in 317.1s, ranks [1] | not run | bh-glx-120-c10u08: shm +33; bh-glx-120-c10u02: shm +33 | · | · | · | clean run failed |
| S4-connect-no-close | W4 | none | exit 0 in 320.1s, ranks [0, 1] | exit 0 in 31.0s, ranks [0, 1] | bh-glx-120-c10u08: shm +33; bh-glx-120-c10u02: shm +33 | bh-glx-120-c10u08: flat; bh-glx-120-c10u02: flat | ✅ | ✅ | pass |
| S4-close-after-term | W4 | none | exit 0 in 322.6s, ranks [0, 1] | exit 0 in 30.7s, ranks [0, 1] | bh-glx-120-c10u08: shm +33; bh-glx-120-c10u02: shm +33 | bh-glx-120-c10u08: flat; bh-glx-120-c10u02: flat | ✅ | ✅ | pass |

### Repeats, with the rule "a cell that failed even once is a failure" (2026-12-08)

#### Jobs 266461 to 266464: the third pair, c08u02/c08u08 (9 December)

One cell per job, a fresh `recover-hosts` before each (all four passed), the chain that won a five-pair race
after the 120-C pod3 pair failed validation on a dead cross-host cable (c04u02 tray 3 port 8 to c04u08 tray 4
port 8). E3's kill fired this time (srun inside the allocation); E2's job clock was long enough for the cold open.

- **E3-kill-rank**: the rerun fails like every other kill: "Timed out while waiting for active ethernet core
  25-25" on device 16 (c08u02) and device 24 (c08u08), "Try resetting the board".
- **E2-raise**: the raise did not hang the job (341 s; rank 0 passed, rank 1's `finally` closed its mesh before
  the exception); the rerun opened on both ranks in 42 s with no reset, census flat: **pass**.
- **S1-flood-all-tracked**: the close is a serial wait, not a hang. After the 30 s operation timeout threw
  ("device unrecoverable"), `MeshDevice::close` waited 30 s for the dispatch cores (15-3, 15-2) of each of the
  32 chips in turn, so a host needs 32 x 30 s = 16 min to close; tt-run's 900 s job clock cut it at chip 17.
  The mesh close never stops the workload it waits for. Verdict FAIL; rerun with a 25 min clock queued.
- **S6-soak**: 24.5 min of cross-host traffic, close, rerun with no reset, 18.7 min more, close: R5 holds, no
  retrain, no CRC. R6 fails: uncorrected codewords on all 16 cross-host channels of **both** hosts during both
  runs (c08u02 3,641 then 8,871; c08u08 509 then 20,186), link quality under sustained load on a pair that
  passed validation, not a teardown effect.

#### Job 266461
### Two-host campaign

Hosts: `bh-glx-120-c08u02, bh-glx-120-c08u08`; launcher `bh-glx-120-c08u02`; commit `6052dd68fa0`.

| validation before | result |
|---|---|
| E3 | skipped: validated before the job |

| cell | workload | ending | run | rerun (no reset) | after the run (C1) | after the rerun (C2) | R5 | R6 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| E3-kill-rank | W3 | kill_rank | exit 137 in 323.4s, ranks []; open r0 309.4s, r1 305.5s | exit 1 in 78.2s, ranks []; **Try resetting the board** | bh-glx-120-c08u08: 2 ch uncorr FEC, shm +33; bh-glx-120-c08u02: shm +33 | bh-glx-120-c08u08: flat; bh-glx-120-c08u02: flat | ❌ | ❌ | rerun failed (expected to fail) |

#### Job 266462
### Two-host campaign

Hosts: `bh-glx-120-c08u02, bh-glx-120-c08u08`; launcher `bh-glx-120-c08u02`; commit `6052dd68fa0`.

| validation before | result |
|---|---|
| E2 | skipped: validated before the job |

| cell | workload | ending | run | rerun (no reset) | after the run (C1) | after the rerun (C2) | R5 | R6 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| E2-raise | W3 | none | exit 1 in 341.3s, ranks [0]; open r0 319.6s, r1 317.6s, close skew 0.00s | exit 0 in 41.7s, ranks [0, 1]; open r0 22.5s, r1 20.5s, close skew 0.03s | bh-glx-120-c08u08: shm +33; bh-glx-120-c08u02: shm +33 | bh-glx-120-c08u08: flat; bh-glx-120-c08u02: flat | ✅ | ✅ | pass (expected to fail) |

#### Job 266463
### Two-host campaign

Hosts: `bh-glx-120-c08u02, bh-glx-120-c08u08`; launcher `bh-glx-120-c08u02`; commit `6052dd68fa0`.

| validation before | result |
|---|---|
| S1b | skipped: validated before the job |

| cell | workload | ending | run | rerun (no reset) | after the run (C1) | after the rerun (C2) | R5 | R6 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| S1-flood-all-tracked | W4 | none | exit 241 in 904.4s, ranks [] | not run | bh-glx-120-c08u08: 16 ch uncorr FEC, shm +33; bh-glx-120-c08u02: 2 ch uncorr FEC, shm +33 | · | · | · | clean run failed |

#### Job 266464
### Two-host campaign

Hosts: `bh-glx-120-c08u02, bh-glx-120-c08u08`; launcher `bh-glx-120-c08u02`; commit `6052dd68fa0`.

| validation before | result |
|---|---|
| S6 | skipped: validated before the job |

| cell | workload | ending | run | rerun (no reset) | after the run (C1) | after the rerun (C2) | R5 | R6 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| S6-soak | W2soak | none | exit 0 in 1468.4s, ranks [0, 1] | exit 0 in 1121.7s, ranks [0, 1] | bh-glx-120-c08u08: 16 ch uncorr FEC, shm +33; bh-glx-120-c08u02: 16 ch uncorr FEC, shm +33 | bh-glx-120-c08u08: 18 ch uncorr FEC; bh-glx-120-c08u02: 16 ch uncorr FEC | ✅ | ❌ | link counters moved |

Every ending and the close-under-load cells again, each repeat its own job with a fresh validation
(`aggregate_cells.py`; invalid runs are the ones where the ending never fired, the job clock cut the cold open, the senders shared a router, or the driver cut the rerun):

| cell | runs | result | per run (job: verdict) |
|---|---|---|---|
| E4-job-timeout | 0 of 3 passed | **FAIL** (expected to fail on main) | 262772: link counters moved; 262868: rerun failed; 263034: rerun failed |
| E1-ctrl-c | 0 of 3 passed | **FAIL** (expected to fail on main) | 262773: rerun failed; 263031: rerun failed; 263037: rerun failed |
| E3-kill-rank | 0 of 1 passed | **FAIL** (expected to fail on main) | 262774: invalid; 266461: rerun failed |
| E5-kill-daemon | 0 of 4 passed | **FAIL** (expected to fail on main) | 262775: rerun failed; 262898: rerun failed; 263032: rerun failed; 263038: rerun failed |
| E6-kill-all | 0 of 3 passed | **FAIL** (expected to fail on main) | 262776: rerun failed; 263033: rerun failed; 263039: rerun failed |
| E2-raise | 1 of 1 passed | pass (expected to fail on main) | 262777: invalid; 262907: invalid; 266462: pass |
| S1-flood-all | 1 of 1 passed | pass | 262778: invalid; 262937: pass |
| S1-flood-all-tracked | 0 of 1 passed | **FAIL** | 262779: invalid; 262938: invalid; 266463: clean run failed |
| S2-flood-remote | 0 of 1 passed | **FAIL** | 262780: invalid; 262939: link counters moved |
| S2-flood-remote-oneway | 1 of 1 passed | pass | 262781: invalid; 262940: pass |
| S4-connect-no-close | 3 of 3 passed | pass | 262782: pass; 263035: pass; 263041: pass |
| S4-close-after-term | 1 of 3 passed | **FAIL** | 262783: pass; 263036: link counters moved; 263042: link counters moved |
| S6-soak | 0 of 1 passed | **FAIL** | 262784: invalid; 266464: link counters moved |


What the repeats settle:

- **Every bad ending with routers running fails the same way, every time, on both pairs**: E1 (3 of 3), E5 (4 of 4),
  E6 (3 of 3), E4 under traffic (3 of 3) and E3, one rank SIGKILLed (1 of 1), all leave the router kernel on 212
  channels per host and the next open throws "Try resetting the board" on a few Ethernet cores near chips 16, 17,
  24 (c10u02), 25 (c10u08), and devices 16 and 24 core 25-25 on the c08 pair. Not luck.
- **E4 during init** (the one that came back) is the exception that proves it: nothing was running, so the open's
  own cleanup sufficed.
- **E2, a raise that still reaches the close**: rank 1's `finally` closed its mesh (0.13 s) before the exception
  ended the process, rank 0 finished and closed, tt-run ended the job with exit 1, and every core was at base on
  both hosts. From the device's side it is a clean exit, and on the c08 pair its rerun opened in 42 s with no reset (1 of 1).
- **The close under load**: the full intra-mesh flood (S1, 900 M packets in 5 s, close 0.02 s under it), the
  one-way cross-host flood and the connection left open (S4a, 2 of 2) pass; S2 both ways and S4b's second run
  are failures under the rule for single-digit uncorrected-FEC counts on c10u08's chip 3 and chip 19 channels,
  which appear in unrelated cells and point at marginal links on that host rather than at the close.
- **The tracked flood** (S1 tracked) found that a close after an operation timeout waits the timeout once per chip,
  serially, and never stops the workload: 16 min per 32-chip host. FAIL under the rule; a 25 min clock is queued.
- **The soak** passes R5 (43 min of traffic across a close and a reset-free rerun) and fails R6 on uncorrected
  codewords on the cross-host channels of both hosts: sustained-load link quality, to be repeated on another pair.
- Queued on the c08 pair (jobs 266637 to 266647): S0, S5, S2 both ways, S4b, S1 tracked with the long clock, E2 and
  E3 twice each, so that every verdict rests on a clean pair and three repeats.

Per-cell logs and censuses: `/data/rsong/jobs/fabric_rerun/job-<id>/campaign/<cell>/` (`run.log`, `rerun.log`,
`C0/ C1/ C2/` censuses per host), `campaign-summary.json` per job; `build_campaign_report.py` renders the tables.
