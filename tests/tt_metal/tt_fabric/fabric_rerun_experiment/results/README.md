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


## Two-host campaign: the attempts so far (2026-12-07)

Three submissions on the Exabox Slurm cluster, none reached a workload; each failed inside the cluster validation
that the protocol runs before the first group (`recover-hosts`: reset plus validation of both hosts). The findings
are operational, and they fix the job script:

| job | pair | failed at | cause | fix |
|---|---|---|---|---|
| 260377 | bh-glx-110-a08u02, a08u08 | recover-hosts' MPI stress test, `MPI_Init` segfault (`PMIX_ERR_FILE_OPEN_FAILURE` in `pmix_shmem.c`) | the job's `TMPDIR` was on NFS (copied from an older job script); PMIx's shared-memory backing file cannot live there | node-local `/tmp` (or `/dev/shm` when short) |
| 260386 | same pair | the cross-host port-down before the reset, 300 s timeout, then the cleanup reset: `ttop-ipmi-reset: command not found` | on a08u08 a process in another namespace held the KMD lock on `/dev/tenstorrent/0`; the helper's default reset command is not on a batch job's PATH | `--glx-reset-cmd 'tt-smi -glx_reset_auto'`; a different pair |
| 260396 | bh-glx-110-a08u02, a08u20 | the same port-down timeout on a08u20, before and after a successful `tt-smi -glx_reset_auto` of both hosts | a `tt-media-inference-server` docker container up for 11 h on a08u20 (and on a08u08) holds the devices from its own namespace; Slurm shows the node idle | a pre-check in the job script that refuses a node with a foreign device holder or such a container; queued on another pair |

What the three say about the protocol: cluster validation before a group is the right gate, and it found two
nodes that Slurm would have handed to any job. The campaign is queued on `bh-glx-120-c06u02, c06u08`.
