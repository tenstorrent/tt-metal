# Fabric rerun experiment: can tt-metal main rerun a two-host fabric job without a reset?

The single-host experiment below runs on a four-chip Blackhole QuietBox 2. Sections 1–8 describe the follow-up
on two cabled Blackhole galaxies. The [hardware test report](results/README.md) includes the two-chips-per-rank results and per-pair measurements.

## 0. Status: what is done, what is not

`whats_left.html` is the one-page view of the whole teardown effort: progress per group, the Gantt of what is
left in order, and the steps (teardown cleanup, reclaim at the next open, dynamic Ethernet link retrain).

Two campaigns, both on hardware. The single-host one (a four-chip Blackhole QuietBox 2, December 4 and 6,
[results](results/README.md)) ran **the clean close only** and every one of its 45 immediate reruns passed with
no reset, no retrain, no validation in between. The two-host one (two cabled Blackhole galaxies,
`bh-glx-120-c06u02, c06u08`, December 7, [results](results/README.md#two-host-campaign-2026-12-07-two-cabled-blackhole-galaxies))
has run the clean groups S0, S5, S7, S8: **every clean rerun opened with no reset (R5)**; R6 failed twice, both
times one-sided on c06u02's sixteen cross-host channels (uncorrected FEC after the W2 rerun; all sixteen down with
one retrain after an idle open/close, up again at the next open), which the between-group validation absorbed.
The third job (260597) showed that S9 has no two-host cell on main (1D is single-mesh only, the mux is
refused on a multi-mesh fabric), that the soak as sized outran its 40 min job timeout (so it became an unplanned
E4, and is resized), and, from E4 itself, **what a SIGTERM ending leaves on both hosts: every fabric router
kernel still running, no eth core returned to base firmware**, links up and counters flat; the job was cancelled
from outside during E4's rerun. The endings then ran on two more pairs (c10, c08): every one that skips the close needs a reset, a raise that reaches the close comes back.

**The rule for every table below: a cell that failed even once is a failure, however many repeats passed.**
R6 counts: a link counter that moved is a failure of the cell even when the rerun opened.

| hypothesis | single host (done) | two hosts (not run) |
|---|---|---|
| H1 links stay trained through every ending | holds for the clean close: all 16 endpoints up at all 135 checkpoints, retrain / CRC / uncorrected-FEC deltas 0 | holds on the clean cells but for two one-sided events on c06u02's cross-host channels (S0-W2 rerun: Uncorr CW +12..+606; S5-idle#2: all sixteen down, Retrain +1, Uncorr +8, up again at the next open); the c06u08 ends flat; validation passed before every group |
| H2 a clean close leaves every router TERMINATED, eth cores at base FW | holds: the native 2D case read TERMINATED on all 16 routers after each exit; firmware stages recorded | the eth half holds: after every clean close all 320 active channels per host read base firmware, heartbeat up (the two-host census does not read the router status words) |
| H3 after a death the routers are left running and the next open reclaims them | not run (E1 E3 E4 E6) | measured: after Ctrl-C, a dead daemon or a kill-all with routers running (E1 E5 E6) the next open brings 316 of 320 cores back and fails on the same four ("Try resetting the board"); after a SIGTERM during init (E4) it comes back fully. The reclaim exists and is one fixed set of cores short |
| H4 startup skew on the rerun exceeds the 10 s sync window at times | not run | seen once on the clean open: slow dispatch, cold compile, one NFS kernel cache for both hosts: the hosts reached the cross-host routers minutes apart, `Fabric Router Sync: Timeout` on both, links flat; gone with a node-local cache (open 308 s on both ranks within 1 ms); also passes with the window at 120 s |
| H5 a raise hangs until the clock, the survivor dies in close, the rerun opens | not run (E2) | half right: the raise did not hang (341 s, the survivor passed), the rerun opened on both ranks in 42 s with no reset (E2, c08 pair) |
| H6 stale traffic from a dead peer dirties the next session | not run (E3 E5) | not reachable yet: after E3 and E5 the next open fails on the stuck cores before any traffic |
| H7 nothing survives any ending on either host | holds for the clean close: no device holder at any checkpoint; the UMD lock filenames that appear after the first close are benign | holds for every ending measured: no device holder, lock owner or process after E1 E4 E5 E6; the UMD CHIP_IN_USE files name the dead pids |
| H8 repeated cycles do not degrade | holds: 50 idle opens, open time 3.25 s on cycle 1 and 0.13 s on cycle 50; a 30 min soak then a 0.14 s reopen | S5 ran 2 of its 10 cycles (the second ended the group, H1); open 14 s then 11 s, close 0.14 s; the soak as sized outran its job timeout at 40 min of traffic (resized, to rerun) |
| H9 a clean close under traffic leaves Ethernet-side residue | partly: 128 all-gathers queued at close reopened fine; but TXQ Resends +7.1 M and RXQ Drops +907 M over the 50 idle opens, and corrected FEC +140 M in a 10 s interval with no workload, with no payload mismatch: the counters are not flat even idle, which the expectation did not foresee | S4a (connection left open) and S4b (close against a terminated router) pass: close 0.02 s, rerun opens, counters flat; S1 S2 (flood at the termination word) rerun with one sender per link, queued; the idle counters move as on one host |
| H10 a clean close cannot complete under a dead link | not run (S11) | not built (mailbox port-down helper) |

| cell | single host | two hosts |
|---|---|---|
| S0 plain clean close | 10/10 all-gather pairs | W1 pass 2 of 2; W2 **FAIL** 0 of 2 and W3 **FAIL** 2 of 3 on R6 only (uncorrected codewords on one host's links during traffic or an idle retrain); every rerun opened with no reset |
| S5 idle open/close loop | 25 pairs, 50 opens | **FAIL** 11 of 12 under the rule: 10 of 10 on c08 (counters flat); the one failure dropped c06u02's sixteen cross-host links (R6) |
| S6 soak then close | 30 min, 9.25 M all-gathers, rerun 0.14 s | **FAIL** on R6 only (c08 pair): 24.5 min of traffic, close, rerun with no reset, 18.7 min more (R5 holds, no retrain); uncorrected codewords on all 16 cross-host channels of both hosts during both runs |
| S7 single-ERISC | 1/1 | pass (open 234 s cold, 44 s rerun) |
| S8 bounded waits / dispatch | operation timeout 30 s: 1/1 | op timeout 30 s on W1: pass; slow dispatch on W3: pass after the node-local kernel cache (open 308 s cold, 37 s rerun; sync timeout on the shared NFS cache before); slow dispatch with a 120 s sync window: pass |
| S9 1D vs 2D, mux | 1D mux, 2D mux: 2/2; native 2D: 1/1 | no two-host cell on main: 1D is single-mesh only, the mux is refused on a multi-mesh fabric with an inter-mesh VC |
| S10 skew at close | not applicable | the two hosts' closes start within 0.1 s (4 s once: an open 4 s slower on one rank); close 0.02 to 0.14 s |
| two MPI ranks on one host | 2 chips per rank 2/2, 1 chip per rank 1/1 | the campaign |
| S1 S2 S3 S4 close under traffic / backpressure / open connection | queued-at-close only (1/1) | every close under load reran with no reset (R5): S1 flood pass 1 of 1; S2 one-way pass; S4a pass 3 of 3; S4b 2 of 4 and S2 both ways 0 of 2 **FAIL** on R6 (c10u08 chip 3 / 19, c08u08 chip 27 codewords); S1 tracked **FAIL** on R6 only once its clock was long enough: a close after the 30 s operation timeout is 32 x 30 s = 990 s per host, serial; S3 not built |
| S11 link down under the close | not run | not built |
| E1 to E6 the endings | not run | **FAIL**, not luck: E1 3 of 3, E5 4 of 4, E6 3 of 3, E4 under traffic 3 of 3, E3 3 of 3 all need a reset, on the same four cores on two pairs (devices 16, 17, 24 core 25-25; device 25 core 23-25); E4 during init came back; E2 (a raise that reaches the close) reran with no reset 3 of 3, 2 of 3 under the rule (R6 codewords once) |

What the two results say together: the clean path of main meets R5 on one host and on two, for the ttnn path
and the native fabric path, with or without the mux, in both ERISC modes, under slow dispatch and a bounded
operation timeout. R6 holds on one host (45 of 45) and on two hosts except for one pair of cables that drops
one-sidedly at times, which is a link event and not a teardown one. The counters that are not in R6 (corrected
FEC, resends, drops) move on both. The endings are measured on two pairs (c10, c08): a SIGTERM during init and a raise that reaches the close come
back; Ctrl-C, a dead daemon, a kill-all and one SIGKILLed rank with routers running do not, failing on a few
Ethernet cores near the same chips every time. The close under load passes for the untracked flood, the one-way
cross-host flood and a connection left open; a close after an operation timeout is a 32 x timeout serial wait.
The soak comes back across a close with no reset. R5 (the rerun opens with no reset) failed only on the endings that skip the close; every clean-cell failure under the
rule is R6 link noise on a few links of each pair. Still open: the dead-link close (S11) and the backpressured receiver (S3), neither built; see [plan.html](plan.html#coverage) for the coverage table and the plan.

## Single-host testing first

On 4 December 2026 all 43 fresh hardware reruns passed on the four-chip QuietBox 2, including a
30-minute soak and all-to-all traffic on two local MPI ranks with two chips each. This two-chip-per-rank case also passed in both jobs on 6 December. The [results table](plan.html#results)
records the individual cases, link observations, host cleanup and remaining cross-host work.

Run the local baseline before reserving a Galaxy pair. Use an idle QuietBox 2 with four visible chips, an existing
Python environment with TTNN dependencies and tt-exalens, and a Release build from this checkout. From the
repository root, point `PYTHON_ENV_DIR` at the environment and run:

```sh
source "$PYTHON_ENV_DIR/bin/activate"
export TT_METAL_HOME="$PWD" PYTHONPATH="$PWD/ttnn:$PWD/tools:$PWD"
./build_metal.sh
./build_metal.sh --configure-only --build-tests
cmake --build build --target fabric_unit_tests test_tt_fabric test_system_health
E=tests/tt_metal/tt_fabric/fabric_rerun_experiment
OUT=build/fabric-rerun
python "$E/run_single_host.py" collective "$OUT/S0" --pairs 10
baseline=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["baseline_open_s"])' "$OUT/S0/summary.json")
python "$E/run_single_host.py" idle "$OUT/S5" --pairs 25 --baseline-open-s "$baseline"
TT_METAL_DISABLE_MULTI_AERISC=1 python "$E/run_single_host.py" collective "$OUT/S7" --baseline-open-s "$baseline"
TT_METAL_OPERATION_TIMEOUT_SECONDS=30 python "$E/run_single_host.py" collective "$OUT/S8" --baseline-open-s "$baseline"
python "$E/run_single_host.py" mux-1d "$OUT/S9-1d" --baseline-open-s "$baseline"
python "$E/run_single_host.py" mux-2d "$OUT/S9-2d" --baseline-open-s "$baseline"
python "$E/run_single_host.py" cpp-2d "$OUT/native-2d"
python "$E/run_single_host.py" collective "$OUT/S6" --soak-seconds 1800 --baseline-open-s "$baseline"
python "$E/run_single_host.py" queued "$OUT/queued" --baseline-open-s "$baseline"
export PATH="/opt/openmpi-v5.0.7-ulfm/bin:$PATH"  # Adjust to the ULFM installation used by this build.
python "$E/run_single_host.py" two-rank "$OUT/two-rank"
python "$E/run_single_host.py" two-rank build/fabric-rerun-one-chip-per-rank --rank-binding "$E/qb2_one_chip_per_rank.yaml"
python "$E/report_single_host.py" "$OUT"
```

Each pair runs in two fresh processes. C0 precedes the first open, C1 follows its exit and C2 follows the rerun.
The collective gathers four distinct tiles around a 1D ring and checks every chip against the host tensor.
S5 omits the op for 50 opens and closes. S6 repeats the checked collective for 30 minutes and then runs one
short collective in a new process. The bounded queue case checks one collective, enqueues 128 more,
then calls close without a host completion wait. Its rerun checks a new collective. Sampling outstanding
packets at the termination word remains part of W4. The native 2D case sends a checked payload and semaphore update to a
neighbour. Its gtest emits the active router list and both L1 addresses into XML while the mesh is open.
The Python probe reads those exact words with tt-exalens after the native process has exited.
The two-rank case assigns two chips to each local MPI process. It requires both ranks to report actual
all-to-all traffic on the run and rerun. Native traffic-process timings include setup, traffic and teardown.

Each output directory must be new. It retains workload logs, C0/C1/C2 SQLite and JSON snapshots, timings and
`summary.json`, including the last attempted pair on failure. R5 requires a successful immediate rerun.
The local R6 checks all 16 sampled link endpoints, retrain/CRC/uncorrectable FEC deltas, and a rerun open within
1.5× the reference. Native process time includes its workload and close, so the native open-time criterion is
unscored. Corrected FEC, TXQ resends, RXQ drops, firmware stages, visible device holders and shared-memory names
are recorded separately. A lock filename can survive a successful reopen. The driver issues no device reset or
link retrain and stops launching workloads on a failed run or rerun.

To sample inactive ports as well, create a fresh directory and run `python "$E/fabric_census.py" DIRECTORY`.
The all-port JSON includes each channel's firmware stage and link state. The host-state snapshot reads owner
PID/TID fields from existing UMD mutex files whose layout matches this build. Zero means no recorded owner
at the sampling instant. An unreadable or unrecognized record is stored as null.

For cross-host implementation, first validate the two-rank launcher and W1 control plane on the dual-Galaxy mock.
The clean dual-host driver below runs W1 and W2 with a fresh per-node census at each checkpoint. W1 checks
the control-plane routing and forwarding lists. W2 sends traffic. In hardware mode the driver samples all Ethernet
channels, including ports facing the other host, and saves per-host link and host-state differences. Compare
the observed endpoints to the cabling inventory before signing off on R6. Full two-host R6 also needs an
instrumented mesh-open measurement. W4 and the remaining clean-close stresses are follow-up work in section 6. Keep separate results for the two host ranks and stop the hardware chain on a failed
rerun. A physical Galaxy pair is required for the cross-host teardown and link verdicts.

## 1. Background

tt-metal issue [#56902](https://github.com/tenstorrent/tt-metal/issues/56902) asks for a distributed job that ends
and restarts without `recover.sh`: no `tt-smi` reset, no cluster validation, no retrain between runs (requirements
R5 and R6 of the teardown plan, tt-blaze [#6298](https://github.com/tenstorrent/tt-blaze/pull/6298)). The launcher
half is merged (tt-metal [#65121](https://github.com/tenstorrent/tt-metal/pull/65121): `tt-run` and the
`tt-run-rank` wrapper stop a job gracefully and name the failing rank). The rank half is in review (tt-metal
[#64546](https://github.com/tenstorrent/tt-metal/pull/64546): polled waits, `teardown()`). Neither touches the
device: on main today the device teardown (router termination, eth cores back to base firmware, RISC reset) runs
on a clean exit only.

What a clean close does on main, per rank, read from the code at `7f8f59947d1` (main 2026-12-03):

1. `MeshDeviceImpl::close_impl`: an MPI barrier across all ranks, then the dispatch teardown (TERMINATE to the
   command queues, `wait_for_dispatch_cores`).
2. `FabricFirmwareInitializer::teardown`: the termination word to each tensix mux core and to each chip's
   **master router only**; no wait for `EDMStatus::TERMINATED`.
3. On the device, `fabric_router::teardown` (`router_init.hpp`): drain the receiver channels' NoC transaction
   ids, reset the NoC counters, relay the termination word to the subordinate routers, write TERMINATED.
   It does **not** wait for the Ethernet TXQ to go idle, drain the RXQ, restore the TXQ configuration it
   changed (ACCEPT_AHEAD, packet mode, resend mode), or tell the peer router.
4. `RiscFirmwareInitializer::teardown`: on Blackhole in 2-ERISC mode, clear the metal run flag, wait for base
   firmware's heartbeat (bounded, a timeout is logged as "Skipping RISC reset"), reset ERISC1, leave ERISC0 in base
   firmware; clear `routing_enabled`. Link training is never touched.
5. UMD close; `MPI_Finalize` at exit.

The only cross-rank synchronisation is the barrier in step 1. After it each host terminates its routers and
returns its eth cores to base on its own clock, so host A can be resetting ERISC1 while host B's routers still
send into A's link, with resend mode on. Every failure ending (Ctrl-C, a raise, a death, a timeout) skips 2 to 4
entirely: the routers keep running until the next process's open reclaims the **local** chips
(`terminate_active_ethernet_cores_on_all_chips`, `exit_erisc_kernel`, the POSTCODE poll, a RISC reset, zeroed
sender bookkeeping in `configure_fabric_cores`). The full trace is in the "what is left" canvas
(<https://claude.ai/artifact/PSPKGV1YrxG92jau8WoEag>, group A).

Link retraining on main exists only in cluster validation (`tools/scaleout/validation/utils/ethernet_link_api.cpp`:
`ETH_MSG_PORT_ACTION` down, a barrier across hosts, `ETH_MSG_PORT_REINIT_MACPCS`; the eth core must be in base
firmware first, `return_links_to_base_firmware`). Nothing in the runtime path retrains; Piotr's drafts
tt-metal #67080 / #67092 / #67098 move that code into the control plane at startup.

## 2. The question

For a fabric workload across two cabled Blackhole galaxies on tt-metal main, with no PR under test:

- does a **clean close** really leave every router TERMINATED and every active eth core in base firmware, with
  the links trained and the counters flat, and does the immediate rerun open at baseline speed with no reset;
- which **stresses on a clean close** break that: full Ethernet buffers at the moment of the termination word,
  a backpressured receiver, a worker left connected, a link down under the close, a long soak before it, 2-ERISC
  vs single-ERISC, fast dispatch over fabric, 1D vs 2D;
- how many cycles it holds (drift in open time, resends, retrains);
- and, as expected-fail cells built but not run in the first pass, what each **failure ending** leaves behind.

Everything is test code. No change under `tt_metal/` is part of this experiment.

## 3. Hypotheses

| # | hypothesis | expected on main | cells | decided by |
|---|---|---|---|---|
| H1 | link training is untouched by any ending; the links are up before the rerun | true | all | census: every link up, both hosts, cross-host included; Retrain Count delta 0 |
| H2 | after a clean close every router reads TERMINATED and every active eth core is at base FW | true | S0 | census: router status word, eth firmware stage per erisc |
| H3 | after a death the routers are left running and the next open reclaims them when both hosts rerun together | true | E1 E3 E4 E6 | rerun opens; no sync timeout, no "Try resetting the board", no CHIP_IN_USE wait |
| H4 | startup skew on the rerun after a death exceeds the 10 s router-sync window at times | sometimes | E-cells, V2 | sync timeout at 10 s vs 60 s; the per-host "Initializing Fabric" timestamps |
| H5 | a rank that raises hangs the job until the clock (P1); the survivor dies in close (P3); the rerun opens | true | E2 | the job ends only at `--job-timeout`; the wrapper's line; rerun verdict |
| H6 | stale traffic from a dead peer dirties the next session's counters | unknown | E3 E5 | the rerun's first traffic; TXQ Resends / RXQ Drops deltas across the dead link |
| H7 | nothing survives any ending on either host | true | all | host census on both hosts |
| H8 | repeating the cycle does not degrade | unknown | stress | per-cycle open time, counters, verdict |
| H9 | a clean close under traffic leaves Ethernet-side residue (TXQ not waited, RXQ not drained) that the next session's zeroed counters absorb or trip over | unknown | S1 S2 | counters at the rerun's handshake vs their init values; the rerun's first traffic |
| H10 | a clean close cannot complete when a link is down under it: a sender stuck on the dead link's TXQ never reaches its round boundary and never sees the termination word | true, from the code | S11 | TERMINATED missing on that chip; the heartbeat-wait line; the rerun after a directed retrain |

## 4. The matrix

### Workloads (all through tt-run, dual-galaxy MGD, two hosts)

| id | command | exercises | length |
|---|---|---|---|
| W1 | `tt-run --tcp-interface ens5f0np0 --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_bh_galaxy_experimental_mesh_graph_descriptor.textproto --hosts A,B ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=MultiHost.BHDualGalaxyFabric2DSanity` | dual-Galaxy 2D control-plane routing and forwarding checks (Blackhole mock coverage in `tests/scripts/multihost/run_fabric_cpu_only_unit_tests.sh`) | 1 to 2 min |
| W2 | same launch, `./build/test/tt_metal/tt_fabric/test_infra/test_tt_fabric --test_config tests/tt_metal/tt_fabric/test_infra/test_yamls/test_fabric_multi_mesh_stability_short_running.yaml` with `--num-packets` sized to 3 min | sustained cross-host traffic, so an ending or a stress lands with every link loaded | 3 min |
| W3 | same launch, `pytest tests/tt_metal/tt_fabric/fabric_rerun_experiment/test_ttnn_open_op_close.py` (a copy of tt-blaze's `tools/teardown_probe/hw/test_hw_probe.py` probe) with `TEARDOWN_FABRIC=FABRIC_2D`, one 8x4 mesh per rank | the ttnn path with fault points (after open, after the op, in close) | 1 min |
| W4 | same launch, the new `test_fabric_close_stress` gtest (section 6.3) with its case knob | the S1 to S4 stresses: kernels still running when the fixture's close runs | 1 to 2 min |

### Endings

The clean driver runs E0 and lists E1–E6 under `endings_not_run`. The table describes the planned failure-ending matrix.

| id | ending | injection | expected on main |
|---|---|---|---|
| E0 | clean | none | full teardown; the baseline |
| E1 | Ctrl-C at tt-run | SIGINT to tt-run on the "traffic started" line | tt-run relays SIGTERM; a main rank has no handler and dies of it; routers left running; 130 |
| E2 | rank 1 raises (W3) / asserts (W1) | `TEARDOWN_FAULT=raise@after_op` on rank 1 | P1: the job hangs until `--job-timeout`; P3: the survivor dies in close; routers left running |
| E3 | rank 1 SIGKILL mid-traffic | SIGKILL the rank pid on host B on the traffic line | the wrapper reports 137 and stops the job; the survivor's barrier gets PROC_FAILED, throws out of the destructor; routers left on both hosts |
| E4 | `--job-timeout` mid-traffic | `--job-timeout 60` on a 3 min W2 | SIGTERM to every rank, they die, 241 |
| E5 | the daemon on host B dies | `kill -9` prted on host B on the traffic line | B's wrapper stops its rank; prterun ends the job; A's survivor dies in close |
| E6 | every rank SIGKILLed at once | SIGKILL all rank pids on A and B within 100 ms | nothing on either host ran any teardown |

### The clean case, stressed (pass 1)

| id | case | stresses | how (test code) | expected on main | pass |
|---|---|---|---|---|---|
| S0 | plain clean close, W1/W2/W3 | the baseline | as is | every router TERMINATED, every eth core at base FW, rerun at baseline speed, counters flat | that, 10 cycles |
| S1 | close with traffic in flight on every link | TXQ never waited, RXQ never drained, senders mid-write into a terminating router | W4: senders on every chip stream to a neighbour with no completion wait, slow dispatch; the test body returns with the kernels running | routers reach TERMINATED; the next session may see late credit traffic (counters not at init, or a hang in its first traffic) | TERMINATED on all; rerun opens, its traffic passes; no resend/drop delta |
| S2 | cross-host links saturated at close | no cross-rank sync after the termination word; resend mode always on | W4 aimed at the remote mesh only; variant one direction | B blocks on credits that never come until B terminates; late frames into A; A's rerun may report the inter-host router at STARTED | as S1, plus both hosts' terminate and return-to-base timestamps |
| S3 | receiver backpressured at close | buffers full, credits exhausted when the word arrives; the trid drain against a sink that stopped reading | W4 with a sink that consumes N pages then stops | the sender step is non-blocking so the round boundary is reached; TERMINATED written | TERMINATED on all within the heartbeat wait; no "Skipping RISC reset" |
| S4 | worker left connected | a sender channel still connected at termination; the #42429 `close_finish` spin | W4: a kernel that opens its connection and exits without `close()`; variant: `close()` after the termination word | first harmless (zeroed at open); second may spin until the tensix reset ends it | close ends within the bound; TERMINATED; rerun opens |
| S5 | open/close with no traffic, 50 cycles | drift | W3 with the op skipped, looped | flat | open time within 1.5x of cycle 1 at cycle 50; counters flat; nothing left |
| S6 | 30 min soak, then close | accumulated resends and retrains meeting the teardown | W2 sized to 30 min | flat on a healthy pair; on a weak link Uncorr CW rising and a retrain under load | TERMINATED, base FW, rerun opens; the counters are the record |
| S7 | single-ERISC vs 2-ERISC | the erisc syncs and the heartbeat wait exist only in 2-ERISC mode | S0 and S1 with `TT_METAL_DISABLE_MULTI_AERISC=1` | both pass idle; S1 single-ERISC resets a router mid-drain | as S1 per mode |
| S8 | fast dispatch over fabric vs slow | the dispatch teardown's unbounded wait sits before the router termination | S0/S1 fast dispatch, with and without `TT_METAL_OPERATION_TIMEOUT_SECONDS=30` | pass; the wait length is the measurement | as S1; dispatch wait time |
| S9 | 1D vs 2D, mux on | more routers, VC1/VC2, the mux termination word, the master's fan-out mask | W3 with `TEARDOWN_FABRIC` 1D and 2D | pass; 2D leaves more to drain | TERMINATED on every router and mux |
| S10 | skew at close | the barrier removes skew before the termination word; the real skew is after it | timestamps on every cell; control: a 20 s sleep on rank 1 before close | seconds; a post-barrier skew cannot be injected without a code change | recorded |
| S11 | a link down at close | a sender stuck in `eth_txq_is_busy` on a dead link never sees the termination word; the master never writes TERMINATED | mid-traffic, `ETH_MSG_PORT_ACTION` down on one link through the mailbox (as cluster validation does), then a clean close; a directed retrain before the rerun | the close does not complete on that chip: routers at READY, "Skipping RISC reset", the rerun's sync timeout on that router unless the reclaim works | whether the rerun opens after the retrain with no reset |

Order: S0 (10 cycles), S5, S1 to S4 (one gtest with knobs), S7/S8/S9, S6, S11 last.

### Variants

V1 fabric 1D vs 2D; V2 `TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS` 10000 vs 60000 on the rerun (skew vs stale
router); V3 `TT_METAL_OPERATION_TIMEOUT_SECONDS=30` vs unset on the faulted run; V4 rerun host A alone first
(single-galaxy MGD) then both.

## 5. The protocol, one cell

```
census C0 (both hosts) -> W under E/S (bounded, 900 s) -> census C1 -> W clean, no reset -> census C2 -> verdict
```

The driver takes the initial census on the machine as found and issues no reset. The cells run back to back. A rerun that fails ends the chain: the failure is recorded with its
census, the operator decides whether to reset and resume (`--resume-from`), and that reset counts against R6.
S11's directed retrain is the cluster-validation protocol (`run_cluster_validation --mode LINK_RETRAIN` on the
one link) and is recorded as such.

### The census (read-only, both hosts)

| what | how | for |
|---|---|---|
| every link: port status, Link, RX Link Up, Retrain Count, CRC, Corr/Uncorr CW, ERR_STAT, TXQ Resends, RXQ Drops, heartbeat, eth FW version | `tools/triage/check_eth_status.py` (tt-exalens). Without Inspector data it reads on-host links only: the census runs it over every channel of every chip so the cross-host QSFP links are included | H1, H6, H9 |
| every active eth core: the eth firmware stage per erisc (base FW, metal FW, a kernel, in reset) | same tool | H2, H3 |
| every router: the status word at `edm_status_address` (STARTED 0xa0b0c0d0, REMOTE_HANDSHAKE_COMPLETE 0xa1b1c1d1, LOCAL_HANDSHAKE_COMPLETE 0xa2b2c2d2, READY_FOR_TRAFFIC, TERMINATED) and the termination word | tt-exalens `read_word_from_device` at the address the job logs at init ("Fabric Router Sync: master chan=…, sync address=0x…"); the enum is `EDMStatus` in `tt_metal/fabric/hw/inc/edm_fabric/` | H2, H3, H10 |
| host side: pids holding `/dev/tenstorrent/*`, `/dev/shm/TT_UMD_LOCK.*`, Open MPI shm and session dirs, processes of the job tag | the device and host census in `fabric_census.py` (from tt-blaze's `device_census.py`), over ssh on both hosts | H7 |
| from the logs: per-host time from launch to "Initializing Fabric", the sync outcome, "Try resetting the board", "Skipping RISC reset", "Waiting for lock", the wrapper's stop line, tt-run's job end line, each host's fabric-terminate and return-to-base timestamps | the driver parses tt-run's output | H4, H5, S10, the verdict |

### Verdict per cell

- **R5, no reset needed**: the rerun opened (control plane up, fabric synced, the workload passed), no reset between.
- **R6, no retrain, no validation**: every link up before the rerun; Retrain Count, CRC, Uncorr CW deltas 0
  across the cell; no link in "Retraining"; open time within 1.5x of the S0 baseline.
- **device state after the ending**: routers TERMINATED and eth at base (clean) or routers running and eth in
  kernel (death); recorded, not graded.
- **nothing left**: the host census diff is empty on both hosts.

## 6. Implementation plan

This section retains the design for the full matrix. The single-host harness and the clean W1/W2 dual-host baseline are implemented locally. The W4 stresses, failure-ending runner and resume protocol are planned.

Everything lives under `tests/tt_metal/tt_fabric/fabric_rerun_experiment/` in this repo: the plan, the census, the driver and its YAML, the
sbatch, the ttnn probe and the close-stress gtest. The census and the driver start from tt-blaze's
`tools/teardown_probe/hw/device_census.py` and `run_hw_array.py` (tt-blaze #6298), copied here so the experiment
needs only tt-metal.

### 6.1 Checkout and build (0.5 d)

- `/data/rsong/tt-metal-main-exp`: origin/main, built with tests so `fabric_unit_tests`, `test_tt_fabric`,
  `test_system_health`, `tt-run-rank` and `run_cluster_validation` exist (`./build_metal.sh --build-tests`,
  `CC=clang-20 CXX=clang++-20`, the kernel cache on `/data`). tt-exalens in the venv for the census.
- On NFS so both galaxies run the same binaries; `TT_METAL_HOME` points at it in the sbatch.

### 6.2 `tests/tt_metal/tt_fabric/fabric_rerun_experiment/fabric_census.py` (1 d)

- `snapshot(hosts, job_log=None) -> dict`: runs on each host over ssh: `tools/triage/check_eth_status.py` over all
  chips and channels (JSON out), the router status and termination words for every active eth core when a job log
  gave the sync address (else skipped and marked), the device census (fd holders, UMD locks, tt-smi snapshot) and
  the host census (processes of the job tag, Open MPI shm and session dirs).
- `diff(a, b) -> dict`: per link the counter deltas and state changes; per router the status transition; the
  host-side additions and removals.
- JSON schema: `{"t", "hosts": {host: {"links": {(dev, chan): {...}}, "routers": {(dev, chan): {"status",
  "term"}}, "eth_stage": {(dev, erisc): str}, "fd_holders", "umd_locks", "procs"}}}`.
- Read-only. Never opens a device through metal; tt-exalens reads L1 and the eth mailbox region without
  touching training.

### 6.3 `test_fabric_close_stress` gtest (built)

- `tests/tt_metal/tt_fabric/fabric_rerun_experiment/test_fabric_close_stress.cpp` (`FabricCloseStress.CloseUnderLoad`,
  in `fabric_unit_tests`) and its kernel `kernels/close_stress_sender.cpp`. Run through tt-run on both hosts like
  `MultiHost.*`: each rank opens its host's mesh under the job's mesh graph descriptor with FABRIC_2D, launches
  senders on every chip that nobody stops, checks that every sender's packet counter moves, floods for
  `TT_FABRIC_CLOSE_STRESS_SECONDS`, then closes the mesh with the senders running. It asserts nothing after the
  close; the census does.
- `TT_FABRIC_CLOSE_STRESS_CASE`: `flood_all` (S1: every chip floods a neighbour in its own mesh), `flood_remote`
  (S2: every chip floods its twin in the other mesh, so the route leaves through the exit chips' Z links),
  `flood_remote_oneway` (S2 from MPI rank 0 only), `connect_no_close` (S4a: senders send 64 packets and exit with
  the connection open), `close_after_term` (S4b: senders poll the router's status word over the NOC and `close()`
  only once it reads TERMINATED). `TT_FABRIC_CLOSE_STRESS_SENDERS` cores per chip (4), `TT_FABRIC_CLOSE_STRESS_SECONDS` (5).
- `TT_FABRIC_CLOSE_STRESS_LAUNCH`: `untracked` (default) launches through the slow-dispatch path
  (`slow_dispatch::LaunchProgramAsync`, as the host RDMA persistent kernels do), which the mesh command queue does
  not track, so the close goes straight to the fabric teardown with the senders running; it needs
  `TT_METAL_SLOW_DISPATCH_MODE=1`, since fast-dispatch firmware refuses a forced slow launch. `tracked` enqueues one
  mesh workload non-blocking: the close then waits for every launched core to go idle, forever unless
  `TT_METAL_OPERATION_TIMEOUT_SECONDS` bounds it (S8 meets S1: the command-queue destructor gives up with a
  warning and the teardown proceeds). This order, command queues before routers, was not in the plan as written.
- S3 (a backpressured receiver) has no separate case: a fabric unicast write is sunk by the destination router's
  own NOC write, so the only backpressure a sender sees is a saturated link, which S1 and S2 apply.
- The packet counter, the stop flag (never set) and the status scratch sit in each sender's unreserved L1.
  Test code only; nothing under `tt_metal/` changes. Every case ran on the mock dual galaxy (the launch path,
  the kernel build and the close; nothing executes there).

### 6.4 `tests/tt_metal/tt_fabric/fabric_rerun_experiment/fabric_rerun_experiment.py` (1 d)

- Built on tt-blaze's `run_hw_array.py`: a YAML (`fabric_rerun_2host.yaml`) lists the hosts, the workloads W1 to W4 with
  their commands, the endings E0 to E6 with their injection (log-line regex, target rank or host, signal), the
  stresses S0 to S11 (workload, knobs, repeat count), and the variants.
- Injection as in the mapper runner: a regex on tt-run's output names the moment; the action is a signal to
  tt-run, to a rank pid on a named host (over ssh, found by the job tag), to prted on a host, or the S11
  mailbox port-down through a helper that calls `run_cluster_validation --mode LINK_RETRAIN`'s port-down path
  on one link (same tool, `--skip-reinit` or the equivalent; to be confirmed when written).
- Per cell: C0, the run (bounded), C1, the rerun (bounded), C2, verdict, one JSON record under
  `results/fabric_rerun/<jobid>/<cell>.json` and the two tt-run logs.
- `--include-failures` enables E1 to E6; by default they are recorded as `xfail: not run`.
- `--resume-from <cell>`; never resets; stops the chain when a rerun fails.
- `build_rerun_report.py` renders the results table and the per-cycle trend into `plan.html`'s Results section
  (the same page, republished).

### 6.5 `tests/tt_metal/tt_fabric/fabric_rerun_experiment/fabric_rerun_2host.sbatch` (0.5 d)

- `#SBATCH -N 2 --exclusive -t 06:00:00`, partition `bh_sc36_2_120c_pod1` (or `bh_rev_c_sp4_A2A9`), the pair
  passed in ring order; the leaked-MCA cleanup and the `/data` TMPDIR from `blaze_k26_teardown.sbatch`; the
  health check; one `recover.sh` at the start (the baseline); then the driver.
- Logs under `/data/rsong/jobs/fabric_rerun/<jobid>/`.

### 6.6 Dry run on the mock (0.5 d)

The matrix against the dual-galaxy mock on the sandbox through tt-run: mock skips the fabric teardown, so
the device census is empty, but the injection, the parsing, the verdict logic and the expected-fail handling
are exercised end to end.

### 6.7 Hardware pass 1 (0.5 d) and stress (1 d)

Pass 1: E0 under S0 to S11 once, S0 ten times (about 3 h). Stress: 3 rotations of S0 to S4 on W2, then V1 to
V4 and the modes on the cells that failed or were marginal (about 5 h). Then the report (0.5 d).

Total about 7 engineer-days and 1.5 galaxy-pair days.

## 7. Running the clean dual-host baseline

```sh
# build (once)
cd /data/rsong/tt-metal-main-exp && CC=clang-20 CXX=clang++-20 ./build_metal.sh --build-tests

# Print the launch command, then actually execute W1 and its rerun on two local mock ranks.
E=tests/tt_metal/tt_fabric/fabric_rerun_experiment
python "$E/fabric_rerun_experiment.py" "$E/fabric_rerun_2host.yaml" --mock --dry-run
python "$E/fabric_rerun_experiment.py" "$E/fabric_rerun_2host.yaml" --mock --output build/fabric-rerun/mock-driver

# From the shared checkout on the Slurm cluster, run W1 and W2 on the allocated pair.
sbatch -p bh_sc36_2_120c_pod1 --nodelist=bh-glx-120-c01u02,bh-glx-120-c01u08 "$E/fabric_rerun_2host.sbatch"
# The job writes job-<id>/dual-host-summary.json and a directory per workload.
# Each contains rank-tagged logs and a read-only C0/C1/C2 snapshot from each host.
```

The clean baseline driver uses the pair as found and issues no reset, including at startup. Run one Slurm job at a time; a failed rerun stops the chain and the
operator decides; nothing is submitted to hardware until the host pair and the go are confirmed.

## 8. What the outcomes mean

- Every rerun opens: main already meets R5 for a clean close on two hosts; the plan's A1 (confirm TERMINATED)
  and A4 (reclaim a dirty fabric at open) become readback and speed, and the eth-side drain is about
  correctness under traffic, measured by H9's counters.
- A rerun fails with a router-sync timeout: V2 says whether it is skew (passes at 60 s) or a stale router (fails
  at 60 s too; the stage table names it); the census says what state it was in. That is A4's input.
- A link retrains or goes down: the ending that did it and the counters at C1 are the evidence for the link
  items (B2, B4) and contradict H1; the most important finding this experiment can make.
- Something is left on a host: a tt-run bug or the cross-host case of tt-metal #66310; the census names the pid.
- S11 needs a reset after the retrain: the clean close cannot be trusted under a dead link until the router's
  teardown checks the termination word inside its send loops (a fabric change, out of scope here, recorded for
  the plan).

## 9. The two-host campaign (the S cells and the endings on two galaxies)

`fabric_rerun_campaign.py` runs the cells of `fabric_rerun_campaign.yaml` on an allocated cabled pair, with the same
census and the same no-reset rerun as the clean baseline driver, and `fabric_rerun_campaign.sbatch` wraps it in
one two-node Slurm job (a W0 `Cluster.ReportIntermeshLinks` first, so the pair's cabling is on record).

- Workloads: W1 (the CI dual-galaxy fabric sanity gtest), W2 (`test_tt_fabric` cross-host traffic), W2soak
  (`soak_multi_mesh.yaml`, the same traffic with the iteration counts multiplied), W3 (`dual_host_probe.py`: each
  rank opens its 4x8 mesh under tt-run, checked all-gathers for `--work-seconds`, close; it prints
  `[probe r=R] <event> t=<unix>` so the driver has per-rank open, op and close times, which is S10).
- Clean cells, in order: S0 (W1, W2, W3 x3), S5 (W3 idle x10), S7 (`TT_METAL_DISABLE_MULTI_AERISC=1`),
  S8 (`TT_METAL_OPERATION_TIMEOUT_SECONDS=30` on W1; slow dispatch on W3, and with a 120 s router sync window),
  S6 (the soak). S9 has no two-host cell (1D is single-mesh only; the mux is refused on a multi-mesh fabric).
- Endings, run only with `--include-failures` and after every clean cell: E4 (`--job-timeout 90` on W2),
  E1 (SIGINT to tt-run once both ranks opened), E3 (SIGKILL rank 1's process on host B, found over ssh by
  its command line and not its wrapper), E5 (`pkill -9 prted` on host B), E6 (every rank on both hosts
  SIGKILLed), E2 (`TT_PROBE_FAULT=raise` on rank 1 after the op). Each is recorded as `expect: fail`.
- The trigger for a mid-run ending is "both ranks reported their mesh open" (W3) or "Fabric Initialized" on
  both ranks (W1/W2), plus a settle of a few seconds so traffic is flowing.
- W4 (`FabricCloseStress.CloseUnderLoad`, section 6.3) carries S1, S2 and S4, each its own group. Not in this
  campaign: S11 (the mailbox port-down).

```sh
E=tests/tt_metal/tt_fabric/fabric_rerun_experiment
python3 $E/fabric_rerun_campaign.py $E/fabric_rerun_campaign.yaml --mock --dry-run          # the launch lines
python3 $E/fabric_rerun_campaign.py $E/fabric_rerun_campaign.yaml --mock --cells S0-W1,S0-W3 --output build/fabric-rerun/mock
PYTHON_ENV_DIR=<venv with ttnn deps and tt-exalens> sbatch -p <pod partition> -w hostA,hostB $E/fabric_rerun_campaign.sbatch
FABRIC_CAMPAIGN_ARGS="--include-failures" PYTHON_ENV_DIR=... sbatch ... $E/fabric_rerun_campaign.sbatch
```

The record is `job-<id>/campaign-summary.json` (one entry per cell: the commands, both runs' exit, wall time,
ranks that passed, the probe times, the sync-timeout / "Try resetting" / "Skipping RISC reset" / "Waiting for lock"
lines if any, the C1 and C2 census diffs, R5, R6, the verdict) plus the per-cell logs and censuses.
