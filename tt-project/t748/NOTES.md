# t748: 10Eros H3 phase 2 (o80): ring attention split and VAE decode, go/no-go per lever

Status: in progress (started 2026-11-21 00:31 PST). No code lands from this task (notes and
measurements only).

## Starting point (existing data, nothing new measured yet)

- Steady t2v clip at HiFi2 (#697 job 702): 11.19 s; steps 2.25 s; VAE 1.37 s wall (1.23 s device).
- LoFi ring matmuls (#707, now default on f4651b30096): step 2261 -> 1902 ms, clip 11.15 -> 9.69 s.
- Ring SDPA at HiFi2: 30.5 ms per call, 50 calls per step, 1.52 s per step (68%).
  LoFi saved 359 ms per step = 7.2 ms per call, so a LoFi call is about 23.3 ms
  (derived from step times, not measured per op), 1.165 s per step, 4.66 s per clip.
- Work per call per chip: 14 heads x 9216 local tokens x 73,728 ring tokens x 128 x 2
  (QK and PV) = 2.44 TMAC. About 80 TMAC/s at HiFi2 and 104 TMAC/s at LoFi.

## Open question

How the per-call time splits between matmul compute, softmax and K/V ring transfer wait.
The ops CSV has only spans per RISC, so it cannot answer this.

## Plan

1. Read the ring SDPA kernels to name the wait points (done below as it lands).
2. If needed, one or two blx06 broker jobs: the single-op ring SDPA harness at the 10Eros
   shape with LoFi, with device zones that separate wait from compute. Own worktree only.
3. Size VAE levers from job 702's profile.
4. Ranked lever list with go/no-go.

## Findings from code and existing data (2026-11-21 00:55 PST; estimates, not yet measured)

Kernel paths are under ttnn/cpp/ttnn/operations/transformer/sdpa/device/ at f4651b30096.

- Shape per chip: 14 heads, 288 local token tiles, K total 73,728 tokens; q chunk 8 tiles,
  k chunk 16 tiles; 110 worker cores (11x10), last column kept for the K/V all-gather
  (4 of its 10 cores are used).
- HiFi2 -> LoFi saved 7.2 ms per call. That is one fidelity phase of the matmuls
  (about 14.4 cycles per tile-matmul over 676k tile-matmuls per core per call). So at LoFi the
  matmul FPU time is about 7.2 ms of the 23.3 ms call, and about 16 ms is everything else:
  exp, max reduce, pack/unpack and any K/V wait. That 16 ms is what the device job must split.
- exp_approx_mode=False is not a lever: the main softmax exp already hardcodes the approximate
  exp (compute_streaming.hpp, exp_packthread_tile<true, ...>); the flag only touches the
  first-column rescale and the normalize.
- Slot balance: flat_q_split(504 chunks, 110 cores) gives 64 cores 5 q chunks and 46 cores 4.
  The busiest core does 40 tile-rows against an ideal 36.65 (9% over). With 110 cores no
  tile-aligned q chunk does much better. Cores with fewer chunks process dummy K/V chunks, so a
  head chain runs in lockstep and its slowest link paces it.
- K/V reaches each core by one injector core per head chain (DRAM read) and core-to-core NoC
  forwards (ring_joint_reader.cpp k_chain/v_chain). The only ring wait is one semaphore sync
  per ring iteration (reader line 933-938).
- The kernel's stage zones (Q@KT MM+Pack, SUB, EXP, Reduce max, QKT@V MM+Pack, ...) exist but
  are compiled out (profiling_enabled=false), and the streaming profiler build drops them too.

## Measurement design (step 2)

Single-op ring SDPA harness (tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py config
minimax_h3_10s_768p, q=256 k=512) on blx06 through its broker, legacy device profiler, LoFi
injected by my own driver. Profiling-only kernel edits in worktrees/t748 (never pushed):
cycle accumulators emitted once per core per call for (a) the compute kernel's K, Q and V
waits, (b) its stage zones, (c) the reader's ring sync, DRAM fetch, chain receive and forward.
Tree on blx06: hardlink copy of #702's staged build (same C++ and kernels as f4651b30096).

## Instrumentation as built (2026-11-21 01:20 PST)

- Worktree tt-project/worktrees/t748 (blx04, detached at f4651b30096, uncommitted, never pushed): 2 new
  headers (tt_metal/hw/inc/api/debug/t748_prof.hpp, t748_level.hpp) and edits to circular_buffer.h,
  compute_streaming.hpp, ring_joint_sdpa.cpp, ring_joint_reader.cpp, ring_joint_writer.cpp and
  fused_op_receiver.hpp. Each RISC sums cycles per slot and emits one profiler data row per slot at
  kernel end: data = slot << 56 | count << 32 | cycles.
- Slots: 0..31 time blocked in CB wait_front / reserve_back by CB id; 32 kernel_main; 33..45 compute
  stage zones; 46 other; 47 RING_SYNC; 48..50 K recv / DRAM / forward; 51..53 V the same; 54 Q_READ;
  100+n maps CB argument n to its CB id. Level header: 0 off, 1 waits and dataflow scopes, 2 also zones.
- Staged on blx06 by stage748.sh: worktrees/t748 = hardlinks of #702's built tree plus the 8 files
  (stamp f4651b30096+298a20c8289fa912, 1329 kernel sources verified by git hash-object). Ledger #5670
  (ends 2026-11-28 01:19 PST; undo removes worktrees/t748, tt-project/t748 and data/t748 on blx06).
- Job: run748.sh <arm> (arms lofi2 lofi0 hifi2 = fidelity + level), one ring SDPA call x2 at H3's shape
  through tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py's runner, DRAM device profiler, 540 s cap.
  Chain: chain748.sh (chain_job, 2 tries per arm), then reduce748.py on blx06; small files come back to
  blx04 data/t748/out_<arm>/ (table.txt, summary.json, key.txt, driver.json).
- First two submits were refused (scripts not executable); fixed by chmod (28cccd96423). First job: 100.

## VAE decode: sized from existing data (job 702, HiFi2 head; the LoFi default does not touch the VAE)

Source: data/t697/analysis700/breakdown.txt and t697/NOTES.md lines 283-362. VAE wall 1.373 s, device
1.232 s, 5806 ops; 468 attention blocks at 1824 tokens per chip.

| program (468 calls each unless noted) | s per clip | tile-matmuls per s per chip |
| --- | --- | --- |
| MLP up matmul 2048 -> 16384 | 0.382 | 2.29 G |
| qkv matmul 2048 -> 6144 | 0.162 | 2.02 G |
| SDPA 32 heads x 1824 x 64 | 0.147 | |
| MLP down matmul 8192 -> 2048 | 0.139 | 3.13 G |
| RMS norm (936) | 0.080 | |
| LayerNorm (936) | 0.055 | |
| proj matmul 2048 -> 2048 | 0.052 | 2.1 G |
| create heads | 0.052 | |
| gathers, concat, small ops | about 0.11 | |

For scale: the DiT's FF up runs at 2.52 G, FF down at 2.74 G, ring SDPA at 2.44 G (HiFi2). The VAE's
matmuls are in the same class, so they are not badly laid out; there is no cheap "fix the slow op".

Levers:
- LoFi on the VAE matmuls and SDPA. Measured LoFi savings on ops of this class: 21% on FF up (#721),
  24% on ring SDPA (#731). Applied: 0.21 x (0.382 + 0.162 + 0.052) + 0.30 x 0.139 (MLP down is the
  most FPU-bound, so a higher share) + 0.24 x 0.147 = about 0.20 s per clip at most. Quality risk is the
  highest of any lever: the VAE writes pixels directly, and both bf8 weights and FF-up LoFi were
  already dropped on PSNR. No-go (under 0.3 s and risky).
- Host side: device idle 0.126 s per chip during the decode plus a 0.146 s host tail. If both went to
  zero: 0.27 s; a real change gets a fraction (VAE tracing gave no gain in #697, readback at most
  0.13 s and is on the do-not-redo list). No-go.
- Norms (0.135 s for both kinds) and gathers (0.074 s): each under 0.15 s even if free. No-go.

Verdict: no VAE lever reaches 0.3 s per clip.

## Status and next step (2026-11-21 01:25 PST)

- Chain chain748 runs detached (launched 01:19 PST by run 2849; log tt-project/t748/chain748.log, results
  chain748.results, exit code in chain748.done and in state/runs/2849/chain748.rc). Arms lofi2, lofi0,
  hifi2, one blx06 broker job each. Job 100 (lofi2) was queued at 01:22 PST behind sulphur's yield guard
  job 099. It is also the compile test of the instrumented kernels.
- Next: when the chain ends, read chain748.results, then data/t748/out_<arm>/table.txt on blx04.
  Chain exit 21 = the lofi2 job never completed: read out_lofi2/key.txt and the job log's last 20 lines
  (blx06: tt-device-mcp logs -j <id>), fix the kernel edit in worktrees/t748, rerun stage748.sh, relaunch
  with CHAIN_NAME=chain748b. Exit 22 = a later arm failed: judge from the arms that completed.
- How to read table.txt: compute-bound if the reader's blocked time on the K/V CBs is large and TRISC0's
  wait on K/V/Q is small; transfer-bound if TRISC0 waits on K/V and the reader's time sits in RING_SYNC,
  K/V_RECV or K/V_DRAM; writer-bound if TRISC2 waits on the out CB. Upper bound of a transfer lever =
  wait share x 23.3 ms x 200 calls per clip. Cross-checks: lofi0 op time against 23.3 ms, hifi2 against
  30.5 ms (job 702), lofi2 against lofi0 (instrumentation overhead).
- Then: the ranked lever list here and in the hand-off, a follow-up per 'go' lever, and the o80 receipt.

## For a continuation: only what is left (2026-11-21 01:27 PST)

- Broker jobs (blx06): job 100 = arm lofi2 (queued 01:22 PST). The chain submits lofi0 and hifi2 itself;
  their ids appear in tt-project/t748/chain748.state and chain748.results (ignored by git, on blx04).
- Output: on blx06 /home/smarton/fasth3/data/t748/out_<arm>/ (<arm>.log, key.txt, driver.json,
  profile_log_device.csv, complete). Reduced files (table.txt, summary.json, reduce.log) are written there
  and copied to blx04 /home/smarton/fasth3/data/t748/out_<arm>/ by the chain.
- The chain is done when tt-project/t748/chain748.done exists (it holds the exit code: 0, 21, 22 or 40).
  Probe: tt-project/harness/bin/ttp detach --check tt-project/state/runs/2849/chain748.rc
- If the chain died before reducing an arm whose job completed, the commands still to run are (CPU only):
    tt-project/t702/blx06-sh.sh "bash /home/smarton/fasth3/tt-metal/tt-project/t748/post748.sh <arm>"
    rsync -a --max-size=20m --exclude=home --exclude='*.csv' -e "ssh -o BatchMode=yes" \
      g14blx06:/home/smarton/fasth3/data/t748/out_<arm>/ /home/smarton/fasth3/data/t748/out_<arm>/
  A missing arm: relaunch the same chain (it adopts recorded jobs):
    ttp detach chain748 --idle-ok "waits on the blx06 broker" -- bash tt-project/t748/chain748.sh
- Then the one judging step: read out_<arm>/table.txt (SUMMARY lines first), write the ranked lever list
  with go/no-go below, one follow-up per 'go' lever, ttp obligation receipt o80. Do not rerun anything
  that already has a table.txt.
- Done so far and not to redo: the VAE sizing (above; no VAE lever reaches 0.3 s per clip), the
  instrumented build and its staging (ledger #5670), the scripts.
- Sizing fact for the list: at LoFi t2v runs 1902 ms per step (#707), ring attention 50 x 23.3 ms =
  1.17 s of it, 4.66 s per clip. 0.3 s per clip = 1.5 ms of the 23.3 ms call (6.4%).

## Result (2026-11-21 02:00 PST): ring attention is compute-bound; no lever reaches 0.3 s per clip

Jobs: blx06 broker 100 (lofi2), 103 (lofi0), 104 (hifi2), all exit 0, 32 chips after each
(tt-project/t748/chain748.results). Each job ran the ring SDPA op twice at H3's shape on all 32 chips;
the table has 64 kernel-run groups per arm (32 chips x 2 calls) and they agree within 0.03 ms.
Tables: /home/smarton/fasth3/data/t748/out_{lofi2,lofi0,hifi2}/table.txt (blx04). Raw CSVs stay on blx06
(ledger #5670, ends 11-28). The instrumentation diff is saved as data/t748/t748-instrumentation.patch.

Op kernel time per call (longest kernel on a chip): LoFi without zones 20.59 ms, LoFi with zones 22.27 ms
(the zones cost 1.7 ms), HiFi2 with zones 26.43 ms. Host time per call, as the driver logged it:
SUMMARY arm=lofi0 host call ms: 1694.06, 22.29 (fidelity seen ['MathFidelity.LoFi'])
SUMMARY arm=lofi2 host call ms: 1943.87, 23.89 (fidelity seen ['MathFidelity.LoFi'])
SUMMARY arm=hifi2 host call ms: 1651.28, 28.72 (fidelity seen ['None'])
The LoFi host call (second, warm) is within 1 ms of the 23.3 ms per call derived from the e2e runs, so the
harness matches production. Not explained and not chased: the harness shows HiFi2 -> LoFi saving 4.2 ms
per call, the e2e step times gave 7.2 ms.

The split at LoFi (means over the 110 compute cores, zones on, kernel 20.39 ms mean, 22.16 ms median):
- K/V transfer wait seen by the compute kernel: 0.12 ms on k_in, under 0.05 ms on v_in: about 1%.
  The ring sync is 0.000 ms. The reader spends 8.0 ms (39%) blocked on full k_in/v_in buffers, so it is
  ahead of the compute kernel, not behind. The writer idles 17 ms on its signal buffer.
  One core waits up to 18.7% on k_in, but the slowest core is only 0.12 ms over the median, so no
  starved core paces the op.
- Softmax(Q@KT) phase: 11.0 ms (54%). The pack thread paces it: exp 4.2 ms + pack 3.8 ms + Q@KT pack
  2.3 ms + reduce max 0.8 ms = 11.1 ms. The math thread's Q@KT matmul is 3.8 ms and it then idles about
  2.5 ms (its SUB zone is 4.6 ms at LoFi against 2.1 ms at HiFi2 for the same work).
- Softmax@V phase: 8.9 ms (44%): V matmul 4.9 ms on the math thread, the correction step 1.4-2.8 ms.
- Core balance: 64 cores do 5 q chunks (40 tile-rows), 46 do 4. Without zones the 5-chunk cores take
  20.42 ms and the 4-chunk cores 16.76 ms (from mean 18.89 ms): 3.66 ms per chunk plus 2.1 ms fixed.

Ranked levers (200 ring calls per clip; all figures are upper bounds, none measured as a change):

| # | lever | upper bound, s per clip | evidence | size | quality risk | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Even q split across cores (cores get 36-37 tile-rows through unequal q chunks; today the max is 40) | 0.27 (0.31 if kernel time were purely proportional to rows) | 5- vs 4-chunk kernel times above: 2.1 + 37 x 0.4575 = 19.05 ms against 20.42 ms | medium, C++: program factory split plus per-core chunk size in the reader, compute and writer kernels of a shared op | none expected (rows are independent; same-seed sha256 would prove it) | no-go: under 0.3 s, and the bound assumes unequal chunks add no cost |
| 2 | Balance the softmax phase between the pack and math threads (move exp or pack work off the pack thread) | 0.25 | pack thread busy 11.1 of 11.2 ms, math thread idle 2.5 ms; best case moves 1.27 ms | large, C++ kernel and LLK (exp on the pack thread is an LLK feature) | low if the same exp is kept | no-go |
| 3 | VAE: LoFi on its matmuls and SDPA | 0.20 | VAE section above (job 702 breakdown, #721 and #731 savings rates) | small, Python | highest: the VAE writes pixels; bf8 and FF-up LoFi already failed on PSNR | no-go |
| 4 | VAE host side (device idle 0.126 s + host tail 0.146 s) | 0.27 if both went to zero | VAE section above | medium, Python | none | no-go: a real change gets a fraction; readback and tracing are already ruled out |
| 5 | VAE norms and gathers | under 0.15 each | VAE section above | medium | low | no-go |
| 6 | Ring K/V transfer (forwarding, DRAM injectors, ring sync) | 0.03 | compute kernel waits 0.12-0.17 ms per call on K/V | medium, C++ | none | no-go: the open question from #697 is answered, the op is compute-bound |

Conclusion: every lever is under 0.3 s per clip, so the phase-2 search stops here and no follow-up is
queued. If the 0.3 s line is ever relaxed, lever 1 is the one to try first: it is the largest, and the
output should stay bit-identical. Levers 1 and 2 are independent (about 0.5 s together at best) but need
a medium and a large kernel change in an op other models share.
Left in place: worktree tt-project/worktrees/t748 on blx04 (instrumented, uncommitted, never pushed) and
the staged tree on blx06 (ledger #5670, its undo removes it; ends 2026-11-28 01:19 PST).
