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
