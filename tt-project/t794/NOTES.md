# t794: Sol at 10 s, two runs of one seed differ

Times are PST (2026-11-27).

## Final state (03:55 PST 11-27): fix proven at 243 frames on two boxes; the 158-frame check is the one open item

- Cause: the K gather of the next block was not held behind a ring barrier (section "Suspected cause").
- Fix: commit a182fbb4a6a5 (+ docstring 9142aca30618) on `ttp/t794-sol-at-10-s-two-runs-of-one-seed-differ-`,
  base f5a3c0431f34. Sol path only (H3_SOL_ATTN=1, default off). Not pushed: the review lands it.
- 243 frames: fix 5 of 5 gens equal the reference md5 1751e9fdbd54f95cab94b9edd49faec1 (exabox job 240214: 3,
  blx04 job 796: 2); base 3 of 3 differ (19.72, 18.26, 19.1 dB). Same md5 on both boxes.
- Per step: blx04 1414 (base) vs 1414 and 1415 (fix); exabox 1476 and 1485 (base) vs 1484, 1493, 1495 (fix).
- 158 frames with the fix: NOT measured. Job 796 died at its first 158-frame gen, in my driver (below). All 4
  device jobs of the spec are used, so no fifth job from this task. Ready to run for whoever is given one job:
  `ttp detach chain794 --idle-ok "waits on the blx04 broker" -- bash tt-project/t794/chain794.sh 158`
  (spec-158.txt, `run794.sh 158`: one load, 158 frames only, plan sync,plain,fix,fix,plain,fix, about 160 s;
  device-lint passes at 03:50 PST). Result: /home/smarton/fasth3/data/t794/out/t794-158/result-<pid>.json,
  every `fix` gen must have `same_as_ref` true. Known before the fix: 15 of 15 gens equal at 158 (job 699, #773).
- Hash arm (mask-hash-243-gen1-vs-gen2): never reached, dropped. The barrier on the K gather alone restores the
  reference, which already places the first differing tensor at the gathered K's buffer.

The sections below are the history, oldest first.

## State (01:45 PST)

- Fix and CPU test: commit a182fbb4a6a5 on `ttp/t794-sol-at-10-s-two-runs-of-one-seed-differ-` (base f5a3c0431f34).
  `SolPrepass._gather(..., barrier=True)` for the K gather: it waits on a ring barrier before any chip sends.
  Not yet proven on a device.
- Device run submitted to exabox: run `t794-cause-1127T093130`, node bh-glx-120-a07u08.
  Build job 240124 (CPU only, new tree `t794`), then the device job, up to 3 parts of 10 min (`--repeat 3`).
  Job count: 1 build job (no device) + at most 3 device jobs = at most 30 box-minutes. One job of the 4 is kept back.
- Nothing ran on blx04 for this task. blx04 is free again since 01:27 PST (order o126); it is the fallback, see below.

## Next step

1. `tt-project/exabox/submit.sh status t794-cause-1127T093130` (exit 0 once the run ended).
2. `tt-project/exabox/submit.sh fetch t794-cause-1127T093130`; results in
   `/home/smarton/fasth3/data/exabox/t794-cause-1127T093130/t794/`: `result-<job>.json`, `hashes-<job>.json`,
   `progress.json`, `href.json`; logs `h3-<job>.log` one level up.
3. Read it with the table below, fill the cells, write result.json.

## Suspected cause (from the static read)

The K gather of block L+1 had no barrier and takes a fresh output buffer. The allocator can place it where
block L's mask or pooled K/V were (freed right after the sparse op was queued). A chip that finished the sparse op
of block L early then writes its K slice into that buffer on a slower chip, whose sparse op of block L is still
reading it. The SP ring is only held together by the K/V gathers, so the lead is per block: at 243 frames the sparse
op takes about 17 ms on the slowest chip against about 9.5 ms for the rest of a block, at 158 frames about 9 ms, so
6 s clips repeat and 10 s clips do not.

Ruled out by reading: stale or unwritten rows in the pool outputs and the mask, stale moment tiles, top-k or
address-order ties (the route is a threshold compare), a host cache keyed without the length, cross-chip effects
inside the route. CPU (`cpu_repeat.py`, 243-frame shapes, two processes): the host side of the pre-pass repeats
bit for bit.

## The device plan (driver `test_t794_drive.py`, job script `h3-794.sh`)

Default plan, in order, one seed, 9 steps, 1344x768:
`sync,plain,fix,plain,fix,fix,synchash,hash,sync@158,fix@158,fix@158,plain@158,hash,dense,dense`

- `sync`: device sync before every pre-pass call, K gather without barrier: the base code with no chip ahead. The
  reference. Each job part starts with one if it has none.
- `plain`: base code (no barrier). `fix`: the tree's code. `synchash`/`hash`: crc32 per chip of q_bar, kc_local,
  vc_local, mask, pooled_k, pooled_v for forwards 1-3 (SP ring of TP rank 0), reference and compared run.
- `dense`: Sol off, twice (is dense repeatable at 243: not in any existing log).

How to read it:

| Result | Meaning |
|---|---|
| `sync` md5 equal across job parts | the reference repeats; the difference comes from chips running ahead |
| `sync` md5 differ | not (only) a cross-chip race: look at `hash` first difference; cause still open |
| `plain` differs from `sync` and from each other | the difference reproduces on this node |
| `plain` equals `sync` every time | it does not reproduce on exabox: run the same driver on blx04 (one job) |
| `fix` equals `sync` (3 of 3) at 243, and at 158 | fix holds: cells fix-243-md5 and fix-158-md5 |
| `fix` differs | try `kv` (barrier on K and V) in the job kept back: `--env T794_PLAN=sync,kv,kv,kv` |
| `hash` first difference: pool outputs on a few chips at call c, call c-1 equal | the sparse op of block c-1 read a buffer being overwritten on those chips (the suspected cause) |
| `hash` first difference: only pooled_k / pooled_v | the gather itself |
| `hash` first difference: only mask | the route |

`hashes-<job>.json` `addr` rows: [K gather out, V gather out, mask, pooled K, pooled V] buffer addresses per call:
the K gather output of call c+1 sitting at an address of call c's mask or pooled K/V is the reuse the cause needs.

Per-step cost of the fix: `denoise breakdown` lines of `plain` against `fix` in the same job part (same node).
Expected about 3 ms per step (50 K gathers, about 60 us each).

## Orders

- o123 / o126 (blx04 users first, then free again): no job of this task went to blx04; device work is on exabox.
- o124 point 2: one batched plan (one model load per job part, all arms and both lengths), weights already
  converted on the node by t778, no tau arms. Point 1 (the 1.4 s outside the steps) is not this task.

## 01:50 PST

- Branch head is now 9142aca30618 (docstring wording only, on top of a182fbb4a6a5, which is what the exabox tree
  runs). CPU test at the head: 1 passed; with base f5a3c0431f34's sol_prepass.py: 1 failed.
- `ttp checks` on 9142aca30618: rc 1 at harness/checks/ltx-unit-tests.sh, 7 failed / 175 passed / 2 skipped, all 7 in
  models/tt_dit/tests/unit/test_ltx_dit_trace_reload.py ('Pipe' object has no attribute 'ccl_manager'). Same on the
  base (runs 3004 and 3007 of other tasks); LTX tests, not touched (LTX work is stopped).
- Ponytail review (opus, fresh context): no block findings, 3 nits on the test, left as they are.
- The driver in the exabox run folder was replaced once before the device job started (address reads guarded);
  it equals the committed tt-project/t794/test_t794_drive.py (md5 5aff22ce831d2051fba20c55dbfb297f).

## State at 03:15 PST 11-27: cause proven at 243 frames; last device job goes to blx04

### Result so far (exabox job 240214, node bh-glx-120-a07u02, one model load)
Code a182fbb4a6a5 (the head 9142aca30618 changes a docstring only), seed 0, 9 steps, 243 frames, 1344x768.
`sync` = base code with a device sync before every pre-pass call (the reference), `plain` = base code, `fix` = the
K gather waits on a ring barrier.

| gen | mode | md5 video | same as reference | PSNR vs reference | ms/step | whole gen |
|---|---|---|---|---|---|---|
| 0 | sync | 1751e9fdbd54f95cab94b9edd49faec1 | reference | - | 1572 | 274.0 s (first gen) |
| 1 | plain | 8809b03ba8bea5c45b01c82b0e533910 | no | 19.72 dB | 1476 | 14.9 s |
| 2 | fix | 1751e9fdbd54f95cab94b9edd49faec1 | yes | - | 1484 | 15.0 s |
| 3 | plain | adcc8a848a4396cfc39bc2a651167270 | no | 18.26 dB | 1485 | 15.0 s |
| 4 | fix | 1751e9fdbd54f95cab94b9edd49faec1 | yes | - | 1493 | 15.0 s |
| 5 | fix | 1751e9fdbd54f95cab94b9edd49faec1 | yes | - | 1495 | 15.0 s |

- Base code: 2 of 2 gens differ from the reference and from each other, already after forward 1.
- With the fix: 3 of 3 gens equal the reference (video and audio md5; audio ec2dc0813e9d743c8d96d01c243bcfce).
- The same video and audio md5 are what blx04 gave for task 773's first gen
  (/home/smarton/fasth3/data/t773/out_time-243/run.log), so the fixed output agrees across two boxes.
- Per step: plain 1476, 1485; fix 1484, 1493, 1495. Both arms drift up about 5 ms per gen in run order. Fix gen 2
  against the mean of its two plain neighbours (1480.5): +3.5 ms. Mean of fix minus mean of plain: +10 ms (0.7%),
  which includes the drift. Whole gen: 14.9-15.0 s in both arms (8 forwards), so the two views agree: no cost that
  shows above the drift. The barrier is on the Sol path only (H3_SOL_ATTN=1, default off).
- Files: /home/smarton/fasth3/data/exabox/t794-cause-1127T093130/t794/result-240214.json.

### Where the time of the three exabox jobs went
| job | node | weight load | kernel compile | gens finished | end |
|---|---|---|---|---|---|
| 240145 | bh-glx-120-a07u02 (first FastH3 use: cold disk) | all 10 min (transformer cache 231 s, text encoder over 260 s) | none reached | 0 | exit 75 |
| 240177 | same | about 100 s | the rest: new build, cache 106754 -> 108515 M | 0 | exit 75 |
| 240214 | same | 27.8 s | inside the first gen: 274 s (first step 38.9 s, preamble 17.1 s, the rest text encoder and decode first runs) | 6 (5 warm gens of 15 s) | exit 75: a hashed gen needed 101 s, 73 s were left |

Lesson: a new build tree on a new exabox node costs two 10 min jobs before the first gen. Device jobs used: 3 of the
4 allowed, 30 box-minutes (plus build job 240124, CPU only). The run's "FAILED" status only reflects exit 75
(plan open); the 243-frame comparison is complete.

### Last job (4 of 4): blx04 broker, one batched preemptable 600 s job
Why blx04: weights and kernels are warm there (task 773's cache, hard-linked to /home/smarton/fasth3/data/t794/jit),
the fault was first seen there, and exabox would need the 158-frame kernels compiled cold.
- Built tree worktrees/t764 (dd353bb06b04; ttnn/ and tt_metal/ equal f5a3c0431f34), Python from worktrees/t794.
- Files: run794.sh (job), spec-fix.txt, blx04-submit.sh, chain794.sh (resubmits only after a preempt).
- Plan, most important first: sync, plain, fix, fix (243) | sync@158, fix@158, fix@158, plain@158 | synchash, hash
  (243, forward 1: the first tensor that differs).
- Expected on blx04: load about 150 s, first gen 57 s, warm gens 14 s, first gen at 158 about 40 s.
- Results: /home/smarton/fasth3/data/t794/out/t794/result-<pid>.json, hashes-<pid>.json, progress.json;
  log /home/smarton/fasth3/data/t794/out/run-<n>.log. Chain: t794/chain794.log, chain794.state, chain794.done.

### Result of the last job: blx04 broker job 796 (g15blx04, ended 03:38 PST, 215 s on the device, queued 813 s)
Tree 9142aca30618 (Python) on built tree worktrees/t764, seed 0, 9 steps, 243 frames, model load 62.6 s.

| gen | mode | md5 video | same as reference | PSNR | ms/step | whole gen |
|---|---|---|---|---|---|---|
| 0 | sync (reference) | 1751e9fdbd54f95cab94b9edd49faec1 | - | - | 1537 | 42.3 s (first gen) |
| 1 | plain (base code) | b95ce91ba22a7b4cbdbfea0db474e2a6 | no | 19.1 dB | 1414 | 15.5 s |
| 2 | fix | 1751e9fdbd54f95cab94b9edd49faec1 | yes | - | 1414 | 15.7 s |
| 3 | fix | 1751e9fdbd54f95cab94b9edd49faec1 | yes | - | 1415 | 14.4 s |

- Per-step lines, verbatim. plain: `denoise breakdown: preamble 0.1s (rope 0.0s) | first step 1.4s | steady 9.9s
  over 7 steps (1414 ms/step)`. fix: `preamble 0.1s (rope 0.0s) | first step 1.5s | steady 9.9s over 7 steps
  (1414 ms/step)` and `first step 1.4s | steady 9.9s over 7 steps (1415 ms/step)`.
- Reconciled: 9 steps = first step 1.4-1.5 s + 7 steady steps 9.9 s + the last step, about 12.8 s of denoise in
  both arms; the rest of the 14.4-15.7 s is text encode, VAE and audio decode, which the fix does not touch.
- Audio md5 of both fix gens ec2dc0813e9d743c8d96d01c243bcfce (= reference and = exabox); plain 8ca244ec...
- The reference md5 is the same as on exabox and as task 773's first gen on blx04.
- Barrier count per fix gen: 400 K gathers with the barrier, 400 V gathers without.
- Files: /home/smarton/fasth3/data/t794/out/t794/result-3776120.json, progress.json; log out/run-0.log.

Why the job ended "failed" (exit 1) after gen 3: the plan's next entry was `sync@158`. Its denoise ran (`steady
6.1s over 7 steps (877 ms/step)`), then the audio decode raised. First error line (run-0.log:864):
`E   RuntimeError: audio CCL is not prepared for this decoder/shape; warm before capture`
(models/tt_dit/models/audio_vae/vocoder_ltx.py:497). With LTX_TRACED=1 the audio decoder keeps the trace of the
first clip length and refuses a second shape in the same model load. A fault of my mixed-length plan, not of the
fix: task 773's job 699 ran 158 frames alone. Last lines of the log:
```
FAILED ../../../tt-metal/tt-project/worktrees/t794/models/tt_dit/tests/models/minimax_h3/test_t794_drive.py::test_t794_eros[blackhole-4x8] - RuntimeError: audio CCL is not prepared for this decoder/shape; warm before capture
================== 1 failed, 2 warnings in 205.93s (0:03:25) ===================
BuildKernels | JIT cache stats: 1428/1448 hits (98.6%)
Device | Closing user mode device drivers
UMD | Cluster destructor completed.
[t794] rc=1 plan 0 -> 4
T794_EXIT=1
```
Broker after the job: device healthy, no reset needed.

Device jobs used: 4 of 4 (exabox 240145, 240177, 240214 on bh-glx-120-a07u02; blx04 796). Nothing of this task
runs on any box (blx04 broker at 03:52 PST: jobs 795-798 all ended, none of this task queued; exabox run
t794-cause-1127T093130 ended 02:57 PST by `exabox/submit.sh status`; no chain794, run794 or h3-794 process here).
run794.sh now takes the clip length as its argument and runs one length per job.

## Review #811 (2026-11-27): 158-frame check and landing state

Verdict on 9142aca30618: pass, no blocking finding. Not blocking: the device bench in
`test_sol_prepass_minimax_h3.py` still times `_gather` without the barrier.

158-frame check (6 s, 1344x768, 10Eros-Max, seed 0, 8 steps), blx04 broker job 806, 04:40-04:43 PST,
`/home/smarton/fasth3/data/t794/out/t794-158/result-2483963.json`:

| gen | mode | same_as_ref | PSNR against the reference | ms/step | wall s |
|---|---|---|---|---|---|
| 0 | sync (reference) | true | - | 876 | 29.74 |
| 1 | plain | true | identical bytes | 760 | 9.08 |
| 2 | fix | true | identical bytes | 761 | 9.67 |
| 3 | fix | true | identical bytes | 761 | 9.75 |
| 4 | plain | true | identical bytes | 761 | 8.59 |
| 5 | fix | true | identical bytes | 761 | 9.64 |

All six clips: video md5 2bbbc0a78bc5a9a159675ce44fe2f8c4, audio md5 8f6b11b2e294a56f36e1ebd7ec32a4f8.
The fix gives the reference bytes 3 of 3 times. Plain Sol also matched at 158 frames: the race shows only at
243 frames. The barrier costs 0-1 ms per step at 6 s.
CPU test `test_sol_prepass_gather_minimax_h3.py::test_k_gather_waits_on_a_ring_barrier`: passes on the fix
(9142aca30618 and its rebase 4f2e44f50ab5), fails on the base at the barrier assert.

Landing: the two commits rebased onto ltx-rt db64696263a9 are 4f2e44f50ab5 (tree ae2c5ed282a4). The standard
Sol-off e2e on that head has not run yet: blx04 jobs 819 and 827 ended at pytest collection (the job script
named a test id without the box's arch prefix; fixed in t811/run811.sh, root commit 53b18318ba24). It is
restaged as chain811c (08:22 PST); results go to /home/smarton/fasth3/data/t811/out/ (`bash t811/judge811.sh`).
