# t773: Sol mask reuse or fixed masks on H3: notes

Times are PST. Files: `tt-project/t773/` in the project root (scripts), `/home/smarton/fasth3/data/t773/` (data).

## What runs (run 2959, started 21:25 PST 11-26)

- `chain773.sh` (launched 21:56 PST with `ttp detach chain773`, rc file `tt-project/state/runs/2959/chain773.rc`,
  marker `tt-project/t773/chain773.done`, rows in `tt-project/t773/chain773.results`):
  1. `time-243` (job 696) and `time-158`: 10Eros-Max, Sol on, 8 forwards, one length per job. One cold gen with
     synced per-stage times and mask dumps (6 s: also Q/K of layers 0,12,24,36,48), then timed gens interleaved in
     one process: `sol`, `pre2x` (whole pre-pass twice), `route2x`, `pool2x`, `gather2x`, then `held` (mask and
     pooled K/V of each layer's first call kept: no pre-pass work after forward 1; output differs, PSNR against
     `sol` is logged). Cost of a stage = its 2x mode minus `sol` in steady ms/step. The 2x modes must give the md5
     of `sol`. This is a duplication measure inside one process, not a code A/B.
  2. `report.py --gate` writes `/home/smarton/fasth3/data/t773/gate.json`. Only if the whole pre-pass costs at
     least 2% of the Sol step at either length, the chain adds the dump jobs `dump-158-city`, `dump-158-kitchen`,
     `dump-158-fox1` (seed 1), `dump-243-city` (masks, and Q/K for the attention mass).
- Results: `/home/smarton/fasth3/data/t773/out_<unit>/{run.log,result.json}`, dumps under `dump/<unit>/`.
- Trees: built tree `worktrees/t764` (dd353bb06b04, read only: ttnn and libs); Python under test
  `worktrees/t773run`, detached at f5a3c0431f34 (pinned by `tt-project/t773/COMMIT.t773run`). The two trees differ
  only in `models/tt_dit/utils/cache.py` and its test. JIT cache: `/home/smarton/fasth3/data/t773/jit`, a reflink
  copy of t764's `jit_after`.

## Findings so far

- On 4x8 the H3 denoise runs eager: `trace_denoise` is on only for the quad preset. #764's "timed traced gens" are
  eager denoise steps (the one "capturing trace" line in its logs is the VAE). So the "traced pre-pass share" on
  4x8 is the share of the eager step as served, and a per-step reuse switch needs no trace variants on 4x8.
- The sparse op takes the pooled K and V as inputs. A reused or fixed mask can skip only the route and the Q
  pooling; K/V pooling and both gathers stay unless stale pooled K/V pass quality (`held` gives a first read).
- `mask_reuse=N` in `SolPrepass.forward` is dead in the hookup: `_sol_attention` frees the mask after every call.
- From #764's dumps (fox, seed 0, forwards 2 and 6 only, block counts, not mass): a mask 4 steps old keeps
  73-91% of the fresh mask's blocks (6 s and 10 s alike); a mask 12 layers away keeps 39-59%; mask density
  0.20-0.25, always-kept part 0.03-0.04.

## Job 696, `time-243` (10 s, 21:56-22:04 PST, completed, exit 0)

Log `/home/smarton/fasth3/data/t773/out_time-243/run.log`. Steady ms/step over forwards 2-8, two gens per mode:

| mode | ms/step | against `sol` | per call | share of the step |
|---|---|---|---|---|
| sol | 1414, 1414 | | | |
| pre2x (whole pre-pass twice) | 1444, 1445 | +30 | +0.61 ms | 2.2% |
| route2x | 1424, 1421 | +8 | +0.17 ms | 0.6% |
| pool2x | 1431, 1427 | +15 | +0.30 ms | 1.1% |
| gather2x | 1426, 1424 | +11 | +0.22 ms | 0.8% |
| held (no pre-pass after forward 1) | 1414, 1414 | 0 | 0 | 0 |

- `held` is the upper bound of any mask reuse or fixed-mask scheme (it also drops K/V pooling and both gathers,
  which reuse cannot). It gains under 1 ms/step at 10 s. Doubling costs 30 ms but removing gains nothing: not
  explained yet; `det-158`'s `hostdelay` gens test whether the step is bound by host dispatch.
- Synced stage medians in the cold gen: pool 0.76 ms, each gather 0.40 ms, route 0.74 ms, sparse op 16.85 ms.
- Sol gens of one seed in one process all differ (md5 of video and audio; PSNR between them 18-24.6 dB). The
  pipeline reseeds per call, so the noise is the same. So "2x modes give the md5 of `sol`" cannot be checked, and
  PSNR between two Sol runs has an 18-19 dB floor. `det-158` checks whether dense repeats.
- Block overlap at 10 s (fox, seed 0, 10 layers, min / mean): previous step 0.905 / 0.923; frozen from forward 2
  0.744 / 0.804; from forward 3 0.794 / 0.840; layer above 0.364 / 0.471; layer below 0.372 / 0.484.

## Job 699, `time-158` (6 s, 22:10-22:15 PST, completed, exit 0)

Log `/home/smarton/fasth3/data/t773/out_time-158/run.log`. Steady ms/step over forwards 2-8, three gens per mode
(two for `held`); whole clip = wall time of one warm gen:

| mode | ms/step | against `sol` | per call | share of the step | whole clip |
|---|---|---|---|---|---|
| sol | 760, 765, 765 | | | | 7.32-7.41 s |
| pre2x (whole pre-pass twice) | 782, 780, 781 | +16 | +0.32 ms | 2.1% | 7.52-7.54 s |
| route2x | 767, 766, 767 | +2 | +0.04 ms | 0.3% | 7.40-7.46 s |
| pool2x | 773, 771, 771 | +6 | +0.12 ms | 0.8% | 7.42-7.56 s |
| gather2x | 768, 770, 770 | +5 | +0.10 ms | 0.7% | 7.43-7.57 s |
| held (no pre-pass after forward 1) | 749, 755 | -13 | -0.26 ms | -1.7% | 7.37-7.40 s |

- Synced stage medians in the cold gen: pool 0.53 ms, each gather 0.30 ms, route 0.55 ms, sparse op 8.01 ms.
- `held` saves 13 ms/step at 6 s (0.1 s over 8 forwards by the step sum; the whole-clip time does not move: 7.37-7.40 s
  against 7.32-7.41 s) and its video is 19.0 dB PSNR away from `sol`. It is the upper bound: it also drops the K/V
  pooling and both gathers, which a reused or fixed mask cannot (the sparse op reads the pooled K and V). The part a
  reused mask can skip (route + Q pooling) is at most 2 + 6 = 8 ms/step at 6 s and 8 + 15 = 23 ms/step at 10 s by
  the duplication measure, where removing everything gained 0.
- At 6 s Sol repeats: all 15 gens of `sol` and the 2x modes have one md5 (video and audio). At 10 s (job 696) no two
  of them matched, while the two `held` gens did. So the run-to-run difference at 10 s comes from the per-call
  pre-pass at that length (masks or pooled K/V differ between runs), not from the sparse op with a held mask. Not
  followed up here; it bears on any PSNR compare of Sol at 10 s (#772).

## Decision (22:50 PST 11-26): no-go, outcome rejected

Stop rule of the 22:35 PST update: under 20 ms/step saved at 6 s by dropping or reusing the pre-pass means stop.
Measured: 13 ms/step at 6 s, 0 at 10 s, both for the upper bound. So no mask reuse and no fixed per-model masks
are built; `ab_6s`, `ab_10s` and `quality_5seeds` have nothing to compare. The sized gain of the plan (0.4-0.9 s per
10 s clip) assumed 1 ms or more per call; the pre-pass costs 0.61 ms per call at 10 s and 0.32 ms at 6 s when
doubled, and the step does not get shorter when it is removed.

What was stopped: the drivers `chain773` and `post773` (by process group, 22:50 PST). Never submitted:
`dump-158-fox1`, `dump-243-city`, `det-158`. Job 710 (`dump-158-kitchen`) was already running and ended by itself
(completed, exit 0, 144 s). No job of this task is queued or running on blx04.

## Decision rule (coordinator update 21:34 PST)

- Whole pre-pass under 2% of the Sol step at both lengths: stop, report the bound, no mask reuse built.
- Else judge per candidate. Mask reuse removes only route + Q pooling: that part must be worth it (2% of the step,
  0.5 ms per call), and the reused mask must keep at least 95% of the fresh mask's kept mass; fixed masks: 95% on
  held-out prompts at no more than 1.3x Sol's density.
