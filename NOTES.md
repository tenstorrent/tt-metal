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

## Running now (both detached from run 2959)

- `chain773`: job 699 = `time-158` (submitted 22:10 PST), then the gate (10 s share 2.16%: go on) and the dump
  jobs `dump-158-city`, `dump-158-kitchen`, `dump-158-fox1`, `dump-243-city`.
- `post773` (`tt-project/t773/post773.sh`, rc `tt-project/state/runs/2959/post773.rc`): waits for the chain, runs
  `overlap.py mass` on the Q/K dumps, the job `det-158` (dense x2, sol x2, hostdelay x2, fox seed 0: repeat check,
  PSNR Sol against dense, masks of all layers), then writes `/home/smarton/fasth3/data/t773/post773.report.txt`:
  the share report, the overlap tables for 6 s and 10 s and where the masks of `time-158` and `det-158` first differ.

## Decision rule (coordinator update 21:34 PST)

- Whole pre-pass under 2% of the Sol step at both lengths: stop, report the bound, no mask reuse built.
- Else judge per candidate. Mask reuse removes only route + Q pooling: that part must be worth it (2% of the step,
  0.5 ms per call), and the reused mask must keep at least 95% of the fresh mask's kept mass; fixed masks: 95% on
  held-out prompts at no more than 1.3x Sol's density.

## Next step

When `ttp detach --check tt-project/state/runs/2959/post773.rc` no longer exits 1: read
`/home/smarton/fasth3/data/t773/post773.report.txt` and `tt-project/t773/chain773.results`. Judge 6 s (`pre2x`
share, `held` against `sol`), the overlap tables (95% of the kept mass), `det-158` (does dense repeat, PSNR). If
`held` gains nothing at 6 s too: no-go, hand back the table and the numbers; no code is built. A failed job: quote
its last 20 log lines and first error line before naming a cause.
