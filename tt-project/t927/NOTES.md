# t927 notes (50-step base H3 step cache: default on per length)

State at 21:40 PST 2026-11-27 (run 3342).

## Code
- Branch `ttp/t927-50-step-h3-step-cache-device-check-on-th`, head 0287df68908 (6 s default on) on aeb650556f7
  (#774's step cache, cherry-picked from 0b096124198) on 006e48b30d3 (origin/ltx-rt then).
- `MINIMAX_H3_STEP_CACHE` unset = the request's default: 0.06276 for a text-only request of the base checkpoint at
  50 steps and 6 s, bucketed and untraced; off elsewhere. `MINIMAX_H3_STEP_CACHE=0` is the off switch.
- CPU: 206 passed (the four H3 test files); `ttp checks --target origin/ltx-rt --no-device`: 4 checks passed on
  0287df689087. The two new tests fail on the base sources (2 failed in 1.82 s). Ponytail lane done, findings fixed.
- Not landed: #774's cache itself waits on its fix round #919 and re-review #920. After it lands: rebase onto
  origin/ltx-rt, re-fit the commit and `drive927.py`'s `_capture_reports` (it wraps `FirstBlockCache.summary`), one
  standard e2e through the broker on the exact landing head, then hand to review.

## Device (blx04 broker, one job at a time, at most 600 s, preemptable)
- Job 967 (old driver with warm-up clips): 1 dense 6 s clip, wall 62.07 s (denoise 60.96, vae 0.82), host load 86.
  A job has about 340 s after the model load; a process's first clip costs about 100 s extra.
- Driver now (`drive927.py`): no warm-up clips; the first clip of a process, mode or cache state is marked
  `"first": true` in its `gen_<tag>.json` and left out of timing (`sum927.py` prints it with `*`).
- Chain: `ttp detach chain927d ... chain927.sh main2.plan` (state `main2.state`, log `main2.log`, results
  `main2.results`, done marker `main2.done`; rc `state/runs/3342/chain927d.rc`). Line 1 `check6`: 6 s, ex1 seeds
  0,1, arms off and default (variable unset) -> `/home/smarton/fasth3/data/t927/out_check_f158/`. Line 2 `q10`: 10 s,
  ex1 seeds 0,1,2 and ex2 seeds 3,4, arms off and 0.06276 -> `out_q10_f243/`. Up to 12 jobs a line; a line stops
  after two jobs in a row without a new clip. Relaunch the same command after a reboot (chainlib adopts jobs).
- The tree snapshot `tree-ec4ef6cd585f` predates the review fixes (keyframe gate, traced/dynamic gate): a text-only
  request on the bucketed untraced denoise behaves the same as on 0287df68908.

## After the chain (model-free, already started)
- `ttp detach post927 ... after927.sh main2 <chain rc>` waits for the chain, then writes per out folder
  `firstpass.txt`, `motion.txt`, `lpips.txt`, `vb/<tag>.log`, `summary.txt`, and the sheets under
  `/home/smarton/fasth3/private/t927-stepcache/6s` and `/10s` (`over_*.png`, `det_*.png`, `sbs_*.mp4`, README.txt).
  rc: `state/runs/3342/post927.rc`. VBench list `data/t927/vb-main2.list`, log `vb-main2.log`.

## Next steps (the wake after post927 ends)
1. 6 s check: `gen_t2v_ex1_s*_default.json` must show `report.config` ending `R0.06276` and reused steps; the off
   clips `report: null`. Clip times off against default from `summary.txt` (first clips out).
2. 10 s verdict: `out_q10_f243/summary.txt` (VBench not worse than dense), look at `10s/over_*.png` and
   `det_*.png`, audio by its own numbers for both arms. Write `VERDICT.txt` in the sheet folder (format of
   `/home/smarton/fasth3/private/t774-stepcache/VERDICT.txt`). Pass: own commit adding
   `video_latent_num_frames(get_num_frames(10)): "0.06276"` to `MINIMAX_H3_STEP_CACHE_DEFAULTS` and one test line.
   Fail: report the numbers, leave it off.
3. If origin/ltx-rt has the step cache: rebase, e2e on the landing head, hand to review; then the note to sulphur.
4. 6 s LPIPS (t774's clips, first pass): `data/t927/lp6.log`, mean 0.2389 over 10 pairs.

## For the final hand-off
- Follow-ups to name: the keyframe (fl2va) cell of the base model at 6 s has no default (never quality-checked with
  the cache): its own look and VBench, then default on; the default table is shared with sister tasks #932
  (10Eros-Max Non-Turbo) and #940 (Mystic Full): whoever lands second merges it.
- Say plainly: this is the 50-step model; it does not move the 3.7 s target's 10Eros-Max clip (no gap row moves).
- A/B method: both arms share one 49-forward schedule, pairs back to back, first clips out, host load about 90-100.
- Exabox was not used: only the 10Eros-Max weights are staged there.
- Sulphur: its warm-up does not run the cache's ops, so a process's first cached request builds their programs once.
- Job 971 was the first job of chain main2 (submitted 21:35 PST 11-27).
