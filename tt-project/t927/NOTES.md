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

## State at 00:15 PST 11-28 (run 3378)

- blx04 was power-cycled by its broker at 23:15 PST 11-27 (1/32 chips off the bus; not our job: 971 had ended about
  21:4x PST and every later submit was refused). chain927d and post927 died with it. q10 never got a job (40 refusals:
  rank-1 checks, t932, a live stream, then the broker's hold).
- Relaunched at 00:12 PST, same commands: chain927e (rc `state/runs/3378/chain927e.rc`) and post927
  (rc `state/runs/3378/post927.rc`). Wake probe: `ttp detach --check .../state/runs/3378/post927.rc`.
- 6 s check done (job 971, `out_check_f158/`, 4 clips, on tree-ec4ef6cd585f): variable unset -> report.config
  `F1B0_W0I1M0MC0_R0.06276`, 25 of 49 steps reused (both seeds, same steps); `MINIMAX_H3_STEP_CACHE=0` -> report null.
  Steady pair (seed 1): wall 60.45 s off, 31.36 s default (1.93x); denoise 59.34 -> 30.23 s. Seed 0's default clip
  was the process's first (76.50 s, left out); seed 0 off 62.07 s (job 967). Reconcile seed 1: off 1.32 s first
  step + 48 x 1.209 = 59.34; + encoder 0.20 + audio 0.05 + vae 0.82 = 60.41 against 60.45 (0.04 s residue);
  default 1.32 + 23 x 1.21 + 25 x 0.04 = 30.2; + 0.20 + 0.05 + 0.85 = 31.33 against 31.36. Host load 85-99.
  This is not yet the check "on the landed head": the cache is not on origin/ltx-rt (tip 006e48b30d3 at 00:05 PST).
- Coordinator steer 00:06 PST: at most 4 workers, landing reviews first; this run handed off at once.
- Next steps unchanged (the list above), once post927 ends.

## State at 08:15 PST 2026-11-28 (run 3475; replaces the state sections above)
- Head a67dde8fc444 (one commit on origin/ltx-rt c4776d4f357): 6 s default on, with the first review's fixes
  (warm-up runs the cache, off after a low-res first stage, t2va only, one served-condition helper).
  Host tests: 223 passed. Second review (fresh context, opus): pass, one warn: no test that the default reaches
  `_denoise` or is held back after a low-res first stage (add it to test_decode_order_minimax_h3.py with the
  10 s commit, or alone).
- Plan main4.plan on tree-a67dde8fc444: check6b (6 s, seeds 0,1, off against unset) = the e2e on the landing
  head, broker job 122; q10b (10 s, seeds 2,3,4, off against 0.06276).
- Detached from run 3475: chain927g (chain927.sh main4), post927c (after927.sh main4: LPIPS, sheets, VBench,
  summaries). Done markers: main4.done here; rc files state/runs/3475/chain927g.rc and post927c.rc.
- Converted-weight links in data/t927/dit_cache were re-made after task 975's clean-up (machines change 6568).
- Next: read out_check6b_f158/summary.txt (unset arm must show reused steps and F1B0_R0.06276); 10 s verdict
  over seeds 0-4 (out_q10_f243 + out_q10b_f243) into /home/smarton/fasth3/private/t927-stepcache/VERDICT.txt;
  if it passes, the 10 s commit (one table entry in policy.py, one test line) with its own e2e on its head;
  after each landing the note to sulphur with the landed commit.
