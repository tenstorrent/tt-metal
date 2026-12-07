# Task 1422: ErosMax 10 s first+last-frame stream clip, fast recipe (3 small + 1 refine) against full renders

Chat msg 3552 (22:03 PST 12-06), user's words (verbatim): "is the fast as sharp and shimmer and artifact free as
full? Have you been checking for all known artifacts like I told you??" No push: renders, rows and notes only.

## Where things are
- Rule, written before any clip was read: `/home/smarton/fasth3/private/fast-vs-full/RULE.txt`
  (sha256 a6879ccbc3a871b40e9ffd5474b01c80494593062a59b3d6139821e08c5ef519, 22:40 PST 12-06). Pass lines P1-P5 for F
  against arm 5 and arm 50, the bisect trigger and the measure of each artifact column are in it.
- Results folder `R=/home/smarton/fasth3/private/fast-vs-full`: `TABLE.txt`, `table.json`, `rows-s<seed>.txt` (text of
  the ROWS note per seed), `clips/<name>-raw.mp4` + `-diff.mp4` + `-page.mp4` (colour over diff), `crops/*.jpg` (2x
  crops), `pairs/` (side by sides), `log/`.
- Data `D=/home/smarton/fasth3/data/t1422`: `out/<label>/<label>-<token>.{yuv,json,aud.npy}`, tree copy
  `tree-74d30a3909cd` (origin/ltx-rt tip 74d30a3909cd, build e73131f2687c), `frames/`, `cases.json`.
- Scripts here: `prep1422.sh` (stage), `drive_t1422.py` + `run1422.sh` (one model load per job), `blx04-submit.sh`,
  `chain1422.sh <name> <label> <plan> <optional> <max jobs>`, `chains1422.sh` (srv, then v1n and off),
  `post1422.sh` (CPU: exports, diff videos, measures, crops, pairs, table), `extra1422.py` (seams, joins, colour,
  grain, audio, last frame), `table1422.py`, `postwatch1422.sh` (runs the post step as each chain ends),
  `probe1422.sh` (wait probe).

## Arms (hedgehog ex4 first+last-frame request, 10 s, 1344x768, seeds 44, 42, 43, same start noise)
| arm | clip name | what |
| --- | --- | --- |
| S | `srv-ex4fl-10-f4-eu-s<seed>` | one pass as served: v1t, 4 Euler forwards, serving's load switches |
| F | `srv-ex4fl-10-f3r1-2e-s<seed>` | fast recipe: 3 forwards at 896x512, learned upscaler, 1 full forward |
| 5 | `srv-ex4fl-10-f5-eu-s<seed>` | 5 full-size Euler forwards |
| 50 | `v1n-ex4fl-10-f49-eu-s<seed>` | v1n (the full-steps file; v1t's card is low-step only), 49 forwards, no CFG |
| O | `off-ex4fl-10-f4-eu-s<seed>` | S with AGMM accurate, FF-up, SDPA and QKV HiFi2, overlap 64, step cache off, assemble-beside-decode off |
| ba bf bs bv | `<b>-ex4fl-10-f4-eu-s<seed>` | bisect, one switch off each; only if O beats S by the rule's line |
Also: `srv-ex4s-4-f8r3-2p-s<seed>` (4 s start-picture clip as served on the web, 8 small + 3 full LCM; msg 3556:
fur detail at 8 / 24 / 96 and the start-noise sha256) and the face scene ex6, seed 44 (`srv-ex6fl-10-*`,
`v1n-ex6fl-10-f49-eu-s44`), an optional tail of the srv and v1n jobs.

## State (23:45 PST 12-06)
- Chain `chain1422` (detached from run 5121, pid 1417312) runs `chains1422.sh`: srv job 454 was submitted 23:07 PST
  and stood second in blx04's queue at 23:42 PST. Markers: `<N>.state`, `<N>.results`, `<N>.done`, `all.done`.
- The post watch `postwatch1422` (detached) runs `post1422.sh` after each chain and writes `R/log/post-<stage>.done`.
- The scoring watch `scorewatch1422` (detached) runs `score1422.sh` (VBench through `fasth3-score --list`: the three
  fast dimensions on every ex4 stream clip, motion_smoothness on the srv and v1n clips) after each measured stage,
  rewrites the table and writes `R/vb/scored-<stage>`; logs `R/vb/<clip>.fast.log`, `.ms.log`, `R/log/score.log`.
- The post step and the table were run once on scratch copies of task 1380's clips (folder removed): every
  measure parsed, the crop sheets read well, and the serving-like export of those clips gave the relayer's
  front-door rows (not quoted: other clips).
- Root disk on blx04 is at the device-lint's 85% line; a refused submit makes the chain wait and retry. Upstream note
  9aee0291b67986d6 asks for `/tmp/pytest-of-smarton` (another project's 4.3 GB) to be cleared; ledger #7721.
- Commits on fasth3-opt: 64efc04ba4dd (drivers, chain), 5e446ef196f1 (post, measures, table, watch, probe),
  ea2448aaac96 and the one after (VBench list, scoring watch, table block, probe stages).
- `probe1422.sh` wakes for stage srv, v1n and all (each measured and not judged), for the VBench read after
  `judged-all`, and at the epoch in `R/log/wake-by` (a check-in when the queue stalls; rewrite it at each wake).

## State (00:05 PST 12-07, run 5128: an early wake, nothing measured yet)
- blx04's broker went into its own recovery at about 23:51 PST 12-06 (health-gate reset, holds 463-466) and came
  back at 23:57 PST ("device RECOVERED, hold ended"); nobody of ours touched it. Job 453 (task 1419) then started;
  srv job 454 is first in the queue behind it at 00:01 PST. No t1422 clip exists yet.
- `chain1422`, `postwatch1422` and `scorewatch1422` (detached from run 5121) all still run.
- `CARD.md` (this folder) holds the model-card and sources block for the answer, from records.
- The post step already runs the background-stability measure on ex6 (`R/bgstab.jsonl`); no artifact column is
  missing against the memory records.
- Not added: the card's 8+3 LCM two-pass on the stream request as a sixth arm (not in the spec; named in CARD.md as
  the candidate follow-up arm).

## Next step for a wake
1. `bash tt-project/t1422/probe1422.sh` names the stage that is measured and not judged.
2. Read `R/TABLE.txt` and `R/rows-s<seed>.txt`; look at `R/crops/fur-s<seed>.jpg`, `sign-s<seed>.jpg` and frames of
   `R/clips/*-diff.mp4`; a number is quoted only when the look shows the same thing.
3. Post one `ROWS fast-vs-full erosmax s<seed>` note per seed (seconds per clip of each arm, clip and diff-video
   paths, render date, box blx04, tree 74d30a3909cd), the 4 s rows, the cross-check against the relayer's
   `/home/smarton/chat-run/cb/b4` rows (sf = 3+1, so = one pass; a gap over 3% flicker or 0.1 detail gets its cause).
4. `touch R/log/judged-<stage>`. After `all.done`: pass lines against arm 50, the O-vs-S bisect decision
   (`bash chain1422.sh ba ba <plan> - 2` etc. only if it triggers), the VBench block (scoring watch), the answer; `touch R/log/judged-vb` after the VBench read.
5. `ttp obligation progress o569` every 2 h; `ttp obligation receipt o569` once the table is checked.

## State (01:00 PST 12-07, run 5138: stage srv read and judged)
- Stage srv (job 454, rendered 00:01-00:09 PST 12-07) is measured, looked at and judged (`R/log/judged-srv`). Notes
  posted: `ROWS fast-vs-full erosmax s44`, `s42`, `s43`, `ROWS 4s-same-shape erosmax as served`, `CROSS-CHECK
  fast-vs-full` (against the relayer's cb/b4 rows).
- F against arm 5, three-seed means (raw export): P1 detail holds (+0.04/+0.27/+0.21 at 8/24/120), P2 flicker misses
  on fur (+9.7%: s44 +5.4%, s42 -18.8%, s43 +51.1%; sign -14.0%, leaves +2.7%), P3 luma holds, P4 kept_min holds
  (0.757 against 0.754). Steady seconds per clip: F 6.5-6.8, S 9.9-10.5, 5 11.8 (each arm's s44 clip was its first
  of the job: S 70.4 s cold, F 8.7 s, 5 13.0 s; never quote the S mean 30.2 s).
- Look (P5): F's fur is at least as sharp as S and 5 on all seeds; sign text and leaves are still in every arm and
  F's sign is the steadiest (mean of diff frames 24-96, sign window: F 4.9-5.1, S 5.6-6.2, 5 5.3-5.8). One F-only
  artifact: the blink near frame 120. Seed 43: half-closed eyes with rainbow colour fringes for about 5 frames
  (118-122), `R/crops/eyes3x-s43.jpg`; seed 44: faint yellow lids at 124-128, `R/crops/eyesF-s42-s44.jpg` (rows F
  s42, 5 s42, F s44, 5 s44); seed 42 clean. S and 5 blink clean on all three. The s43 fur-flicker excess is this
  blink. Fine colour speckle in the fur window is 6-8% higher in F on every seed (p99.5 of |U,V - blur|: F
  15.9-16.2, S and 5 14.9-15.4), with no spike frame; F's U shift (about -1.2 against -0.3) is not seen as a tint.
- Cross-check: one pass matches the relayer's `so` rows; F matches `sf` at f8/f24, is 0.10 under at f120 on s44 and
  s42. Not the export: frame 0 matches at 42.7 dB, later frames 23-37 dB in both recipes (`look1422.py psnr`), so
  the front-door clips are other realisations; f120 sits in the head turn (120-128).
- 4 s clips are 107 frames; `noise_sha256` in the clip's json is a list, pass 1 (small) then pass 2 (full).
- New: `look1422.py` (modes mean, frames, chroma, psnr; run as `fasth3-cpu python_env/bin/python -I`; a batch of
  sheets takes over 2 minutes, so start it with nohup and read its log).
- Chain: v1n job 470 (submitted 00:09 PST) was still queued at 01:06 PST, seventh in blx04's queue behind jobs
  of tasks 1419 and 1424 and of other projects; `chain1422`, `postwatch1422`, `scorewatch1422` run.
  `R/log/wake-by` is set to 02:52 PST.
- Still open: arm 50 (pass lines against 50 and the look), arm O and the bisect decision, the VBench read, the
  page clips with arm 50, the follow-up naming the cheapest arm that holds P2/P5 (candidates: arm 5 at 11.8 s, the
  card's 8+3 two-pass, F with 2 refine steps: none rendered on this request except arm 5).
- Hand-off of run 5138 (01:10 PST): `waiting` on the probe, with the stage-srv numbers as the chat message and one
  follow-up filed early: "ErosMax stream clip: the cheapest recipe without the fast recipe's blink artifact and
  fur flicker" (3 small + 2 refine `ex4fl-10-f3r2-2e`, 4 small + 1 refine `ex4fl-10-f4r1-2e`, same noise, same
  measures; both tokens parse in `drive_t1422.py`, neither is rendered). At the final hand-off check
  `ttp task FastH3 list` first and file it again only if no such task exists. Among the rendered arms only arm 5
  (11.8 s) holds every line: S is level with 5 on fur (1.07) and blinks clean, but sits 3.8% over 5 on the sign and
  5.3% on the leaves.

## State (02:15 PST 12-07, run 5147: arm 50 on seeds 44 and 42 read; seed 43 and arm O queued)
- v1n job 470 (rendered 01:37-01:45 PST) hit its 600 s limit after seeds 44 and 42 (s44 cold 190.5 s, s42 warm 134.5 s:
  denoise 132.2 s, 2.7 s a forward, decode 1.2 s). The chain resubmitted seed 43 (+ optional ex6 s44) as job 492,
  eighth in blx04's queue at 02:08 PST. A partial post step ran at 02:04 PST (`R/log/post-v1p.done`): TABLE.txt, rows-s44,
  rows-s42, the fur/sign crops and `R/pairs/F-50-s44|s42.mp4` now carry arm 50 on two seeds (table means of arm 50 are
  two-seed means until job 492's post step).
- F against arm 50 (seeds 44, 42): P1 detail holds (+0.15/+0.63/+0.33 and +0.23/+0.26/+0.08); P2 flicker misses (fur +48%
  and +83%, sign 3.1x and 2.6x, leaves 3.5x); P3 luma misses by 4.2-4.6 grey levels (v1t arms sit about -6 under the
  start picture, arm 50 about -1.5); P4 kept_min 0.001-0.002 under (0.757/0.758, 0.758/0.760: inside rounding, report as
  level). S and 5 miss P2 and P3 against 50 by as much as F, so the gap belongs to the low-step file v1t at 4-5 forwards,
  not to the fast recipe's small pass; 5 full-size steps do not close it. Arm 50 also has lower start/end flash
  (0.23/0.36 against 0.59-0.92) and a last frame nearer the last picture (36.1 dB against 30.5-31).
- Look done for s44 and s42: `R/crops/diffmean-50-s44.jpg`, `diffmean-50-s42.jpg` (columns F, 5, 50: sign text and
  bunny outlines are far dimmer in 50; mean diff x8 frames 24-96, sign F 5.12/4.85, 5 5.84/5.52, 50 1.74/1.66; leaves
  4.70/4.69, 4.80/4.70, 1.94/1.99), `fur-s44.jpg`, `fur-s42.jpg`, `sign-s44.jpg` (arm 50 visibly brighter, near the
  picture), `chest3x-50-s44.jpg` (rows F, 5, 50 at frames 24 and 120: F's fur strands are as crisp as 5's, arm 50's
  are a little softer; F's higher detail ratio is real texture plus some speckle). Chroma speckle in the eye window
  282,350,160,140 (median p99.5): F 7.05/6.32, 5 5.42 (s44), 50 4.94/5.49; arm 50 has no spike frame. Arm 50's held
  frames 7-9% are slow stretches in its motion series (0.3 0.3 0.1 0.1 0.3 0.5), not an on/off stutter pattern; its
  content is another realisation (other file, 49 forwards), so pose and motion columns do not compare one to one.
- Notes posted 02:12 PST: `ROWS fast-vs-full erosmax s44` and `s42` with arm 50, and a correction (the s42 note's
  'malformed eye at frame 120' line is wrong: a plain mid-blink frame, seed 42 blinks clean, see eyesF-s42-s44.jpg).
- Arm O: started early as detached job `offchain1422` of run 5147 (same command chains1422.sh issues after v1n); blx04
  job 496 submitted 02:06 PST, twelfth in line. chains1422.sh's own call for `off` finds the driver through `off.pid`
  and waits for it. If v1n needed a third job after the off driver ended, chains1422.sh would submit one more off
  job that renders nothing (kept clips are skipped).
- `R/log/wake-by` is set to 04:10 PST. The cheapest-arm follow-up of run 5138 is not a task yet (`ttp task FastH3 list
  --all` at 02:10 PST): the hand-off of run 5147 carries it again, word for word.
- Still open: arm 50 seed 43 and the three-seed lines against 50 (touch `R/log/judged-v1n` after its look), arm O and
  the bisect decision, the VBench read, page clips with arm 50, the final table and answer, the obligation receipt.

## State of run 5166 (2026-12-07 03:55 PST)

- Update of 02:45 PST (ladder) and the urgent update after it are taken up. Rule addendum written before the submit:
  `R/RULE-addendum-ladder.txt`, sha256 `5c86a100a931cd63d2e44e1753d3439d8fb50e4f048382fac313b6d78eade7be` (RULE.txt
  unchanged, `a6879ccb...`). Lines L1 flicker (sign, leaves within 3% of arm 50, else share of the gap S to 50 closed),
  L2 luma (within 1.0 grey level of arm 50 at 8/24/120), L3 pulse (still px amp at or under arm 50's + 0.03), L4
  kept_min not under S's and no artifact in the look that S lacks, L5 warm seconds against 8.0 s. Seeds 44 and 42.
- Driver: `drive_t1422.py` takes arm `lc` (MINIMAX_H3_SAMPLER=lcm) and 12 forwards. Tokens: K8 `ex4fl-10-f8-lc-s<seed>`,
  E8 `ex4fl-10-f8-eu-s<seed>`, K12 `ex4fl-10-f12-lc-s<seed>`, label `srv` (the served low-step file v1t).
- Chain `lad` (detached `lad1422` of run 5166): blx04 job 514 submitted 03:37 PST, plan K8 s44, E8 s44, K8 s42, E8
  s42, K12 s44, K12 s42 (optional K12 s43, K8 s43, E8 s43; at most 2 jobs). 12th in line at 03:50 PST. Estimate from
  the 5-step clip (1.88 s a full-size forward): about 17.4 s a clip at 8 forwards and 25 s at 12, so the six clips
  may need the second job. K8 s44 is the first clip of its process and K12 s44 the first of its block: their seconds
  are not warm numbers (ladder1422.py marks them).
- Post wiring for the ladder: `ladwatch1422.sh` (detached `ladwatch1422` of run 5166) waits for `lad.done`, runs
  `post1422.sh` (export, diff video, measures; it now takes `R/log/post.lock` so two post runs never overlap) and
  `ladder1422.sh` (pulse of task 1432's script `R/log/pulse1432.py` on the raw exports -> `R/ladder/pulse.jsonl`,
  diff-mean stills `R/ladder/diffmean-s<seed>.jpg`, 2x sheets `sign-`, `fur-`, `eyes-`, `head-`, `last-s<seed>.jpg`,
  `chroma-s<seed>.txt`, then `ladder1422.py` -> `R/ladder/LADDER.txt` with L1-L5 per seed and on both seeds), then
  writes `R/log/post-lad.done`. `probe1422.sh` wakes on it until `R/log/judged-lad` exists. Tested at 03:50 PST on the
  twelve existing clips (`T1422_LADDER_ALL=1 bash ladder1422.sh`): pulse still px amp S +0.339/+0.325/+0.335, F
  +0.347/+0.341/+0.344, 5 +0.317/+0.317/+0.320, 50 +0.083/+0.155/+0.109 (seeds 44/42/43; the table of task 1432 has
  0.32-0.34 and 0.12).
- Arm 50 seed 43 judged (blx04 job 492, post 03:39 PST, `R/log/judged-v1n` set). Rows `R/rows-s43.txt`: S fur/sign/
  leaves flicker 1.06/0.54/0.39, luma -6.17/-6.71/-6.39, 10.5 s; F 1.39/0.45/0.38, -5.78/-6.08/-5.86, 6.5 s; 5
  0.92/0.51/0.37, -5.93/-6.37/-6.25, 11.8 s; 50 0.75/0.14/0.11, -1.76/-1.76/-1.76, 152.2 s (first clip of its
  process). Diff-mean still `R/crops/diffmean-50-s43.jpg` (columns S, F, 5, 50; x8, frames 24-96): sign 5.62, 4.88,
  5.31, 1.63; leaves 4.67, 4.63, 4.55, 1.91. Note `ROWS fast-vs-full erosmax s43 with arm 50` posted.
- Three seeds, F against 50 (`R/TABLE.txt`): P1 fur detail holds (+0.19/+0.35/+0.23, 'rewards grain'); P2 flicker
  misses (fur +70%, sign 3.0x, leaves 3.5x); P3 luma misses (4.3-4.4 grey levels darker); P4 kept_min misses by the
  letter (0.757 against 0.759). S and 5 miss the same lines. F against 5: P1 holds, P2 misses on fur (+9.7% mean,
  seed 43 alone +51%), P3 and P4 hold.
- In the line at 03:50 PST: job 496 (arm O, running since 03:47 PST), job 514 (ladder). `postwatch1422` (run 5121)
  measures arm O and writes `post-all.done`; `R/log/wake-by` is 05:40 PST.
- The cheapest-arm follow-up of runs 5138 and 5147 is not carried again: the ladder of the 02:45 PST update is that
  work, inside this task.
- Still open: arm O and the bisect decision (only if O beats S by 0.10 fur detail or 3% fur flicker; `touch
  R/log/judged-all` after its look), the ladder note `ROWS fast-vs-full erosmax ladder` (look at the sheets first;
  `touch R/log/judged-lad`), the VBench read (`judged-vb`), page clips F, S, 5, 50 with diff videos, the final table
  and answer, the obligation receipt.

### Hand-off of run 5166 (04:00 PST)

- `waiting` on the probe. The chat message carries seed 43 with arm 50, the three-seed lines, the pulse numbers of the
  existing arms and the ladder's submit. Written by `tt-project/t1422/tmp/result5166.py` (untracked).
- Arm O rendered in blx04 job 496 (03:47-03:52 PST, exit 0, 257.6 s): noise hashes equal S's on all three seeds.
  Seconds from `D/out/off/renders.jsonl`: 2.53-2.57 s a forward against S's 1.89 s; 12.6 s (s42) and 13.4 s (s43) a
  clip against S's 9.9 and 10.5 s; s44 is the first clip of the process (94.8 s). `postwatch1422` was exporting it at
  03:55 PST; its rows and its look are the next wake's first step (stage all), then the bisect decision.
- Job 514 (ladder) was eleventh in line at 03:54 PST: start likely 05:00-05:45 PST, rows about 10 min after its end.

### State of run 5173 (04:30 PST 12-07)

- Arm O (every speed default off, blx04 job 496) judged against S on seeds 44, 42, 43; `R/log/judged-all` set. Not
  visibly sharper: 2x fur crops and 3x sign and leaves crops (`R/crops/furOS-|signOS-|leavesOS-s{44,42,43}.jpg`, rows
  S, O) cannot be told apart. The still background is a little steadier, in the rows and in the diff-mean stills
  alike (`R/crops/diffmeanOS-s*.jpg`, frames 24-96, x8: sign 5.48/5.27/5.76 for O against 6.05/5.62/6.20 for S on
  seeds 42/43/44; leaves 4.42/4.20/4.53 against 4.91/4.67/5.05). Three-seed means, O less S: fur detail +0.057/
  +0.103/+0.100 at frames 8/24/120 ('rewards grain': grain 2.10 against 1.83), flicker fur -3.1%, sign -6.2%,
  leaves -14.4%; luma 0.3 grey levels closer; kept_min 0.755 both; head dip D 1.67 against 0.67; sign pulse 3.48
  against 2.99. Warm seconds (seeds 42, 43): clip 13.04 against 10.18, denoise 10.69 against 7.64 (2.54 s against
  1.89 s a forward). Sheets were made by `tmp/look_off.sh`. Note `ROWS fast-vs-full erosmax all-off` posted.
- Bisect: the rule's trigger is met on the three-seed means (+0.103 >= 0.10 at frame 24; -3.1% fur flicker), so
  `bisect1422.sh` runs detached (`bisect1422`, run 5173): lane A bv then ba, lane B bs then bf, each one job of
  `chain1422.sh <b> <b> ex4fl-10-f4-eu-s44,..s42,..s43 - 2`. At 04:23 PST both first submits were refused (12 FastH3
  jobs wait on blx04, the cap); the chains hold tickets and retry every 60 s. After bv and bs: `post1422.sh`, then
  `R/log/post-bis1.done`; after ba and bf: `R/log/post-bis2.done`. The probe wakes on each (`judged-bis1`,
  `judged-bis2`). `table1422.py` prints, in the block 'speed defaults', the mean line of O less S and one line per
  one-switch arm: gains, flicker %, warm seconds (seeds 42, 43; seed 44 is a job's first clip) and its share of O's
  gain, NAMED when at least half.
- Ladder job 514: 8th of 15 waiting at 04:22 PST (job 504 running).
- VBench of arm O is being scored (`score1422.sh`; s42 fast done 04:2x PST); `R/vb/scored-all` wakes nothing alone
  (probe changed after this note's first version): the rows are read at the next wake, whichever comes first
  (ladder, bisect or the check-in in `R/log/wake-by`, 06:20 PST 12-07).

### Next step for a wake (after run 5173)

1. `bash tt-project/t1422/probe1422.sh` names the stage. At any wake, if `R/vb/scored-all` exists and `R/log/judged-vb` does not:
   read the VBench rows of O beside S, F, 5, 50 in `R/TABLE.txt`, `touch R/log/judged-vb`. `post-lad.done`: ladder look and note (see run 5166's list), `touch
   R/log/judged-lad`. `post-bis1.done` / `post-bis2.done`: read the one-switch lines in `R/TABLE.txt`, make sheets
   like `tmp/look_off.sh` for the arm (rows S, arm, O), `touch R/log/judged-bis1` / `judged-bis2`; a switch is named
   only with its warm seconds beside it (follow-up 12782: at least half the gain for under 1.0 s a clip); it lands
   nothing.
2. Then page clips F, S, 5, 50 with diff videos, the final table and answer (where F misses a line, the cheapest arm
   that holds it), `ttp obligation progress o569` every 2 h and the receipt once the whole table is checked.

### State of run 5191 (06:20 PST 12-07)

- Ladder (blx04 job 514) judged on seeds 44, 42, 43; `R/log/judged-lad` set; note `ROWS fast-vs-full erosmax ladder`
  posted 06:15 PST. Verdict: 8 LCM, 8 Euler and 12 LCM forwards of the low-step file do not buy back the 50-step
  file's flicker, luma or pulse (L1, L2, L3 missed on every seed) and cost 18.5 / 17.4 / 26.8 s a warm clip against
  the 8.0 s line. Three-seed means S / K8 / E8 / K12 / 50: sign flicker 0.55 / 0.48 / 0.57 / 0.47 / 0.15, leaves
  0.40 / 0.33 / 0.39 / 0.32 / 0.11, fur 1.07 / 1.18 / 0.98 / 0.81 / 0.69, luma at frame 24 -6.6 / -5.1 / -5.8 /
  -5.0 / -1.7, pulse 0.33 / 0.28 / 0.27 / 0.23 / 0.12. Head dip is not removed: K8 16 px (s44) and 3 px (s43), E8
  6 px (s44), K12 4 px (s42), S 2/0/0; `R/ladder/dip-s44.jpg` (rows S, K8, E8, frames 0-10) shows K8's face lower
  by frame 10, a nod under LCM rather than a duck in frames 0-8.
- Thin-line measure (05:30 PST update): `crisp1422.sh OUT.jsonl LABEL...` runs sharp-chili `crisp.py` version 2 on
  `R/clips/<label>-raw.mp4` (about 40 s a clip, through fasth3-cpu); `crispsum1422.py JSONL...` prints band c rows
  (eyes, quill: f0, all, still, f8, f24, f120), the seed means and 'all' against S in percent. Rows of S, F, 5, K8,
  E8, K12, 50, O on three seeds: `R/ladder/crisp.jsonl`, `R/ladder/crisp.txt`. Means eyes / quill 'all': S 1.26 /
  0.87, F 1.24 / 0.92, 5 1.34 / 0.90, K8 1.39 / 0.95, E8 1.44 / 0.96, K12 1.42 / 0.99, 50 1.33 / 0.95, O 1.36 /
  0.90; frame 0: S 0.79 / 0.77, F 0.80 / 0.75, 5 0.81 / 0.78, E8 0.85 / 0.85, K12 0.89 / 0.88, 50 0.88 / 0.85, O
  0.86 / 0.77. 3x crops of both windows (`tmp/look_crisp.sh` -> `R/ladder/eyes3-s*.jpg`, `quill3-s*.jpg`, rows S,
  F, 5, K8, E8, K12, 50, O) do not show these differences; K8, K12 and 50 move the head out of the fixed eye
  window after frame 0 and the arms blink at different frames, so 'all' on the eyes follows pose and blinks: only
  frame 0 and the quill window are like for like, and no sharpness verdict rests on the figure alone. The frame-0
  arm belongs to the sharpness task (#1430), not repeated here.
- One-switch arms: bs (job 529) and bv (job 535) rendered; `post1422.sh` was exporting them from 06:13 PST
  (`R/log/post-bis1.out`), then `R/log/post-bis1.done`. bf (job 548) and ba (job 549) were 10th and 11th in line at
  06:18 PST: likely done 07:40-08:10 PST, rows about 20 min later (`R/log/post-bis2.done`).
- The 06:02 PST order (msg 3693, CPU reference renders may leave blx04) changes nothing here: this task runs none.
- Page clips with diff videos exist for S, F, 5, 50, O, K8, E8, K12 on the three seeds (`R/clips/*-page.mp4`,
  `*-diff.mp4`).

### Next step for a wake (after run 5191)

1. `bash tt-project/t1422/probe1422.sh` names the stage. `post-bis1.done` (bv, bs) / `post-bis2.done` (ba, bf):
   read the one-switch lines in the block 'speed defaults' of `R/TABLE.txt` (leaves, sign, fur flicker against S and
   O; warm seconds from seeds 42 and 43); run `tt-project/t1422/crisp1422.sh R/ladder/crisp-bis.jsonl <labels>` on
   `bv-|bs-|ba-|bf-ex4fl-10-f4-eu-s{44,42,43}` and `crispsum1422.py R/ladder/crisp.jsonl R/ladder/crisp-bis.jsonl`;
   sheets like `tmp/look_off.sh` (rows S, arm, O; diff-mean stills of leaves and sign); post rows as
   `ROWS fast-vs-full erosmax switch-bisect`; `touch R/log/judged-bis1` / `judged-bis2`. The 04:30 PST update: name
   the switch that carries most of the leaves gap (-14.4% for O) with its seconds a clip; under 0.3 s a clip it is a
   landing candidate, the coordinator decides, nothing lands from this task. The seed-44-only saving no longer
   applies: all four arms were submitted on three seeds.
2. Then the final table and answer (where F misses a line, the cheapest arm that holds it, as a follow-up),
   `ttp obligation progress o569` every 2 h (last 06:10 PST) and the receipt once the whole table is checked.

### Hand-off of run 5191 (06:27 PST 12-07): the wake waits for the judging material too

- `tmp/matwatch1422.sh` runs detached (pid 2260623, log `tt-project/state/runs/5191/matwatch1422.log`, ends by itself
  after bis2's material or at 12:00 PST): after `R/log/post-bis1.done` it runs `tmp/mat_bis.sh bis1 bv bs`, after
  `R/log/post-bis2.done` `tmp/mat_bis.sh bis2 ba bf`. Each writes `R/ladder/crisp-<tag>.jsonl` (thin-line rows),
  `R/ladder/crisp-all.txt` (crispsum over the ladder file and every crisp-bis*.jsonl), the sheets
  `R/crops/{leaves,sign,fur,diffmean}-<tag>-s{44,42,43}.jpg` (rows S, the arms in order, O), `R/log/look-<tag>.out`
  (the diff-mean figures per clip) and at the end `R/log/mat-<tag>.done`.
- `probe1422.sh` now fires on `mat-<tag>.done` without `judged-<tag>` (no longer on `post-<tag>.done`), and at the
  check-in time in `R/log/wake-by` (08:00 PST; rewrite it at each wake).
- So step 1 of 'Next step for a wake' shrinks to: read the one-switch lines in the block 'speed defaults' of
  `R/TABLE.txt`, `R/ladder/crisp-all.txt`, `R/log/look-<tag>.out`, view a leaves and a diff-mean sheet, post
  `ROWS fast-vs-full erosmax switch-bisect`, `touch R/log/judged-<tag>`. Warm seconds from
  `/home/smarton/fasth3/data/t1422/out/<arm>/renders.jsonl` (`render_s`; drop seed 44, the first clip of the process):
  bv 9.93, 9.96; bs 11.24, 12.14; S 9.87, 10.48; O 12.63, 13.45.
- The chat message of run 5191 carried the ladder answer and the thin-line rows; the next message carries the switch rows.

### State of run 5205 (06:50 PST 12-07): bis1 (bv, bs) judged; bis2 (ba, bf) in blx04's line

- bs (SDPA HiFi2, `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`, blx04 job 529) carries the still-background flicker gap, more
  than O: mean against S sign -16.5%, leaves -24.4%, fur -1.2% (O -6.2%, -14.4%, -3.1%); per seed 44/42/43
  sign/leaves bs 0.46/0.31, 0.46/0.30, 0.45/0.29 against S 0.55/0.40, 0.55/0.40, 0.54/0.39 and O 0.51/0.35,
  0.52/0.34, 0.51/0.33. Diff-mean stills (`R/log/look-bis1.out`) agree. Warm clip 11.69 s against 10.18 s (+1.5 s,
  2.25 against 1.89 s a forward): past the 0.3 s line of the 04:30 PST update, so not a landing candidate as it
  stands. Side rows: sign pulse 3.70 against 2.99, start/end flash 0.84/1.16 against 0.70/0.92, join 2.96 against
  2.65; fur detail, head dip, kept background unchanged. Still 3x arm 50 (sign 0.46 against 0.15, leaves 0.30
  against 0.11).
- bv (decode tile overlap 64, blx04 job 535): no effect (flicker within 1%, 44.0 dB against S, 9.95 s a clip).
- The table script prints 'not named' for bs: its naming rule keys on O's detail and fur-flicker gain. Per the
  04:30 PST update the switch to name is the one that carries the leaves gap: bs. Not a fault of the rows.
- bs alone beats O on sign and leaves, so one of O's other switches (AGMM accurate, FF-up HiFi2, step cache off,
  assemble-beside-decode off) gives some back: ba (job 549) and bf (job 548) show two of them.
- Done this run: note `ROWS fast-vs-full erosmax switch-bisect` (first half), `R/log/judged-bis1`, `R/log/wake-by`
  = 08:40 PST (1796661600), `ttp obligation progress o569` at 06:45 PST.
- Next wake: probe fires on `R/log/mat-bis2.done` (matwatch pid 2260623 still runs; chains ba pid 938079, bf pid
  800915; bisect1422.sh pid 4046114) or at 08:40 PST. Read ba and bf the same way (TABLE 'speed defaults',
  `R/ladder/crisp-all.txt`, `R/log/look-bis2.out`, sheets `R/crops/*-bis2-s*.jpg`, `renders.jsonl` warm seconds),
  post the second half of the switch note, `touch R/log/judged-bis2`, then the final table and answer, the receipt
  for o569 and the hand-off `done` with every cell. At a check-in wake with bis2 still queued: rewrite `wake-by`,
  post `ttp obligation progress o569` (due by 08:45 PST), hand back `waiting`.

### State of run 5218 (08:28 PST 12-07)

- Posted in this run: `ROWS fast-vs-full erosmax speed-defaults` (the bisect), `ROWS fast-vs-full erosmax dip`,
  `ROWS fast-vs-full erosmax adapters` (from clips on disk, start-picture request, not first+last).
- Coordinator's decision (08:07 PST): bs (`MINIMAX_H3_SDPA_MM_FIDELITY=hifi2` at load) is the one switch carried
  forward; no stream candidate (+1.5 s a clip); a candidate for start-picture and text jobs (served two passes:
  8 LCM small, learned upscaler, 3 LCM full) only with rows on that shape and on a motion scene.
- My motion-scene chain of before that order (`motion1422.sh`, jobs 574 and 575, first+last shape) was stopped by
  pid and its two queued jobs cancelled as superseded; `R/log/judged-mot` is touched so the probe ignores it.
- Driver: case `mo` and shape `t` (text job) added; two-pass tokens `ex4s-10-f8-2p-s<seed>`, `mot-10-f8-2p-s<seed>`.
- Pass lines T1-T5: `R/RULE-addendum-twopass.txt` (read-only, sha256 cd7915b293aa...; written before any frame).
- Hedgehog S is not rendered: task 1431's clips of blx04 job 537 (`/home/smarton/fasth3/data/t1431/out/v1t`, same
  tree 74d30a3909cd, same load switches as my `srv`, same upscaler and start picture), exported with my encode.
  `tpdip1422.py` reproduces its head dip D: 15 / 0 / 9 px for seeds 44 / 42 / 43.
- Running: `ttp detach tp1422` = `tp1422.sh`: chain `tpbs` (label bs: hedgehog seeds 44/42/43 + motion seed 44,
  optional motion 42/43; first job 585) and chain `tpsrv` (label srv: motion S; first submit refused while 12
  FastH3 jobs wait, the chain retries), then the CPU post step into `R/tp/` and `R/log/mat-tp.done`.
  Jobs used under my own cap of 12: 9 before + up to 3 here.
- At the wake (`probe1422.sh` passes on `mat-tp.done`): read `R/tp/ROWS.txt` (from `tpsum1422.py`: same-request
  check, T1-T5, seconds), look at the diff videos' rows and the 2x crops `R/crops/tp-{fur,sign,eyes,head}-s<seed>.jpg`
  and `tp-mot-*`, post `ROWS fast-vs-full erosmax sdpa two-pass`, `touch R/log/judged-tp`. A missed line is
  reported with numbers; the coordinator decides whether it goes to sulphur. If clips are missing (job preempted or
  out of time), `bash tp1422.sh post` again after more clips exist; a re-run of the chains needs cap room.
- Left after that: v1n under LightX2V 4 and HyperFlow 8 on the first+last request (a merged-weights build job and
  a render job per arm; HyperFlow needs task 1123's 62 G hybrid folder again) - a follow-up; the head-move dip line
  that F misses (5 full-size steps hold it) - the coordinator's call.

### State of run 5255 (10:25 PST 12-07): last run, hand-off `done`

- Posted: `ROWS fast-vs-full erosmax adapters look` (10:08 PST) and `ROWS fast-vs-full erosmax sdpa two-pass`;
  `R/log/judged-tp` set. No device job submitted in this run (HyperFlow Flash jobs go first; the adapter renders on
  the stream request moved to a new task).
- Adapters look (CPU only, `adlook1422.py` -> `R/adapters/ad-diff.jpg`, `ad-crops-signleaves.jpg`,
  `ad-crops-fur.jpg`, `look-sheet.txt`): agrees with the figures. Mean frame difference sign / leaves in grey
  levels: v1t-4 0.83 / 0.57, v1n+LightX2V-4 0.21 / 0.21, v1n-49 dense 0.18 / 0.18, v1n-49 as-served attention
  0.30 / 0.29. Seed 44 only, start-picture request, each clip its own task's export. Task 1432's pulse table and
  diff sheets reused (`/home/smarton/fasth3/private/pulse/adapters/`).
- Two-pass bs (jobs 585, 586; `R/tp/ROWS.txt`): not a candidate as measured. T1 missed on fur flicker (+12.8 %,
  seed 43 0.58 -> 0.83 with a different pose in the window; sign -7.4 %, leaves -15.3 % hold), T2 and T3 hold, T4
  missed (head dip 9 -> 12 px on seed 43), T5 kept_min holds but bgstab has no valid pair on the tracking shot and
  the motion clips' content diverges between arms. +1.2 s a warm hedgehog clip (14.25 -> 15.47 s).
  `tpsum1422.py`'s 'noise DIFFERENT' for the hedgehog S clips is a false alarm (16- against 64-character hashes).
- `probe1422.sh` now names a failed chain job (`R/log/seen-fail-<chain>` marks the look; v1n job 470 marked) and a
  job the broker says ended while its chain recorded no end, and passes with 'every stage is judged' when nothing
  is in line. Jobs 574 and 575 are `killed` (cancelled before they started, run 5218).
- For the new adapters task (stream request ex4fl, 10 s 1344x768, tree `/home/smarton/fasth3/data/t1422/tree-74d30a3909cd`,
  file COMMIT = 74d30a3909cd40dedd637b3e458001c13a5e30f0):
  - S: `/home/smarton/fasth3/data/t1422/out/srv/srv-ex4fl-10-f4-eu-s{44,42,43}.{json,yuv,aud.npy}`, exports
    `R/clips/srv-ex4fl-10-f4-eu-s{44,42,43}-raw.mp4` (also `-diff`, `-page`).
  - 49 forwards (v1n): `/home/smarton/fasth3/data/t1422/out/v1n/v1n-ex4fl-10-f49-eu-s{44,42,43}.{json,yuv,aud.npy}`,
    exports `R/clips/v1n-ex4fl-10-f49-eu-s{44,42,43}-raw.mp4`.
  - Start noise sha256 (same in S and 49-forward records), video / audio: s44 66c38c4a09d805db... / 71125d391cae036e...;
    s42 86f4a49fd5b0211e... / 0373310fab9b8f55...; s43 bf2f6280ec4b7960... / a3d9e75b37fc40c2... (whole hashes in the
    records' json).
  - Request keys: MINIMAX_H3_PROMPT_KEYFRAMES=1, MINIMAX_H3_LOWRES_STEPS=0, MINIMAX_H3_SAMPLER=euler,
    MINIMAX_H3_PROMPT_REUSE=0. Start and last pictures `/home/smarton/fasth3/data/t1422/frames/ex4-{first,last}.png`,
    cases `/home/smarton/fasth3/data/t1422/cases.json`.
  - Drivers: `drive_t1422.py` (labels srv, v1n, off, ba, bf, bs, bv; FILES v1t / v1n), `run1422.sh`, `chain1422.sh`,
    `blx04-submit.sh`, `post1422.sh` (export with `t1345/measure1345.py export --arms raw`, diff video, measures),
    `table1422.py`, `adlook1422.py` (crop and diff sheets of a clip list).
- Left for others: the adapter renders on the stream request (the new task); whether bs goes anywhere (the
  coordinator; not a candidate as measured); the head-move dip of the fast recipe (5 full-size steps hold it).
