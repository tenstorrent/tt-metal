# Task 1280 notes

Times are PST. Host clock and logs are UTC (PST = UTC - 8 h).

## What the task is now (re-ordered 16:30 PST 12-03, user message id 2955)

1. First the pair: the served two-pass start-picture recipe (8 small + 3 full, "8+3") with the LCM step (as
   served) against the Euler step, from the same noise, on ErosMax (v1t) and on Mystic 0.25 (v1tm025).
   Cells: hedgehog ex4 seed 44, ex4 seed 42, ex2 seed 44. 10 s (243 frames), 1344x768, 8 forwards.
   Rule: `RULE-8P3.txt` (sha256 2432f7da06e5409a0c15fc3a0217a4a1be26852b9cc993e5a3206a34e590aace), written
   16:37 PST before any 8+3 Euler clip existed. Never rewrite it.
2. Then VBench on the pair's clips as an added row (harness/bin/fasth3-score --list, detached).
3. Then arm S (4 small + 2 full Euler on ErosMax stream chains against one pass 4), by `RULE-EULER.txt`
   (sha256 28a431ee7e94a42facf95acae2bb340a7c622e0b038ae5848c13e4854cf7a323; its section 6 is replaced by
   RULE-8P3.txt), with what is left of the limits.

Limits: at most 5 blx04 jobs that ran to their end and 50 box-minutes: 2 for the pair, 3 for arm S (cut arm S's
second scene first). blx04 only, broker, --preemptable, 600 s, never 1200. No code change, nothing pushed, no
request to a serving box. Report no seconds for the pair (arm S keeps its seconds per clip).

## Files here

- `run1280.sh`, `drive_t1280.py`, `chain1280.sh`, `blx04-submit.sh`: copies of task 1271's (labels v1te and
  v1tm025, case ex2, cap 5 jobs, notes with LINE: and progress:). A chain whose name starts with `pair` sets
  T1280_PAIR=1: the submit then goes straight to the broker (no WAIT_CAP/TASK_CAP, no wait for task 1253), as the
  update allows for the pair only. Arm S chains must not be named `pair*`.
- `prep1280.sh`: made the ex2 frames and `cases1280.json` in `/home/smarton/fasth3/data/t1280`.
- `post8p3.sh`, `k8p3.py`: the pair's export, measures, crops, pairs, table and page.
- Data: `/home/smarton/fasth3/data/t1280` (ledger #7241, test, undo rm -rf). Results:
  `/home/smarton/fasth3/private/stream-split/euler/` and `web-8plus3/` under it (ledger #7242, kept).

## Windows (native 1344x768)

- ex4: head (240, 328, 224, 208); fur (256, 464, 176, 176) fixed; sign text (1150, 300, 192); leaves (0, 270, 192).
- ex2: head (648, 96, 192, 192); hair (656, 96, 176, 112), moved by the head's measured shift at that frame.
  Arm S clip 2 / last picture head (784, 88, 208, 208).

## Pair jobs (same plan, one LCM warm-up, then per cell LCM then Euler)

Plan: `ex4s-10-f8-2p-s44-w,ex4s-10-f8-2p-s44,ex4s-10-f8-2e-s44,ex4s-10-f8-2p-s42,ex4s-10-f8-2e-s42,ex2s-10-f8-2p-s44,ex2s-10-f8-2e-s44`
(arm 2p = two-pass keys with MINIMAX_H3_SAMPLER=lcm, arm 2e = the same keys with MINIMAX_H3_SAMPLER=euler).

- chain `pair-eros` (label v1te): blx04 job 542, submitted 16:41 PST, place 5 in line.
  Output `/home/smarton/fasth3/data/t1280/out/v1te`. Done file `t1280/pair-eros.done`.
- chain `pair-mystic` (label v1tm025): blx04 job 543, submitted 16:42 PST, place 6 in line.
  Output `/home/smarton/fasth3/data/t1280/out/v1tm025`. Done file `t1280/pair-mystic.done`.
  The driver adds H3_SOL_DENSE_JOB=1 to Mystic's 8-forward start-picture requests, as serving does.

No per-pass sampler switch exists in the tree (only MINIMAX_H3_SAMPLER, policy.py:311-322), so the optional mixed
clip (LCM small pass, Euler full pass) is not rendered: it would need a code change.

## Update 2 (16:50 PST 12-03): head and sound row

- Head: jobs 542 and 543 were already in the line on ltx-rt 51a4e808fa4c, so no resubmit. The tip 68ead95632ea is one
  commit on top (the learned upscaler pads frame counts that do not fill the mesh columns; a shape it cannot run
  renders one pass with a log line). The 10 s 1344x768 shape fills the columns, so by the code the pair's clips take
  the same path on both heads. Named in RULE-8P3.txt's addendum (16:53 PST, before any clip; first 4524 bytes still
  2432f7da..., whole file now 76313271ce6e835ed7563afc332647caac54caa74b1fe1655c5027c5d675567e), in the table and
  page header (k8p3.py HEADLINE) and to be named in each report.
- Sound row: k8p3.py now prints per clip and sampler the samples at full scale (|x| >= 0.999, as
  t1253/measure1253.py counts them) and the peak, and one line per cell saying whether Euler changes the count.

## Pair result (run 4667, reported 17:35 PST 12-03): MISS for ErosMax and for Mystic 0.25, no key

- Jobs: 542 (ErosMax) exit 0, 243.0 s, ended 17:27 PST, log `/var/log/tt-device-broker/2026-12-04_004120_542.log`;
  543 (Mystic) exit 0, 209.2 s, ended 17:30 PST, log `/var/log/tt-device-broker/2026-12-04_004214_543.log`.
  2 jobs, 452 s = 7.5 box-minutes. Both on ltx-rt 51a4e808fa4c.
- Head dip D px in frames 1-8, LCM | Euler: ErosMax ex4 s44 13 | 0, ex4 s42 0 | 18, ex2 s44 23 | 14;
  Mystic ex4 s44 14 | 0, ex4 s42 0 | 16, ex2 s44 24 | 8. Euler moves the dip to the other seed (and softens the fur
  there at frames 6-12); ex2 is a camera push-in under both samplers, not a dip. Texture and brightness rows, the
  look and the sound row: `web-8plus3/TABLE-8P3.txt`, `rows/look-eros.txt`, `rows/look-mystic.txt`, crops in
  `web-8plus3/crops/`, page `web-8plus3/index.html`.
- Reported: three `ttp notify` parts (texts in `/home/smarton/fasth3/data/t1280/tmp/msg/p1.txt, p2.txt, p3.txt`),
  a `pair:` note and a `progress:` note. No note to sulphur for the pair (a MISS sends no key); the pair's result
  goes into arm S's note as a finding if that note is sent.
- Order o487 (message id 2976, 17:32 PST) is about task 1284's chunk-join fix: nothing changes here.

## Detached jobs of run 4667

- `vb8p3`: `harness/bin/fasth3-score --list web-8plus3/rows/vb/vb-8p3.list` (12 pair clips, five dimensions, logs
  `web-8plus3/rows/vb/<clip>.log`, each ends with a `VB {json}` line). rc `state/runs/4667/vb8p3.rc`. A rerun of the
  same list resumes. When all 12 logs have their VB line: write `web-8plus3/rows/vbench.txt` (LCM | Euler per cell
  and model, a miss reported), then `fasth3-cpu python_env/bin/python -I tt-project/t1280/k8p3.py table` and `page`.
- `s-ex4`: chain `s-ex4` (label v1te, plan `plan-s-ex4.txt`, at most 2 jobs): blx04 job 553, submitted 17:46 PST,
  place 3 in line (behind 550 quad, 551 t1284, 552 sulphur). Done file `t1280/s-ex4.done`.
- `s-ex2`: `waitchain1280.sh s-ex4 s-ex2 v1te plan-s-ex2.txt 1`: starts chain `s-ex2` (at most 1 job) only when
  `s-ex4.done` holds 0; else it writes 20 into `s-ex2.done` and submits nothing. Done file `t1280/s-ex2.done`.

## Arm S jobs (RULE-EULER.txt (1): each arm a block behind a dropped clip of its own arm; tree 51a4e808fa4c)

- Job A (ex4): `ex4fl-10-f4-eu-s44-w`, then `ex4fl-10-f4-eu-sN-c1, -c2` for N = 44, 42, 43, 45, 46 (one pass 4 as
  served), then `ex4fl-10-f4r2-2e-s44-w` and `ex4fl-10-f4r2-2e-sN-c1, -c2` (4 small + 2 full, Euler): 22 clips.
- Job B (ex2): the same shape with `ex2fl` and N = 44, 42: 10 clips.
- Sized from records: job 518 (task 1271) took about 160 s to its first kept warm-up, then about 11 s a 4+2 clip;
  job A is estimated at about 420 s, job B at about 300 s (one-pass-4 clip time not measured here yet).
- Clips land in `/home/smarton/fasth3/data/t1280/out/v1te/v1te-<token>.yuv|.json|.aud.npy` beside the pair's.
- Jobs so far: 2 ended (7.5 box-minutes); cap 5 jobs and 50 box-minutes in all.

## Run 4673 (from 18:10 PST 12-03): arm S

- Job A: chain `s-ex4`, blx04 job 553, exit 0, 324.2 s, ended 18:12 PST. 22 ex4 clips kept in `out/v1te`
  (`v1te-ex4fl-10-f4-eu-s<seed>-c<k>` = one pass 4 as served, record arm `eu`; `v1te-ex4fl-10-f4r2-2e-s<seed>-c<k>`
  = 4 small + 2 full Euler, record arm `2e`; `-w` = the dropped warm-up of each block). 3 jobs ended, 776.4 s =
  12.9 box-minutes so far.
- Job B: chain `s-ex2`, blx04 job 557, submitted 18:14 PST by the `s-ex2` waiter. Done file `t1280/s-ex2.done`,
  results `t1280/s-ex2.results`. Job B is the last arm S job planned (4 jobs in all; cap 5).
- Coordinator update 18:12 PST (acked): the hand-off's first 12 lines hold PAIR-V, PAIR-K, PAIR-C (why the pair ran
  on 51a4e808fa4c: see "Update 2" above), PAIR-N (a proposal, from rows on hand, no new job) and the pair's per-cell
  head rows; no time figures for the pair.
- Post scripts (commit a7e22b2ddd40): `posts1280.sh <ex4|ex2> [export|rows|bg|look|table|all|clean]` and
  `ks1280.py <rows|bgpairs|vblist|look|table|page> [case]`. Run as
  `ttp detach post-<case> -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1280/posts1280.sh <case> all`.
  Outputs in `euler/`: `clips/` (exports + each clip's start picture), `warmup/`, `rows/rows-s-<case>.json|.txt`,
  `rows/bg/` (pairs, rows-<case>.jsonl, viz), `rows/vb/` (list `vb-s.list`, a log per clip), `pairs/`
  (`<case>-s<seed>-c<k>-pair.mp4`, `-diff.mp4` = each side's frame minus the frame before it x8, `-absdiff.mp4` =
  |base - arm| x4, `<case>-s<seed>-join.mp4`), `crops/` (`-head.png`, `-fur.png`/`-hair.png`, `-join.png`),
  `TABLE-EULER.txt`, `index.html`.
- Choices made at measure time (the rule names none): a 50 ms block under -60 dBFS counts as near silent (sound row,
  for information unless the arm clips or goes silent where its base does not); E10 counts a pair only when the tool
  calls it valid and both sides' camera move is at least 0.5 px and within 3x (the sheet's rule); the limit is
  2 x SD/mean of the base's own swim, held between 0.3 and 0.5; no counting pair = "not judged by the sheet rule; E6
  stands". E9 is judged on the whole-clip seconds only when the text-encode footing is the same in both arms on
  every clip, else with the text encode taken out (the base block's c1 clips paid it, the arm block's reused it).
- The look (E12) is written by hand to `euler/rows/look-s-<case>.json`:
  `{"E12": "pass"|"fail", "text": "...", "void": [...]}`; then `ks1280.py table` and `page`.
- Detached in run 4673: `post-ex4` (rc `state/runs/4673/post-ex4.rc`), `vb-s-ex4` (`fasth3-score --list
  euler/rows/vb/vb-s.list`, 20 ex4 clips, four dimensions; rc `state/runs/4673/vb-s-ex4.rc`). After job B:
  `ks1280.py vblist` again (adds ex2's 8 clips) and the same list again (it resumes).
- The pair's VBench list `vb8p3` (run 4667) was still on its first clip at 18:25 PST (five dimensions, one clip at a
  time on blx04; it hands the rest to exabox at its next clip if the route is up).
- PAIR-N material (no new job): one-pass Euler clips read 0-2 px (task 1271); 8+3 Euler dips 18 / 16 px at ex4 seed
  42 (ErosMax / Mystic) and 0 at seed 44. Both samplers share the small pass at 2/3 size, the learned upscaler and
  the refine start's re-noising with fresh noise (seed + 1000; 8+3: 3 forwards from sigma 0.813; 4+2: 2 forwards from
  sigma 0.861; pipeline_minimax_h3.py:4061-4078 on 51a4e808fa4c). No row on hand separates the three. Smallest next
  check, keys only (no code change): ErosMax ex4 seed 42, same noise, three clips in one blx04 job: 8+3 Euler as is;
  the same with MINIMAX_H3_LOWRES_UPSCALE=bicubic (the learned upscaler out); one pass 8 Euler at 896x512 (the small
  pass alone, if its noise hash equals the pair's first one, 8373e3a614).

## ex4 result (read 18:35 PST 12-03): MISS by the letter of RULE-EULER.txt section 4

- `TABLE-EULER.txt` line 8: `VERDICT scene ex4: MISS (E1 broken on s45-c1; E2 broken on s46-c2).` 10 of 10 pairs
  read, noise equal on all, 0 program cache misses on kept clips.
- E1/E2 (pulse base | arm; sink base | arm, px): s44-c1 +0.6 | -4.7, 2 | 6; s44-c2 -0.9 | -2.7, 1 | 6; s42-c1 0 | 0,
  0 | 0; s42-c2 -2.9 | +2.2, 3 | 0; s43-c1 +5.2 | 0.0, 0 | 0; s43-c2 -0.8 | -1.0, 0 | 0; s45-c1 +6.5 | +12.5,
  14 | 15 (E1 broken); s45-c2 -4.8 | -5.0, 19 | 10; s46-c1 -6.1 | -4.7, 2 | 7; s46-c2 -5.6 | +0.8, 9 | 16 (E2 broken).
- E3-E9 all hold and favour the arm: detail ratio f2 1.10, f4 1.11, f8 1.19; hair 1.12-1.23, edge 1.07-1.09; mean
  |luma| 7.7 | 5.7 (f0) ... 6.2 | 5.6 (f120); sign-text flicker 0.45 | 0.30, leaves 0.33 | 0.25; last frame PSNR
  29.2 | 30.6 dB; mean |join step| 7.47 | 5.21; whole clip 9.81 | 9.29 s (text encode out: 9.57 | 9.09 s).
- E10: no counting pair (camera 0.01 px a frame on both sides): "not judged by the sheet rule; E6 stands".
- E11: not scored at 18:35 PST (list `vb-s.list`, exabox Slurm job 254515 waiting; blx04's places score meanwhile).
- E12 (the look, `rows/look-s-ex4.json`): pass, from stills only (10 head strips, 5 join strips, 10 fur crops; the
  videos were not played). No void window. On s45-c1 and s46-c2 the base shows the same motion (the same duck,
  smaller; the same head turn, about 2 frames later): the eye sees no new artefact, the numbers break the rule. The
  rule is not rewritten: ex4 is a MISS, so no pick goes to sulphur; the numbers go back as a proposal.
- Sound: one full-scale sample flagged on s46-c2 in both arms' count (base 2, arm 2 over the scene): not a section 4
  line, given beside the verdict.
- Script fixes in this run (uncommitted until the commit after this note): `ks1280.py` (1) sound line wording,
  (2) `vblist <case>` writes `rows/vb/vb-s-<case>.list` for one scene, so a list a running driver reads is never
  rewritten, (3) `text_rows` reads frame keys as numbers or text (`post-ex4` ended rc 5 on `KeyError: 2` when the
  table re-rendered the rows from the json; table and page were then run by hand and are current).
- `waitposts1280.sh` (new): waits for `s-ex2.done`, then `posts1280.sh ex2 all`, `vblist ex2` + `fasth3-score --list
  rows/vb/vb-s-ex2.list`, table and page. Running detached as `post-ex2` (log and rc in `state/runs/4673/`).
- Scoring: `vb-s-ex4` (20 clips; exabox job 254515) and the pair's `vb8p3` (exabox job 254521 for 10 clips) both
  waited in Slurm's queue at 18:23 PST.

## ex2 result (read 18:45-18:55 PST 12-03): MISS by RULE-EULER.txt section 4

- blx04 job 557 (chain `s-ex2`, seeds 44 and 42) ended clean at 18:40 PST, Runtime 216.8 s. Jobs ended: 4 of 5
  (542: 243.0 s, 543: 209.2 s, 553: 324.2 s, 557: 216.8 s) = 993.2 s = 16.6 of 50 box-minutes. No further job.
- `TABLE-EULER.txt` line 167: `VERDICT scene ex2: MISS (E2 broken on s42-c1; E5 fails).` 4 of 4 pairs read, noise
  equal on all, 0 program cache misses on kept clips. Rows: `euler/rows/rows-s-ex2.txt`.
- E1/E2 (pulse base | arm; sink base | arm, px): s44-c1 +5.1 | +3.0, 11 | 14; s44-c2 -0.9 | -1.4, 2 | 0; s42-c1
  +0.3 | +2.3, 5 | 11 (E2 broken); s42-c2 -2.2 | -1.4, 0 | 0. On both c1 clips the camera moves in and the head
  track hits its 24 px search limit sideways in both arms: the c1 sinks read the camera move and head turn too.
- E5 fails at frame 120: mean |luma| base | arm 6.0 | 8.9 (s44-c1 +5.5 | +15.5); at f0, f8, f24 the arm is closer
  (6.9 | 5.3, 7.6 | 6.7, 5.9 | 2.3). At f120 of c1 the two arms' frames differ in content (camera paths differ).
- E3, E4, E7, E8, E9 hold: head hair 1.10 1.11 1.10; hair 1.05 1.09 1.06 1.03, edge 1.04 1.05 1.02 1.00; last frame
  30.3 | 31.6 dB; mean |join step| 6.45 | 4.79; whole clip 9.89 | 9.36 s (text encode out 9.59 | 9.16 s; host load
  51-62 during job 557). E6 is reported only on this scene (roof 1.17 | 1.06, shore 0.47 | 0.35).
- E10: 2 counting pairs (s44-c1, s42-c1): mean ratio_own - 1 = +0.28 against a limit of 0.50; static share 0.54 |
  0.47 (floor 0.7 x base): inside. c2 pairs do not count (camera 0.02 px a frame).
- E12 (`rows/look-s-ex2.json`): pass, from stills only (4 head strips, 2 join strips, 4 hair crops). No void window.
- Both scenes MISS: no pick, no `ttp note --to sulphur`; the numbers go back as a proposal.
- E11 at 18:50 PST: ex4 1 of 20, ex2 0 of 8, the pair 1 of 12 clips scored. Exabox jobs 254515 (ex4, 20 clips),
  254569 (ex2, 8 clips) and 254521 (pair, 10 clips) wait in Slurm's queue; blx04's places score meanwhile (one ex4
  clip took 1057 s, one pair clip 2461 s).
- `vbwait1280.sh [epoch]` (new): the read-only probe of the wait; prints what is scored.

## Next step

1. Wait on `bash tt-project/t1280/vbwait1280.sh <epoch>` (exit 0: all 40 clips scored, or the three list jobs
   ended: rc files `state/runs/4673/vb-s-ex4.rc`, `state/runs/4673/post-ex2.rc`, `state/runs/4667/vb8p3.rc`, or
   the 2 h progress mark of o379). Only the mark passed (the probe without an argument exits 1):
   `bash tt-project/t1280/mark1280.sh` sends the `progress:` note, records `ttp obligation progress o379` with
   the probe's line and prints the next mark's epoch (110 minutes on); wait again on that epoch, light wake.
   Run 4673's hand-off (19:00 PST 12-03) waits this way with the mark at 20:40 PST (epoch 1796359200); its
   message already has both scenes' rows (ex4 MISS, ex2 MISS) and says it is interim in the VBench rows only.
2. All scored or lists ended: `fasth3-cpu python_env/bin/python -I tt-project/t1280/ks1280.py table`, then `page`
   (E11 is read from the logs under `euler/rows/vb/`); read the E11 lines of both scenes in `TABLE-EULER.txt`.
   E11 cannot turn a MISS into a pass: the verdicts stand.
3. The pair's VBench row: write `web-8plus3/rows/vbench.txt` (LCM | Euler per cell and model, a miss reported) from
   the VB lines under `web-8plus3/rows/vb/`, then `k8p3.py table` and `page` through `fasth3-cpu`.
4. Final hand-off: `state/runs/<run>/mkresult.py` of run 4673 is the template (copy it to the new run folder):
   first 12 lines PAIR-V, PAIR-K, the arm S key line V, PAIR-H, PAIR-C, PAIR-N; then V, S, F, D, T, B (with the
   VBench rows), W, N, J, P, X. Its first line says it is the task's final result (coordinator, 18:50 PST 12-03);
   drop the 'interim' line and the 'Only the VBench rows are open' words, set status done, no retry_when.
   `tp-commit` NOTES.md; `tp-commit --check` clean; `ttp obligation receipt o379`.
- Run 4685 (light wake, 19:57 PST 12-03): probe says ex4 20 of 20, ex2 8 of 8, the pair 11 of 12 scored; lists ended 2
  of 3. Open: `v1te-ex4s-10-f8-2p-s42` (scoring on blx04 since about 19:46 PST, a pair clip takes about 38-41 min there).
  Progress mark sent; next mark epoch 1796363163 (21:46 PST). Wait: `vbwait1280.sh 1796363163`. Steps 2-4 above unchanged.
- Run 4689 (light wake, 20:23 PST 12-03): the probe without an argument exits 0: ex4 20 of 20, ex2 8 of 8, the pair 12 of
  12 scored; lists ended 3 of 3. The wait is over. Handed off `waiting`, retry_after_s 0, wake_tier standard: the next
  run does steps 2-4 above (tables, pages, the pair's VBench row, the final hand-off). Nothing else changed.
- Run 4690 (final run, 20:25-20:40 PST 12-03): steps 2-4 done.
  - `ks1280.py table` and `page` rebuilt with the VBench rows. E11 holds on ex4 (10 of 10 pairs; arm minus base:
    subject +0.0000, background +0.0007, imaging +0.0021, motion +0.0003) and on ex2 (4 of 4 pairs; +0.0039, -0.0015,
    +0.0035, +0.0007). E11 cannot turn a MISS into a pass: ex4 MISS and ex2 MISS stand, no stream pick, no note to sulphur.
  - The pair's VBench row: `web-8plus3/rows/vbench.txt` (12 of 12 clips), in `TABLE-8P3.txt` and on the pair's page
    (`k8p3.py vbench`, commits 907fa48f30c0 and 02479a817570). For information only by RULE-8P3; the pair stays a MISS.
  - Background rows of arm S (E10, ex4 and ex2) are on the sheet `/home/smarton/fasth3/private/background-stability/index.html`
    as a marked section (`bgsheet1280.py`, commit c2d56104aeb3; a rerun replaces the section; the sheet as it was is
    `euler/bg-sheet-before-t1280.html`).
  - Final hand-off: `state/runs/4690/mkresult.py <notes commit>` (made by `mk_mkresult.py` from run 4673's script plus
    `tail.py.txt`): status done, 65 message lines, first line says it is the task's final result.
  - Order entry o379: a milestone receipt for this task's part (the shimmer itself is not fixed, the entry stays open).
  - 4 of 5 blx04 jobs ended (542, 543, 553, 557; 16.6 of 50 box-minutes). No further device job. Exabox scoring jobs
    254515, 254521, 254569 ended rc 0; nothing of this task runs there.

## Next step (after run 4690)
None: the task is done. A next check (where the 8+3 head dip enters under the Euler step) is a proposal in the
hand-off's `followups`; it starts only if the coordinator finds an order that covers it.
