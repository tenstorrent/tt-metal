# Task 1971 notes (LCM device step on the other served LCM cells)

State 2026-12-16 07:00 PST (run 7911):
- Part A read done: SERVED-RECIPES.md. 'FIRST: served recipes' note: see below (posted or not).
- No device job yet. No /home/smarton/fasth3/data/t1971 yet.

## Pass/miss rules (written before any clip is opened; not to be rewritten)
Per cell, on switched on against off from the same noise, seeds 42-44:
- VBench: pass when on's mean of each dimension is not below off's mean by more than off's own seed SD (3 seeds) of that dimension; a line within 0.002 of its bar is rescored on CPU.
- Background stability: pass when the swim ratio on / off of each seed is inside 1 +- twice off's seed-to-seed spread (SD / mean), and never over 1.25.
- Look: side-by-side of the worst frame of each pair (lowest frame PSNR): no seam, tile edge, banding or artifact in on that off lacks.
- Sound: its own quality (loudness, clipping, silence share) alike in both arms: loudness within 1 LU, no new clipping.
- Model-free clip measures (still-pixel flicker; first-frames luma and detail at frames 0, 8, 24, 120 against the start picture): on within off's seed spread; luma lines are read on raw clips.
- PSNR, PCC, audio cosine: a first pass only; a miss is reported, never a drop.
- Seconds: saving = off - on of the steady clips; reported with stage split, load and chip clock. A cell passes only if all the above pass; a cell that swims does not land.

## Plan (jobs on blx04 through its broker, 570 s budget each, one model load a job)
- J1: ErosMax 10 s first + last: 3 + 1 Euler stream form (1 untimed + 6 timed), 8 + 3 LCM off (1 + 6), 8 + 3 LCM on (1 + 6). About 60 load + 35 cold + 7 x 6.5 + 7 x 14 + 7 x 13.3 = 330 s.
- J2: ErosMax 8 + 3 10 s start picture (off 1 + 3, on 1 + 3) and text (same): 16 clips x 14 = 225 s + load and cold 110 = 335 s.
- J3: ErosMax 8 + 3 at 5 s, three kinds, off / on 1 + 3 each: 24 clips x 7.5 = 180 s + cold shapes.
- J4: ErosMax 4 + 3 at 10 s and 5 s (picker 4), first + last and start picture.
- J5: 8 + 3 at 6 s and 15 s if a job has room; Mystic adapter 4 + 3 and the test splits last, only with room.
- Count: 4 jobs sure, 5 at most: about 6-7 box-minutes each, 35 box-minutes; under 8 jobs and 2 box-hours.

## Next step
Post the FIRST note, obligation progress, then build the kit from tt-project/t1965 (branch ttp/t1965-erosmax-plain-fast-first-last-10-s-the-l).

## State 06:57 PST 12-16 (run 7911)

- Done: Part A. SERVED-RECIPES.md committed (e6999cfc3e46); the 'FIRST: served recipes' note sent 07:05 PST; obligation o1030 progress recorded (no milestone receipt yet: it needs the note seen in chat c3897f6 with the 8.0 s rows restated).
- Ledger entry made for /home/smarton/fasth3/data/t1971 (blx04, expires 7 d); folders job/ out/ tmp/ cwd/ created.
- ltx-rt tip is 02551066d492 (3 commits past d2770f22abba; e85f6193fbb8 moves text and reference requests' start noise to the host thread, so the text cell must run on the tip). Build key of the tip: 91b739f8f40b (exists). Stage the tip as /home/smarton/fasth3/data/t1971/tree-02551066d492.
- J1 gets a 4th arm: Ef = quality 'fast' first + last (3 + 1 Euler, PROMPT_KEYFRAMES=1), 1 + 3 clips, beside Es = the stream form (PROMPT_KEYFRAMES=0), 1 + 6.
- Owed after J1 is read: a 'ROWS served recipes seconds' note (both recipes, stage split, load, chip clock, reconcile and gap lines, which cuts act, open cuts).
- Next step: build the kit (drive1971.py, run1971.sh, chain1971.sh, blx04-submit.sh, env1971.yaml) from tt-project/t1965 on branch ttp/t1965-erosmax-plain-fast-first-last-10-s-the-l, note the job count and box-minutes, lint, launch J1 detached, then the read kit.

## Text stream pair (order 6616, update 07:05 PST): pass/miss rule, written 07:26 PST before any clip was opened

Arms, same noise, seeds 42-44, text only, 10 s 1344x768 (243 frames), ErosMax as served:
- `tsp4` (dense, left): today's text stream clip, one pass of 4 Euler at full size. Keys as serving sends them:
  `MINIMAX_H3_LOWRES_STEPS=0`, `MINIMAX_H3_PROMPT_KEYFRAMES=1`, no sampler key, `num_inference_steps=5`.
- `ts31` (the arm, right): 3 small + learned upscale + 1 full Euler. Keys: `MINIMAX_H3_SAMPLER=euler`,
  `MINIMAX_H3_LOWRES_SCALE=2/3`, `MINIMAX_H3_LOWRES_UPSCALE=learned`, `MINIMAX_H3_LOWRES_STEPS=3`,
  `MINIMAX_H3_REFINE_STEPS=1`, `MINIMAX_H3_PROMPT_KEYFRAMES=1`, `num_inference_steps=4`.

The two arms are different recipes, so PSNR / PCC between them say little: a first pass only, reported, never a drop.
- VBench: pass when the arm's mean of each dimension is not below dense's mean by more than dense's own seed SD
  (3 seeds). A line within 0.002 of that bar is rescored on CPU.
- Background stability: the arm's swim against dense on each seed; pass when the ratio arm / dense is not over 1.25
  on any seed and its mean over the seeds is not over 1 + twice dense's seed-to-seed spread (SD / mean).
  A clip that swims does not pass, whatever the seconds.
- Look (sheet, dense left, arm right): miss on any of these in the arm that dense lacks: a tile seam, banding,
  an upscaler grid or ringing, smeared or lost fine detail (hair, text, leaves) at frames 8, 24, 120 and the last,
  flicker in still areas, a subject that melts or doubles.
- Sound, each arm on its own: loudness within 1 LU of dense, no new clipping, silence share alike, speech/sync
  where there is speech.
- Model-free measures (still-pixel flicker, detail): the arm within dense's seed spread, or better.
- Seconds: both arms, whole clip with the stage split, 1-minute load, chip clock; reported beside the verdict,
  not part of pass/miss.
Text on 3 + 1 "holds up" only if every line above passes on all three seeds.

## Job plan (07:26 PST)

- j1 (2 tries): es10 (3 + 1 Euler stream form, first + last, 2 untimed + 6 timed), tsp4, ts31 (text stream pair,
  1 + 3 each, exported), fl10 (8 + 3 LCM first + last, off/on, 1 + 3 each, exported); try 2: fl10b (3 more timed
  clips a side, no export). ef10 (quality 'fast') moved to j2.
- j2: st10, tx10 (8 + 3 LCM off/on), ef10. j3: 5 s cells. j4: 6 s and 15 s. j5: picker 4 (4 + 3 LCM).
- Count: 5 jobs, at most 8 submits (j1, j4, j5 may take 2 tries), 6-9.5 box-minutes each, about 60 box-minutes.
- Launch: `ttp detach t1971-j1 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1971/job/chain1971.sh c1 j1:2`
- Rows: /home/smarton/fasth3/data/t1971/out/j1/clips.jsonl; table: `fasth3_ab.py table clips.jsonl`.

## State 07:27 PST 12-16 (run 7911) — READ THIS FIRST ON A WAKE

Done: kit committed (834718a87f09), tree staged at /home/smarton/fasth3/data/t1971/tree-02551066d492, chain c1
(`j1:2`) launched detached at 07:24 PST as `t1971-j1` (pid 2026645; log and rc in tt-project/state/runs/7911/).
The broker refused the submit while task 1970's job 057 ran and sulphur's job 058 waited; the chain retries every
30 s by itself. Milestone `served-recipes-read` of o1030 has its receipt.

Next, in this order:
1. `tail -3 /home/smarton/fasth3/data/t1971/chain-steps.log` (a line `j1 try 1: job N exit E`). Exit 0 or 7 is fine
   (7: out of time, try 2 follows by itself). Exit 6/3: quote the job log's last 20 lines and first error line.
2. Seconds: `python3 tt-project/t1971/secs1971.py /home/smarton/fasth3/data/t1971/out/j1/clips.jsonl` (one JSON line
   an arm: es10, tsp4, ts31, fl10-off, fl10-on) and `python3 tt-project/t1971/fasth3_ab.py table <clips.jsonl>`.
   Post `ttp note "ROWS served recipes seconds ..."` AT ONCE (due 08:30 PST, promised in chat c3897f6): 3 + 1 Euler
   stream form (es10), 8 + 3 LCM (fl10-off), text one pass of 4 (tsp4), text 3 + 1 (ts31): whole clip, stage split
   (text encode, picture encode, set-up, each forward, upscale, decode device + join, export), clean or not with
   the 1-minute load, chip clock, `reconcile:` and `gap:` lines against 8.0 s (older 3.7 s line beside it), which
   of this week's cuts act on each recipe, open cuts. Then
   `ttp obligation receipt o1030 "<note text ref>" --milestone measured-seconds-served-recipes` and
   `bin/fasth3-box-hours add blx04 1971 <seconds> "j1 try 1"`.
   If job 1 has not ended by 08:16 PST: a `ttp note` with the true time at once (queue at 07:27 PST: sulphur job 058, cap 25 min, then task 1966 job 059, cap 10 min, then job 1; worst case end 08:12 PST).
3. Launch the rest once j1's rows look sane:
   `ttp detach t1971-c2 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1971/job/chain1971.sh c2 j2:1 j3:1 j4:2 j5:2`
   (only after c1 has ended: `cat /home/smarton/fasth3/data/t1971/c1.done`).
4. Text stream pair (due 10:00 PST): exports of tsp4 / ts31 under /home/smarton/fasth3/data/t1971/out/j1/ ; sheet
   under /home/smarton/fasth3/private/t1971-text-stream/ (one pass of 4 left, 3 + 1 right, labelled mp4 pairs about
   1280 px wide, frames 8, 24, 120, last); VBench through `tt-project/harness/bin/fasth3-score --list` (device
   backend for the first read); background tool /home/smarton/fasth3/private/background-stability/TOOL; sound; then
   `ttp note "ROWS text stream 3+1 ..."` with answers (1)-(3). CPU reads on yyz2-c31u02, never blx04.
   The read kit is not built: start from task 1965's `pairs1965.py`, `gate1965.py`, `mkresult.py`, `finish1965.sh`
   (branch `ttp/t1965-erosmax-plain-fast-first-last-10-s-the-l`, folder tt-project/t1965/).
5. LCM cells: per job a `ttp note "ROWS lcm cells ..."`, sheets under /home/smarton/fasth3/private/lcm-device-step-cells/.

### Answer (2) of the text stream note, from records (read 07:25 PST; serving's checkout read only)

Why a text stream clip gets one pass of 4 today:
- Serving commit fdb874eabe6 (11-29 12:15 PST): "H3: 10Eros-Max Turbo 10 s text at 4 forwards renders with ltx-rt's
  low-res first steps off, that job only (user msg #6182, task #7707)"; its body: "Drop the entry once FastH3's task
  1020 says its 20 seeds pass." This is the hold of message id 1701.
- FastH3 task 1020 (11-29): on 20 seeds the 3 low-res forwards of that cell MISSED by the look (worse on 20 of 20
  with a dense last forward, imaging -0.0133); the low-res default was removed for the cell on ltx-rt
  (f8748586bc9 + 0177141a772). The 20 seeds never passed, so the entry stayed.
- The entry has since grown: `LOWRES_OFF_CELLS` (h3.py:367) is every 4-forward text and start-picture job of 4-10 s
  on ErosMax, Mystic and the LightX2V twins: `MINIMAX_H3_LOWRES_STEPS=0` per request (h3.py:943-945).
- Serving commit 89079a1c252 (12-05 19:18 PST) switched 3 + 1 Euler on for ErosMax start-picture stream clips only:
  "web, /v1, text and ref streams and other boxes keep their recipes". `stream_two_pass_job` (h3.py:764-778) needs
  `kind == "image"`. Text on 3 + 1 was never rendered as a pair.
- So: the hold still stands for the old recipe (3 low-res forwards, plain upscale, no refine step at full size as
  3 + 1 has it); 3 + 1 (learned upscaler at 2/3, one full Euler refine) is a different recipe that the hold's pairs
  do not answer. This task's pair does. The 11-29 miss was by the look: read the sheet first.

Answer (3), keys for text on 3 + 1: see the rule section above (the `ts31` keys), `num_inference_steps=4`; in
serving it is the `kind == "image"` condition of `stream_two_pass_job` plus the `LOWRES_OFF_CELLS` entry for
(ErosMax, t2v, 4-10 s, 4) that keep text off it. Nothing is turned on by us; no note to sulphur.

### For the final hand-off (keep)

- Follow-ups to name: a default-on landing per passing LCM cell (each alone); voice forms after the fix of the
  voice bug (order o954: voice forms stay out here, task 1966's jobs go first on blx04); the mismatch that tip
  policy.py:261-272 lists the start-picture 4 + 3 LCM 10 s cell as text-only while serving sends
  PROMPT_KEYFRAMES=1 for it (the kit follows serving); no Euler device-step task (the Euler step is on the device).
- Order o1033 changed: job 1 got the text stream pair (cells tsp4, ts31; recipe p4 in drive1971.py), quality 'fast'
  (ef10) moved to job 2, fl10's second round became cell fl10b (try 2 of job 1).
- Outside writes: /home/smarton/fasth3/data/t1971 (ledger #11066); later the sheet folders
  /home/smarton/fasth3/private/t1971-text-stream/ and /home/smarton/fasth3/private/lcm-device-step-cells/.
- result.json `message` goes to the user's chat verbatim: per-form recipe table, whether the 8.0 s rows were on a
  served recipe (no: the 3 + 2 LCM test split), seconds of the served recipes, per-cell table, text stream answer.

## State 08:36 PST 12-16 (run 7951) — READ THIS FIRST ON A WAKE (newer than the 07:27 block)

Done:
- Job 1 = blx04 job 067 (08:25:00-08:32:37 PST, exit 0, 457 s; box-hours row added). ltx-rt 02551066d492, ErosMax, 10 s
  1344x768, chip clock 1350 MHz at both readings, 1-minute host load 20-34 (not clean), 0 cache misses on timed clips,
  first clip of each block dropped. Rows: `/home/smarton/fasth3/data/t1971/out/j1/{rows,clips}.jsonl`;
  per arm: `python3 tt-project/t1971/secs1971.py <clips.jsonl> [arm ...]`.
  | arm | recipe | clip s (3 seeds; es10: 6) | denoise | note |
  | es10 | 3 small + 1 full Euler, first + last | 5.969 (SD 0.089) | 4.321 | no export |
  | tsp4 | text, one pass of 4 Euler | 8.705 | 7.326 | export 0.287 apart |
  | ts31 | text, 3 small + 1 full Euler | 5.639 | 4.239 | 3.07 s less than tsp4 |
  | fl10-off | 8 + 3 LCM first + last (as served) | 14.416 (SD 0.010) | 12.450 | |
  | fl10-on | same, MINIMAX_H3_LCM_DEVICE_STEP=1 | 13.651 (SD 0.036) | 11.679 | 0.765 s saved |
  | fl10b-off | the same cell, second block | 14.406 (SD 0.083) | 12.417 | |
  | fl10b-on | | 13.634 (SD 0.020) | 11.656 | 0.772 s saved |
  Steps fl10-off: 0.842, 0.745, 0.751, 0.752, 0.748, 0.759, 0.756, 0.67 small; 2.479, 2.011, 1.934 full; on: 0.77, 0.668 x6,
  0.654 small; 2.392, 1.928, 1.913 full (small steps give 0.59 s, full steps 0.20 s).
- Note 'ROWS served recipes seconds' posted about 08:31 PST (text: `/home/smarton/fasth3/data/t1971/tmp/note-secs.txt`);
  obligation o1030 milestone `measured-seconds-served-recipes` has its receipt. Still due: `ttp obligation progress o1030`
  at least every 2 h (last: about 08:31 PST).
- Read kit committed (7d18b9ed6f10): pic1971.py (measure + sheet), pairs1971.py (pair TSV + shifted pictures),
  stage-pic1971.sh (stage to yyz2-c31u02, run, fetch, delete; ledger #11090 for the staging folder).

Running, detached from run 7951 (logs `tt-project/state/runs/7951/<name>.log`, done: `.rc` beside it):
- `t1971-read-ts`: text stream pair tsp4 | ts31 -> `/home/smarton/fasth3/data/t1971/read/ts/{rows-ts.jsonl,table-ts.md}`,
  sheet `/home/smarton/fasth3/private/t1971-text-stream/` (text-s42..44.mp4 + stills).
- `t1971-read-fl10`: fl10-off | fl10-on -> `/home/smarton/fasth3/data/t1971/read/fl10/`, sheet
  `/home/smarton/fasth3/private/lcm-device-step-cells/fl10/`.
- `t1971-score-j1`: device-backend VBench of 12 clips (list `/home/smarton/fasth3/data/t1971/score/list-j1.txt`, logs
  `score/<arm>-s<seed>.log`, each gets a `VB {json}` line).
- `t1971-c2`: chain c2 = j2:1 j3:1 j4:2 j5:2 on blx04 (launched 08:34 PST; steps in
  `/home/smarton/fasth3/data/t1971/chain-steps.log`; outputs `out/j2..j5`).

Next steps, in order:
1. Text stream note, due 10:00 PST (order o1033): read table-ts.md + rows, VB lines of tsp4/ts31, look at the stills
   (worst, 8, 24, 120, last), apply the text stream rule above, post `ttp note "ROWS text stream 3+1 ..."` with seconds
   8.71 s against 5.64 s and the answers (1)-(3) ((2), (3) are in the 07:27 block).
2. `ROWS lcm cells` note for fl10 (seconds 14.42 -> 13.65 and 14.41 -> 13.63, VBench, background, look, sound, pass/miss).
3. Per later job (j2..j5): `fasth3-box-hours add`, pairs1971.py per off/on cell, stage-pic1971.sh, fasth3-score --device
   --list, a `ROWS lcm cells` line, then the final table. fl10b exports (if any) can be a second pair set of fl10.
4. result.json in the run folder of the run that ends the task.

## State 08:46 PST (run 7951, after the 4th compaction)

Steer 08:42 PST (turn 7960.5), taken:
- blx04 submits carry `FASTH3_BLX04_DUE=10:00 FASTH3_BLX04_TASK=1971` (chain relaunched as `t1971-c2b`, same state name `c2`, it adopted job 072).
- Both job orders for the default-on verdict: a cut goes on by default only when its saving shows outside the noise with the switch
  off first and with the switch on first. Job 067 (fl10, fl10b) ran its blocks off, on, off, on in one process, each block behind
  one untimed clip: savings 0.765 s (off to on), 0.772 s (second off to on), 0.755 s across the on to off join (fl10-on 13.651 s
  against the later fl10b-off 14.406 s). No process began with the switch on.
- drive1971.py: cells of j3, j4, j5 run `off, on, off2` (off2 not exported); new job j6 = st10r, tx10r with the switch on first,
  seconds only. run1971.sh takes labels j1-j6. Job list (8 jobs = the cap): j1 done (job 067, 457 s), j2 = job 072 (st10, tx10
  off then on with exports, ef10 seconds), j6, j3, j4 (2 jobs), j5 (2 jobs). Chain `c2 j2:1 j6:1 j3:1 j4:2 j5:2`.
- Sized list for the web default (8 + 3 LCM, 14.42 s; 13.65 s with the switch) beyond the device LCM step: from job 067's split and
  records only, no new device job; goes in the 'ROWS text stream 3+1' note or the hand-off.

After each job: `tt-project/harness/bin/fasth3-box-hours add blx04 1971 <seconds> "<what>"`, seconds with
`python3 tt-project/t1971/secs1971.py /home/smarton/fasth3/data/t1971/out/<job>/clips.jsonl`, then
`ttp detach t1971-after-jN --idle-ok "waits on the scoring host" -- bash tt-project/t1971/after-job.sh jN` (pairs, read on
yyz2-c31u02, sheet, device-backend VBench; j6 has no exports: seconds only).

Text stream read (tsp4 = one pass of 4 Euler, left; ts31 = 3 small + 1 full Euler, right), table
`/home/smarton/fasth3/data/t1971/read/ts/table-ts.md`, sheet `/home/smarton/fasth3/private/t1971-text-stream/`:
- seconds 8.705 against 5.639 (3.07 s less).
- background swim ratio s42 1.041, s43 0.905, s44 2.212: seed 44 is over the 1.25 bar, a miss on the background line.
- loudness s42 -19.63 / -21.02 (1.39 LU), s43 -14.95 / -14.63, s44 -21.88 / -23.25 (1.37 LU): two seeds over the 1 LU line.
- Laplacian variance and hair band lower on ts31 at seeds 42 and 44; flicker not worse.
- still open at 08:46 PST: VBench rows (`score/tsp4-s*.log`, `score/ts31-s*.log`, job `t1971-score-j1`), the look at the stills.

fl10 read done (rc 0): `/home/smarton/fasth3/data/t1971/read/fl10/{rows-fl10.jsonl,table-fl10.md}`, sheet
`/home/smarton/fasth3/private/lcm-device-step-cells/fl10/`.

Next: text stream note 'ROWS text stream 3+1' (due 10:00 PST), `ROWS lcm cells` line for fl10, then job 072's reads.

## State 08:52 PST (after the 5th compaction)

Updates taken: o1043 (audio artifacts, message 6650) and o1044 (task 1966's voice recipe) change no step here; no audio study
starts under this task. Where o1043 touches it: each cell's sound rows (loudness, peak, clipping, off against on) go in the ROWS
lines; job 067's exported tracks are `/home/smarton/fasth3/data/t1971/out/j1/audio-*.npy` (ErosMax 8 + 3 LCM and text Euler clips).
Steer 08:52 PST (turn 7967.3): (a) reconcile 0.59 + 0.20 = 0.79 against 0.765 (below); (b) split the 0.12 s the text one-pass-of-4
row (8.71 s) leaves open (audio, picture encode) or name the residue. Budget raised to $60.

Detached (run 7951): `t1971-read-ts` rc 0, `t1971-read-fl10` rc 0, `t1971-score-j1` rc 0 (device backend, all 12 clips of j1),
`t1971-score-ts-cpu` running at 08:51 PST (CPU route, six text stream clips, list `data/t1971/score/list-j1-ts-cpu.txt`,
logs `score/cpu-<arm>-s<seed>.log`), `t1971-c2b` running (job 072 = j2 was still queued on blx04 at 08:50 PST).

### Text stream pair (tsp4 left, ts31 right), read of `data/t1971/read/ts/table-ts.md`
- background swim ratio: s42 1.041, s43 0.905, s44 2.212 (0.0260 / 0.0575): over the 1.25 bar -> miss.
- sound LUFS: -19.63 / -21.02 (1.39 LU), -14.95 / -14.63, -21.88 / -23.25 (1.37 LU): two seeds over 1 LU -> miss; no clipping.
- detail: Laplacian variance seed means dense 81.0, 83.2, 88.6 against 70.4, 83.2, 78.8; hair band 5.4, 6.33, 6.83 against
  4.8, 5.98, 5.68 (lower on all three seeds) -> miss.
- flicker: h3 0.495/0.515, 0.325/0.313, 0.612/0.437; flick1923 0.120/0.089, 0.135/0.104, 0.133/0.108 -> pass.
- first pass: PSNR 18.42 / 17.69 / 17.50, PCC 0.845 / 0.813 / 0.808, audio cosine 0.09 / 0.08 / 0.27 (different recipes).
- look (stills s44 f110 worst, f120, s42 f181, native crops `read/ts/crop-*-s44-f{110,150}.png`): 3 + 1 softer in background and
  fine detail (teddy bear, lamp, posters, shelf); seed 44 frame 110 the hand at the microphone has merged fingers; no seam,
  banding or grid -> miss on the look.
- Provisional answer (1): text on 3 + 1 does not hold up (background s44, loudness on two seeds, detail, look). 8.71 -> 5.64 s.
  VBench rows still to add (CPU rows decide).

### fl10 (ErosMax 8 + 3 LCM, start + last, 10 s), read of `data/t1971/read/fl10/table-fl10.md`, off / on
- seconds 14.416 / 13.651 (0.765 saved), second pair 14.406 / 13.634 (0.772); 0.755 across the on -> off join. Blocks ran
  off, on, off, on in one process; no process began with the switch on.
- reconcile: off stages 0.367 + 0.300 + 12.450 + 0.057 + 1.223 = 14.397 (residue 0.019); steps small 6.023 + full 6.424 (with
  upscale 0.297 and about 0.21 set-up) = 12.447 of 12.450. On: 0.385 + 0.292 + 11.679 + 0.057 + 1.218 = 13.631 (residue 0.020);
  small 5.431 + full 6.233 = 11.664 of 11.679. Saving: small steps 0.592 + full steps 0.191 = 0.783; the denoise stage's own
  rest grew 0.012 -> 0.771 in the stage; other stages net 0.005 the other way (encoder +0.018, vae_encode -0.008, vae -0.005);
  whole clip 0.765. This is steer (a): 0.79 of step time, 0.765 on the clip, residue 0.012 stage rest + 0.005 other stages
  + 0.001 rounding.
- background swim ratio on/off: 1.004, 0.932, 0.909 -> pass. Sound LUFS within 0.42 LU, clip share 0 (peak 0.997 on s43 on).
- luma, Laplacian, hair, last-frame PSNR: level (see the table). flick1923 0.210/0.204, 0.179/0.186, 0.191/0.190: level.
- h3 still-pixel flicker: off 1.791, 1.842, 1.893; on 1.909, 1.822, 2.228. Seed 44 on is 0.335 over off's top: by the written
  line ("on within off's seed spread") a miss on seed 44. `still_flicker` uses each clip's own still mask (|f24 - f8| < 3), so
  different hand motion moves it; a common-mask read would settle it (not done yet).
- look (s42 f67, s44 f123 worst frames): fast hand motion differs slightly; nothing on has that off lacks -> pass.
- first pass: PSNR 32.17 / 32.30 / 33.17, PCC 0.989 / 0.992 / 0.993, audio cosine 0.28 / 0.55 / 0.82.

### Sized list for the web default beyond the device LCM step (13.65 s with the switch; records and job 067 only)
a. LCM small step 0.668 s against Euler small forward 0.627 s: 0.041 x 8 = 0.33 s (measured gap, cause not split).
   Full step 1.92 s against about 1.80 s text Euler full forward: up to 0.3 s (estimated, other conditioning).
b. Text encode 0.37-0.39 s against 0.04 s cached: 0.33 s (measured stage), only on a repeated prompt.
c. Picture encode 0.30 s: no cut on record. d. Set-ups: 0.10 + about 0.17 s: up to 0.27 s (estimated ceiling, task 851).
e. Upscale 0.30 s: no cut on record. f. Decode 1.22 s = device 0.55-0.57 + rest 0.65: up to 0.6 s (estimated; load 20-34).
g. Fewer forwards (owner's recipe question): small step 0.668 s, full step 1.92 s; 8 + 2 about 11.7 s, 6 + 2 about 10.4 s,
   4 + 3 about 11.0 s, 4 + 2 about 9.1 s, 3 + 1 about 6.5 s.
Floor at 8 + 3: forwards alone 10.4-10.8 s; with a-f taken about 11.8-12.2 s. 8.0 s needs faster or fewer forwards.

Next: VB lines (`grep -h -o 'VB {.*' data/t1971/score/*.log`), the 'ROWS text stream 3+1' note (due 10:00 PST), the
`ROWS lcm cells` fl10 note, then after-job.sh j2 when job 072 ends.

## State 08:57 PST

Posted 08:54 PST: 'ROWS text stream 3+1' (answers 1-3, split of the 8.71 s row for steer b) and its part 2 (sized list for the web
default). Texts: `data/t1971/note-ts.txt`, `note-web.txt`. Text stream VBench, one pass / 3+1 seed means: subject 0.9856 / 0.9855,
background 0.9753 / 0.9755, imaging 0.7446 / 0.7375 (CPU rows), motion 0.9946 / 0.9950, dynamic 0 / 0 (device rows): VBench passes,
the pair misses on background s44, loudness, detail and the look.

fl10 VBench (device backend) off / on seed means: subject 0.9701 / 0.9697 (off SD 0.0033), background 0.9755 / 0.9761 (SD 0.0018),
motion 0.99367 / 0.99359 (SD 0.00048; bar 0.99319, on 0.0004 above it: inside 0.002, CPU rows queued), dynamic 1 / 1,
imaging 0.7369 / 0.7359 (SD 0.024). All pass on the device backend.
Queued 08:53 PST: `t1971-score-j1-motion-cpu` (CPU motion_smoothness, fl10 off/on and tsp4/ts31, 12 rows, logs
`score/cpum-<arm>-s<seed>.log`, list `score/list-j1-motion-cpu.txt`).
Launched 08:55 PST: `t1971-flk-fl10` (flk1971.py: fl10 flicker on a common still mask, rows `read/fl10/flk-fl10.jsonl`).

Job 072 = j2 ended 08:53:48 PST, exit 0, 340 s (box hours added). `t1971-after-j2` launched 08:56 PST. Seconds (ErosMax 8 + 3 LCM,
10 s 1344x768, off then on in one process, first clip of a block dropped, 1350 MHz, load 25-29, 0 misses):
- st10 (start picture): 13.427 (SD 0.179) -> 12.670 (SD 0.076): 0.757 s saved. Steps: small 5.725 -> 5.150 (0.575), full
  6.095 -> 5.897 (0.198), sum 0.773; denoise stage 11.821 -> 11.062 (0.759, stage rest grew 0.014); whole clip 0.757.
- tx10 (text): 13.097 (SD 0.029) -> 12.382 (SD 0.052): 0.715 s saved. Steps: small 5.651 -> 5.106 (0.545), full
  6.047 -> 5.857 (0.190), sum 0.735; denoise stage 11.701 -> 10.977 (0.724, stage rest grew 0.011); whole clip 0.715.
- ef10 (stream form 3 + 1 Euler, start + last, new prompt, seconds only): 6.482 s (text encode 0.395).
j6 = job 074 (st10r, tx10r, switch on first, seconds only) queued 08:54 PST. Then j3, j4 (2), j5 (2).

## State 09:08 PST (run 7951, after the 6th compaction)
- Posted (rc 0): `ROWS lcm cells fl10` (text in /home/smarton/fasth3/data/t1971/note-fl10.txt) and
  `ROWS lcm cells job 074` (note-j6.txt). Update 08:57 PST (old Eros restriction) acked: no step changes.
- fl10 verdict as posted: 0.765 s saved (off-first order only); every line passes but h3 still-pixel
  flicker on seed 44 (off 1.791, 1.842, 1.893; on 1.909, 1.822, 2.228). Common mask
  (read/fl10/flk-fl10.jsonl): 1.868/1.844, 1.806/1.784, 1.946/2.056 (seed 44 still 6% higher; on's mean
  1.895 inside off's 1.873 +- 0.070). Reported as a miss by the letter, borderline, pairs to the owner.
- j6 = job 074 (exit 0, 08:59:27 PST; switch on first): st10r on 12.682 (SD 0.093) -> off 13.545
  (SD 0.032) = 0.863 s; tx10r on 12.350 (0.029) -> off 13.168 (0.133) = 0.818 s. Both orders show the
  saving on st10 and tx10. Box hours added (330 s).
- CPU motion list for j1 (`t1971-score-j1-motion-cpu`): yyz2-d26u08 marked not free in Quad's status
  file, 0 of 12 scored at 09:05 PST. If its .rc is 75: wait on `tt-project/harness/bin/fasth3-score-bean up`,
  then rerun `fasth3-score --list /home/smarton/fasth3/data/t1971/score/list-j1-motion-cpu.txt` detached.
  The motion line (always within 0.002 of its bar: off SD about 0.0005) rests on device rows until then.
  CPU motion lists for later jobs: only for cells that pass every other line.
- Detached from run 7951: `t1971-after-j2` (reads st10, tx10, device rows), `t1971-c2b` (chain: j3, j4 x2,
  j5 x2 left), `t1971-after-rest` (after-rest.sh: after-job.sh for j3, j4, j5 as each step ends).
- Next step on wake: read `read/st10/table-st10.md`, `read/tx10/table-tx10.md`, look at the worst-frame
  stills of both sheets, device VB rows (`grep -h -o 'VB {.*' score/st10-*.log score/tx10-*.log`), apply
  the written rules, post `ROWS lcm cells` for job 072's quality rows; then the same per job j3, j4, j5
  (seconds: `secs1971.py out/<j>/clips.jsonl`; box hours per job from c2.state); then the per-cell table.

## State 09:07 PST (the block above was written at about 09:01 PST, not 09:08)
- st10 read is in (`read/st10/table-st10.md`, sheet `/home/smarton/fasth3/private/lcm-device-step-cells/st10/`);
  tx10's read and the device VB rows of both cells were still running in `t1971-after-j2`.
- st10 off / on, seeds 42, 43, 44: background ratio 0.995, 1.024, 1.069 (off swim 0.2098, 0.1932, 0.1209:
  SD / mean 0.27; pass). Sound LUFS -16.35/-16.15, -17.47/-17.36, -17.42/-17.48, no clipping (pass).
  h3 flicker 2.146/2.056, 2.140/2.129, 2.155/2.111: on lower on every seed (not worse; off's spread is
  0.015 wide, so by the letter on is outside it, on the good side). flick1923 0.533/0.521, 0.590/0.591,
  0.550/0.538. Luma 0/8/24/120: s42 113.2/113.3/111.8/122.5 vs 112.8/113.0/112.9/121.3; s43
  113.1/113.4/112.4/115.5 vs 113.0/113.3/112.5/118.2; s44 113.1/113.5/113.2/122.3 vs 113.0/113.6/113.5/121.3.
  Frame 0 is 0.1-0.4 grey levels darker in on while off's seeds agree within 0.1: by the letter outside
  off's seed spread (say so with its size; frames 8, 24, 120 are inside by the mean +- SD reading).
  Laplacian and hair level. First pass: PSNR 26.93 / 31.31 / 27.77 (worst frames 161, 195, 60), PCC
  0.9715 / 0.9895 / 0.9770, audio cosine 0.60 / 0.51 / 0.20: the arms are different takes of the motion
  (no last picture pins them). Look (fworst of seeds 42 and 44 viewed): hands and framing differ as two
  takes; no seam, tile edge, banding or artifact in on that off lacks: pass.
- Left for st10: device VB rows (`score/st10-*.log`), then the verdict; the same for tx10.
- Planned follow-ups for the final hand-off: default-on per passing LCM cell, each alone, only where both
  job orders show the saving; fl10's flicker line on seed 44 and its switch-on-first order; voice forms
  after the voice-bug fix (o954); policy.py:261-272 at the tip lists the start-picture 4 + 3 LCM 10 s
  cell as text-only while serving sends PROMPT_KEYFRAMES=1 for it; CPU motion rows once the scoring host
  is free; `continue:` for cells left.
- Hand-off items to carry: orders o1039, o1043, o1044 and the 08:57 PST update changed no step (o1043:
  sound rows are in the ROWS lines; job 067's tracks /home/smarton/fasth3/data/t1971/out/j1/audio-*.npy
  for the audio task); the 08:30 PST seconds line slipped to about 08:31 PST; steers of 08:42 and 08:52
  PST taken; box seconds 457 (job 067) + 340 (072) + 330 (074); outside writes: /home/smarton/fasth3/data/t1971
  (ledger #11066), staging on yyz2-c31u02 (ledger #11090, deleted after each read), sheets under
  /home/smarton/fasth3/private/t1971-text-stream/ and /home/smarton/fasth3/private/lcm-device-step-cells/,
  the scoring route's own folder on yyz2-d26u08.

## Web default forwards: pass/miss lines (written 09:18 PST 12-16, before job j8 ran; no forwards clip exists yet; not to be rewritten)
Arm = 6 small + 2 full LCM (w62a) or 4 small + 2 full LCM (w42a), switch off. Reference = fl10 off, the 8 + 3 arm of
job 067 (out/j1), same seeds 42-44, noise and pictures. Rows only either way; nothing lands and no recipe leaves.
- VBench (device backend): arm's mean of each dimension not below 8 + 3's mean by more than 8 + 3's seed SD; a line
  within 0.002 of its bar is rescored on CPU.
- Background swim: ratio arm / 8 + 3 per seed inside 1 +- twice 8 + 3's seed spread (SD / mean), never over 1.25.
- Still-pixel flicker on a common mask: arm's value per seed not above 8 + 3's by more than 8 + 3's seed SD.
- Detail and hair band at frames 0 / 8 / 24 / 120 against the start picture: arm not below 8 + 3 by more than 8 + 3's
  seed spread.
- Luma at frames 0 / 8 / 24 / 120 against the start picture (raw clips): arm's offset not larger than 8 + 3's by more
  than 8 + 3's seed SD.
- Last frame against the last picture: arm's PSNR not below 8 + 3's by more than 0.5 dB a seed (8 + 3's own seed
  spread, 0.06 dB, is below what is visible).
- Head shift in frames 1-8: arm's largest luma shift against frame 0 not above 8 + 3's by more than 1.0 grey level.
- Sound: loudness within 1 LU of 8 + 3's per seed, no new clipping.
- Look: worst frame of each pair and 2x crops: no seam, tile edge, banding, smear or artifact that 8 + 3 lacks;
  visibly softer texture at 2x is a miss.
- PSNR / PCC against 8 + 3: first pass only (fewer forwards change the picture; a miss here is a row, not a drop).
- An arm passes only if all the above pass.

State 09:18 PST 12-16 (run 7971, 2 compactions):
- Job kit: j7 = fl10r (8 + 3 LCM start + last, switch on first then off, seconds only); j8 = w62a (6 + 2) and w42a
  (4 + 2), switch off, exported. Chain `t1971-c3` (run 7971): j7:2:1000 j8:2:1130 j5:2:1000 j4:2:1000; rc
  tt-project/state/runs/7971/t1971-c3.rc; state c2.state. j7 = broker job 085, submitted 09:14 PST.
- Old chain t1971-c2b stopped (its rc woke t1971-after-rest of run 7951: j3 is read there, j5 / j4 need a reader on
  the new rc: `after-rest.sh <t1971-c3.rc> j5 j4`).
- To post: 'ROWS lcm cells fl10 on-first' (+ VERDICT fl10 when both orders show it); 'ROWS lcm cells' for job 072's
  quality rows (st10, tx10) with VERDICT lines; job 076 (j3) rows; 'ROWS web default forwards' by 11:45 PST with the
  sheet under /home/smarton/fasth3/private/web-default-forwards/ (8 + 3 left, arm right, 2x crops).
- Obligations: o1045 progress every 2 h and receipt; o1030 milestone receipts.

## State 09:21 PST 12-16 (run 7971, 3 compactions)
- Commits on fasth3-opt: c6c7f4a7f847 (jobs j7, j8), aae4a6de1a76 (forwards pass/miss lines), 0fa7862bc283
  (after-fw.sh, crop1971.py); judge1971.py (the written lines applied to a cell's rows, no clip opened) with this note.
- Chain t1971-c3 (rc state/runs/7971/t1971-c3.rc): j7 = job 085 exit 0 at 09:19 PST; next j8 (due 11:30), j5, j4.
- Detached readers: t1971-after-fw (waits for j8, then w62a / w42a rows, sheets, crops, device VB list-j8),
  t1971-after-rest2 (j5, j4), t1971-after-rest of run 7951 (j3's read).
- tx10 (job 072) read by the letter: background ratios 1.125 / 0.699 / 0.981 inside the band; loudness seed 44
  differs 1.88 LU (over the 1 LU line); first pass PSNR 21.3 / 22.5 / 20.1 (different takes, no picture pins them).
- Next: secs1971.py on out/j7/clips.jsonl -> 'ROWS lcm cells fl10 on-first' + 'VERDICT fl10: both orders, <s>';
  judge1971.py st10 / tx10 / fl5 / st5 / tx5 -> 'ROWS lcm cells' notes; after after-fw ends:
  judge1971.py w62a --forwards --vb-left '.../score/fl10-off-s%s.log' --vb-right '.../score/j8-w62a-s%s.log'
  (same for w42a) -> 'ROWS web default forwards' by 11:45 PST; ttp obligation progress o1045; hand-off.

## State 09:40 PST 12-16 (run 7971, after the 5th compaction)

- Commits: judge1971.py luma guard 72b15824f524; kit 47670667f4c7 (j4, j5 now off, on: ABA did not fit 600 s;
  on-first, seconds-only jobs j9 (fl5r st5r tx5r fl5p4r st5p4r), j10 (fl10p4r st10p4r tx10p4r), j11 (fl15 off, on
  exported + fl6r), j12 (fl15r, st6r); run1971.sh takes j1..j12; readers write `read/<cell>/judge-<cell>.txt` and
  `read/secs-<job>.txt`).
- 09:33 PST I stopped t1971-c3, t1971-after-rest2, t1971-after-fw (the chain had j8, due 11:30, ahead of j5, due
  10:00; j8 was never submitted). 09:35 PST relaunched, all detached in run 7971:
  `t1971-c4` = chain c2 `j5:2:1000 j9:2:1000 j8:2:1130 j4:2:1130 j10:2:1130 j11:2:1230 j12:2:1230`;
  `t1971-after-rest3` = after-rest.sh <c4 rc> j5 j9 j4 j10 j11 j12; `t1971-after-fw2` = after-fw.sh (waits on j8).
- Orders run: job 067 (j1) off first; 072 (j2) off first; 074 (j6) on first (tx10r, st10r); 076 (j3) off, on, off in
  one process = off first only; 085 (j7) on first (fl10). j9, j10, j12 and the r cells of j11 begin with the switch on.
- Done and posted: fl10 rows both orders, 'VERDICT fl10: both orders, 0.77 s'.
- st10, tx10 (job 072 pairs, 074 on-first seconds): seconds in both orders (st10 0.757 / 0.863 s, tx10 0.715 / 0.818 s);
  VBench, background, look pass; by the letter st10 misses |luma - picture| at frames 0 and 8 (seed 42 +0.38 / +0.39,
  seed 43 +0.09 at frame 0), tx10 misses loudness seed 44 (1.88 LU), Laplacian frame 0 seed 43 and frame 24 seed 44,
  flicker seed 43 (+0.099): no VERDICT line from me, the coordinator's call.
- j3 (job 076) judged 09:38 PST, files `read/{fl5,st5,tx5}/judge-*.txt`:
  fl5 MISS: VBench subject 0.9736 under bar 0.9746 (near: CPU rescore), background ratio 2.08 / 1.01 / 2.53 (bar 1.25),
  flicker seed 44 +0.373, luma frame 24 seed 42 +4.39, head shift seeds 42, 43. st5: VBench and background pass
  (1.035, 0.987, 1.125); misses luma frame 24 seed 42 +1.08, head shift seed 44 +0.19 (bar 0.19), loudness seed 42
  +2.02 LU. tx5: VBench and background pass (1.19, 1.03, 1.14); miss flicker seed 42 +0.084 (bar 0.025).
  Look of the three cells: subagent, result in the next block.
- Next: post 'ROWS lcm cells' for job 072 and job 076; when after-fw2 ends judge w62a / w42a
  (`read/<arm>/judge-<arm>.txt`, `read/secs-j8.txt`), look at sheets under
  /home/smarton/fasth3/private/web-default-forwards/, post 'ROWS web default forwards' (due 11:45 PST); then the
  per-job rows of j5, j9, j4, j10, j11, j12, the table and VERDICT lines for cells with both orders and passing lines.

## State 09:46 PST 12-16 (run 7971, hand-off waiting)

- Look of fl5 / st5 / tx5 (job 076, subagent, frames under data/t1971/look/): pass on every seed (fl5 seed 44
  borderline). Nothing swims or warps. The fl5 on arm lights lamps that brighten and fade on seeds 42 and 44 (the off
  arm lights lamps on seed 42 too, fewer and shorter): a different take, which is what the background ratio 2.08 / 2.53
  counts. The flicker misses are not visible. fl5's start and last pictures carry a vertical seam near the left edge
  that both arms keep. fl5 stays a MISS by the written background line; more seeds would settle it (follow-up).
- Notes posted 09:41 PST: note-j2.txt (st10, tx10: both orders, small misses by the letter, no VERDICT from me),
  note-j3.txt (fl5, st5, tx5: off first only).
- Chain t1971-c4 (run 7971): j5 try 1 = job 105, exit 0 at 09:43 PST (fl10p4, st10p4, tx10p4 off, on). Then j9
  (due 10:00), j8 forwards (due 11:30, behind task 1982's 10:45), j4, j10, j11, j12. Readers t1971-after-rest3
  (every job but j8: read/<cell>/judge-<cell>.txt, read/secs-<job>.txt) and t1971-after-fw2 (j8: read/w62a, read/w42a,
  read/secs-j8.txt, sheets and 2x crops under /home/smarton/fasth3/private/web-default-forwards/<arm>/).
- o1045 progress recorded 09:44 PST (again by 11:44 PST). CPU scoring route is up (fasth3-score-bean up, 09:43 PST):
  the near-bar VBench lines can be rescored on CPU through fasth3-score.
- Next wake: (1) forwards: judge w62a / w42a from their judge files and secs-j8.txt, look at the sheets through a
  subagent, reuse fl10 off (8 + 3, 14.416 s), fl10p4 (4 + 3, j5) and ef10 (3 + 1 Euler, 6.482 s), post
  'ROWS web default forwards' by 11:45 PST, then the o1045 receipt. (2) 'ROWS lcm cells' a job for j5, j9, j4, j10,
  j11, j12 with the orders run; VERDICT lines only for cells with both orders and passing lines. (3) The table a cell,
  cells left out, result.json (no_push).
- 09:48 PST: CPU rescore of the VBench lines within 0.002 of their bars queued through fasth3-score (detached
  t1971-score-near-cpu, list data/t1971/score/list-near-cpu.txt, 36 clips, logs score/cpun-<cell>-<side>-s<seed>.log;
  judge1971.py skips cpu* logs, so read them by hand: arm mean against reference mean minus reference SD).
- Follow-ups for the final hand-off: default-on code task a passing cell, each alone (follow-up 23679; fl10 has its
  VERDICT); st10 / tx10 for the coordinator's call with their misses; fl5 on more seeds (needs seeds per cell in the
  kit, one short blx04 job, message id 5468); voice forms after the voice-bug fix (o954); policy.py:261-272 lists the
  start-picture 4 + 3 LCM 10 s cell as text-only while serving sends PROMPT_KEYFRAMES=1; `continue:` for cells and
  on-first blocks left.

## State 10:40 PST 12-16 (run 7999)

- fl5 nine-seed rule (the coordinator's update of 09:47 PST, copied here before the clips of seeds 45-50 exist; never
  rewritten): fl5 passes its background line when over seeds 42-50 the median background ratio on / off is at most
  1.25 AND room lamps or other lights that light up and fade show in at most one more clip of the on arm than of the
  off arm (count them per arm in the look, all 18 clips). Otherwise a miss: fl5 stays off and goes to the owner's
  agent as a proposal with playable side-by-side pairs (off left, on right, labelled, about 1280 px wide) and a
  per-seed table. 'VERDICT fl5: both orders, <s>' only on a pass.
- Kit: drive1971.py cells take `seeds=` (default 42-44); job j13 = cell fl5n (fl5 on seeds 45-50, off then on,
  exported; pictures shift 14-19, the scheme of 42-44); run1971.sh accepts j13. Commit ddf1fb37c2f4, deployed to
  data/t1971/job/. Chain `t1971-c5` (run 7999: `chain1971.sh c5 j13:2:1215`) and reader `t1971-after-j13`
  (`after-rest.sh <runs/7999/t1971-c5.rc> j13`: read/fl5n/, sheets lcm-device-step-cells/fl5n/) run detached.
- Chain t1971-c4 (run 7971): j5 = job 105, j9 = 109, j8 = 118, j4 = 120, j10 = 122 all exit 0; j11 = job 126 submitted
  10:31 PST; j12 after it. Reader t1971-after-rest3 (run 7971) reads them in turn.
- Forwards (job 118, read/w62a, read/w42a, read/secs-j8.txt): note 'ROWS web default forwards' posted 10:34 PST
  (data/t1971/note-fw.txt). 6 + 2 10.895 s, 4 + 2 9.634 s against 8 + 3 14.416 s; both MISS (detail and hair band on
  every seed at frames 0 / 8 / 24, last frame -0.9 / -1.0 dB, luma f0, look: softer at 2x on every seed); background
  ratio inside the band. o1045: progress and my receipt recorded 10:36 PST. o1030 is received.
- j9 (job 109, on first, seconds only; read/secs-j9.txt): fl5r 6.916 -> 7.758 (0.842 s), st5r 6.283 -> 7.026
  (0.743 s), tx5r 6.054 -> 6.924 (0.870 s), fl5p4r 5.563 -> 6.077 (0.514 s), st5p4r 5.329 -> 5.833 (0.504 s).
  Off first (job 076): fl5 0.86-0.90, st5 0.81-0.82, tx5 0.78-0.84 s. VERDICT st5 and tx5 lines are due (the
  coordinator's go-ahead for their single-seed misses); fl5's waits for the nine-seed rule.
- j5 (job 105, off then on): fl10p4 11.520 -> 10.981 (0.539 s), st10p4 11.132 -> 10.567 (0.565 s), tx10p4 10.394 ->
  9.932 (0.462 s); fl10p4 judge: misses flick1923 still quarter s43 (+0.011, bar 0.004), hair share f120 s44 (-0.011).
- Next: VERDICT st5 / tx5 with 'ROWS lcm cells' for job 109; 'ROWS lcm cells CPU rescore' (runs/7971
  t1971-score-near-cpu, score/cpun-*.log); rows for j5, j4, j10, then j11, j12, j13; 'ROWS lcm cell fl5 nine seeds'
  with the lamp count of all 18 clips; the table a cell; result.json.

## State 10:47 PST 12-16 (run 7999, after its 3rd compaction)

Posted this run: 'ROWS web default forwards' (10:34), 'ROWS lcm cells job 109' with VERDICT st5 0.74 s and
VERDICT tx5 0.78 s (10:35), 'ROWS lcm cells fl10p4, st10p4, tx10p4' (10:43; no VERDICT: single-seed misses by
the letter, tx10p4 background under its bar by 0.0004 and waits for the CPU rescore).

Seconds read with secs1971.py, off / on (saved):
- j4 = job 120, off first: fl6 9.891 / 9.034 (0.857); st6 8.700 / 7.924 (0.776); fl5p4 6.091 / 5.647 (0.444);
  st5p4 5.733 / 5.370 (0.363). On first: fl5p4 0.514, st5p4 0.504 (job 109); fl6r 0.869 (job 126); st6r: j12.
- j11 = job 126: fl15 off first 24.572 / 23.782 (0.790; on arm at load 52-59). fl15r: j12.
- j5 = job 105 / j10 = job 122: fl10p4 0.539 / 0.518; st10p4 0.565 / 0.452; tx10p4 0.462 / 0.395.

Looks done (rule as written): fl10p4, st10p4, tx10p4, fl5p4, st5p4, fl6, st6 pass on every seed. Lamp notes:
fl5p4 s44 right bedside lamp lit in on, faint in off; fl6 s43 right lamp lit in off, unlit in on.

Detached, still running at 10:45 PST:
- run 7971: t1971-c4 (j12 to run, due 12:30), t1971-after-rest3 (reader: j4 judge files, then j10, j11, j12).
- run 7999: t1971-c5 (j13 = fl5 seeds 45-50, due 12:15), t1971-after-j13, t1971-score-near-cpu2 (54 clips on
  yyz2-d26u08 through fasth3-score; list score/list-near-cpu2.txt, logs score/cpun-<cell>-<side>-s<seed>.log).
  The first try (run 7971) scored nothing: Quad's status file marked the host busy with our own scoring and the
  route then refused it. If it happens again: waiting on `fasth3-score-bean up` and a follow-up for quad_ok().

Next steps, in order:
1. j4 note when read/{fl6,st6,fl5p4,st5p4}/judge-*.txt exist (form of data/t1971/note-j5.txt).
2. j11 / j12 notes (fl15, fl15r, st6r).
3. 'ROWS lcm cells CPU rescore' from score/cpun-*.log: on's mean against off's mean - off's SD per NEAR line.
4. j13: 'ROWS lcm cell fl5 nine seeds' (ratio per seed 42-50, median, lamp count per arm over 18 clips; rule in
   the 09:47 update, written before the clips). VERDICT fl5 only on a pass; a miss goes as a proposal with pairs.
5. Final table and result.json; `tp-commit --check` clean; o1045 progress.

## State 10:55 PST 12-16 (run 7999, after its 4th compaction; run limit about 12:26 PST)
- Posted this run: 'ROWS web default forwards', 'ROWS lcm cells job 109' (VERDICT st5 0.74 s, tx5 0.78 s), 'ROWS lcm cells fl10p4, st10p4, tx10p4', 'ROWS lcm cells fl6, st6, fl5p4, st5p4' (note files in /home/smarton/fasth3/data/t1971/note-*.txt).
- j12 (job 129, on first): fl15 24.605 / 23.761 = 0.844 s saved; st6 8.633 / 7.834 = 0.799 s. j11 (job 126, off first): fl15 0.790 s, fl6 on first 0.869 s.
- j13 = job 131 (fl5 seeds 45-50, cell fl5n) ended exit 0 at 10:51:48 PST; reader `t1971-after-j13` (run 7999) is on it.
- fl15's read failed in the reader of run 7971 (no error line); rerun detached as `t1971-read-fl15` (run 7999). After it: `python3 tt-project/t1971/judge1971.py fl15 > /home/smarton/fasth3/data/t1971/read/fl15/judge-fl15.txt` if the judge file is missing; then a look on the sheets in /home/smarton/fasth3/private/lcm-device-step-cells/fl15/.
- CPU rescore: `t1971-score-near-cpu2` (list-near-cpu2.txt, 54 clips) runs on yyz2-d26u08; `t1971-score-near-cpu3` (score-after.sh, list-near-cpu3.txt, adds fl6, st6, fl5p4, st5p4) starts after it. Logs score/cpun-<cell>-<side>-s<seed>.log.
- Draft of 'ROWS web default gap list' is in /home/smarton/fasth3/data/t1971/note-gap.txt (3,838 characters): post it after j13's rows.
- Next: (1) fl15 + st6 second order note; (2) fl5 nine seeds note (rule of 09:47 PST: median ratio at most 1.25 AND lamps in at most one more clip of on than off, all 18 clips; look by a subagent); (3) gap list note; (4) CPU rescore note when the cpun logs have VB lines; (5) final table and result.json (`waiting` on the rescore's rc if it has not ended).

## State 11:12 PST 12-16 (run 7999, after its 5th compaction; run limit about 12:26 PST, hand off by 12:10 PST)

Coordinator's calls of 11:03 PST (acked): fl10p4 and fl6 go, st6 go once job 129's on-first order holds (it holds:
8.633 / 7.834 = 0.799 s). Task 1991 lands them with st5 and tx5. VERDICT lines to post: fl10p4 0.52 s, fl6 0.86 s,
st6 0.78 s (lower of the two orders). fl5p4 stays off with fl5.

Rule for st10p4, st5p4, tx10p4 (coordinator, 11:03 PST, written before the clips of seeds 45-50 exist; verbatim,
never rewritten): "Over the nine seeds 42-50: (a) st10p4 and st5p4: head shift in frames 1-8, on minus off: the mean
within the bar and at most 2 of 9 seeds over it; the background ratio inside its limits on every seed; the look passes
on every seed (no head dip, flash or blur that the off arm lacks). (b) tx10p4: detail at frame 24, on minus off: the
mean within the bar and at most 3 of 9 seeds under it; the VBench background line not under its bar on CPU; the look
passes on every seed. A cell that meets its rule gets a VERDICT line and is landed by another task; a cell that misses
stays off and goes in the note with its pairs." Note head: 'ROWS lcm cells nine seeds st10p4, st5p4, tx10p4'. blx04 due 12:45.

j14 (drive1971.py, run1971.sh label check widened): cells st5p4n, st10p4n, tx10p4n = seeds 45-50, off then on, exported.
36 clips are about 630 s by j4's and j5's totals: over the 600 s cap, so the driver cuts at a cell boundary and the chain
sends try 2 (a second model load) for the cell left; each cell's two arms stay in one job and one load.
Chain: `ttp detach t1971-c6 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1971/job/chain1971.sh c6 j14:3:1245`
Reader: detached `t1971-after-j14` (waits for t1971-c6.rc, then `bash tt-project/t1971/after-job.sh j14`): rows in
`read/<cell>n/`, sheets in /home/smarton/fasth3/private/lcm-device-step-cells/<cell>n/. Then judge by the rule above with
seeds 42-44 from read/st5p4, read/st10p4, read/tx10p4 (head shift bar 0.12; lap f24 bar 1.0), look on each of the 18 pairs.

Results since 10:55 PST:
- j13 = job 131 (fl5n, seeds 45-50, off first): 7.705 (SD 0.057) / 6.928 (0.017) = 0.777 s saved; device VBench done 11:07 PST
  (judge file read/fl5n/judge-fl5n.txt).
- fl5 nine seeds, background ratio on/off: 2.080 1.010 2.531 | 0.903 0.930 1.027 1.068 0.979 1.028: median 1.027.
  Lamp count (blind sheets lamps/, unblinded after; record lamps/count.txt): off 2 of 9 (s42, s48), on 3 of 9 (s42, s44, s48):
  one more: inside the rule. Background line passes under the nine-seed rule. Open before 'VERDICT fl5': subject line
  on seeds 42-44 (on 0.9736, bar 0.9746, within 0.002: CPU rescore decides) and fl5n's VBench lines.
- fl5n look: pass on six seeds. fl15 look: pass on three seeds (s43 least certain). fl15 seconds 0.790 / 0.844.
- fl15 read: rerun t1971-read-fl15 rc 0 (the first failure was transient, cause not found); judge file to write.
- Gap list draft: /home/smarton/fasth3/data/t1971/note-gap.txt (post after the fl5 nine-seed note).
- CPU rescore: t1971-score-near-cpu2 runs (about 2.5 h), cpu3 waits behind it: outlasts this run.

Next, in order: launch j14 + reader; post the VERDICT note (fl10p4, fl6, st6, with fl15's rows); post 'ROWS lcm cell fl5
nine seeds'; post 'ROWS web default gap list'; result.json (waiting on t1971-after-j14.rc, wake standard).

Nine-seed rule, how its words are read (fixed 11:13 PST, before j14's clips were read or opened; never changed after):
- "the bar" of head shift (st5p4, st10p4) and of detail at frame 24 (tx10p4) is the bar of the rows the rule was written on:
  off's seed SD on seeds 42-44 (0.12, 0.12, 1.0). Off's SD over the nine seeds is printed beside it; where the two readings
  differ, the stricter one decides. "over it" for head shift = on - off above +bar; "under it" for detail = on - off below -bar.
- "the background ratio inside its limits on every seed": each seed's ratio not over 1 + twice off's SD/mean and never over
  1.25, with off's SD/mean taken over the nine seeds; the bands of each job's own seeds are printed too; over any = miss.
- The look: worst frame of each of the 18 pairs per cell (sheets), judged before reading which lines missed.
- tx10p4's VBench background line on CPU: over the nine seeds through fasth3-score (no device), on's mean not under
  off's mean - off's seed SD.
Script: tt-project/t1971/nine1971.py <cell>.

## State 11:20 PST 12-16 (run 7999, after its 6th compaction): fl6 goes to nine seeds (message id 6722)

Coordinator update of 11:13 PST (turn 8016.2; order o1071, message id 6722, the owner's word via the owner's agent):
'The web default first + last 6 s with flicker +0.38 against a 0.22 bar on seed 44 goes with the six-more-seeds group
instead, the same way the 5 s first + last was handled: a flicker miss nearly twice the bar is not a letter miss.'
fl6 does not land now; fl10p4 and st6 stay a go (task 1991 lands st5, tx5, fl10p4, st6).

fl6's rule, as the update gives it (written about 11:10 PST, before the new clips exist; never rewritten, message id 1701):
"over the nine seeds 42-50, on minus off: still-pixel flicker mean within the 0.22 bar, at most 2 of 9 seeds over the
bar, and no seed over 0.44 (twice the bar); background inside its limits and the look passes on each of the nine seeds
(background: the arm against dense full-resolution steps on the same seeds on the background-stability measure, beside
the speed; a cell that swims does not land); VBench mean not worse than off (device backend for the first read; CPU
scoring for a line within 0.002 of its bar); sound not worse by its own quality. Seed 44's +0.38 counts as one seed
over the bar."

How its words are read (fixed 11:20 PST, before fl6n's clips exist; never changed after):
- still-pixel flicker = the line 'flicker h3 (own mask)' of judge1971.py (pic1971.py: h3_clip_measures.still_flicker(y, 16)
  of each clip on its own still mask), the line that gave seed 44's +0.384 against the bar 0.218. Bar fixed at 0.22, twice
  the bar 0.44. On minus off per seed; the mean of the nine differences at most +0.22; at most 2 differences over +0.22;
  none over +0.44. The common-mask line (flk1971.py, 'flick1923 still quarter') is printed beside it and decides nothing.
- background: ratio on / off of bg.left.swim_mean per seed inside 1 +- twice off's SD / mean over the nine seeds, never
  over 1.25 (the limits of NOTES lines 8-13; each job's own band printed too; over any of them on a seed = miss).
  The off arm is this pair's reference (same steps, same noise, device step unset).
- look: worst frame of each of the 18 pairs' sheets plus the pair clips, judged before reading which lines missed.
- VBench: on's mean over nine seeds not below off's mean minus off's seed SD, per dimension; a line within 0.002 of
  that bar gets its CPU row through fasth3-score.
- sound: loudness within 1 LU of off on each seed, no new clipping.

Done for it:
- 'VERDICT fl6: not yet, nine seeds first (message id 6722)' posted 11:15 PST (my 'VERDICT fl6: both orders, 0.86 s'
  of 11:12 PST is withdrawn by it); the update acked.
- fl6n (fl6 at seeds 45-50, l83, first + last 6 s, off then on, same noise) added as the last cell of j14 before j14's
  second try was sent (try 1 = job 142 ended at the cell boundary after st5p4n + st10p4n, exit 7, as planned; try 2
  waits behind task 1991's chain on blx04): tx10p4n + fl6n in one job, one model load. Staged 11:17:48 PST.
  j15 = fl6n alone is the fall-back if try 2 does not render it (after-c7.sh).
- fl6's seed-44 pair: out/j4/clip-fl6-{off,on}-s44.mp4 (job 120); sheets private/lcm-device-step-cells/fl6/.
  Another task copies them to /home/smarton/relayer-momo/fl6/: write nothing there.

Next: nine1971.py gets the fl6 flicker branch; read j14 when t1971-after-j14.rc appears (secs1971.py, nine1971.py on
st5p4, st10p4, tx10p4, fl6; looks); post 'ROWS lcm cells nine seeds st10p4, st5p4, tx10p4' and 'ROWS lcm cell fl6,
nine seeds' with 'VERDICT fl6: pass' or 'VERDICT fl6: miss'; CPU rescore lines as lists 2, 3, 4 end.

## State 11:27 PST 12-16 (run 7999, after its 7th compaction): update of 11:22 PST (fl15 go, fl5, fl5p4 nine seeds)

Update of 11:22 PST (turn 8018.4), the coordinator's calls:
- fl15: go; 'VERDICT fl15: both orders, 0.79 s' posted with its one miss by the letter (head shift f1-8 s42 +0.10, bar 0.09,
  1.1 times). Task 1991 lands it. Its CPU rows (background in list-fast-b, motion in list-motion-b) are posted as they
  come; 'STOP fl15' at once if a CPU row is under its bar.
- fl5: 'VERDICT fl5: both orders, 0.78 s' only when the CPU subject row of seeds 42-44 is in and passes, with a table of
  each single-seed miss by the letter over the nine seeds (line, seed, value, bar, value over bar). A miss at 1.5 times its
  bar or more, or a CPU row that misses: no VERDICT line, say which.
- fl5p4: seeds 45-50, both arms from the same noise. fl6n was already in j14's second try (job 147, sent 11:21 PST), so
  fl5p4n is the job right behind: j16 (fl5p4n alone), sent by `t1971-c8` (/home/smarton/fasth3/data/t1971/after-c8.sh)
  once chain c6 ends with out/j14/done-fl6n; if j14 did not render fl6n, `t1971-c7` sends j15 = fl6n + fl5p4n.
  Its rule, the coordinator's words, written here before the clips exist and never rewritten (message id 1701):
  "for the background line fl5's rule of 09:47 PST word for word (median ratio on / off over seeds 42-50 at most 1.25;
  lights that light up and fade in at most one more clip of the on arm than of the off arm, counted blind); the look
  passes on each seed; the other lines as in (4)."
  (4): "From now on each VERDICT note lists each miss by the letter with its bar and value over bar. A miss at 1.5 times
  its bar or more is not a letter miss (message id 6722): no VERDICT line, propose more seeds."
  Read as: median of the nine per-seed ratios of bg.left.swim_mean (on / off) at most 1.25; the lamps counted blind per
  arm over the nine clips (as for fl5: lampsheets1971.sh, the arm names hidden), on at most one more clip than off; look
  on the worst frame and the pair clip of each of the nine pairs, judged before the lines are read; VBench, sound and the
  model-free lines as for the other cells, each miss listed with its bar and value over bar.
- The gap list is taken by the coordinator: none of its tests start here; job 067's stage split, its driver and the notes
  stay where they are.

Kit state:
- j14 try 1 = job 142 (st5p4n, st10p4n); try 2 = job 147 (tx10p4n, fl6n; sent 11:21 PST, after fl6n was staged 11:17:48).
- Readers: `t1971-read-st` (after-job.sh j14 now: st5p4n, st10p4n), `t1971-after-j14` (after c6: tx10p4n, fl6n),
  `t1971-c7` (fl6n fall-back j15), `t1971-c8` (fl5p4n j16). after-job.sh takes a flock per job.
- CPU rescore reordered 11:22 PST: the three old lists (near-cpu2/3/4) stopped by me (only fl10 and st10 motion rows were
  done, logs cpun-fl10-*, cpun-st10-*); new chain of four lists in /home/smarton/fasth3/data/t1971/score/:
  list-fast-a.txt (24: st5 subject, tx5 subject, fl10p4 background, fl5 subject + background; `t1971-score-fa`),
  list-motion-a.txt (24: st6, st5, tx5, fl10p4 motion; `t1971-score-ma`), list-fast-b.txt (54; `t1971-score-fb`),
  list-motion-b.txt (60; `t1971-score-mb`). Logs cpuf-<cell>-<side>-s<seed>.log and cpum-...; a 'VB ' line a clip.
- fl6 seed 44 per-frame flicker: flkframes1971.py, read/fl6/flkframes-fl6-s44.json (worst step frame 65 to 66).
- Posted since 11:03 PST: 'VERDICT fl6: not yet, nine seeds first (message id 6722)', 'FILES fl6 seed 44 pair'.

Next steps, in order: (1) read t1971-read-st when its rc is there: secs1971.py out/j14/clips.jsonl, nine1971.py st5p4,
nine1971.py st10p4, the looks of the 12 new pairs, then 'ROWS lcm cells nine seeds st10p4, st5p4, tx10p4'. (2) CPU rows
as they come under 'ROWS lcm cells CPU rescore' (st5, tx5, fl10p4 first; fl5's subject row decides VERDICT fl5).
(3) after job 147: nine1971.py tx10p4 and fl6, 'ROWS lcm cell fl6, nine seeds', VERDICT fl6 pass or miss. (4) after j16:
fl5p4 nine seeds by the rule above.

## State 11:40 PST 12-16 (run 7999, hand-off after its 8th compaction)

Done since the 11:27 block:
- 'VERDICT fl15: both orders, 0.79 s' posted. 'ROWS lcm cells CPU rescore: fl10 and st10 motion' posted (both pass).
- Beanfield route (yyz2-c31u02, yyz2-d26u08) down or flapping since about 11:22 PST: copies cut (rsync 255), `fasth3-score`
  answers route none. Not ours to repair. Two detached waiters restart the work when it answers:
  `t1971-rescore` (rescore.sh: the four CPU lists score/list-{fast,motion}-{a,b}.txt, only while `fasth3-score-bean up`
  passes) and `t1971-reread` (reread.sh: waits for c6, c7, c8, after-j14, read-st, then `after-job.sh` for j14, j15, j16
  until every cell has rows, a judge file and VBench lines). Possible leftovers of stopped scoring runs:
  yyz2-c21u08 /mnt/raid/smarton/fasth3-score/runs/1797448582-884097, yyz2-d26u08 /home/smarton/fasth3-score/runs/1797448940-3985327.
- `cpurows1971.py [cell ...]`: the CPU rows (logs score/cpu{n,f,m}-*) with off's SD, bar, pass or MISS; <cell> + <cell>n as nine seeds.
- `overbar1971.py <cell> ...`: each miss by the letter with bar and value over bar (call 4 of 11:22 PST).
- fl5: no VERDICT line. Posted 'ROWS lcm cell fl5: misses by the letter over nine seeds; no VERDICT line': four misses at
  1.5 times their bar or more (head shift s43 1.58, lap f0 s49 1.80, luma f24 s42 2.63 and s45 1.76), CPU subject row not
  in. Proposal: six more seeds (51-56), not a go. The same note flags that st5, tx5, fl10p4 and st6 (VERDICT lines posted
  before call 4) also have single-seed misses at 1.5 times their bar or more: the coordinator's call.
- Misses at 1.5 times the bar on seeds 42-44 of the nine-seed cells (their rules are the nine-seed ones, written before):
  st10p4 head shift s42 1.83; tx10p4 lap f24 s42 3.20, s43 1.80, loudness s42 2.12; fl6 flicker s44 1.76, luma f24 s43 3.36;
  fl5p4 luma f8 s43 2.69, luma f24 s44 1.69, head shift s44 1.90; st5p4 luma f24 s42 2.84, head shift s44 3.67.

Jobs: j14 try 1 = 142 (st5p4n, st10p4n: 24 clips, read cut by the route), j14 try 2 = 147 (tx10p4n, fl6n; queued 11:21 PST),
j16 (fl5p4n) goes right behind through `t1971-c8` (fall-back j15 = fl6n + fl5p4n through `t1971-c7`).

Next run (wake on `ttp detach --check tt-project/state/runs/7999/t1971-reread.rc`):
1. `python3 tt-project/t1971/cpurows1971.py`: post each cell's line under 'ROWS lcm cells CPU rescore' ('STOP fl15' if an
   fl15 CPU row is under its bar; fl5's subject row decides nothing alone any more: fl5 waits for more seeds).
   tx10p4n's CPU background row is in no list yet: add its 12 clips to a list and run `fasth3-score --list`.
2. `secs1971.py out/j14/clips.jsonl`, `nine1971.py st5p4`, `nine1971.py st10p4`, `nine1971.py tx10p4`, looks of every new
   pair (judged before the lines) -> 'ROWS lcm cells nine seeds st10p4, st5p4, tx10p4', each miss with bar and value over
   bar (overbar1971.py <cell> <cell>n); a VERDICT line only where the written rule is met.
3. `nine1971.py fl6`, looks, background per seed -> 'ROWS lcm cell fl6, nine seeds' + 'VERDICT fl6: pass' or 'miss'.
   Never write to /home/smarton/relayer-momo/fl6/.
4. fl5p4 nine seeds (j16): median of the nine ratios at most 1.25, lamps counted blind (lampsheets1971.sh), looks.
5. Final table in the hand-off; `tp-commit --check` clean.
6. For the final hand-off's follow-ups: default-on landings are task 1991's; policy.py:261-272 lists the start-picture
   4 + 3 LCM 10 s cell as text-only while serving sends PROMPT_KEYFRAMES=1 (check and file); fl15's read failure of run
   7971 was transient; cells left out: voice forms, old Eros (dropped 10:57 PST), the forwards arms (recipe choices).

Update of 11:36 PST (yyz2-c21u08 down, ttproject handles it): after-job.sh now scores through `fasth3-score --list` (CPU
route, no --device) and writes read/cpu-scored-<job>.txt; write 'CPU-scored: yyz2-c21u08 down' beside the VBench rows of
j14, j15 and j16 in every note. `t1971-read-st` (old script in memory) stopped; `t1971-reread` does its read. Device
scoring logs used in posted verdicts all ended before 11:20 PST (fl15 11:10, fl5n 11:07), so none needs a rescore for
that reason. On CPU a clip with motion takes about 10 min: the nine-seed VBench rows will be slow.

## State 12:02 PST 12-16 (run 8042): lamp row (message id 6745), written before the lamp row of seeds 45-50 is read

Order (message id 6745, about 11:50 PST, the owner's word via the owner's agent): 'the lamp brightening in frames 40-70 is
the thing to watch on seeds 45-50, as on the 5 s cell.' and '5 s first + last stays off.' fl5: off, no more work on it
(its rows leave the rescore lists).
Lamp row, per seed: mean luma of the lamp box, step on minus off, mean over frames 40-70, raw clips, grey levels, plus the
largest single-frame difference in that window. Lamp box (task 1993's seed-44 read, /home/smarton/relayer-momo/fl6/INDEX.txt):
x 1152-1248, y 288-384. Reader: tt-project/t1971/lamp1971.py.
Line (the coordinator's, 11:55 PST, before the row of seeds 45-50 is read; not to be rewritten): a seed shows the lamp
brightening when the row is 8 grey levels or more (seed 44 read about 24). fl6 passes only if the nine-seed rule of 11:10 PST
passes AND no seed of 45-50 shows it; else a miss with playable side-by-side pairs and the per-seed table; nothing lands.
At 12:02 PST no fl6 row of seeds 45-50 had been read by me (pic1971's table-fl6n.md exists on disk, not opened).
fl5p4 (j16 = job 154): the same lamp row as a row only.
yyz2-c21u08: one ssh read at 11:59 PST gave rc=0 (device scoring open again; CPU rescores that run finish).

## State 12:06 PST 12-16 (run 8042): lamp rows read (after the line above was committed in 9e3a292824c5)
- Reader: `fasth3-cpu python_env/bin/python tt-project/t1971/lamp1971.py data/t1971/lamps/pairs-<cell>.tsv`; results
  `data/t1971/lamps/lamp-fl6.jsonl`, `lamp-fl5p4.jsonl` (raw clips, on minus off, grey levels, frames 40-70, box x 1152-1248, y 288-384).
- fl6 lamp row by seed 42..50: -0.89, -70.08, +24.99, +3.21, +0.54, -0.35, +0.23, -0.05, +11.31
  (largest frame difference: -2.68 f46, -91.93 f70, +27.86 f48, +5.03 f68, -2.08 f43, -2.04 f40, +0.62 f42, -0.22 f59, +12.67 f67).
  Seed 50 shows it (8 line) -> fl6 is a miss by the 11:55 PST line. Seed 44 reproduces task 1993's about 24.
  Seed 43: the lamp box is 70 grey levels darker with on (off mean 183.96, on 113.88).
- fl5p4 lamp row by seed 42..50 (row only): -2.60, +3.77, +35.66, +0.90, +0.40, -0.18, +45.18, -0.04, -0.16
  (largest: -3.61 f49, +6.17 f64, +47.37 f40, +2.78 f64, +2.15 f42, -0.71 f42, +47.27 f42, -0.29 f51, -0.67 f54). Seeds 44 and 48 show it.
- ssh read of yyz2-c21u08 at 11:59 PST: rc=0 (the one read of this wake). Device scoring open again.
- Still to post: 'ROWS lcm cell fl6, nine seeds' + 'VERDICT fl6: miss' with pairs; fl5p4 lamp row; nine-seed rows of
  st10p4, st5p4, tx10p4, fl5p4; CPU rescore lines (tx5 first); receipts o1030, o1045.

## State 12:20 PST 12-16 (run 8042): fl6 nine-seed rows and 'VERDICT fl6: miss' posted; the other nine-seed reads wait

Times: the two blocks above labelled 12:02 and 12:06 PST were written at 12:01 and 12:04 PST (commit times).

Posted this run (texts in /home/smarton/fasth3/data/t1971/): note-fl6nine.txt ('ROWS lcm cell fl6, nine seeds'),
note-fl6verdict.txt ('VERDICT fl6: miss': lamp row seed 50 +11.31 against the 8 line; loudness seed 49 +1.59 LU against 1;
flicker, background and look pass over nine seeds), note-cpu-1.txt (CPU rows: tx5 subject on 0.98346 against bar 0.98343,
pass by 0.00003; fl10p4 background on 0.97586 against bar 0.97467, pass), note-fl5p4lamp.txt (lamp row of fl5p4, a row only).
fl6 look of seeds 45-50: pass on 6 of 6 (blind subagent, frames in data/t1971/look/fl6n/); lights differ between the arms
on seeds 45, 46, 47, 48 and 50. VBench rows of fl6's seeds 45-50 are not in yet (they cannot turn the miss): add them to
the final table.

fl5p4 blind lamp count (rule of 09:47 PST as for fl5; sheets by `lampsheets1971.sh fl5p4 j4 j16`, blind.txt written before
the key was opened): off 3 of 9 (seeds 42, 44, 48), on 3 of 9 (seeds 42, 44, 48): inside the rule. Record:
data/t1971/lamps-fl5p4/count.txt.

Obligations o1030 and o1045 both read 'received' (`ttp obligation show`): nothing left to record.

Detached and alive at 12:17 PST (pids from ps): after-job.sh j14 (run 7999's t1971-after-j14; reads st10p4n, then st5p4n,
tx10p4n), after-job.sh j16 (child of run 7999's t1971-reread; reads fl5p4n), rescore.sh (run 7999's t1971-rescore: list
motion-a now, then fast-b, motion-b), and run 8042's t1971-dev-nine (`fasth3-score-device --list score/list-dev-nine.txt`:
the 60 clips of seeds 45-50 on yyz2-c21u08's broker; it was still copying clips at 12:17 PST).
Lists changed: list-fast-b.txt has fl15 first, no fl5 lines, and at lines 13-24 the 12 background lines of tx10p4n
(logs score/cpuf-tx10p4n-<arm>-s<seed>.log: the CPU background rows of seeds 45-50 the tx10p4 rule asks for); copies
before each change: list-fast-b.with-fl5.txt, list-fast-b.before-tx10p4n.txt, list-motion-b.with-fl5.txt.

Next run, in this order:
1. Looks first, before any digest line is read: a blind subagent on the worst-frame sheets and pair clips of fl5p4n,
   st5p4n, st10p4n and tx10p4n (/home/smarton/fasth3/private/lcm-device-step-cells/<cell>n/), by the look rule at the top.
2. `tt-project/harness/bin/fasth3-cpu bash tt-project/t1971/finish-nine.sh`, then read data/t1971/read/digest-nine.txt
   (judge, nine-seed lines, misses with bars, seconds of j14 and j16, CPU rows).
3. Post 'ROWS lcm cell fl5p4, nine seeds' (median background ratio at most 1.25, lamp count above, looks, misses with
   bars) and 'ROWS lcm cells nine seeds st10p4, st5p4, tx10p4'; a VERDICT line only where the written rule is met.
4. CPU rescore rows as they come (`cpurows1971.py`): motion of tx5, fl10p4, st6; fl15 background and motion ('STOP fl15'
   at once if a row is under its bar); the others after.
5. The final per-cell table and the hand-off (follow-ups: item 6 of 'Next run' further up).

12:24 PST: handed off `waiting` (probe `bash tt-project/t1971/wake-nine.sh 1797456259`; on pass the harness runs
finish-nine.sh). Order o1078 (message id 6753, the dropped second-pass sound) is task 1990's: nothing changed here.
It touches the rows in one way: every sound line of this task was read on ltx-rt 02551066d492, which has no
second-pass sound fix; where that tree returns the first pass's sound the lines cover the device step in the small
pass only. Said in the hand-off, with a proposed sound re-read per default-on cell after the fix lands (follow-up).
ltx-rt at 12:23 PST has the default on for fl10 (92747ceb1666), st10 (7f6a6f2d757a), tx10 (c3aa12b56948),
st5 (43af2ee2c2d5) and tx5 (b8e76868a126): task 1991's landings.

12:27 PST (run 8056): the hand-off of run 8042 was not taken (its on_pass_cmd wrote no hand-off). Written again without
an on_pass_cmd: the harness runs nothing on a passed probe, so the next wake runs finish-nine.sh itself (step 2 above),
after the looks.

## State 13:12 PST 12-16 (run 8065)

Posted in this run (texts in /home/smarton/fasth3/data/t1971/note-*.txt): nine-seed rows of fl5p4, st10p4 + st5p4,
tx10p4 (no VERDICT line: each has a miss at 1.5 times its bar or more, or a seed over a per-seed bar); 'ROWS lcm cells
CPU rescore, 2' (fl10 motion, st10 motion, st5 subject pass on the Beanfield host). Seconds saved over nine seeds:
fl5p4 0.387, st10p4 0.459, st5p4 0.400, tx10p4 0.480 s a clip. The coordinator posted the first three in chat as
'no cell goes on yet'. fl6 stays 'miss' and off (update 12:42 PST). fl5 off by the owner's word.

Coordinator update 13:02 PST, three items, and what was done:
1. CPU lines: copies to yyz2-c31u02 stopped. `ttp detach --stop` of t1971-rescore, t1971-after-j14, t1971-c8,
   t1971-reread (they were killed, so a run folder of fasth3-score-bean may be left under
   /mnt/raid/smarton/fasth3-score on yyz2-c31u02). The late lines score on blx04's four places:
   `ttp detach t1971-cpu-blx04 ... fasth3-score --blx04 "<update 13:02 PST>" --local --list
   /home/smarton/fasth3/data/t1971/score/list-blx04-a.txt` (run 8065; 36 lines, 2 were scored on the Beanfield host:
   fl10p4 motion x6, st6 motion x6, fl15 background x6, fl15 motion x6, tx5 motion x6, st5 motion x6).
   Read the rows: `python_env/bin/python tt-project/t1971/cpurows1971.py`. Post 'ROWS lcm cells CPU rescore, 3' with
   where each line was scored; 'STOP fl15' at once if an fl15 row is under its bar.
   Left for a second list after it (same command, new list): list-motion-b.txt, list-fast-b.txt, list-j14.txt,
   list-j16.txt lines (fl5p4, fl6, st10p4, st5p4, tx10, tx10p4 and the nine-seed cells' near-bar lines).
2. Later looks are blind: sheets without arm labels (pic1971.py burns the labels in: make label-free, side-shuffled
   sheets before any further look; PIL is in python_env, run through fasth3-cpu).
3. Sound rows again on the tip with task 1990's second-pass sound (8f14ca6224ce: 8 + 3 LCM and 4 + 3 LCM; the
   3 + 2 LCM first + last job is not in policy.REFINE_SOUND_ON, so its sound is unchanged and needs no re-read).
   Tree staged at /home/smarton/fasth3/data/t1971/tree-8f14ca6224ce (hard links of tree-02551066d492, the five changed
   files replaced; build key still 91b739f8f40b). Jobs (e52067c9d53b), off arm sends MINIMAX_H3_LCM_DEVICE_STEP=0:
   - j18: fl10p4s (seeds 42-44), about 210 s, 1 try.
   - j17: st6s, fl15s, fl10s, fl6s (seeds 44, 49, 50), st10s, tx10s, st5s, tx5s: about 1207 s, 4 tries.
   - j19: fl5p4s, st5p4s, st10p4s, tx10p4s on seeds 42-50: about 1044 s, 3 tries.
   Chain: `ttp detach t1971-c9 --idle-ok "waits on the blx04 broker" -- bash
   /home/smarton/fasth3/data/t1971/job/chain1971.sh c9 j18:2:1350 j17:6:1420 j19:5:1500` (run 8065; log
   tt-project/state/runs/8065/t1971-c9.log, steps in /home/smarton/fasth3/data/t1971/chain-steps.log). At 13:10 PST
   blx04's broker refused the submit while another owner's job waited; the chain retries by itself.
   Outputs: /home/smarton/fasth3/data/t1971/out/j17|j18|j19/ (clips clip-<cell>-<side>-s<seed>.mp4, rows.jsonl; the load
   row names the tree's refine_sound table).
   Read: per cell `tt-project/harness/bin/fasth3-cpu bash tt-project/t1971/stage-pic1971.sh <cell> ...` as for the
   earlier jobs (pair audio cosine, gated LUFS on - off, peak, clip share; bar 1 LU a seed), plus a check that each
   new off clip's picture equals the old tree's off clip of the same seed (the sound fix changes only the sound).
   Post 'ROWS lcm cells sound on 8f14ca6224ce'; fl6's pairs then go back to the owner's agent with those rows.

Also running: t1971-dev-nine (run 8042; device-backend VBench rows of seeds 45-50, 60 lines; when its .rc exists run
`tt-project/harness/bin/fasth3-cpu bash tt-project/t1971/finish-nine.sh` and post the rows).
Order o1080 (12:52 PST, user msg 6773) changed nothing in this task.

## State 13:17 PST 12-16 (run 8065, after the 4th compaction)
- Posted 'ROWS lcm cells CPU rescore, 3' (text: /home/smarton/fasth3/data/t1971/note-cpu-3.txt): fl15 background_consistency off 0.97278,
  on 0.97325, bar 0.97139: pass; scored on the project host's four scoring places.
- Detached, run 8065 (logs and .rc in tt-project/state/runs/8065/):
  - t1971-cpu-blx04: list score/list-blx04-a.txt on blx04's four places (`fasth3-score --blx04 ... --local --list`): motion lines of
    fl10p4, st6, fl15, tx5, st5 (28 left at 13:17 PST, about 10 min each, 4 at once).
  - t1971-cpu-exabox: list score/list-exabox-b.txt (109 lines: every other unscored CPU line, tx10 motion first, then fl5p4, fl6, st10p4,
    st5p4, tx10p4 and the nine-seed lists j14, j16) as overflow on the exabox CPUs (`fasth3-score --exabox --list`).
  - t1971-c9: chain j18:2 j17:6 j19:5 (sound rows again on tree-8f14ca6224ce). At 13:16 PST its submit of j18.1 was still refused
    (another owner's job waits in blx04's queue); it retries by itself.
- Detached, run 8042: t1971-dev-nine (device VBench rows of seeds 45-50), no .rc yet.
- Next: `python_env/bin/python tt-project/t1971/cpurows1971.py` for the new CPU rows (post 'ROWS lcm cells CPU rescore, 4', say where each
  line was scored; 'STOP fl15' if an fl15 row is under its bar); the sound rows of out/j18, out/j17, out/j19 through stage-pic1971.sh
  (post 'ROWS lcm cells sound on 8f14ca6224ce'; fl6's pairs go back with them); finish-nine.sh once t1971-dev-nine.rc exists; any later
  look on label-free sheets; then the table per cell.
- Correction, 13:18 PST: t1971-cpu-exabox ended at once with exit 75, no row scored: 'no qualified exabox node is listed in
  harness/bin/fasth3-score-nodes.txt'. The 109 lines of score/list-exabox-b.txt (tx10, fl5p4, fl6, st10p4, st5p4, tx10p4, lists j14 and
  j16) have no route now: exabox has no listed node, the copies to yyz2-c31u02 are stopped by the 13:02 PST update, and that update names
  the project host's switch for the lines of fl10p4, st6, fl15, tx5 and st5 only (stricter reading). They wait: at the next wake try
  `tt-project/harness/bin/fasth3-score-bean up`, or run them on the project host's four places if the coordinator names the switch for them.

## State 13:26 PST 12-16 (run 8065, after the 5th compaction): hand-off `waiting`

- Update of 13:18 PST (message id 6788): fl6's look does not block; only its loudness re-read is open. Job j17's cell
  `fl6s` runs on nine seeds (drive1971.py, 893192c6f118) on tree 8f14ca6224ce. After it: 'ROWS fl6 loudness re-read: ...'
  (the poster sends it), then a model run posts 'VERDICT fl6: go' or 'VERDICT fl6: miss' by the written lines (1 LU a
  seed; a single-seed miss at 1.5 LU or more is a real miss; under that the cell goes ahead with its numbers told).
  Before the VERDICT check: the `LOAD j17: refine_sound` line holds (8, 8, 3, "lcm"), the job log's `tree 8f14ca6224ce`
  line, and 'picture keys ... equal' in the ROWS line.
- Reader of j18 / j17 / j19: `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1971/sound1971.py <job>`
  (local, no copy; 6ddd023a8a89). The picker cells' loudness (fl10p4s in j18; fl5p4s, st5p4s, st10p4s, tx10p4s in j19)
  is read the same way before any verdict on them.
- Detached and still running (run 8065's folder holds their logs and .rc):
  - `t1971-cpu-blx04`: score/list-blx04-a.txt on the project host's four scoring places (motion lines of fl10p4, st6,
    fl15, then tx5, st5).
  - `t1971-c9`: chain j18, j17, j19 at blx04's broker. Its submit of j18.1 was refused 23 times (another FastH3 job, then another
    owner's job waiting in blx04's queue); at 13:25 PST j18.1 went in as broker job 195.
  - `t1971-post` (post1971.sh): model-free poster. Posts each CPU motion line when its six clips are scored ('STOP fl15'
    if fl15's is under its bar) and each finished sound cell's line; record in
    /home/smarton/fasth3/data/t1971/posted-8065.txt (key, ttp note's exit code, time, text). A line with a non-zero
    code there must be posted again by the next run. It writes no VERDICT.
  - `t1971-dev-nine` (run 8042): when its .rc exists, `fasth3-cpu bash tt-project/t1971/finish-nine.sh`.
- score/list-exabox-b.txt (109 CPU lines: tx10, fl5p4, fl6, st10p4, st5p4, tx10p4, lists j14 and j16) has no route:
  exabox lists no node, the copies to yyz2-c31u02 are stopped, the project host's switch is named for five cells only.
- Wake probe: `bash tt-project/t1971/probe-8065.sh` (0 once out/j17/done-fl6s exists or chain c9 or the poster ended).
- Left after that: VERDICT fl6; the picker cells' sound rows; CPU rows of list b once a route exists; blind
  (label-free) sheets for any later look; the final per-cell table and the chat message.

## State 14:41 PST 12-16 (run 8115): urgent update of 14:33 PST (stall of the CPU motion rows)

- Cause of the stall: one `fasth3-score --list` run scores its clips one after another by design (the script: "A call
  never starts clips in parallel"), so list run `t1971-cpu-blx04` (run 8065) used one of the project host's four
  scoring places. No place was lost, no clip failed, and the reader `cpurows1971.py` misses no row.
- Seconds a clip, measured in tt-project/state/runs/8065/t1971-cpu-blx04.log (one process, 2 threads, nice 19):
  motion_smoothness on a 10 s clip 968, 964, 845, 782, 793, 770 s; background_consistency on a 15 s clip 40-108 s.
  Estimates: motion on a 6 s clip about 500 s, on a 15 s clip about 1250 s, on a 5 s clip about 450 s.
- Clips scored per cell at 14:40 PST (motion_smoothness, six clips a cell):
  | cell | scored | row |
  |---|---|---|
  | fl10p4 | 6 of 6 | posted 14:38 PST ('ROWS lcm cells CPU rescore, 4'): off 0.99372, on 0.99368, bar 0.99350: pass |
  | st6 | 0 of 6, first clip started 14:38 PST | serial: about 15:30 PST; with four places: about 20 min after the gate opens |
  | fl15 | 0 of 6 (background 6 of 6, posted, pass) | serial: about 17:35 PST; four places from st6's end: about 45 min after |
  | tx5 | 0 of 6 | after fl15 |
  | st5 | 2 of 6 (off s42, s43) | after tx5 |
- Fix started 14:35 PST: three more list runs on the same list file (a list run skips a clip that is scored or that
  another list run holds, so the four runs share the list in its order: fl10p4, st6 motion, fl15 background, fl15
  motion, tx5, st5):
  `ttp detach t1971-cpu-blx04-{b,c,d} --cores 2 -- tt-project/harness/bin/fasth3-score --blx04 "<reason>" --local
  --list /home/smarton/fasth3/data/t1971/score/list-blx04-a.txt` (run 8115; logs and .rc in
  tt-project/state/runs/8115/). They have not started a clip yet: `ttp detach`'s users-first gate
  (`ttp occupancy --wait --step test`) holds them while a real user's stream runs on blx04 (stream clip 16633 at
  14:35 PST, still live at 14:39 PST). The gate is left as it is; each run looks again every 15 s and starts by itself.
- No other route at 14:39 PST: `fasth3-score-bean up` exits 75 (yyz2-d26u08, yyz2-c31u02 and yyz2-c21u08 do not
  answer, rc 255: the route through f201 is down), and harness/bin/fasth3-score-nodes.txt lists no exabox node.
- Chain c9 (unchanged by this run): j18 done 13:29 PST (job 195); j17 try 1 (job 202) ended 14:01 PST with exit 7
  after st6s and fl15s; the submit of j17.2 (fl6s, the loudness re-read) has been refused 68 times through 14:39 PST
  ("blx04 held by a live stream"); it retries by itself. j19 follows.
- Poster `t1971-post` (pid 290548, run 8065) alive; posted so far: snd-fl10p4s 13:30, snd-st6s 13:58, snd-fl15s 14:02,
  cpu-fl10p4 14:38 PST, all with code 0.
- `finish-nine.sh` rerun 14:34 PST (t1971-dev-nine ended): /home/smarton/fasth3/data/t1971/read/digest-nine.txt now
  has the device-backend VBench lines of seeds 45-50, 12 of 12 a cell (the 12:58 PST digest, without them, is
  read/digest-nine-1258.txt). New: fl5p4 dynamic_degree on 0.8333 under its bar 1.0000 (miss); every other VBench
  line of fl6, fl5p4, st5p4, st10p4 and tx10p4 passes on the device backend; the lines within 0.002 of their bar
  (motion_smoothness in all five, background_consistency in fl5p4 and st5p4) need a CPU row and have no route.
- Obligations o1030 and o1045: both show `received`.
- Next: when st6's and fl15's motion rows are in, the poster sends them ('STOP fl15' if under its bar). After
  out/j17/done-fl6s: `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1971/sound1971.py j17`,
  check the `LOAD j17: refine_sound` line, then 'VERDICT fl6: go' or 'miss' by the written lines; the picker cells'
  loudness from j18 and j19; 'VERDICT tx10p4: proposal' or 'miss'; the final table and the chat message.

## State 14:45 PST 12-16 (run 8115, continued)

- 14:42 PST the stream ended: list run d passed the gate (st6 off s43 beside run a's off s42); b and c follow at their
  next look. Chain c9 submitted j17.2 as broker job 210 at 14:42:54 PST (fl6s, the loudness re-read, then fl10s ... tx5s).
- Posted 14:41 PST: the `update:` note on the stall (text /home/smarton/fasth3/data/t1971/note-stall-1441.txt) and
  'ROWS lcm cells nine seeds, VBench of seeds 45-50' (text .../note-nine-vb.txt; fl5p4's dynamic_degree seed 46 on = 0).
- overbar1971.py fixed (2b212400feea): a VBench miss whose off SD is 0 no longer divides by zero.
- Follow-on poster `t1971-post2` (run 8115; tt-project/t1971/post1971b.sh): the first poster (pid 290548) stops 4 h
  after its start (17:25 PST) or when list run a and chain c9 have ended, which can be before runs b, c, d finish.
  post1971b.sh waits for the first poster's .rc, then posts from the same record until every list run a-d and chain
  c9 have ended (or 8 h). No line is posted twice.
- Wake probe: `bash tt-project/t1971/probe-8115.sh` (0 when out/j17/done-fl6s exists and
  /home/smarton/fasth3/data/t1971/verdict-fl6-reread.txt does not; when chain c9 or the follow-on poster has ended; or
  from 17:15 PST while st6's or fl15's motion line is not in the posted record). The run that posts 'VERDICT fl6'
  after the re-read writes its text to verdict-fl6-reread.txt.
- Expected with four places from 14:44 PST: st6's motion row about 15:00-15:05 PST, fl15's about 15:40-15:50 PST,
  then tx5 and st5 about 16:10 PST.

## State 14:48 PST 12-16 (run 8115, hand-off)
- CPU list: all four list runs are through the users-first gate (d at 14:42 PST, b and c at 14:45 PST); four scoring
  processes at 14:47 PST, all on st6 motion (off-s42 at 521 s then, the other three started 14:43 and 14:45 PST).
  Expected rows unchanged: st6 about 15:05 PST, fl15 about 15:45 PST, tx5 and st5 about 16:10 PST. The posters post them.
- Chain c9: j17 try 2 = broker job 210 (submitted 14:42:54 PST, 570 s). At 14:46 PST it was on fl10s (on-s43); fl6s had
  not started, so fl6's nine seeds most likely end in try 3 (about 15:05-15:15 PST if no stream holds the box). The chain
  writes the box-hours lines itself (checked: j18.1 and j17.1 are in /home/smarton/fasth3/data/box-hours/2026-12-16.tsv).
- No VERDICT line was posted in run 8115. Wake probe: `bash tt-project/t1971/probe-8115.sh` (done-fl6s with no
  verdict-fl6-reread.txt, or c9's .rc, or post2's .rc, or 17:15 PST with st6 or fl15 motion not posted).
- Next run: 1. `cut -f1,2,3 /home/smarton/fasth3/data/t1971/posted-8065.txt`: post again any line with a non-zero code.
  2. With out/j17/done-fl6s: `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1971/sound1971.py j17`;
  check `LOAD j17: refine_sound` holds (8, 8, 3, "lcm"), the job log's `tree 8f14ca6224ce` line and 'picture keys ...
  equal'; the poster posts 'ROWS fl6 loudness re-read' (key snd-fl6s); then post 'VERDICT fl6: go' or 'VERDICT fl6: miss'
  by the written lines and write its text to /home/smarton/fasth3/data/t1971/verdict-fl6-reread.txt.
  3. After j19: picker cells' loudness (fl5p4s, st5p4s, st10p4s, tx10p4s), 'VERDICT tx10p4: proposal' or 'miss' (never
  'go'), the final table and the chat message. 4. A later wait: write a new probe (probe-8115.sh passes at once after
  the fl6 verdict only if c9 or post2 has ended; else it keeps waiting on them, which is right).

## State 14:58 PST 12-16 (run 8125, hand-off)
- fl6 loudness re-read is in (job j17 try 2 = broker job 210, tree-8f14ca6224ce, load line refine_sound holds
  [8,8,3,"lcm"], picture keys equal to the first read 9 of 9 in both arms). Rows:
  /home/smarton/fasth3/data/t1971/read/fl6s/sound-fl6s.jsonl. On - off in LU: 42 +0.15, 43 -0.12, 44 +0.29, 45 +0.12,
  46 +0.42, 47 +0.37, 48 +0.09, 49 +2.73, 50 +0.83. No clipping (peak 0.861 off, 0.867 on).
- Posted 14:55 PST (ttp note rc 0): 'VERDICT fl6: miss' (seed 49 at 2.73 times its 1 LU bar, a real miss by the written
  line; rule not rewritten). Text: /home/smarton/fasth3/data/t1971/verdict-fl6-reread.txt. The poster had posted
  'ROWS fl6 loudness re-read' at 14:51 PST (key snd-fl6s, code 0).
- For the listen: /home/smarton/fasth3/private/lcm-device-step-cells/fl6s/ (18 wavs, the two mp4 of seed 49, INDEX.txt),
  made by /home/smarton/fasth3/data/t1971/wavs-fl6s.sh through fasth3-cpu. A write outside the task folders.
- Loudness re-reads so far: fl10p4s pass, st6s pass, fl15s pass, fl10s pass (worst -0.45 LU), fl6s miss.
- Chain c9: j17 try 3 (st10s, tx10s, st5s, tx5s) is refused at submit since 14:51 PST, 'blx04 held by a live stream';
  it retries every 30 s (cap 600 tries) and then runs j19 (picker cells). Nothing to do by hand.
- CPU list: four places on st6 motion, then fl15 motion, tx5, st5; the posters post the rows. All six lines in
  posted-8065.txt have code 0.
- Wake probe unchanged: `bash tt-project/t1971/probe-8115.sh` (its fl6 branch no longer fires; c9's .rc, post2's .rc, or
  17:15 PST with st6 or fl15 motion not posted).
- Next run: 1. `cut -f1,2,3 /home/smarton/fasth3/data/t1971/posted-8065.txt`: post again any non-zero line.
  2. `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1971/sound1971.py j17` (st10s, tx10s, st5s,
  tx5s) and `... j19` (fl5p4s, st5p4s, st10p4s, tx10p4s) if the posters have not posted them. 3. 'VERDICT tx10p4:
  proposal' or 'miss' (never 'go'). 4. The final per-cell table (sources: data dir note-*.txt, posted-8065.txt, the
  State blocks above) and the chat message. 5. Follow-up for the 109 CPU lines with no scoring route.

## State 15:58 PST 12-16 (run 8152: the unsent cells move to the ErosMax lane on yyz2-c21u08)
- Update of 15:32 PST (urgent): c9's unsent jobs go to the lane on yyz2-c21u08 through tt-buddy's broker
  (templates/broker-box/send.sh), not blx04. c9 stopped 15:40 PST with `ttp detach --stop t1971-c9`
  (state/runs/8065/t1971-c9.rc = 137); nothing of this task is in any broker's queue. Dropped as posted: j17's st6s,
  fl15s, fl10s, fl6s and j18's fl10p4s. Unsent: j17's st10s, tx10s, st5s, tx5s and j19 (fl5p4s, st5p4s, st10p4s, tx10p4s).
- Update of 15:48 PST (order 6872) is task 2010's: its jobs and task 2017's proof job go ahead of mine on that box.
- Lane: /mnt/raid/smarton/fasth3-c21u08, build-91b739f8f40b, tree-4f60c90b109a (the ltx-rt tip; staged there by
  another task; checked 15:56 PST: COMMIT is the full sha and all 14924 file and link lines equal `git archive`,
  lists in /home/smarton/fasth3/data/t1971/stage/). No second copy staged. Free 208180 MiB at 15:56 PST (start line
  202 GiB = 206848 MiB, stop line 201 GiB).
- New files: run1971-box.sh (the lane body: budget and label j17-cN / j19-cN, exit 0 done / 7 cut on time / 6 failed /
  3 missing / 75 nothing started), stage1971-box.sh (`job` makes <lane>/t1971 with body, driver, inputs, job.env and
  the four done files of j17; `tree` is not needed any more), drive1971.py's T1971_COLD1_S (lane only, 130: a block's
  first clip on a box that never ran it took 136 s there against 6 s warm, by task 1999's rows; marker files
  warm-<block> in the output folder; unset on blx04, where nothing changes).
- Next step: write chain1971-box.sh (model: tt-project/t1999/chain1999.sh; one job at a time, pre-check of room,
  chips, HOLD files; give way while a sender of task 2010 or 2017 is alive; after each job move clips, ykeys and audio
  to /home/smarton/fasth3/data/t1971/out/c21-<job>/ and copy rows and logs), `bash stage1971-box.sh job`, killscan,
  the ledger entry for the folder, the note with the job count, then
  `ttp detach t1971-c21 --step none --idle-ok "waits on the yyz2-c21u08 broker" -- bash tt-project/t1971/chain1971-box.sh j17:5 j19:7`.
  After a job's cells are done: `fasth3-cpu python_env/bin/python tt-project/t1971/sound1971.py c21-j17` (c21-j19) and
  post 'ROWS lcm cells sound on 4f60c90b109a (yyz2-c21u08)' and the VERDICT lines myself (the posters read only blx04's
  out/j17..j19).

## State 16:00 PST 12-16 (run 8152, after the 4th compaction: lane chain ready to launch)

- Done since 15:58 PST: `chain1971-box.sh` written (killscan clean); `stage1971-box.sh job` ran, rc 0: the job folder
  `/mnt/raid/smarton/fasth3-c21u08/t1971` on yyz2-c21u08 holds `job/{drive1971.py e20451585d8a, fasth3_ab.py
  63b3c38c51ae, run1971-box.sh 39418fb1a5ed}`, `in/{home.png, prompt.txt}`, `job.env`, and `out/j17/done-{st6s,fl15s,
  fl10s,fl6s}` (their rows are posted from blx04). Ledger entry 11220 of yyz2-c21u08 names the folder and its undo.
  All paths the body needs are on the box (checked 15:59 PST), free 208206 MiB, no HOLD file.
- Nothing is sent to the broker yet. Launch (one chain, one job at a time, tasks 2010 and 2017 go first):
  `ttp detach t1971-c21 --step none --idle-ok "waits on the yyz2-c21u08 broker" -- bash tt-project/t1971/chain1971-box.sh j17:5 j19:7`
  State lines: `/home/smarton/fasth3/data/t1971/c21.state`; a try's sender log `c21-chain-<tag>.log` there; the sender's
  records `tt-project/t1971/broker/<tag>.{job,rec}`; what comes back: `/home/smarton/fasth3/data/t1971/out/c21-<job>/`.
- Chain exit: 0 all done, 7 tries used up (launch again with more tries: finished cells are skipped), 75 nothing sent
  (room under 202 GiB, chips, hold, no answer: launch again later), 6 a job failed (read `c21-chain-<tag>.log`:
  the body prints the first error lines and the last 20 log lines).
- After a job's cells are done the chain writes `c21-<job>.sound.txt` (sound1971.py): post its `ROWS` lines as
  'ROWS lcm cells sound on 4f60c90b109a (yyz2-c21u08)' and the VERDICT lines by the written lines (1 LU a seed; a
  single-seed miss at 1.5x its bar or more is a real miss; tx10p4: 'proposal' or 'miss', never 'go'). A seconds row
  from the lane carries aiclk and load1 and is never set beside a blx04 row.
- If the driver or the body is edited: `bash tt-project/t1971/stage1971-box.sh job` again before the next send.

## State 16:05 PST 12-16 (run 8152, hand-off `waiting` on the lane chain)

- Launched 16:00 PST: `ttp detach t1971-c21 ... chain1971-box.sh j17:5 j19:7` (log and rc in
  `tt-project/state/runs/8152/t1971-c21.{log,rc}`). First try j17-c1 = broker job 332 on yyz2-c21u08 (queued 16:00 PST
  behind task 1998's job 331). Pre line: free 208175 MiB, 32 chips, load1 6.3.
- CPU motion rows: st6 (posted 15:10 PST, pass) and fl15 (15:55 PST, pass) are out; with fl10p4 (14:38 PST) the three
  rows task 1991's landings wait on are all posted. `posted-8065.txt`: 8 lines, all with code 0.
- Order 6872 (task 2010's HyperFlow rows on the same box): no file of mine changed; my chain gives way to the jobs
  of tasks 2010 and 2017 (giveway() in chain1971-box.sh).
- Wake probe: `bash tt-project/t1971/probe-8152.sh` (passes when the chain ended, or when a job's
  `c21-<job>.sound.txt` is there and `c21-<job>.read` is not).
- Next wake: 1. `tail -n 12 /home/smarton/fasth3/data/t1971/c21.state`, the rc file. 2. For each job with
  `/home/smarton/fasth3/data/t1971/c21-<job>.sound.txt` and no `c21-<job>.read`: check the LOAD line (refine_sound on,
  picture keys), post each `ROWS` line as 'ROWS lcm cells sound on 4f60c90b109a (yyz2-c21u08): ...' and the VERDICT
  lines by the written lines, then `touch /home/smarton/fasth3/data/t1971/c21-<job>.read`. 3. Chain rc 7: launch it
  again with more tries (new probe with the new run's rc path); 75: launch again once the box has room (202 GiB);
  6: read `c21-chain-<tag>.log` (first error lines, last 20 lines), fix, `stage1971-box.sh job`, launch again.
  4. Chain still running: hand off `waiting` on the same probe. 5. All done: the table a cell and the chat message;
  remove nothing on the box but the exports the chain already moved (the job folder stays until the task ends:
  ledger 11220 has its undo).

## Seeds 45-50 on the two seed-43 lines: the pass/miss lines (written 16:22 PST 12-16, before the job exists; never rewritten, message id 1701)

Updates 16:03 and 16:08 PST (review task 2017; the owner's agent, message id 6880: 'Keep the seed 45-50 reads for the
two seed-43 lines; if either line still misses there, take that cell off by default.'). Rule of message id 6722: 'a
flicker miss nearly twice the bar is not a letter miss.' The bars stay the ones the seed 42-44 read used (the off
arm's sample SD over seeds 42-44): 0.004 for fl10p4's still-quarter flicker (0.00384), 0.034 for st6's hair share at
frame 120 (0.03386). Arms: key unset (on, as the tree's table has it) against MINIMAX_H3_LCM_DEVICE_STEP=0, same
noise, both arms in one job on one box (yyz2-c21u08, tree-4f60c90b109a). Same form as fl6's group line (11:10 PST).

- fl10p4 flicker 45-50 (ErosMax picker 4 + 3 LCM, first + last, 10 s; pic1971.py 'flick1923 still quarter', higher is
  worse): "over the six seeds 45-50, on minus off: mean within +0.004, at most 1 of the 6 seeds over +0.004 (with seed
  43 that is the group's 2 of 9), and no seed over +0.008 (twice the bar)." All three hold: the line passes. Any one
  fails: the line misses; I post the per-seed table with playable pairs (off left, on right) and change no table entry.
- st6 hair 45-50 (ErosMax 8 + 3 LCM, start picture, 6 s; pic1971.py 'hair share f120', lower is worse): "over the six
  seeds 45-50, on minus off: mean not under -0.034, at most 1 of the 6 seeds under -0.034 (with seed 43 that is the
  group's 2 of 9), and no seed under -0.068 (twice the bar)." All three hold: the line passes. Any one fails: the line
  misses; per-seed table with playable pairs (off left, on right), no table entry changed by me.
- A seed whose clip is missing or whose arms did not start from the same noise is rendered again, not dropped.
- Point (3) of the 16:03 update (background against dense at full resolution) is dropped by the 16:08 update: no job.

## State, run 8173 (16:30 PST 12-16)

- Updates taken: 16:03 PST (seeds 45-50 on fl10p4 flicker and st6 hair; CPU rescore of dynamic_degree for st6-on seed
  42), 16:08 PST (message id 6880: no dense full-resolution job; the seed job behind task 2019's jobs), 16:17 PST (order
  o1095, message id 6883: the 0.3 s overlap is built after tasks 1998 and 2005; nothing in this task changes for it, this
  task writes no code).
- Lane job **j20** = cells `fl10p4x` (10 s, 4 + 3 LCM, first + last) and `st6x` (6 s, 8 + 3 LCM, start picture), seeds
  45-50, off arm `MINIMAX_H3_LCM_DEVICE_STEP=0`, on arm the switch unset (the tree's table at 4f60c90b109a decides);
  each clip row has `lcm_on_device` (what `policy.lcm_device_step` answered: [True] on, [False] off). 2 jobs of at most
  570 s. `run1971-box.sh` now passes `T1971_COLD1_PLAN_S=65` (job 332: the 130 s count sent a warm cell to a job of its
  own; the check before a block's first clip keeps 130).
- Chains: `t1971-c21` (run 8152) finishes j17 and j19 (sound cells, order o1077, due 17:55 PST); `t1971-c21x` (run 8173,
  `next1971.sh`) waits for its rc file, then runs `chain1971-box.sh j17:9 j19:12 j20:5` (adopts what ended, then j20,
  then `after-j20.sh`: CPU read on yyz2-c31u02 and `seeds1971.py` into
  `/home/smarton/fasth3/data/t1971/c21-j20.verdict.txt`). Wake probe: `bash tt-project/t1971/probe-8173.sh`.
- CPU rescore: detached `t1971-cpud` (run 8173), list `/home/smarton/fasth3/data/t1971/score/list-cpud-st6.txt`, log
  `/home/smarton/fasth3/data/t1971/score/cpud-st6-on-s42.log` (device row: dynamic_degree 1.0 on, 1.0 off).
- Next: per job whose rows are there and `c21-<job>.read` is not: j17/j19: read `c21-<job>.sound.txt`, post 'ROWS lcm
  cells sound on 4f60c90b109a (yyz2-c21u08): ...' and the VERDICT lines, `touch c21-<job>.read`; j20: read
  `c21-j20.verdict.txt` (rerun `bash tt-project/t1971/after-j20.sh` if a cell has no rows), post 'VERDICT fl10p4
  flicker 45-50: ...' and 'VERDICT st6 hair 45-50: ...' with the per-seed tables (a miss: the pairs under
  `/home/smarton/fasth3/private/lcm-device-step-cells/<cell>/`), `touch c21-j20.read`. No table entry is changed here.

## tx10 sound on seeds 45-50: the pass/miss line (written 16:47 PST 12-16, before the job exists; never rewritten, message id 1701)

The sound re-read on 4f60c90b109a (lane job j17, note 'ROWS lcm cells sound on 4f60c90b109a (yyz2-c21u08)' of 16:40
PST): st10, st5, tx5 pass; tx10 misses on seed 44 (on - off -1.90 LU, 1.9 times the 1 LU bar; seeds 42, 43: +0.75,
+0.04; the first read had -1.88 on the same seed). The arms are different takes of the sound (pair cosine 0.14-0.50),
so one seed cannot say whether that is one take or a lean. Lane job **j21** = cell `tx10x` (ErosMax 8 + 3 LCM, text,
10 s, `H3_SOL_DENSE_JOB=1` as serving sends it), seeds 45-50, switch unset (the tree's table) against =0, same noise,
one job of about 426 s on yyz2-c21u08, behind j20 and the jobs of tasks 2010, 2017, 2019 (the owner's agent: 'A
4-minute job that makes a result mean something never needs a word from me: run it and tell me after.').

- tx10 sound 45-50 (gated loudness on minus off a seed, bar 1 LU): "over the six seeds 45-50: the mean of on minus off
  within +-1 LU, at most 1 of the 6 seeds past 1 LU either way (with seed 44 that is the group's 2 of 9), no seed at
  1.5 LU or more either way, and no clipping in the on arm that the off arm does not have." All hold: the line passes.
  Any one fails: the line misses; I post the per-seed table with the track pairs and change no table entry.

## State, run 8173 (16:38 PST 12-16, read from the clock: `TZ=America/Los_Angeles date`)

- Time labels of this run before this block ran 14-18 min ahead of the clock (they were not read from it). By commit and
  note times: the pass line for tx10 sound on seeds 45-50 above was committed 16:33:15 PST (3d4161358178; its heading
  says 16:47), before job j21 was staged or sent, and its bar stands as written; the "State 16:30 PST" block is of
  16:27:56 PST; the j17 rows note went out 16:31:46 PST (said 16:40 in places), the st6 CPU rescore row 16:34:10 PST,
  the note on job j21 16:34:11 PST (its text says 16:52). The comment in drive1971.py ("16:40 PST") is of 16:32 PST;
  the staged driver is left as it is (sha 7f3c6e211bb8).
- Posted: 'ROWS lcm cells sound on 4f60c90b109a (yyz2-c21u08)' for st10, tx10, st5, tx5 (j17; broker jobs 332, 335,
  337): st10, st5, tx5 pass, tx10 miss on seed 44 (-1.90 LU). 'ROWS st6 dynamic_degree, CPU rescore': 1.0, inside its
  bar. Both marked read (c21-j17.read, cpud.read).
- `ttp obligation progress o1077` is refused for this task ("task #1971 is not a required owner of o1077"): the notes
  are the delivery; record nothing there.
- Running: broker job 340 = j19-c1 (picker cells sound) since 16:33:52 PST; behind it in the queue 341 (task 2022) and
  339 (another project's bench). j19 needs 4 jobs (chain t1971-c21 of run 8152), then j20 (2 jobs, t1971-c21x), then
  j21 (1 job, t1971-c21y: `next1971.sh <run 8173>/t1971-c21x.rc j21:4`).
- Box room: 207134-207282 MiB free against the 206848 MiB start guard. Under it the chain sends nothing (rc 75): hand
  off `waiting`, never a blx04 job for these.
- Wake probe: `bash tt-project/t1971/probe-8173.sh` (exit 0: a job's rows are there and not yet posted, or t1971-c21y
  has ended).
- Next step, in this order as each is there: (1) j19: read /home/smarton/fasth3/data/t1971/c21-j19.sound.txt, post
  'ROWS lcm cells sound on 4f60c90b109a (yyz2-c21u08): ...' for fl5p4, st5p4, st10p4, tx10p4 with VERDICT lines
  (tx10p4: 'proposal' or 'miss', never 'go'), touch c21-j19.read. (2) j20: read c21-j20.verdict.txt, post 'VERDICT
  fl10p4 flicker 45-50: ...' and 'VERDICT st6 hair 45-50: ...' with the per-seed tables (on a miss: the side-by-side
  pairs, off left, on right; the coordinator takes the cell off), touch c21-j20.read. (3) j21: read c21-j21.sound.txt,
  check lcm_on_device in out/c21-j21/clips.jsonl, post 'VERDICT tx10 sound 45-50: ...', touch c21-j21.read. (4) the
  final table, a row a cell, and the hand-off.

## Final table draft (16:53 PST 12-16, run 8173)

- `tt-project/t1971/TABLE-draft.md`: 19 rows from the records (14 switch cells; ts, w62a, w42a, es10, ef10 as "not a
  switch pair" or left out), with `pending` where j19, j20 and j21 still owe rows and `not in records` where a value
  was never read (a subagent drafted it from NOTES.md, SERVED-RECIPES.md and the data dir's note-*.txt; no number was
  computed). Its "Open points" list is to be settled in the final table, among them: tx10 is on by default
  (c3aa12b56948) while its sound line misses on seed 44 (j21 decides); fl6's saving reads 0.857 s and 0.856 s in two
  notes; fl5p4's background line is told three ways (note-j4, note-fl5p4nine, note-nine-vb: the nine-seed note is
  the last word); tx10p4's first-read loudness names three seeds past 1 LU in one note and two in another; fl10p4's
  sound re-read is on tree 8f14ca6224ce (j18, blx04), the other picker cells' on 4f60c90b109a (lane). Check each
  against its source before it goes in the final table; the draft is not posted.
- The copy back from the lane box takes about 12 min a job now (about 250 MB a job through the shared queue), so j19's
  four jobs end about 18:45 PST, past the 17:55 PST due time of order o1077: each picker cell's sound row is posted
  as its job is back (`fasth3-cpu python sound1971.py c21-j19` prints done cells and marks the rest partial).

## State, run 8173 (16:59 PST 12-16, read from the clock)

- Posted about 16:55 PST: the sound re-read rows of fl5p4 and st5p4 on 4f60c90b109a (broker job 340 = j19-c1, 309 s,
  both cells in one job), 'VERDICT fl5p4 sound: pass', 'VERDICT st5p4 sound: pass'. Text:
  /home/smarton/fasth3/data/t1971/note-j19sound-1.txt. st5p4's picture-key check was not in then (key files were still
  in the copy back): it comes with the full st5p4s line the poster sends.
- j19 needs two more jobs (st10p4s, tx10p4s, about 470 s each, each followed by a copy back of about 12-15 min), behind
  other tasks' jobs on the lane. Their rows will likely come after order o1077's 17:55 PST.
- Poster running detached: `t1971-postj19` (tt-project/t1971/post-j19.sh; log and rc in tt-project/state/runs/8173/).
  It posts each picker cell's full ROWS line by `ttp note` as its job is back and records it in
  /home/smarton/fasth3/data/t1971/posted-8173.txt (cell, ttp note rc, time, text). It writes no VERDICT line.
- Box hours: send.sh records each lane job itself (line 123); nothing to add by hand.
- Orders o1095 (0.3 s overlap build) and o1097 (Flash voice sound): nothing changed here for either.
- Next steps, in the order the jobs come back (probe: `bash tt-project/t1971/probe-8173.sh`):
  1. j19 all done: read /home/smarton/fasth3/data/t1971/c21-j19.sound.txt and posted-8173.txt (post again a line with a
     non-zero code), post the VERDICT lines of st10p4 and tx10p4 ('VERDICT tx10p4: proposal' or 'miss', never 'go') and
     st5p4's picture-key result, then `touch /home/smarton/fasth3/data/t1971/c21-j19.read`.
  2. j20: read c21-j20.verdict.txt, post 'VERDICT fl10p4 flicker 45-50: ...' and 'VERDICT st6 hair 45-50: ...' with the
     per-seed tables (a miss: side-by-side pairs, off left, on right; the coordinator takes the cell off), touch c21-j20.read.
  3. j21: read c21-j21.sound.txt, check lcm_on_device in out/c21-j21/clips.jsonl, post 'VERDICT tx10 sound 45-50: ...'
     by the line committed 16:33 PST, touch c21-j21.read.
  4. The final table from TABLE-draft.md (settle its open points against the sources first) and the final hand-off.
- A chain's exit: 7 = tries used up (start it again with more tries), 75 = nothing sent (room or a hold; start again
  when the pre-check passes), 6 = a job failed (quote its first error line and last 20 log lines, fix, restage).

## State, run 8173 (17:12 PST 12-16, read from the clock): rows made on the box, new chain

Update of 17:02 PST taken (the copy back of about 300 MB took 15-20 min a job):
- `boxsound1971.py` (staged with `pic1971.py` in the lane's `t1971/job/`) makes a sound job's rows on the box's host
  cores at nice 19: `boxsound.jsonl` in the job's out folder, one row a pair (cell, seed): both arms' sound numbers,
  the cosine, the sha256 of each arm's picture keys. Checked: on j17's files its rows give ROWS lines identical to the
  posted `c21-j17.sound.txt` (diff 0 lines, 4 cells); on the box it runs (`BOXSOUND rows 0` on the empty j19 folder).
- `sound1971.py` reads a pair's row from the box when its tracks are not here (`read_on: box`); the ROWS line is the same.
- `chain1971-box.sh` `back()`: the row maker under `ttp lock --cpu --timeout 300 yyz2-c21u08` (never more than 5 min
  of waiting; no rows: the exports of a done cell come back the old way), the small files back, then
  `boxlists1971.py`: the clips of a seed at 1 LU or more come back (the playable pair of a miss), every other export of
  a pair whose row is here is removed on the box by its bare name. j20: clips back (its lines are read from clips),
  their keys and tracks removed on the box. Log: /home/smarton/fasth3/data/t1971/c21-boxsound-<job>.log.
- Start guard 202 -> 201 GiB free (my own margin; the floor is 200): at 17:08-17:09 PST both old chains ended with 75
  at 201.4 GiB free (`under 202 GiB free: nothing sent`), and a job of mine now leaves at most about 0.4 GiB on the
  box for the minutes until its rows are back. Nothing of mine is left on the box (exports 0, folder 24 MB).
- Chains: t1971-c21 (run 8152) ended after its copy back (17:08 PST: 36 clips, 36 tracks here); t1971-c21x and
  t1971-c21y ended with 75. One chain now: `t1971-c21z` (run 8173) = `wait1971.sh j19:12 j20:5 j21:4` (the chain
  again every 5 min for up to 3 h while it ends with 75). 17:11 PST: j19-c2 passed its pre-check and is being sent.
- Wait probe: `bash tt-project/t1971/probe-8173b.sh` (the chain ended, or a 10 s picker cell's rows are posted with no
  /home/smarton/fasth3/data/t1971/verdict-<cell>s.read, or a job has all cells with no c21-<job>.read).
- Posted 17:11 PST: 'CELL fl5p4: miss, not ready to land' and 'CELL st5p4: miss, not ready to land' (both by
  single-seed misses at 1.5 times or more on raw-clip luma lines; their sound passes; st5p4 picture keys 9 of 9 equal).
- Updates 17:07 / 17:08 PST (order o1099, the mallow set on Harry's clip): task 2001's; nothing changed here.

Next steps (a later wake):
1. st10p4s / tx10p4s rows posted by the poster (posted-8173.txt): post 'VERDICT st10p4 sound: ...', 'VERDICT tx10p4:
   proposal|miss' and 'CELL st10p4: ...', 'CELL tx10p4: ...' (st10p4 already misses background seed 47 1.298 against
   1.25 and head shift 3 of 9; tx10p4 detail frame 24 4 of 9), then touch verdict-<cell>s.read; j19 all done: touch c21-j19.read.
2. j20: read c21-j20.verdict.txt, post 'VERDICT fl10p4 flicker 45-50:' and 'VERDICT st6 hair 45-50:', touch c21-j20.read.
3. j21: read c21-j21.sound.txt, post 'VERDICT tx10 sound 45-50: pass|miss', touch c21-j21.read.
4. The final table from TABLE-draft.md and the final hand-off.

## State, run 8205 (17:28 PST 12-16, read from the clock): st10p4 closed, the final message prepared

- Posted 17:21 PST: 'VERDICT st10p4 sound: pass' (nine seeds, worst -0.74 LU on seed 42, no clipping, picture keys 9 of 9
  equal in both arms) and 'CELL st10p4: miss, not ready to land' (head shift frames 1-8 past the 0.12 bar on 3 of 9
  seeds, at most 2 allowed, seed 42 +0.22 = 1.83 times; background ratio seed 47 1.298 against 1.25). Note text:
  /home/smarton/fasth3/data/t1971/note-st10p4-cell.txt; `verdict-st10p4s.read` touched. The cell stays off.
- Updates of 17:23 PST: the two files named as uncommitted were committed already (`tp-commit --check`: none). Budget
  raised to $215. Order o1102 (the serve line moves to 82482c13efa1) is task 2027's; no job of mine changes: the rows
  still owed stay on 4f60c90b109a, the tree the pairs were made on.
- Settled against git: the landing commits of fl10p4 (1fc7ecd1a7bc), st6 (a24e689d67af) and fl15 (b583dde65f83) are on
  ltx-rt; LCM_DEVICE_STEP_ON at tip 82482c13efa1 lists nine jobs (task 1965's 3 + 2 cell, fl10, st10, tx10, st5, tx5,
  fl10p4, st6, fl15). TABLE-draft.md has them and st10p4's sound row.
- `MESSAGE-draft.md`: the final chat message (one table, a row a cell, left out and why, still open) with eight
  placeholders: {{TIME}}, {{HEADLINE}}, {{TX10_J21}}, {{TX10_V}}, {{ST6_J20}}, {{FL10P4_J20}}, {{TX10P4_SND}},
  {{TX10P4_V}}, {{OPEN}}. Task links are `[task #N](http://127.0.0.1:18701/#task=N)`, commit links
  `https://github.com/tenstorrent/tt-metal/commit/<full sha>`.
- Chain `t1971-c21z` and poster `t1971-postj19` (run 8173) still run; 17:19 PST: j19-c3 (tx10p4s) queued behind 2
  waiting jobs. Wait probe unchanged: `bash tt-project/t1971/probe-8173b.sh`.
- tx10p4's cell line, as the written rules give it whatever its sound says: the detail line at frame 24 misses by the
  stricter bar of seeds 42-44 (4 of 9 seeds, at most 3; seed 42 at 3.2 times), which is the reading that decides
  (NOTES.md 547-550); by off's nine-seed SD it would pass (0 of 9), so re-opening it is the coordinator's call. So:
  'VERDICT tx10p4: miss' and 'CELL tx10p4: miss' with those numbers and the sound re-read beside them; never 'go'.

Next steps (a later wake), each alone as the probe names it:
1. tx10p4s rows in posted-8173.txt: post 'VERDICT tx10p4 sound: ...', 'VERDICT tx10p4: miss' (or 'proposal'), 'CELL
   tx10p4: ...'; `touch /home/smarton/fasth3/data/t1971/verdict-tx10p4s.read`; j19 all done: `touch .../c21-j19.read`.
2. j20: read /home/smarton/fasth3/data/t1971/c21-j20.verdict.txt against the lines at NOTES.md 1021-1040; post 'VERDICT
   fl10p4 flicker 45-50: ...' and 'VERDICT st6 hair 45-50: ...' with the per-seed tables (a miss: playable pairs, off
   left, on right; no table entry changed by me); `touch .../c21-j20.read`.
3. j21: read c21-j21.sound.txt against the line at NOTES.md 1064-1077, check `lcm_on_device` in out/c21-j21/clips.jsonl;
   post 'VERDICT tx10 sound 45-50: pass|miss'; `touch .../c21-j21.read`.
4. All three in: fill the placeholders of MESSAGE-draft.md and the `pending` cells of TABLE-draft.md, save them as
   TABLE.md and the hand-off's `message`, tp-commit, hand off `done` with `no_push` and the follow-up for the 109 CPU
   lines with no scoring route.

## State, run 8205, 17:38 PST 12-16 (after the 17:28 PST update, turn 8206.3)

The update's changes: (1) st10p4 goes ahead by the coordinator's call under message id 3135 (a separate code task lands
its entry); my lines stay as read ('CELL st10p4: miss', seed 42 head shift at 1.83 times its bar); I owe only its rows
and seconds row in the table. (2) st5p4 and fl5p4 do not land yet; added with no device job (below). (3) Order stays:
tx10p4, j20 (fl10p4 flicker and st6 hair on seeds 45-50, promised 19:00 PST), j21 (tx10 sound 45-50), then (2).

Done for (2), host only:
- `tt-project/t1971/dir1971.py <cell>`: from the rows, clip luma minus the start picture at frames 0, 1, 2, 4, 8, 24, off
  and on, and the signed head shift. Outputs: /home/smarton/fasth3/private/lcm-device-step-picker/st5p4-luma-direction.md
  and fl5p4-luma-direction.md.
  - st5p4 (raw clips, grey levels): both arms start 4.3-4.9 under the picture and rise. On minus off at frame 8, seeds
    42-50: -0.20 +0.07 +0.58 +0.19 +0.25 +0.37 +0.25 +0.21 +0.08 (mean +0.20); at frame 24: +2.92 +0.04 +1.71 +0.59
    +0.23 +0.28 +1.29 +0.05 -0.40 (mean +0.75). On is brighter on 8 of 9 seeds at both frames. Seed 42 frame 24: off
    +0.21, on +3.12 against the picture (on over-shoots). Seed 44 frame 24: off -1.91, on -0.20 (on closer). Head shifts
    all upward, off / on: 42 .40/.40, 43 .40/.48, 44 .62/1.05, 45 .34/.50, 46 .22/.33, 47 .22/.30, 48 1.04/1.32,
    49 .33/.48, 50 .36/.45.
  - fl5p4: on minus off at frame 8: -0.17 -0.36 +1.00 +0.09 +0.15 +0.11 -0.26 +0.17 +0.11 (mean +0.09); at frame 24:
    -0.58 +0.98 +3.44 -0.06 -0.06 -0.40 -0.51 +0.08 -0.13 (mean +0.31). Seed 43: frame 8 off -3.65 / on -4.00 (on 0.36
    darker), frame 24 off -1.76 / on -0.78. Seed 44: frame 8 off -3.88 / on -2.88, frame 24 off +3.09 / on +6.53 (on
    3.44 brighter, over the picture), head shift off +1.04 / on +1.96.
- `tt-project/t1971/blindpairs1971.sh NAME CELL JOB_A JOB_B "SEEDS" "FRAMES;FRAMES"` (through fasth3-cpu): label-free,
  side-shuffled sheets in /home/smarton/fasth3/data/t1971/look/blind-NAME/, key in look/blind-NAME.key.tsv.
  - st5p4, nine pairs blind (two subagents, unblinded after): 9 of 9 'same', no worse side, neither side unacceptable.
    Small notes that fall on the on arm: seed 44 warm glow at the window sill stronger and the lamp starts slightly
    earlier at frame 24; seed 42 hand blur a bit larger at frame 24; seed 50 shelf glow a bit stronger.
  - fl5p4, seeds 43 and 44 blind: both 'on slightly worse', both serveable. Seed 43: the plant on the window sill has a
    yellow glow at frames 36-84 in on only. Seed 44: both arms light a candle at frames 12-72; on also has a glowing
    wall lamp right of the chair from frame 8 to 72 (the background ratio 1.604 is that light).
- fl5p4 dynamic degree on seed 46, CPU: detached `t1971-dd46` (list /home/smarton/fasth3/data/t1971/score/list-dd46.txt,
  logs score/cpudd-fl5p4n-{off,on}-s46.log); check
  `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/8205/t1971-dd46.rc`.

Owed for (2): copy the missing seeds' labelled pairs (st5p4: 42, 44, 45, 48, 49; fl5p4: 43, 44, 46, 48) from
/home/smarton/fasth3/private/lcm-device-step-cells/<cell>[n]/ into /home/smarton/fasth3/private/lcm-device-step-picker/
with the per-seed tables; notes 'ROWS look st5p4 ...' and 'ROWS look fl5p4 ...' (the second with the dd46 rows).
Then: MESSAGE-draft.md and TABLE-draft.md say st10p4 goes ahead by the coordinator's call; result.json of 17:29 PST is
stale and is rewritten at the end of the run.

## State: run 8205, 17:46 PST 12-16 (after the 17:37 PST update, order o1103 / message id 6938)

Done for the 17:37 PST update (st10p4 held by the owner's agent: the background-ratio line is the swim line):
- (4) 'ROWS background of landed cells' posted 17:38 PST: worst seed a cell fl10 42 1.004, st10 44 1.069, tx10 42 1.125,
  st5 44 1.125, tx5 42 1.190, st6 43 1.145, fl15 43 1.038, fl10p4 44 1.024, task 1965's cell 43 1.09. None past 1.25.
  Seeds 45-50 of fl10p4 and st6 (job j20): their background ratio is read with the flicker and hair lines (owed).
- (2) Blind seed 47 pair: blind47.sh made A.mp4, B.mp4, AB.mp4 in
  /home/smarton/fasth3/private/lcm-device-step-picker/st10p4-seed47-blind/ from out/j14/clip-st10p4n-{off,on}-s47.mp4;
  key in tt-project/t1971/st10p4-seed47-blind.key.tsv (never in a note to ltx-rt-mac before its verdict). Note to
  ltx-rt-mac@Steve-Martons-Mac sent 17:40 PST, id be66e793951a4f7a (`ttp note --status be66e793951a4f7a`).
  Its verdict, when a note arrives, goes out as given in a 'ROWS st10p4 seed 47 recheck' note.
- (1) Re-render answered from records, no new device job: job j19-c2 on yyz2-c21u08 (tree 4f60c90b109a, broker) had
  re-rendered st10p4 seed 47 off and on from the same noise (17:16 and 17:18 PST). clips.jsonl frame hash over all 243
  frames equals the first render's (blx04 job j14-1): off e8a84e4c766483f7, on 93c03ebb05e6e4d2. A re-render gives the
  same frames, so the ratio is 1.298 again (past 1.25). Posted 17:41 PST 'ROWS st10p4 seed 47 recheck: first 1.298,
  re-render 1.298 ...' and 'CELL st10p4: stays off (the re-render check)'.
- (5) fl5p4 stays off by the coordinator's decision (background seed 44 1.604): its dd46 CPU rescore (t1971-dd46, never
  got past the blx04 occupancy wait, no scoring process started) stopped by its own pid 17:45 PST (rc 75); no look
  note, no pairs for it.
- (6) TABLE-draft.md is committed (779d7b43105b); tp-commit --check lists nothing of t1971.
- tx10p4 (j19-c3 sound rows): 'VERDICT tx10p4 sound: miss' (+2.31 +0.31 +0.05 +0.57 +1.77 +0.00 +0.39 +0.07 +0.47 LU;
  seeds 42 and 46 at 1.5 times or more), 'VERDICT tx10p4: miss' (sound; detail at frame 24 on 4 of 9 seeds),
  'CELL tx10p4: ... stays off' posted. verdict-tx10p4s.read and c21-j19.read touched.

Reading from now on (item 4): a seed past its background ratio bar 1.25 is a swim-line miss, never a proposal.

Owed, in order:
1. st5p4: copy the labelled pairs of seeds 42, 44, 45, 48, 49 into /home/smarton/fasth3/private/lcm-device-step-picker/
   with the per-seed table; note 'ROWS look st5p4 ...' (nine blind pairs 9 of 9 same; direction from
   st5p4-luma-direction.md).
2. j20 (seeds 45-50 of fl10p4 and st6; j20-c2 sent 17:39 PST): c21-j20.verdict.txt against lines 1021-1040 here;
   'VERDICT fl10p4 flicker 45-50: ...', 'VERDICT st6 hair 45-50: ...' with per-seed tables, and the background ratio
   of those seeds from read/<cell>x/rows-<cell>x.jsonl (bg.ratio_mean); touch c21-j20.read.
3. j21 (tx10 sound 45-50): c21-j21.sound.txt against lines 1064-1077; 'VERDICT tx10 sound 45-50: ...'; touch c21-j21.read.
4. MESSAGE-draft.md placeholders, TABLE-draft.md -> TABLE.md, result.json (the one of 17:29 PST is stale).
Wait probe: bash tt-project/t1971/probe-8173b.sh (0 once j20 or j21 results are back).

## State, run 8205, 17:52 PST 12-16 (after the 17:45 PST update, turn 8212.3)

Update taken: st10p4 and tx10p4 are closed as 'stays off' (order o1103 closed). Left, in this order: j20 (seeds 45-50 of
fl10p4 and st6, background ratio with the flicker and hair lines; a seed past 1.25 goes out as a ROWS line at once),
j21 (tx10 loudness on seeds 45-50), then the final table and the hand-off.

Done since the block above:
- Follow-up note to ltx-rt-mac b96affcefa41abe1 (about 17:45 PST): the blind look at the st10p4 seed 47 pair is no
  longer needed. If it sends a verdict anyway, report it as given.
- st5p4 look and pairs: `/home/smarton/fasth3/private/lcm-device-step-picker/st5p4-pairs/` (five pairs, off left, on
  right, and README.md); note 'ROWS look st5p4' posted about 17:46 PST. The cell stays off.
- fl5p4's CPU rescore (detached job t1971-dd46) stopped by its pid; no scoring process had started. Its look and pairs
  are dropped (the coordinator's decision).
- Drafts committed (6961d7137f4a): MESSAGE-draft.md and TABLE-draft.md.
- Helpers committed (8cee804395ff): `bgx1971.py <cell>...` prints a cell's background ratios a seed and the seeds past
  1.25; `msg1971.py FILL.json` fills MESSAGE-draft.md's placeholders (TIME, HEADLINE, TX10_J21, TX10_V, ST6_J20,
  FL10P4_J20, OPEN) and refuses a left or unused key. The interim fill: `/home/smarton/fasth3/data/t1971/msg/fill-interim.json`.

Lane: j20-c2 ended 17:50 PST (rc 0, 187 s); j20 back 17:51 PST with 24 clips, 2 cells done. The chain (pgid 1543548)
then runs after-j20.sh (pairs, picture rows on yyz2-c31u02, seeds1971.py) and after it j21.

Exact next steps (a wake does these):
1. `bash tt-project/t1971/probe-8173b.sh` exits 0: for each job with 'all cells done' in
   `/home/smarton/fasth3/data/t1971/c21.state` and no `c21-<job>.read` file:
   - j20: read `/home/smarton/fasth3/data/t1971/c21-j20.verdict.txt` against the lines written above (fl10p4 flicker
     45-50, st6 hair 45-50); `python3 tt-project/t1971/bgx1971.py fl10p4x st6x`. A seed past 1.25: 'ROWS ...' note
     first, with pairs from `/home/smarton/fasth3/private/lcm-device-step-cells/<cell>x/`. Then the notes
     'VERDICT fl10p4 flicker 45-50: ...' and 'VERDICT st6 hair 45-50: ...' with the per-seed table. A miss gets
     playable pairs (off left, on right). No table entry on ltx-rt is changed here. `touch c21-j20.read`.
   - j21: `c21-j21.sound.txt` against the tx10 sound line written above; `lcm_on_device` in
     `out/c21-j21/clips.jsonl`; note 'VERDICT tx10 sound 45-50: pass|miss'. `touch c21-j21.read`.
2. TABLE-draft.md: replace `{{BG_J20}}` and the `pending` marks (lines 13, 18, 20, 47), save as TABLE.md; fill
   MESSAGE-draft.md with msg1971.py; tp-commit; `tp-commit --check`; write result.json (`no_push`, the `message`).

## State: run 8205, 18:05 PST 12-16: all reads in, the task is at its end

- 17:52 PST update (turn 8214.3) taken: st5p4 stays off, no CPU rescore and no further read; no picker cell is open; no new
  device job beyond j20 and j21.
- j20 read at 17:57 PST (lane job on yyz2-c21u08, seeds 45-50): 'VERDICT fl10p4 flicker 45-50: miss' (still-quarter flicker on
  minus off -0.0090 +0.0045 +0.0130 +0.0246 +0.0063 +0.0016, mean +0.0068 against +0.004, 4 of 6 seeds past the bar); by
  message id 6880 the cell comes off by default; the commit that takes its entry out is the coordinator's, not this task's.
  'VERDICT st6 hair 45-50: pass' (-0.004 +0.048 -0.013 -0.033 +0.083 +0.026, mean +0.018): st6 stays on. Background ratios of
  both cells on seeds 45-50 are 0.92-1.14: no seed past 1.25. Pairs of the fl10p4 miss:
  /home/smarton/fasth3/private/lcm-device-step-picker/fl10p4-flicker-45-50-pairs/ (README.md there).
- j21 read at 18:04 PST (tx10 sound, seeds 45-50, broker job 359, 252 s): 'ROWS tx10x: ... +0.97 +0.15 +0.53 -0.25 +0.09 +0.28
  ...; clip share max off 0, on 0'. Against the line written before the clips (lines 1064-1077 above): mean +0.29 LU, 0 of 6
  seeds past 1 LU, none at 1.5 LU, no clipping, on arm device step on 6 of 6 timed clips and off arm on none:
  'VERDICT tx10 sound 45-50: pass'. The seed 44 miss of seeds 42-44 (-1.90 LU) stands as written. The job kept only the sound
  rows (boxsound.jsonl); its clips stay on the lane box.
- final1971.py (new) applies that line and fills TABLE-draft.md -> TABLE.md and MESSAGE-draft.md -> the chat message
  (/home/smarton/fasth3/data/t1971/msg/message-final.md); with --result it writes the hand-off. Run for run 8205: status done.
- ltx-rt tip at 18:05 PST is still 82482c13efa1: fl10p4's entry is still in the table there.
- Not done: the 109 CPU VBench lines of /home/smarton/fasth3/data/t1971/score/list-exabox-b.txt (a follow-up in the hand-off;
  no verdict waits on them). Nothing went to sulphur, no key was handed over, no table entry was changed by this task.
- Exact next step: none for this task. A later wake only has to check `tt-project/harness/bin/tp-commit --check`.
