# Task 1351: stream clips, arms on top of two passes 3 small + 1 full Euler

All times PST (2026-12-05). Order o497 (message id 3131). Run folder of the first run: state/runs/4877.

## Rules (written before any clip; never rewritten)

- `/home/smarton/fasth3/private/stream-flicker/RULE-ADD.txt` (08:27 PST; sha256 1e8b248ce88a...). Its first line first
  said 08:36 PST by my mistake; corrected to the true 08:27 PST and hashed again before any clip existed.
- `/home/smarton/fasth3/private/stream-flicker/RULE-ADD2.txt` (08:41 PST; sha256 8be44c9091f5...), for the
  coordinator's update of 08:33 PST: 3 + 1 Euler went to sulphur as the stream recipe (canary, by another task), so
  the arm to beat is CONTROL = 3 + 1 Euler; SERVED (one pass 4 Euler) is the second reference in every table.
  B2 hand-over rule, B3 flicker / detail row (R = F / D3, R2 = F / mean(detail 24, 120)), B4 fur row at frames 5-9 of
  seed 44, B5 as-served rows, B6 background row on ex6 (BACKGROUND: note), B7 what was known.

## What changed for the updates of 08:33 and 08:34 PST

- Judged against 3 + 1 Euler first, served second (was: against served only).
- New rows: flicker / detail, fur at frames 5-9 of seed 44 with a crop check, an as-served row under each raw row.
- The background pair (3 + 1 Euler against served, scene ex6 with camera motion, seeds 44 and 42) is first in job 1.
- 08:34 PST user order (message id 3248): "urgent: fix everything! ... And you can pass everything without my word!"
  Nothing in the plan changes for it beyond the above; the work is committed as it is made.

## Tree

ltx-rt commit 4601c870464c (the tip until 08:23 PST; built libraries of worktree t1140-land, the commits since
change no C++). At 08:23 PST ltx-rt moved to 91179de6a19a: the video decode overlaps its tiles by 32 px by default,
only for the served one-pass 4-forward ErosMax 10 s 1344x768 first+last-frame job; a two-pass job keeps 64 unless
`H3_VAE_TILE_OVERLAP=32` is set. The jobs of this task stay on 4601c870464c with the key unset, so the served clip,
the control and every arm decode alike (overlap 64, as task 1328 timed them). The overlap cut is a cut of its own
on the decode (about 0.15 s a clip from the records: 3 + 1 Euler 7.10 -> 6.95 s); it is stated beside the seconds,
not mixed into an arm.

## Arms

Full forward's start level by `MINIMAX_H3_REFINE_DENOISE` with one forward (CPU read of `refine_sigmas(1, d)`):
0.15 -> 0.536; **0.2 -> 0.533 (a-lo)**; 0.25 -> 0.725; **unset = 0.3 -> 0.719 (control)**; 0.34, **0.4**, 0.5 -> **0.975 (a-hi)**.
The key reaches no level between 0.725 and 0.975.

| arm | token | keys beside 3 + 1 Euler |
| --- | --- | --- |
| control | ex4fl-10-f3r1-2e | (none) |
| base (served) | ex4fl-10-f4-eu | one pass, 4 Euler |
| a-lo | ex4fl-10-f3r1-al | MINIMAX_H3_REFINE_DENOISE=0.2 |
| a-hi | ex4fl-10-f3r1-ah | MINIMAX_H3_REFINE_DENOISE=0.4 |
| b-big | ex4fl-10-f3r1-bb | MINIMAX_H3_LOWRES_SCALE=5/6 (1120x640 small pass) |
| c-4p1 | ex4fl-10-f4r1-2e | MINIMAX_H3_LOWRES_STEPS=4 |
| d-4p1-lo | ex4fl-10-f4r1-al | MINIMAX_H3_LOWRES_STEPS=4, MINIMAX_H3_REFINE_DENOISE=0.2 |
| e-s80 (own) | ex4fl-10-f3r1-e8 | full forward from 0.80 (driver patch of the refine schedule; no serving key yet) |
| f-s88 (own) | ex4fl-10-f3r1-f8 | full forward from 0.875 (same patch) |

### Why the two own arms (written 08:55 PST, before any clip of them exists; RULE-ADD A3)

- The key's notches jump from 0.72 (control) to 0.975 (a-hi). 0.975 is close to a one-step render from noise: it
  may lose the small pass's layout and blur. Nothing between is reachable by the key.
- Task 1328's re-grid rows (one pass, last forward from 0.35 / 0.28 instead of 0.80) showed MORE fur-window
  flicker (x1.21 / x1.07) and more head travel when the last forward starts lower. The served grid's own last
  forward starts at 0.80. So the records point to a HIGHER start than 0.72, not a lower one: 0.80 (the served
  clip's last level) and 0.875 (halfway to a-hi).
- How: the driver replaces the refine schedulers' sigmas `[start, 0]` (video) and the audio pair as the tree pairs
  it (`shift_sigmas(video, audio_shift / video_shift)`). The pass re-noises from the scheduler's own first level
  (`pipeline_minimax_h3.py` refine pass: `schedule.scale_noise(rows, schedule.timesteps[0], noise)`), so the patch
  moves both the re-noise level and the forward's start. A serving key for such a level is a tree change: if one of
  them qualifies it is handed over as a follow-up for that key (RULE-ADD2 B2), not as a recipe.

## Picture latents (spec question; no change)

The tree does not upsample the small pass's picture latents for the full forward. It encodes the pictures twice,
at full and at small size, before the small pass: `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py:2789-2823`
(`small = [prepare_keyframe_image(k, size[0] * ratio, size[1] * ratio, True) ...]`,
`rows = self._encode_keyframes(self._vae, keyframes + small)`), and the full forward "gets its full-resolution
condition rows back untouched" (`_denoise_lowres`, `:4243`).

## Second scene (background row)

ex6 of `/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/` (handheld camera slowly orbiting), its own
first.jpg and last.jpg through serving's cover crop to 1344x768, the "Generated video:" half of its prompt. Task
1328 marked the cell unrunnable only because its step C depended on step B (the head row did not clear); there was
no technical reason.

## Job plan (plan-g.txt; one model load per job, 570 s budget, resumable: exit 7 = more to do)

Order: ex6 pair (served, 3 + 1 Euler; warm clip + seeds 44, 42 each), then on ex4 control, base, a-lo, a-hi, c-4p1,
d-4p1-lo, e-s80, f-s88, b-big; each block one warm clip (-w, not timed, not kept) then seeds 44, 42, 43.
42 clips; expected 3 to 4 jobs (model load 72 s, first clip of a shape 30 s, then 7 to 10 s a clip).

## State

- 09:11 PST: data folder `/home/smarton/fasth3/data/t1351` in blx04's change ledger (#7413, ends 12-12).
- 09:14 PST: prep ok (prep1351.sh: frames of ex4 and ex6, tree 4601c870464c, build e73131f2687c).
- 09:16 PST: chain `g` launched detached (`ttp detach g1351`, rc file state/runs/4877/g1351.rc; files t1351/g.log,
  g.state, g.ran, g.done). Tries 1 and 2 were refused by this task's own submit script ("TTP_NO_DEVICE=1"); the
  check was removed (commit a74a5bc0f655, missing-entry note sent); job 004 went in at 09:18:33 PST.
- 09:40 PST: job 004 is 4th in the broker's line (sulphur's 000 runs, 25 min preemptable; 001, 002, t1357's 003
  ahead). No clip yet.
- 09:12 PST update (coordinator): the hand-off also closes the recipe's open rows (3 + 1 Euler, at sulphur since
  08:47 PST, our note f17a7231734021ee, reply to sulphur's c48ad649b0568ffd): VBench on 10 seeds against served, the
  background row on ex6, "a person's look: none yet" (stream-2pass/LOOK.txt is an AI look only); then the default-on
  line and whether an arm should replace the recipe; rows to sulphur as `ttp note --reply c48ad649b0568ffd`.
  Obligation o497: `ttp obligation progress o497 "<evidence>"` at least every 2 h (first sent 09:22 PST), receipt
  at the end.
- Recipe's VBench: `/home/smarton/fasth3/private/stream-2pass/vb10/` had only seed 42 scored (18 of 20 logs
  without a VB line, nothing scoring them). Restarted at 09:39 PST as `ttp detach vb10r1351` through
  `fasth3-score --list /home/smarton/fasth3/private/stream-flicker/vb10/list.txt` (logs beside it; the two
  seed-42 logs copied in). Read with `python -I t1351/measure1351.py vb <result> <result>/vb10` -> RECIPE-VBENCH.txt.
- CPU work after each job: `t1351/postg1351.sh srv` (the chain starts it under fasth3-cpu). It sends the
  BACKGROUND: note and the FIRST: note itself, once each (markers `log/sent.background`, `log/sent.first` in the
  result folder). Result folder `/home/smarton/fasth3/private/stream-flicker/`: TABLE.txt, table.json, FIRST.txt,
  background/BACKGROUND.txt, rows/, tools/pf/ (perframe output), clips/ (raw `st` and sharpened `st.sharp`
  exports), as/ (as-served exports), pairs/, sheets/ (crops, fur window at frames 5-9), log/.
- 10:57 PST: BACKGROUND: note sent (ex6 handheld orbit, seeds 44 and 42: 3 + 1 Euler inside served's swim ratio,
  HOLDS). RECIPE-VBENCH.txt: 10 seeds, sharpened exports, 3 + 1 Euler against served: subject_consistency 0.9778
  against 0.9780, background_consistency 0.9876 against 0.9872, imaging_quality 0.7864 against 0.7856: HOLDS.
- 11:19 PST: jobs 004, 015 and 023 ended (42 clips: 9 arms x 3 seeds x 1 timed + untimed first clips, 4 ex6 clips).
  Nothing of this task is on blx04's device after that.
- 11:29 PST: TABLE.txt complete (101 lines, table rc 0), FIRST: note sent by the post script (FIRST.txt,
  marker log/sent.first).
  Result (RULE-ADD2 B2, against 3 + 1 Euler, 3 seeds, raw export): NO ARM IS THROUGH.
  a-hi (MINIMAX_H3_REFINE_DENOISE=0.4, full forward from 0.975): 6.95 s; gain on both rows (fur-window flicker
  0.973 = x0.839 of 3 + 1 Euler and under served's 1.077; head travel -3.20 px); losses: raw brightness about
  3 grey levels darker (-8.5/-8.8/-9.5 against -5.6/-5.8/-6.5; as served within 0.7 of 3 + 1 Euler because
  serving's tone lift takes up to 12 levels), frame 1-2 step on seed 44 (3.0 px against 1.4).
  b-big: 8.48 s, over 8.0; head travel -3.36 px; whole-frame flicker +9.9%. a-lo, c-4p1, d-4p1-lo, e-s80,
  f-s88: no gain (start levels 0.80 and 0.875 raise the fur-window flicker by 3% and 8%).
  Seconds a clip (mean of 3 timed): served 9.93, 3 + 1 Euler 6.87, a-lo 6.87, a-hi 6.95, c-4p1 7.40,
  d-4p1-lo 7.54, e-s80 6.70, f-s88 6.79, b-big 8.48.
  So step 4: no 10-seed job; rows, pairs and the list of what is left go to the user.
- 11:28 PST update (coordinator; user msg 3283's exceptions for the repainted background of start-picture clips):
  another issue, no change to this task's plan; acked.
- 11:35 PST, AI look (mine, on crops of the raw `st` clips; sheets in state/runs/4905/look/):
  (1) The rule's fur window (BOX=100,330,320,240: x 100-420, y 330-570) does not hold chest fur only. In the start
  picture and at each of frames 5, 6, 7, 8 and 9 of seed 44 (served, 3 + 1 Euler, a-hi alike) it holds the
  hedgehog's face, the raised arm, spines, the flowers and the shelf behind; chest fur fills only its lower right
  third. Its still-pixel share is 44% on 3 + 1 Euler seed 44. So "fur-window" rows are rows of the hedgehog's head
  and what is around it. This holds for every task that used this box (1328, 1345, 1351).
  (2) a-hi repaints the face: on seeds 44, 42 and 43 the eyes carry coloured rings and extra lines at frames 8, 24
  and 120 (served, 3 + 1 Euler and b-big keep clean eyes). Its higher "fur detail" (1.60/2.14/2.12) is in part
  this. a-hi is not a proposal to serve as it is.
- 11:36 PST: `t1351/chest1351.sh` queued behind the post job (`ttp detach chest1351`, run 4905): the perframe rows
  on a chest-only window (x 270, y 520, 120x90), shown beside the rule's rows, not judged ->
  tools/chest.txt, tools/chest-rows.txt.
- 11:49 PST: the post job ended (t1351/g.done): 47 pairs (1280x366, served left and arm right, labelled, with
  sound; `CTL-<ARM>` = recipe left), sheets fur59-s44.jpg, window-s44.jpg, crops-s44/42/43.jpg, tools/fur59.txt,
  tools/stale.txt, the table again with the pairs.
- Fur row at frames 5-9 of seed 44 (RULE-ADD2 B4; rule's window, raw export; detail as x of the start picture):
  served 0.92/0.94/0.89/0.93/0.95; 3 + 1 Euler 0.97/1.02/1.04/1.05/1.29; a-lo 0.98/1.05/1.05/1.05/1.19;
  a-hi 1.45/1.51/1.58/1.59/1.86; c-4p1 1.08/1.09/1.09/1.07/1.27; d-4p1-lo 1.08/1.09/1.05/1.05/1.18;
  e-s80 0.99/1.04/1.06/1.07/1.32; f-s88 1.07/1.14/1.11/1.08/1.38; b-big 1.09/1.07/1.08/1.08/1.25.
  No arm is under served or under 3 + 1 Euler by more than 0.10 at any of the five frames.
  Crop check (AI look, sheets/fur59-s44.jpg): at each of frames 5, 6, 7, 8 and 9 the window holds the face, the
  raised arm, spines, flowers and the shelf: the subject's edge and the background are inside it at every frame.
- 11:50 PST, chest-only window on 3 seeds (tools/chest-rows.txt; shown, not judged): flicker served 1.353,
  3 + 1 Euler 1.517 (x1.121 of served), a-lo x0.980 of 3 + 1, a-hi x0.765, c-4p1 x1.015, d-4p1-lo x0.978,
  e-s80 x1.009, f-s88 x1.002, b-big x0.914. Chest detail 8/24/120: served 0.83/0.86/0.93, 3 + 1 Euler
  1.00/1.16/1.45, a-hi 0.90/0.87/0.99 (under the recipe by 0.10/0.29/0.46: a-hi smooths the chest; flicker per
  unit of chest detail is the same 1.26 as the recipe's), b-big 1.01/0.97/1.16. Still shares are small (11-79%).
- 11:52 PST, the recipe's 10 seeds on both windows (`t1351/chest10-1351.sh`, clips of task 1328's gate, blx04
  job 738, raw export; tools/chest10-rows.txt). Rule's window recomputed: served 1.078, recipe 1.196 (+10.9%,
  higher on 7 seeds, lower on 2): the same numbers as TABLE-H10, so the input is the same. Chest-only window:
  served 1.485, recipe 1.619 (+9.0%, higher on 9 seeds, lower on 1); chest detail 0.94/0.94/1.07 against
  1.07/1.17/1.51; flicker per unit of detail 1.508 against 1.297. Read (decided before the rows were read: within
  +3% would have put the miss on the head and background part of the window): the miss holds on the chest fur
  too. The recipe keeps more fur detail than served and that fur flickers 9% more in absolute terms, 14% less per
  unit of detail.
- 11:52 PST, for the 11:50 PST update (order o497, user msg 3288: fur crops at frames 6, 12, 24):
  sheets/belly-6-12-24-s44/42/43.jpg (belly x 235-420, y 500-630, 2x, every arm). AI look at seed 44: the
  recipe's fur tufts are as clear as served's at frames 6, 12 and 24; a-hi is softer at frame 24; b-big is like
  the recipe.
- 11:53 PST: the rows went to sulphur as note a89e4bd8467332d4 (reply on c48ad649b0568ffd, names f17a7231734021ee).
- Hand-off: done; no arm through, no 10-seed job; the recipe stays as handed over.
- 12:05 PST: the chat answer is saved as /home/smarton/fasth3/private/stream-flicker/PROPOSAL.txt (rows, ranked list of cuts with seconds, files); result.json of run 4905 written; o497 receipt sent.
