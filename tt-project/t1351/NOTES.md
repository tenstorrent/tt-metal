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

(filled in as the work goes)
