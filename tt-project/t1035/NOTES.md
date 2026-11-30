# t1035: the 16 shift-table cells task 1030 left unnamed (no device job, no push)

Times are PST, 11-29.

- The 16 cells of this task's `cells:` line (seed 6 and old case 4; 4 forwards at video shift 12, 8, 6, 4, 3 and the
  sigma list 1, 0.95, 0.85, 0.6, 0; 8 forwards at shift 6 and 12) are the 16 clips blx04 job 544 rendered for task 1030
  at 21:53-21:58. Task 1030 wrote their table (`/home/smarton/fasth3/private/dense-parity-v1t/shift/SHIFT.txt`,
  `index.html`) but its hand-off's `cells` named only its other 8 cells. Nothing was missing on disk, so nothing was
  rendered again.
- `check_cells.py` (22:47, through `fasth3-cpu`): for every cell the row in job 544's `results.jsonl` (sigmas
  recomputed from the shift, timed forwards, seed, one starting noise a case), the clip in the user's folder
  byte-identical to the job's file, 243 frames, 1344x768, 24 fps, 10.16 s of sound, a shimmer row and a face call.
  16 of 16 valid. The job's load line: dense (H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0), sulphur's v1t file, no fallback.
  The as-served cell `s6-4f-sh12` is frame-identical (ffmpeg PSNR inf) to arm D's `dense_s6.mp4` of job 349.
  Output: `shift/cells.json` in the user's folder (inside ledger entry #6716's `shift` folder).
- Second look (AI, task 1030's rule, its sheets `data/t1030/look/z_shift_s6_{a,b}.jpg` and `shift/crops/look_ex4_{1,2}.jpg`):
  agrees with task 1030's calls. Seed 6: no in all 8 (streaks across the eye and mouth band, changing each frame; 8 forwards
  at shift 6 the least broken). Case 4: yes in all 8.
- Verdict unchanged: best 4-forward setting: none.

Next step: none.
