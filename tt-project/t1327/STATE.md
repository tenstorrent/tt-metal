# Task 1327 state, run 4913 (12-05 12:02 PST)

The full notes and the cell table are in NOTES.md on branch `ttp/t1327-default-on-of-video-decode-tile-overlap-`
(`git show ttp/t1327-default-on-of-video-decode-tile-overlap-:NOTES.md`). The worktree sits on the land branch
`ttp/t1327-default-on-of-video-decode-tile-overlap--land`, head 97b1dfc1ca7c = ltx-rt 91179de6a19a + 3 commits.

Done before this run: checks pass on 97b1dfc1ca7c (runs/4902/checks.*), review lane pass on it (runs/4902/ponytail.json,
copied to runs/4913), default-path jobs submitted: blx04 032 (df2, chain g) and 033 (ed2, chain h), 11:36 PST.

This run: both jobs still queued (WAIT20 note sent at 11:57 PST). The wait is now staged, model-free:
1. when both chains end (`ttp detach --check runs/4902/g.rc runs/4902/h.rc`) the daemon runs
   `tt-project/t1327/land-default.sh`: judge_default.py, a 0.3 s gross-slowdown guard on timed decodes, the head and
   ltx-rt-unmoved guards, then `ttp push --detach` from the worktree. Its files: /home/smarton/fasth3/data/t1327/land/
   (judge-default.out, push-start.out, push.marker). Any guard failing wakes the task with the output.
2. then `tt-project/t1327/push-probe.sh` waits for that push; its pass wakes the task (standard).

Left for the wake after the landing:
- check origin/ltx-rt holds 97b1dfc1ca7c itself (same sha); `ttp note "landed: <sha> ..."`.
- read /home/smarton/fasth3/data/t1327/land/judge-default.out: warm32 seconds per label and decode seconds beside the
  32 arm; one note to sulphur (reply chain of 0df8de149181fe7d): commits as links, cells now 32 by default (old Eros
  10 s 1344x768, ErosMax 768x1344 10 s, ErosMax 5 s 1344x768), each listed cell adds one decode to the load warm-up
  (measured seconds), off switch H3_VAE_TILE_OVERLAP=64, square and 15 s stay 64, text and start-picture cells not
  measured, the two-pass 3 small + 1 full Euler clip only timed; ends `[Authored by AI]`.
- `bin/fasth3-gap-row vae-decode <saved s> <commit> 1327` (old Eros 0.175; portrait 0.069; 5 s 0.085),
  `ttp obligation receipt o497 "<evidence>"`, `tp-commit --check`.
- final result.json: per-cell table (NOTES.md), note ids 43fcb0507f1ab8ea, 3f1c41cda046e7c2, 9a07beaa040eddb0,
  0df8de149181fe7d and the new one, follow-ups (two-pass 3+1 Euler row at seeds 44/42; text and start-picture cells;
  the release helper copied from `_denoise`), no person looked at the clips.
- if land-default.sh refused because ltx-rt moved: rebase the 3 commits, checks, rerun labels df2/ed2 on the new head
  (chain cap 11, 9 used), then push. If `ttp push --detach` was refused outside a run (review lane file): run it from
  the model run, where runs/<id>/ponytail.json can be copied from runs/4902.
