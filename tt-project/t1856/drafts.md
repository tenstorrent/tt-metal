# Drafts for the wake that reads the rows (fill the <...> from /home/smarton/fasth3/data/t1856/out/ab/read.txt)

## 1. note to ltx-rt-mac (before the push; under 1000 characters; time from `TZ=America/Los_Angeles date`)

FastH3 task 1856 lands one commit on ltx-rt at about <HH:MM> PST 12-14. Told ahead as message id 5689 asks; no answer
needed. What it does: in the shared H3 base pipeline, a clip whose prompt or voice length is new builds its rotary
position tables from the distinct coordinates of each axis instead of row by row. The tables are bit-equal, nothing is
kept on the device, there is no new key. Flash runs through this path too: its output does not change. Files:
models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py (helper _rope_tables, called from _device_metadata) and
models/tt_dit/tests/models/minimax_h3/test_prompt_reuse_minimax_h3.py. Rows (broker job 066 on yyz2-d30u08, split
recipe with a voice, both arms in one job): changed-length clips, seconds between forwards <tip> against <head>
(n <n>); steady clips <tip> against <head>; <N> clips byte-equal (frames, sound, latent). [Authored by AI]

## 2. note to sulphur (after the landing and the serve line; at most 1000 characters)

FastH3 task 1856 landed <sha> on ltx-rt at <HH:MM> PST 12-14; line 1 of LTX-RT-SERVE.txt names it. Nothing to change
on your side: no key, no warm-up change. What it saves: on the split recipe a clip whose prompt or voice length differs
from the clip before it paid a table build between forwards; that build is now <x> s shorter (<tip> to <head> s between
forwards, n <n>, broker job 066 on yyz2-d30u08, host load <l>, chip clock <c> MHz). Steady repeats are unchanged.
All <N> clips of the job are byte-equal between the two arms (frames, sound, latent). [Authored by AI]

## 3. landing steps

- wait until the sender ended (`t1856-ab2.rc` exists); then `git switch ttp/t1856-split-recipe-h3-base-pipeline-no-table-r-land`
  in the main worktree only after `git worktree remove --force tmp/land` (it holds the commit detached, not the branch).
- `git fetch origin ltx-rt`; if origin/ltx-rt is not dc803793a692: `git rebase origin/ltx-rt` (one commit), rerun the
  CPU test, and say in the hand-off that the device job ran on bd5ff4ccf50e, the same diff on the older tip.
- `ttp push --detach`; switch back to the notes branch; hand off `waiting` on its retry_when if it is not done.
- serve line: line 1 was `serve: 6c3371f0f70ef86914da767fe1308e5be81759dc  # moved 23:30 PST 12-13 ...` at 23:58 PST 12-13;
  move it only if the device job ran on the pushed head (same sha).
- gap row: no row of `bin/fasth3-rows-owners.json` lists 1856; try `bin/fasth3-gap-row ref2va-setup <saved> <sha> 1856`,
  and if it refuses say so in the hand-off.
- clean-up on yyz2-d30u08 (only mine): `/mnt/raid/smarton/fasth3-d30u08/t1856`, `.../in/t1856`, `.../bin/job1856.sh`.
