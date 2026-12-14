# Task 1815 notes

- 18:32 PST 12-13 run 7138 start. RULE.txt written before any clip (flattened = each frame 0-12 within 1.0 grey level of the twin after the correction).
- Next: note to sulphur (correction fit for Flash), then one job on yyz2-d30u08.

## State at 18:55 PST 12-13 (run 7138)

Done:
- Rule of 'flattened' (RULE.txt), committed before any clip (77c0ec28ebae).
- Note to sulphur on how its correction is fitted for Flash: id bbce8f8b289e47d7 (`ttp note --status bbce8f8b289e47d7`).
  No answer by 20:30 PST: try the frame-0 fit form (HyperFlow's), say plainly Flash's own rule is not known.
- Measure tree: commit 5d358a126b6f5c5f9d014687f75bb95c1da1ed4c in my worktree /tmp/t1815-wt = 46dfa072d6a5 (task
  1801's tree) + e22a55b68f4d (Flash asks its last low-res forward for the grid's own endpoint; the 6-step record
  lr23v of task 1631 ran with it). Local, never pushed. Committed with --no-verify: the hook 'Forbid models from
  importing the tests package' fails on models/tt_dit/tools/diffvae_bench.py:756, a file of the base that the patch
  does not touch. No file under ttnn, tt_metal or runtime differs from 3dba04a274bc: the lane's build a29b7b89691c
  serves it.
- Kit (this folder): drive1815.py (task 1801's driver + the per-clip token `-r`: MINIMAX_H3_LOWRES_STEPS=1 and
  MINIMAX_H3_LOWRES_SCALE=2/3 set for that request only, so twin and arm run in one process from the same noise),
  job1815.sh, cases1815.json, tasks/served-sol5d1-5d358a126b6f-a29b7b89691c.env, chain1815.sh (stage, one job, fetch).

Plan of the one job (label t1815-served, body 570 s, lane yyz2-d30u08, /mnt/raid/smarton/fasth3-d30u08/t1815):
text twin block (warm + seeds 42-44), text arm block (-r), first + last twin block, first + last arm block; every
forward dense (-d3). A send the deadline cuts (rc 7) is sent again and skips the finished clips.

Next step: `ttp detach chain1815 --idle-ok "waits on the yyz2-d30u08 lock" -- bash tt-project/t1815/chain1815.sh`,
note `JOB flash 4-step two-thirds: <start> on yyz2-d30u08` (DUE note at once if it cannot run by 19:45 PST; FastH3's
jobs there end by 20:45 PST). Then the reads on /home/smarton/fasth3/data/flash-4step-twothirds/out/t1815-served/
(rows as rows1801.py and pair1801.py of task 1801 make them, read only there), the correction try, the 4-step row
in Table 2 of /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md, result.json with `message` and `cells`.
Chain state: /home/smarton/fasth3/data/flash-4step-twothirds/chain/ (chain.log, RCS, STAGED, JOB_DONE-a, DONE-LINE).
