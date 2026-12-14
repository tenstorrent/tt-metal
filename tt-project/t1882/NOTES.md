# Task 1882: Flash with NVIDIA's Sol schedule (edge blocks dense), arms A, B, C

State at 03:48 PST 12-14 (run 7337, 3rd compaction):
- Done: DUE note and the note to ltx-rt-mac (reply id e507442db34a726d); reads of the kit (t1847 driver and job
  script, t1868 r1.sh and watch.sh, t1581 edge-block patch); design of the port (below).
- Not yet: driver files, staging on the box, jobs, RULE.txt, reads.

Box: yyz2-d30u08 (weights, tree-bd5ff4ccf50e and build a29b7b89691c are there; kit of task 1847 in
/mnt/raid/smarton/fasth3-d30u08/t1847). Tree run: bd5ff4ccf50e (origin/ltx-rt is cfce12888e58, one commit
later, which touches only the Flash 4-forward sheet-job path).

Design of the port (driver only, no tree change):
- drive1882.py = t1847's drive1847.py plus: T1882_EDGE_LAST=2 keeps the last two blocks dense beside the
  tree's first H3_SOL_DENSE_LAYERS=2 (task 1581's loop); per forward the list of blocks whose attention is
  not armed is logged and recorded; -d0 = arm (forwards 1-2 dense by H3_SOL_DENSE_STEPS=2, the rest sparse),
  -d<forwards-1> = dense twin (H3_SOL_DENSE_JOB=1); for a 4-forward arm clip the Flash rule of commit
  fd342a5f7f68 (4 forwards = all dense) is lifted in the driver; arm C = -d0-r (two-thirds first forward,
  H3_SOL_COUNT_LOWRES=1 so the full-res stage starts at schedule step 1).
- job1882.sh = job1847.sh with the gates for these keys; r1882.sh = t1868's r1.sh; watch.sh copied.
- Cases: text = st1 (243 frames), first + last = kit case `ex4` in mode e with the plain 1215-character prompt
  (not the sheet prompt; message id 5289 holds).
- Jobs in order: A text, B text, C text, B first + last, A first + last; one label, so finished clips are shared.

Next step: write the files in tt-project/t1882/, stage on the box under /mnt/raid/smarton/fasth3-d30u08/t1882,
ledger entry, device-lint, send A text with BROKER_BOX_QUIET=1 (state dir /home/smarton/fasth3/data/t1882/broker).
Write RULE.txt under /home/smarton/fasth3/private/flash-sol/nvidia-schedule/ before any clip is opened.

## State 03:58 PST (after the 4th compaction)
- Done: `drive1882.py` (task 1847's driver + 11 edits marked `task 1882`; compiles). Switch `T1882_EDGE_LAST=2`:
  the request wrapper keeps blocks 0, 1, 45, 46 without a request; per forward a `T1882 forward:` line; per clip
  `T1882 edge <name>: ... ok=True`; 4-forward arm clips lift Flash's all-dense rule (`_LIFT4`); `-r` arm clips set
  `H3_SOL_COUNT_LOWRES=1`.
- Update 03:55 PST (coordinator): bind identities per clip (tree commit, build, sha256 of the driver patch, job keys,
  clip sha256 + sidecar, start-noise hash, block map 0,1,48,49 -> 0,1,45,46 from the log; sink = prefix); keep the
  broker's `pre-job:` line with the seconds rows.
- Next: `job1882.sh` (patched copy of job1847.sh: P=$T/t1882, tree stays $T/t1847/tree-bd5ff4ccf50e, env file
  `tasks/nvsched-bd5ff4ccf50e-a29b7b89691c.env`, swant `1:1|1:1.25|1:2|1:2|1:2`, mark ARM-nvsched, post-checks
  `dense_steps=2, dense_layers=2`, `dense blocks [0, 1, 45, 46]`, `T1882 edge ... ok=True`), `r1882.sh`, watch.sh,
  cases1882.json, job.env; stage under /mnt/raid/smarton/fasth3-d30u08/t1882; ledger entry; device-lint; send
  A text, B text, C text, B first + last, A first + last with BROKER_BOX_QUIET=1 in a detached chain.
- Plans (label t1882nv-served; one warm token per kind, the `-d0` clip):
  A text `wst1s-n243-f6-t-s42-d0,st1s-n243-f6-t-s42-d5,st1s-n243-f6-t-s42-d0,(s43, s44 the same)`;
  B text f4 with `-d3` (4-step dense) and `-d0`; C text the same with `-r`; first + last: scene ex4s, mode e.
- RULE.txt is written before any clip is opened.
