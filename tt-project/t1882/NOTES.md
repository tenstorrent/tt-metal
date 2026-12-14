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

## State 04:04 PST 12-14 (after the 5th compaction)

- Kit staged and checked on yyz2-d30u08 under /mnt/raid/smarton/fasth3-d30u08/t1882/ (ledger entry 10359, ends
  2026-12-21): drive1882.py (sha256 610210d7204563f47e3d1710f7ba883dc60f3c465a6b7476dd2e0fd3745c77eb), job1882.sh
  (sha256 bd8406e30b1c133e2fcdbcd28c513d4431804a026741593cda0d67b782242031), r1882.sh, watch.sh, cases1882.json,
  job.env, tasks/nvsched-bd5ff4ccf50e-a29b7b89691c.env. Copies of all in tt-project/t1882/box/.
- Tree run: /mnt/raid/smarton/fasth3-d30u08/t1847/tree-bd5ff4ccf50e (COMMIT bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae),
  build a29b7b89691c. origin/ltx-rt is one commit later (cfce12888e58, only the Flash 4-forward sheet-job path).
- Chain launched 04:03 PST: `ttp detach chain1882 ... -- bash tt-project/t1882/chain1882.sh` (pid 1865136), log
  tt-project/state/runs/7337/chain1882.log, rc file .../chain1882.rc. Order: atext, btext, ctext, bfl, afl. A job that
  ends rc 7 or 75 is sent again as <name>b, then <name>c. Labels: t1882at-served, t1882bt-served, t1882ct-served,
  t1882bf-served, t1882af-served. Outputs on the box: t1882/out/<label>/ (mp4, json records, noise/), job logs
  t1882/jobs/<name>.log|.rc|.clk|.clips and t1882/jobs/<name>/flash.log.
- Plans: warm arm clip `w<scene>s-n243-f<N>-<mode>-s42-d0[-r]`, then per seed 42-44 the dense twin `-d<N-1>[-r]` and the
  arm `-d0[-r]`. C's twin is 4 dense forwards with the two-thirds first forward; the plain 4-step dense reference is
  B's twin (same box).
- Box choice: yyz2-d30u08 (weights, tree and kit are there). yyz2-c21u08: see below.

### Next steps

1. RULE.txt under /home/smarton/fasth3/private/flash-sol/nvidia-schedule/ before any clip is opened.
2. `ttp obligation progress o930`.
3. When atext ends: in jobs/atext/flash.log check `T1736 sol request ... dense blocks [0, 1, 45, 46] (tree asked 2)`,
   `T1882 forward:` lines, `T1882 edge ... ok=True`, `T1762 tail ... ok=True`, the tree's `attention: Sol-Attn` line
   (sink), the broker record's `pre-job:` line, jobs/atext.clk and .clips (load, chip clock). Then seconds and the
   `FIRST flash nvidia sched:` note.
4. Fetch clips, records, noise to /home/smarton/fasth3/data/flash-sol/nvidia-schedule/ (timeout on each copy);
   reads on blx04 through fasth3-cpu; table and pairs under /home/smarton/fasth3/private/flash-sol/nvidia-schedule/.
5. One `ROWS flash nvidia sched:` note per arm, each also `ttp note --reply e507442db34a726d`.
6. If the chain still runs near 05:03 PST or the 8th compaction: hand off `waiting`, retry_when
   `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7337/chain1882.rc`.

## State at 04:19 PST 12-14 (run 7337, after the 7th compaction)

- Chain `chain1882.sh` (detached, log `tt-project/state/runs/7337/chain1882.log`, rc file `chain1882.rc` beside it):
  atext broker job 158 (04:04-04:08 PST, rc 0, 162 s), btext job 160 (rc 0, 154 s), ctext job 162 (rc 0, 153 s),
  bfl job 164 sent 04:16:53 PST, afl follows. Box yyz2-d30u08 for every job (yyz2-c21u08 not used: another owner's
  job ran there, tree and kit not staged, a twin-match clip would cost more than the two jobs it could take).
- A text proof lines (box `t1882/jobs/atext/flash.log`): `T1736 sol request: tau 1.25, 47 blocks, dense blocks
  [0, 1, 45, 46]` x7; `T1882 forward: dense=False, 4 of 47 blocks hold no request: [0, 1, 45, 46]` x16;
  `T1882 edge ... sparse forwards 4 ... ok=True` on arm clips, `sparse forwards 0` on twins; `T1762 tail ... dense
  flags [True, True, False, False, False, False]`; `attention: Sol-Attn (tau 1.25, dense steps 2, dense layers 2,
  ... sink 910)`. Rows of A text are not clean: load 9.45 at the clips (gate did not get under 8), chip clock rose
  from 32x800 at the start to 1206-1350 MHz.
- RULE.txt written 04:08 PST before any clip was opened: `/home/smarton/fasth3/private/flash-sol/nvidia-schedule/RULE.txt`.
- Fetch: `fetch1882.sh` detached (log `tt-project/state/runs/7337/fetch1882.log`, rc `fetch1882.rc`): records, job
  logs, box sha256 list (`box-sha256.txt`) and raw clips to `/home/smarton/fasth3/data/flash-sol/nvidia-schedule/
  <label>/` (labels t1882at-served, t1882bt-served, t1882ct-served, t1882bf-served, t1882af-served). The route is slow.
- Next: seconds rows from `<label>/results.jsonl` (arm `-d0` beside twin `-d5` / `-d3`); check B and C proof lines
  (B: lift4=True, flags [True, True, False, False]; C: count_lowres=1); `pre-job:` lines in
  `/var/log/tt-device-broker/2026-12-14_*_<id>.log` on the box; FIRST note; crf 23 encodes and the reads (RULE.txt
  names every tool); ROWS notes per arm, each also `ttp note --reply e507442db34a726d`; result.json.
