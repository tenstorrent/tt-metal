# Task 1999: ErosMax on the yyz2-c21u08 broker lane (state file, newest first)

## State at 15:33 PST 12-16 (run 8148): READY, nothing left

- Proof passed: p1 = broker job 322 (15:17-15:20 PST, 190 s, rc 0, load 23.5 s), cell st5 side off, web default 8 small + 3 full
  LCM, 124 frames 1344x768, seed 42, tree b8e76868a126. `cmp.txt` (/home/smarton/fasth3/data/t1999/): 3 of 3 clips equal,
  byte for byte, in frames and sound to blx04 job 145 of task 1991 (hashes 9a9d0d503c64c6ea, c3b71bc7778a76bb,
  b8a1b2e45be73bd8); ykeys-st5-off-s42.npy and audio-st5-off-s42.npy equal. Timed clip 6.274 s (denoise 5.134 s) against
  6.406 s on blx04, at host load1 8.3, AICLK 1350 MHz: not a timing row. First clip 135.9 s (kernels and traces compiled).
- READY-erosmax written in the lane at 15:28 PST (sha256 09e0174377d0..., 4455 bytes); copy: tt-project/t1999/READY-erosmax.
- Lanes list: three comment lines under the yyz2-c21u08 line of tt-project/harness/bin/fasth3-lanes.txt, harness commit
  b9959c26 (the harness is its own repository: tp-commit refuses its paths, so a plain commit of that one path).
- Ledger: entry 11197 text updated (leaf, kernel cache, READY-erosmax; undo unchanged); entry 11202 as it was.
- Box hours: both jobs were recorded by the chain (184 s and 190 s).
- ROWS note posted at 15:32 PST. Free on /mnt/raid: 219700211712 bytes (204.6 GiB) at 15:28 PST; it fell about 0.2 GiB in
  3 minutes from other tasks' job output (t2003, t2010). The floor is 200 G.
- Not mine, seen on the way: bin/tests/test_fasth3_blx04_last_resort.py::test_passes fails (rc 75) while a FastH3 task has
  a promised time on record: the gate's `due check` reads live records the test does not replace (today: task 1971's
  promise of 14:20). The gate does not read the lanes list (it only names it in messages), and its one output line names
  that promise, so the comment lines are not the cause.
- Nothing runs for this task: no detached job, no broker job, no fetch.

## State at 15:17 PST 12-16 (run 8139): leaf written, proof chain runs detached

- Build job b1 = broker job 319: true rc 7 as planned, 184 s, load 167.69 s, `leaf written, left-over staging folders 0`,
  leaf 39543 MiB in 531 files, /mnt/raid 206 GiB free after it (221235269632 bytes at 15:14 PST). Post-job health
  gate: all 32 chips, no reset.
- The leaf proper is ONE FOLDER BELOW the name the scripts used:
  `cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16`, staged as
  `.TP4_0_SP8_1_mesh4x8_bf16.staging-<pid>-<hex>` beside it. run1999.sh (`leafok`, `stag`) and chain1999.sh fixed
  for that; run1999.sh on the box and in the kit copy has sha256 f0c202ca4bae1d2d... . Proof start needs 202 GiB
  free (was 203), the watcher still stops under 201.
- Proof: `ttp detach chain` in run 8139 runs `tt-project/t1999/chain1999.sh <b1.rc>`: pre-check of the box before
  each submit, p1 (p2, p3 while true rc 7) through send.sh, copy of `<lane>/t1999/out/j1/` to
  `/home/smarton/fasth3/data/t1999/out/j1/`, then cmp1999.py into `/home/smarton/fasth3/data/t1999/cmp.txt`.
  Steps: `/home/smarton/fasth3/data/t1999/chain.state`; per job `chain-p<N>.log` there; rc file
  `tt-project/state/runs/8139/chain.rc` (0 compared, 7 three jobs not enough, 75 nothing sent, 6 failed).
  A relaunch of the chain adopts sent jobs (send.sh's .job files) and skips collected ones (.rec).
- After the chain: read cmp.txt (`equal clips: N of 3`), write `<lane>/READY-erosmax`, one ErosMax comment line in
  `tt-project/harness/bin/fasth3-lanes.txt`, `ttp machines change edit 11197` (leaf there, kernel cache additions,
  READY-erosmax), the note `ROWS erosmax lane c21u08: ...`, tp-commit, result.json.
## State at 15:20 PST 12-16 (run 8139, attempt 2): room is there, build job b1 sent

- 15:07 PST read (one ssh): /mnt/raid 262408912896 bytes free (244.4 GiB), no HOLD file, broker idle (hold of 13:42
  ended 13:45 PST "device RECOVERED", job 317 completed 15:00 PST exit 0), 32 chips in /sys/class/tenstorrent, all
  at 800 MHz. Task 2013 made the room (ended 15:03 PST). Coordinator's 15:07 PST word: go on.
- run1999.sh got a disk guard (sha256 3110d58da950...; staged on the box, kit copy updated): no start under 242 GiB
  free for the build (203 for the proof), and a watcher that stops the run and removes the leaf's staging folder
  when free space falls under 201 GiB. Collect-only check on the box passed (1 test collected).
- Build job: `ttp detach b1` in run 8139 (send.sh run ... b1 570 ... run1999.sh 570 b1 build); log
  `tt-project/state/runs/8139/b1.log`, broker state `tt-project/t1999/broker/b1.*`. True rc 7 = as planned.
- Build key of origin/ltx-rt tip 1fc7ecd1a7bc is still 91b739f8f40b: the lane's build serves it; the proof
  stays on tree b8e76868a126 because the twin (task 1991, blx04 job 145) was rendered on it and the later tip
  changes the web default's sound (second-pass sound fix, c24324150f4f).
- Next: proof job p1 (p2, p3 on rc 7), copy rows + exports back, cmp1999.py, READY-erosmax, lanes comment line,
  ledger edits, the note `ROWS erosmax lane c21u08`.

## State at 13:44 PST 12-16 (run 8092, attempt 2): the removal is task 2013's; this task waits for 244 GiB; the route to the box is down

Coordinator's words: 13:26 PST, make room (option a) to 244 GiB free (205 GiB line + the 38.6 GiB leaf);
13:40 PST, the removal is a task of its own (task 2013, queued at 13:43 PST):
this task removes none of the listed folders. What stays mine:
- free space under 203 GiB at a wake: remove the staged v1t first (`<lane>/models/erosmax-v1/v1t.safetensors`
  and `<lane>/DONE-v1t`; re-fetch with `<lane>/t1999/fetch.sh` in 210 s; edit ledger 11197);
- df at 244 GiB or more: step 4 (build job b1, proof job p1, compare, READY-erosmax, lanes comment line,
  ledger edits, the note `ROWS erosmax lane c21u08`), as in the 13:18 PST section's next steps 1-4;
- task 2013's note `ROWS room c21u08` says 244 GiB cannot be reached: option (c): remove the staged v1t and
  the upscaler copy, write NOT READY with the numbers, end. Never under 200 G (message id 6345).

This run changed nothing on the box: ssh failed four times (13:36, 13:37, 13:40, 13:43 PST) with
`ssh: connect to host 127.0.0.1 port 2244: Connection refused` / `route (bridge or tunnel) down: the
loopback forward refused the connection`. Task 1939's notes have the route down since about 13:32 PST.
Last reading before that: 208 GiB free at 13:29 PST, v1t staged (`/home/smarton/fasth3/data/t1999/room.txt`).

The wait: `tt-project/t1999/room1999.sh` (exit 0 on ROOM, on LOW, or on ENDED = task 2013 ended with the
room still missing; 255 while ssh fails; 1 otherwise).

Written before the 13:40 PST word and unused by this task; task 2013 may take them (all in this folder):
- `room-run.sh check <paths>`: read-only, two ssh calls: task 1937's message-5106 check (`CHK` lines) and
  `named1999.sh` (`DF`, `V1T`, `HOLDFILE`, `STAGING`; per path `NAMED`: env files and scripts outside the
  folder that name it, command lines that name it, age of its newest file, its small result files; for
  `out`, `tmp`, `cpu*` the children with size and age).
- `room-run.sh keep <path>`: copies a folder's rows, logs and notes (under 4 MiB each) to
  `/home/smarton/fasth3/data/t1999/kept/<folder>/`.
- `room-run.sh rm <tag> 244 <paths>`: `rm1999.sh` on the box: stops once df shows the target, checks each
  path again (not ours, mounts, open, named by a process, written in the last 30 min) and refuses its keep
  list (tasks 1895, 1847, 1841, 1936, 1939, 1758, 1999, 2001, 2003, 2010, 2011, builds a29b7b89691c and
  91b739f8f40b, trees a29b7b89691c, bd5ff4ccf50e, b8e76868a126, cache, models, venv, tmp, jobs, quiet,
  fasth3-t1895, fasth3-t1792, fasth3-checks, fasth3-score). None of the three has run on the box yet.

What the local read settled (for the removal):
- `build-a29b7b89691c` must STAY: open task 1895 runs on it (`tt-project/t1895/stage1895c.sh` line 10).
- Tasks 924, 1757, 1686, 1712, 1700, 1917, 1739 and 1694 are all done.
- Candidates without that build (MiB at 13:04 PST): t924 6199, `out` 5418, t1757 5296 (hard-link trees: may
  free less), t1686 3945, t1712 3853, cpu1917 3353, t1700 2305, build-f1d42f712847 1747, t1823 862, t1693
  652, ten older tree-* folders (about 264 each). About 34 GiB: from 208 GiB that may fall short of 244.

## State at 13:18 PST 12-16 (run 8076, attempt 2): still not READY, waiting for room on /mnt/raid

Attempt 1's question (may the leaf be written) came back with no answer; this run sent no device
job, removed nothing and changed nothing on the box (read-only ssh only).

- Free on /mnt/raid: 231.65 GB (215.7 GiB) at 13:04, 226.1 GB (210.6 GiB) at 13:17 PST. The drop is
  FastH3's own running work: `cache/jit` 20046 -> 22490 MiB (a job of task 2003 is on the box) and
  `t1758` (the scorer's folder) 12127 -> 12598 MiB.
- The ErosMax DiT cache leaf is 38.6 GiB (41.4 GB). With it: 172 GiB / 185 GB free. Under the 200 G
  floor (message id 6345) in either unit, so the build job stays unsent (spec: stop with a note).
- Unit: the spec's "272 G free" at 12:04 PST fits decimal GB (274.5 GB = 255.6 GiB before this
  task's staging). Stricter reading is GiB; the probe uses GiB.
- Room needed before the build job: 244 GiB free (205 + 38.6); kernel-cache additions of an ErosMax
  shape were about 2.4 GiB for task 2003's job today, inside the 5 G between stop line and floor.
- Wait: `bash tt-project/t1999/room1999.sh` (retry_when). Exit 0 with `ROOM` = go on with the
  list below. Exit 0 with `LOW` = free under 203 GiB while v1t is staged: remove our own staged
  `models/erosmax-v1/v1t.safetensors` and `DONE-v1t` (37.5 GiB; re-fetched with fetch1999.sh in
  210 s, sha256 204b9a5d...476b), note it on ledger entry 11197's task, hand off waiting again
  (the probe then asks for 282 GiB). Readings: /home/smarton/fasth3/data/t1999/room.txt.

### What a removal task could free (sizes in MiB at 13:04 PST; none removed, none checked beyond size)

Records read: `ttp machines change list yyz2-c21u08 --all`, task 1937's spec (the owner's agent's
clean-up order of message id 6345, classes A-D), ledger 9929 (task 1757 removed 49.9 GB of old
frame files itself, with a kept list).
- Candidates, all of tasks that read `done`: t924 6199 (ledger 8987, ends 12-17 02:59 PST),
  t1757 5296 (ledger 9936; other tasks' trees were hard-link copies of its tree: check link
  counts), t1686 3945 (8827/8861), t1712 3853 (9699, with task 1739's files 9897/9913),
  t1700 2305 (9086): 21.1 GiB together. Then `out` 5418, `cpu1917` 3353, builds
  build-a29b7b89691c 2065 and build-f1d42f712847 1747 if no open task's job.env names them, the
  ten older tree-* folders (about 264 each), t1823 862, t1693 652, t1847 265.
- Keep (in use or kept on purpose): t1758 (scorer; six processes of ours work in it), t2003,
  t1895 and /mnt/raid/smarton/fasth3-t1895 (task 1895's CPU renders), fasth3-t1792 (ledger
  10053/10096), fasth3-checks, fasth3-score, the LightX2V, HyperFlow, Flash and base weights and
  leaves, text_encoder and vae_decoder caches, cache/jit, uv-cache, build-91b739f8f40b,
  tree-b8e76868a126, models/erosmax-v1, t1999.
- Checks before each removal (message 5106's, from ledger 9954): only our files, no link or mount
  leading outside, no process using it; plus task 1937's keep rules (KEEP.txt, results on the
  project host with equal bytes). None found at the top of /mnt/raid/smarton/*/KEEP.txt today.
- 21.1 GiB is not enough in the GiB reading (needs 34 GiB at 13:17 PST and the gap grows while
  our jobs write): the removal task needs `out`, `cpu1917` and the old builds too, or the floor
  has to be read in GB (then 21 GB is short as well: 226.1 - 41.4 = 184.7 GB, needs 20.3 GB plus
  kernel cache), or ErosMax stays off this box.

## State at 13:00 PST 12-16 (run 8047, attempt 1): staged, the leaf waits on the disk word

On the box (lane `/mnt/raid/smarton/fasth3-c21u08`):
- `models/erosmax-v1/v1t.safetensors` 40222982712 bytes, fetched on the box from its public source in 210 s
  (12:46-12:50 PST, sha256 checked by fetch.sh against blx04's 204b9a5d...476b: FETCH_OK). No lane copy needed.
- `build-91b739f8f40b` + `DONE-build-91b739f8f40b` (blx04's build of that key, which serves the ltx-rt tip
  b8e76868a126 of 12:10 PST; copied through the copy lane in 5 min net, about 40 min with its waits),
  `tree-b8e76868a126`.
- The first `all` ended with rc 5 twice: my `ttp lock --cpu $BOX --timeout 300` had the options in the wrong order
  (fixed: `--cpu --timeout 300 $BOX`). `stage1999c` (detached 12:56 PST, rc
  `tt-project/state/runs/8047/stage1999c.rc`) reruns the import check (`DONE-check-91b739f8f40b`) and the sha256 of
  v1t and the upscaler on the box (`data/t1999/sha-box.txt`), then links the upscaler, writes SHA256SUMS, `DONE-v1t`.
- Proof kit in `<lane>/t1999` (local copy `/home/smarton/fasth3/data/t1999/kit`): `job.env`, `job/run1999.sh`
  (tt-project/t1999/run1999.sh), `job/drive1999.py` (= `/home/smarton/fasth3/data/t1991/job/drive1991.py` with line
  146 `sides=Z3` -> `sides=("off",)`; tx5 is skipped by `out/j1/done-tx5`, which run1999.sh touches),
  `job/fasth3_ab.py`, `in/home.png`, `in/prompt.txt` (from `/home/smarton/fasth3/data/t1912/in`).
- Free on /mnt/raid at 12:57 PST: 232505380864 bytes = 216.5 GiB (v1t is in). Load 11.3 / 6.8 / 5.5.

OPEN (disk rule, message id 6345): the ErosMax DiT leaf `cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln`
(38.6 GiB) would leave about 178 GiB, under the 200 G rule (stop line 205). 27 GiB must go first, or a word that
allows it. My pick: FastH3's data of finished tasks on the box (lane folders t924 7 G, t1757 6 G, t1686 4 G,
t1700 3 G, t1712 4 G and `/mnt/raid/smarton/fasth3-t1792` 7.9 G: about 32 G). I removed nothing. No device job sent.

How the leaf gets built (read from origin/ltx-rt and t1593): the stock pipeline builds and writes a missing leaf by
itself during the load (cache.py load_model, create_cache=True), into `.<leaf>.staging-<pid>-<hex>` and renames it:
never a partial leaf, no resume, a killed job leaves the staging folder (run1999.sh build removes left-overs).
The Flash leaf of the same size took 193 s on this box (task 1593, job b1-061140). drive1991.py checks its
deadline only after the load, so `T1991_FIRST_S=9999` makes a build-only job (cut row, exit 7).

Twin rows (task 1991, blx04 job 145, `/home/smarton/fasth3/data/t1991/out/j1/rows.jsonl`, arm st5-off, seed 42):
warm shift 100 sha c3b71bc7778a76bb audio 879599a10859fb34; warm shift 101 b8a1b2e45be73bd8 / 56addf61f20850b4;
timed shift 11 9a9d0d503c64c6ea / 38d114674c065b49. `tt-project/t1999/cmp1999.py <lane out copy>` compares.

## Next steps (after the disk word)
1. Read-only checks: `ssh yyz2-c21u08 df -B1 --output=avail /mnt/raid` (needs 205 GiB + 38.6 GiB = 261.6e9 bytes
   before the build job), `ttp machines change list yyz2-c21u08`, no HOLD file in the lane, DONE-check-91b739f8f40b
   and models/erosmax-v1/DONE-v1t there. Optional CPU-only kit check:
   `ttp lock --cpu --timeout 300 yyz2-c21u08 -- ssh yyz2-c21u08 "bash /mnt/raid/smarton/fasth3-c21u08/t1999/job/run1999.sh 120 chk check"`.
2. Build job: `ttp detach b1 --step none --idle-ok "waits on the c21u08 broker" -- tt-project/harness/templates/broker-box/send.sh
   run yyz2-c21u08 1999 b1 570 "ErosMax leaf build" -- bash /mnt/raid/smarton/fasth3-c21u08/t1999/job/run1999.sh 570 b1 build`
   (true rc 7 = as planned; its last line says leaf written or MISSING and the free space).
3. Proof job(s): the same with tag p1 (p2 on rc 7) and no third argument; rc 0 = the three st5-off clips done.
   Rows `<lane>/t1999/out/j1/rows.jsonl`, exports `clip-/ykeys-/audio-st5-off-s42.*`: copy rows and the two .npy
   back (small) and run cmp1999.py; if hashes differ, the PSNR lines and the first stage that differs.
4. READY-erosmax in the lane (files with sha256, build commit, proof result), one ErosMax line in
   `tt-project/harness/bin/fasth3-lanes.txt` (temp file + mv, tp-commit), ledger entry for the extra paths
   (DONE-check-91b739f8f40b, tmp/check-*, leaves a first job writes, cache/jit additions), the note
   `ROWS erosmax lane c21u08: ...` (proof, fetch 4 min + build copy 5 min, free space).

## State at 12:43 PST 12-16 (run 8047)

Lane: `/mnt/raid/smarton/fasth3-c21u08` on yyz2-c21u08. Ledger entry 11197 (undo removes the task's additions;
it does not list `DONE-erosmax-leaf`, `DONE-check-91b739f8f40b`, `tmp/check-91b739f8f40b`: add them when they exist).

Running, detached since 12:42 PST: `tt-project/t1999/stage1999.sh all`, log
`tt-project/state/runs/8047/stage1999b.log`, rc `tt-project/state/runs/8047/stage1999b.rc`
(`ttp detach --check <rc>`). The first detach (stage1999.log, rc 143) was stopped by me at 12:41 PST to change the
v1t route; its build copy resumes in the new one. `all` runs two parts side by side:
- build + tree + check: blx04's build of key 91b739f8f40b (serves the ltx-rt tip b8e76868a126) copied to
  `build-91b739f8f40b` with `DONE-build-91b739f8f40b` (the lane's two earlier builds were copied the same way),
  `tree-b8e76868a126` (the tip's models, tests, conftest; equal to task 1991's tree-6fbf5e987789), then the
  lane's `bin/build1593.sh check 91b739f8f40b tree-b8e76868a126` (CPU only). Log line `BT_DONE`.
- weights: sha256 of v1t and the upscaler on blx04 (`data/t1999/sha-blx04.txt`, must be 204b9a5d...476b), room
  check, then v1t FETCHED ON THE BOX from its public source (`tt-project/t1999/fetch1999.sh`, staged as
  `<lane>/t1999/fetch.sh`; log `<lane>/t1999/fetch.log`, rc `<lane>/t1999/fetch.rc`; it goes on by itself if
  the blx04 side dies; progress line in `data/t1999/fetch-progress.txt`), sha256 on the box
  (`data/t1999/sha-box.txt`), upscaler link, `models/erosmax-v1/SHA256SUMS` and `DONE-v1t`. Log line
  `WEIGHTS_DONE`. If the fetch fails it falls back to the copy lane (`stage1999.sh weights-lane` does only that).
The last log line is `ALL_END build+tree+check rc <r1>, weights rc <r2>`. Minutes: `data/t1999/minutes.txt`.
Exit 4 = disk rule, 5 = ssh or box step, 6 = blx04 input, 7 = rsync (start `stage1999.sh all` again, detached).

Findings so far:
- Step 1 premise: no ErosMax file in the lane and none elsewhere under /mnt/raid (find by name, depth 5).
- The copy route is slow: every rsync goes through `ttp copy`'s bridge lane (1 slot, 2000 KB/s cap, 10 min
  turns, shared with Quad). The build copy reached 181 MB in 14 min. v1t (40.2 GB) would need 5.6 h or more.
- v1t is a public file: TenStrip/10Eros-Max on Hugging Face, `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors`
  (task 807). Checked from the box at 12:40 PST with no token: HTTP 302, x-linked-size 40222982712,
  x-linked-etag 204b9a5d...476b = blx04's SHA256SUMS line. The lane's earlier weights were fetched the same way
  (t1593 box1593.sh fetch: own HF_HOME, implicit token off, nice 19, cores 8-15).
- Loader: the real `v1t.safetensors` must be on the box (header, curve table, metadata are read even on a cache
  hit) plus the DiT cache leaf `comfy_pruned_v1t_40222982712_resident_adaln` (38.6 GiB, 531 files). The lane's
  READY says another model builds its leaves in its first jobs (`build.env`, T1588_BUILD=1), so the leaf can be
  built on the box instead of copied (`stage1999.sh leaf` copies it: 5.6 h on the lane; not part of `all`).
- Disk: /mnt/raid free 256.3 GiB at 12:36 and 12:41 PST (271 at 12:15: another writer took 15 GiB). v1t
  (37.5 GiB) leaves about 219 GiB: allowed. The leaf (38.6 GiB) would then leave about 180 GiB: under the 200 G
  rule (message id 6345; the stop line is 205). OPEN, the coordinator's word: free FastH3's data of finished
  tasks on the box (lane folders t924 7 G, t1757 6 G, t1686 4 G, t1700 3 G, t1712 4 G and
  `/mnt/raid/smarton/fasth3-t1792` 7.9 G: about 32 G, gives about 212 GiB with the leaf) or allow the leaf to
  leave about 180 GiB. I removed nothing.
- Twin for the proof: task 1991's blx04 job j1, cell st5 (5 s start picture, recipe l83 = 8 + 3 LCM), seed 42,
  side `off` (switch unset). Kit: `/home/smarton/fasth3/data/t1991/job/` (run1991.sh, drive1991.py, env1991.yaml,
  fasth3_ab.py), exports `clip-/ykeys-/audio-off-s42` and rows in `/home/smarton/fasth3/data/t1991/out/j1/`.
  Inputs `/home/smarton/fasth3/data/t1912/in/home.png`, `prompt.txt`; `data/t1942/job/unset.inc`.

## Next steps as of 12:43 PST (replaced by the list above)
1. When the detach ends: read the tail of stage1999b.log (`ALL_END`), minutes.txt, sha-blx04.txt, sha-box.txt,
   free GiB (`ssh yyz2-c21u08 df -B1 --output=avail /mnt/raid`).
2. Leaf: only with room (205 GiB left after it) or an update that allows less. Read the lane's READY in full
   (the build.env line) and `tt-project/t1593/job1593.sh` narrowly; build the leaf on the box in the first
   device jobs (each under 600 s, preemptable, through the broker kit). No room and no word: hand off `blocked`
   with the one disk question and the pick above; the lane is then "not READY: disk rule", the cell not run.
3. Proof job through the broker kit: `templates/broker-box/send.sh run yyz2-c21u08 1999 <tag> <=570 <what> --
   bash <script on the box>`; stage `<lane>/t1999/job.env` (TT_METAL_HOME), a run script that mirrors run1991.sh
   with lane paths (B=build-91b739f8f40b, W=tree-b8e76868a126, V=models/erosmax-v1,
   MINIMAX_H3_MODEL_PATH=<lane>/models/minimax-h3, TT_DIT_CACHE_DIR=<lane>/cache/dit, TT_METAL_CACHE=<lane>/cache/jit),
   drive1991.py with T1991_JOB=j1 cut to st5 / side off, AICLK read inside the job. Before the submit: broker
   list, `ttp machines change list yyz2-c21u08`, no HOLD file. Never over 600 s, preemptable.
4. Compare with the twin (byte-equal, or frame PSNR and the first stage that differs), write READY-erosmax in
   the lane, one ErosMax comment line in `tt-project/harness/bin/fasth3-lanes.txt` (temp file + mv, tp-commit),
   post `ROWS erosmax lane c21u08: ...` (proof, copy and fetch minutes, free space).
