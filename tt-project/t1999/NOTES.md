# Task 1999: ErosMax on the yyz2-c21u08 broker lane (state file, newest first)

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

## Next steps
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
