# Task 1999: ErosMax on the yyz2-c21u08 broker lane (state file, newest first)

## State at 13:00 PST 12-16 (run 8047): staged, the leaf waits on the disk word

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
