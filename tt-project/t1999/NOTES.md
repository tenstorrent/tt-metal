# Task 1999: ErosMax on the yyz2-c21u08 broker lane (state file, newest first)

## State at 12:35 PST 12-16 (run 8047)

Lane: `/mnt/raid/smarton/fasth3-c21u08` on yyz2-c21u08. Ledger entry 11197 (undo removes the task's additions;
it does not list `DONE-erosmax-leaf` yet: add it if the leaf step runs).

Running, detached: `tt-project/t1999/stage1999.sh all` (pid 2073004), log
`tt-project/state/runs/8047/stage1999.log`, rc `tt-project/state/runs/8047/stage1999.rc`. It does, in order:
1. build: blx04's build of key 91b739f8f40b (serves the ltx-rt tip b8e76868a126) copied to `build-91b739f8f40b`
   with `DONE-build-91b739f8f40b`. The lane's two earlier builds were copied from blx04 the same way.
2. tree: `tree-b8e76868a126` (the tip's models, tests, conftest), equal to task 1991's tree-6fbf5e987789.
3. check: the lane's `bin/build1593.sh check 91b739f8f40b tree-b8e76868a126` (CPU only).
4. weights: sha256 of v1t on blx04 (must be 204b9a5d...476b), room check, v1t copy to
   `models/erosmax-v1/v1t.safetensors`, sha256 on the box, upscaler link (if the lane's file equals blx04's).
Copy minutes land in `/home/smarton/fasth3/data/t1999/minutes.txt`. Rerun of the script resumes (exit 7 = rsync).

Findings so far:
- Step 1 premise: no ErosMax file in the lane and none elsewhere under /mnt/raid (find by name, depth 5).
- The copy route is slow: every rsync goes through `ttp copy`'s bridge lane (1 slot, 2000 KB/s cap, 600 s
  slices, shared with Quad). The build copy grew 34.5 MB in 40 s on the box. v1t (40.2 GB) needs about 5.6 h at
  the cap, more if the lane is shared. Not "minutes".
- Loader: the real `v1t.safetensors` must be on the box (header, curve table, metadata are read even on a cache
  hit) plus the DiT cache leaf `comfy_pruned_v1t_40222982712_resident_adaln` (38.6 GiB, 531 files). The lane's
  READY says another model builds its leaves in its first jobs (`build.env`, T1588_BUILD=1), so the leaf can be
  built on the box instead of copied (stage1999.sh `leaf` copies it; not part of `all`).
- Disk: /mnt/raid free fell 271 GiB (12:15) -> 265 (12:27) -> 257 G (12:31) while this task had written 0.14 G:
  another writer adds GiB per minute. v1t + leaf = 76 GiB would leave about 181 GiB, under the 200 G rule
  (message id 6345; the spec's stop line is 205). stage1999.sh stops with exit 4 before a copy that would leave
  under 205 GiB. Note with my pick posted (remove lane folders of finished FastH3 tasks t924, t1757, t1686,
  t1700 = 20 G, or allow less); with the falling free space that pick no longer reaches 205.
- Twin for the proof: task 1991's blx04 job j1, cell st5 (5 s start picture, recipe l83 = 8 + 3 LCM), seed 42,
  side `off` (switch unset). Kit: `/home/smarton/fasth3/data/t1991/job/` (run1991.sh, drive1991.py, env1991.yaml,
  fasth3_ab.py), exports `clip-/ykeys-/audio-off-s42` and rows in `/home/smarton/fasth3/data/t1991/out/j1/`.
  Inputs `/home/smarton/fasth3/data/t1912/in/home.png`, `prompt.txt`; `data/t1942/job/unset.inc`.

## Next steps
1. When the detach ends (`ttp detach --check .../runs/8047/stage1999.rc`): read the log tail, minutes.txt,
   `data/t1999/sha-blx04.txt`, `sha-box.txt`, free GiB. rc 4 = disk rule, 7 = rsync (start `stage1999.sh all`
   again, detached), 5/6 = read the log.
2. Leaf: only with room (205 GiB left after it) or an update that allows less: build it on the box in the first
   job (the lane's build.env way) or `stage1999.sh leaf` (copy, 5.6 h more on the lane).
3. Proof job through the broker kit: `templates/broker-box/send.sh run yyz2-c21u08 1999 <tag> <=570 <what> --
   bash <script on the box>`; stage `<lane>/t1999/job.env` (TT_METAL_HOME), a run script that mirrors run1991.sh
   with lane paths (B=build-91b739f8f40b, W=tree-b8e76868a126, V=models/erosmax-v1,
   MINIMAX_H3_MODEL_PATH=<lane>/models/minimax-h3, TT_DIT_CACHE_DIR=<lane>/cache/dit), drive1991.py with
   T1991_JOB=j1 cut to st5 / side off, AICLK read inside the job. Before the submit: broker list empty,
   `ttp machines change list yyz2-c21u08`, no HOLD file. Never over 600 s, preemptable.
4. Compare with the twin (byte-equal, or frame PSNR and the first stage that differs), write READY-erosmax in
   the lane, one ErosMax comment line in `tt-project/harness/bin/fasth3-lanes.txt` (temp file + mv, tp-commit),
   post `ROWS erosmax lane c21u08: ...` (proof, copy minutes, free space).
