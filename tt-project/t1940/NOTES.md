# Task 1940 notes (ErosMax fast against the authors' code on CPU, Momo case, order of message id 6390)

## State at 16:35 PST 12-15 (run 7720)
- Read: task 1936's HANDOVER.md (device kit, keys, wraps for latent saves), the ComfyUI CPU rig of tasks
  1125/1342/1495 (ref1495.py recipe driver, xdec1342.py decode of device rows, job1495.sh box staging).
- Boxes: yyz2-c21u08 answers (229 G free on /mnt/raid, raw low-step file gone, leaf there); yyz2-c31u02 answers
  (load 59 at 16:30 PST: task 1895's ref-ex5-s45 render and test6367 arms, push checks; 203 G free, 445 G RAM free).
- Nothing staged yet on either box. First note sent 16:30 PST.

## Plan
1. c21u08: fetch raw v1t (`ssh yyz2-c21u08 /mnt/raid/smarton/fasth3-t1936/get1936.sh`, 11 min), stage
   `/mnt/raid/smarton/fasth3-c21u08/t1940` (driver with latent saves), one job: base seed 42 at 243 frames with saves
   (frames sha must start 3ee162098ec44705), then the 5 s twin (121 frames). Remove raw file after the last job.
2. c31u02: stage `/mnt/raid/smarton/fasth3-t1940` (ComfyUI 89f6f3d5, venv, VAE), decode the device's final latents
   (xdec1342.py), export k25, shim.py -> `em4_refvae_s42_cpu.mp4`.
3. c31u02: fast recipe in ComfyUI (ref1495.py adapted: euler, 3 small forwards on the served grid, learned upscale,
   1 full forward from sigma 0.719, the device's noise) at 5 s or 10 s -> `em4_ref_s42_cpu[_5s].mp4`.
4. Bisect or "reference as rough". 5. em4 README entries.

## Open items / housekeeping
- change ledger entries: none yet. box-claim on c31u02: none yet. o948 progress: none yet.

## State 16:40 PST 12-15 (run 7720, after compaction 5)
- Sent: first ROWS note 16:30 PST with times (latents job 17:30, ref decode row 19:00, 5 s twin 17:45, rig up 18:00, recipe rows 22:00 at 5 s / 03:00-05:00 12-16 at 10 s). A slip needs a ROWS note before it passes.
- Ledger: #10871 (yyz2-c21u08: /mnt/raid/smarton/fasth3-c21u08/t1940 + the raw file in /mnt/raid/smarton/fasth3-t1936), #10872 (blx04: /home/smarton/fasth3/data/t1940).
- Raw low-step file fetch on c21u08: detached `t1940-getraw` (started about 16:38 PST), check:
  `tt-project/harness/bin/ttp detach --check --host yyz2-c21u08 --mirror tt-project/state/runs/7720 /mnt/raid/smarton/fasth3-c21u08/t1940/detach/t1940-getraw`
  (file: /mnt/raid/smarton/fasth3-t1936/v1t.safetensors, log get.log beside it, GET_DONE).
- Served pipeline file copy for reading: /home/smarton/fasth3/data/t1940/pipe-ba296.py (tree ba296b215de6).
- Coordinator update 16:34 PST: route blx04 -> Beanfield boxes may flap (no retry loops); when the comparison no longer
  needs them remove task 1936's files on c21u08 with mine (job folder t1936 in the lane folder, leaf
  cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln with its staging folder if 1936's, /mnt/raid/smarton/fasth3-t1936;
  ledger 10859, 10854), after the check of message id 5106 (find -xdev, only own files, no symlink/mount to elsewhere, no process uses it);
  close both entries with the listing; say /mnt/raid free in the hand-off. Never the lane's shared tree, build, venv, models.
- Driver design (not written yet): tt-project/t1940/box/drive1940.py = copy of t1936/box/drive_flash1936.py with
  T1940_FRAMES (243 / 121) and, behind T1940_SAVE=1, a recorder wrap (host tensors of args and returns to ROOT/lat/*.npy + index json) on
  pipeline._decode_video, _learned_upscale, _refine_noise, _denoise_lowres, _denoise_refine and pme.draw_request_latents,
  pme.lowres_noise_rows, pme.lowres_handoff_rows. Frames sha of base seed 42 must stay 3ee162098ec44705.
  Job script: copy of t1936/job1936c.sh -> t1940/job1940c.sh (Q=$T/t1940); stage script copy of stage1936c.sh.
- Next: write driver + job + stage, stage, send job 1 (10 s with saves), then 5 s twin; beside it stage the ComfyUI decode rig on c31u02.
