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
