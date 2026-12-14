# Task 1876: LightX2V v1.3 forward 1 on a device, per block, against the authors' fp32 and bf16

Run 7313 started 02:31 PST 12-14. Order: message id 5771 (02:16 PST), ledger o928, due 04:15 PST.
no_push: measurement and notes only.

## State at 02:48 PST

Done:
- DUE note posted 02:36 PST.
- Read what task 1825 kept: no per-block rows, only `forwardNN.pt` per forward (25.6 MB each),
  the three noise files, `text-state.pt`, final latents. Fold arm:
  `/home/smarton/fasth3/data/fold-check/read/out-rest/`; fp32 arm: `/home/smarton/fasth3/data/t1740/lx107/`.
  So step 4b (whole forward 1 with per-block dumps, fp32 and bf16) is needed.
- Folders: `tt-project/t1876/` (kit, notes), `/home/smarton/fasth3/data/lightx2v-block-read/` (data, empty).
- Change ledger: #10314 yyz2-d26u08 `/home/smarton/fasth3-t1876`, #10315 yyz2-d30u08
  `/mnt/raid/smarton/fasth3-t1876`, both end 12-17 02:45 PST.

Box reason line: yyz2-d30u08, because the LightX2V weights and the tree of bd5ff4ccf50e are there;
yyz2-d35u02 is out while the serving project's worker runs there; yyz2-c21u08 had chip faults tonight.
Picker line (read 02:41 PST): `yyz2-c21u08`. Not used: no broker record seen of its reset and check
after the chip 6 fault, and the weights are not confirmed there.

## Case (task 1825)

hedgehog ex4 start picture, seed 44, 107 frames, 1344x768, LightX2V v1.3 adapter
`minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors` (rank 128, alpha 8.0), video shift 6.0,
audio shift 3.0, sigma of forward 1 = 1.0 (video and audio). Noise: condition [1,24,1,48,84],
video [1,24,32,48,84], audio [356,32]. Prompt: cases.json key ex4, field video_prompt.

## Findings that change the plan

- The copy lane between boxes runs about 1 MB/s. The 62 GB base transformer cannot go to
  yyz2-d26u08 by `ttp copy` (17 h): it is fetched there from the public repo with no token, as
  task 1841's `upd26-1841.sh` did, sha256 against `/home/smarton/models/minimax-h3/SHA256SUMS`.
  This replaces the spec's `ttp copy rsync` route for that one file set. Adapter (1.4 GB) and
  inputs go by `ttp copy`.
- Full per-block dumps (about 1 GB a block in fp32) cannot cross boxes: each side keeps full dumps
  locally and writes a fixed row subset per point (video row k where k % 136 == 0, audio k % 4 == 0,
  text k % 8 == 0; the velocity in full). Block rows of the table are read on that subset.
- yyz2-d26u08 runs task 1841's render on CPUs 8-31 (24 threads, for many more hours). Free cores:
  0-7 with siblings 32-39. fp32 run: `taskset -c 0-7,32-39`, 16 threads. bf16 run: `taskset -c 40-55`,
  16 threads (siblings of 1841's cores: slows that render somewhat). Both nice 19.

## Plan

1. Authors' side on yyz2-d26u08 (subagent): fetch, recorder from `t1740/fold/ref1770.py` arm r3
   without `--fold-device` (the authors' fp32, adapter unmerged), a bf16-transformer option,
   stop after forward 1, per-block dumps, subset writer, block 0 input package for the fed arm.
2. Device side (this run): `drive1876.py`, `devjob1876.sh`, `send1876.sh` from task 1843's kit and
   task 1857's LightX2V driver; stage to `/mnt/raid/smarton/fasth3-t1876`; send through the broker
   (`-t 600 --preemptable`), tree `tree-bd5ff4ccf50e`, build `build-a29b7b89691c`.
3. RULE.txt before any compare; table; RESULT.md; notes FIRST and ROWS; note to ltx-rt-mac.

## Exact next step

Launch the authors'-side subagent; write and stage the device kit; send the forward-1 dump job.
