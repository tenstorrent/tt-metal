# Task 1517 notes (Flash seed 42: device arms sway, float32 CPU reference holds)

## State (run 5643, 12-08 10:00 EST)
- Read-in done. No device job sent yet (0 of 3).
- Step 3a started for forward 0 (its input is the start noise, the same on every side): detached `cpu1517`
  (pid 2692526, 09:58 EST), `fasth3-cpu` with 8 threads on blx04 CPUs 16-23, rig `t1517/ref1517.py` (copy of
  t1446/ref1446.py with `--transformer-dtype bfloat16`), launcher `t1517/cpu1517.sh 0`. Output:
  `/home/smarton/fasth3/data/t1517/bf16-f0/forward00.pt` and `run.log`. Done marker: run 5643's `cpu1517.rc` (0 = the
  forward is on disk).

## Facts found
- The authors' own runs use bfloat16: `src/hyperflow_h3_flash/pipeline.py:294` (components), `:303-308` (transformer,
  `torch_dtype=torch.bfloat16`), `README.md:152`; repo Video-Rebirth/hyperflow-h3-flash at dc67ea77de77
  (local: /home/smarton/fasth3/data/t1446/src-gh-flash/repo). Task 1446's reference forced float32
  (`t1446/ref1446.py:253`, `:358-359`).
- Reference per-forward files: /home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42/forward00..05.pt
  (`x`, `xa` = input of forward N; `v`, `va` = its velocity; float32; x is (1,33264,96), rows 0..1007 the start picture).
- Arm O's seed-42 clip (blx04 job 691): /home/smarton/fasth3/data/t1445/out/flasho3/ (rows.npy = final latent).
- Arm O already sets each accuracy switch the port has (t1445/runp1445.sh, label flasho*). No switch exists for: the
  to_out/ff2/adaLN matmuls (HiFi2), the attention kernel's fp32 accumulation, bf16 state on the device.
- Lane yyz2-d35u08: gate1467.sh said "not yet" at 09:45 EST (tt-buddy's list: reachable False). Task 1486 runs timing
  jobs there.

## Next steps
1. Device dump of arm O, seed 42 (cell dump-O): own driver copy that wraps MiniMaxH3Transformer3DModel.forward and saves
   input and velocity of each forward; plan `wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42`. Lane yyz2-d35u08 through
   `t1467/start1467.sh own <tag> 570 t1517/<script>`; if taken for over 30 min, blx04 with own blx04-submit.sh (600 s).
2. Compare per forward with the reference (cell first-parting-forward): cosine and PSNR of x_i and v_i.
3. Read `bf16-f0/forward00.pt` against the reference's forward00.pt `v` (cell bf16-cpu-forward) and against the device's v_0.
4. Cell accurate-defaults: arm O's switches named; a job only if something beyond arm O can be set.

## State at 10:01 EST (after the 4th compaction)
- cpu1517 (bf16 CPU forward 0, blx04, 8 threads) runs: /home/smarton/fasth3/data/t1517/bf16-f0/, rc file $TTP_RUN_DIR/cpu1517.rc
  (run 5643). When forward00.pt is there: compare its v/va with ref forward00.pt (rows [1008:], audio).
- Authors' own number format: torch.bfloat16 (pipeline.py:123, :294, :306; README.md:152 at dc67ea77de77). Our
  reference of task 1446 forced float32 (tt-project/t1446/ref1446.py:253, :358-359).
- Lane: yyz2-d35u08 gate said "not yet" at 09:42 and 09:57 EST; at 10:00 EST tt-buddy's list reads free with a broker.
  blx04: broker up, device not held; arm O's build, tree and caches are intact under /home/smarton/fasth3/data/t1445/port/.
- Dump plan: driver copy of tt-project/t1445/drive_port1445.py that wraps MiniMaxH3Transformer3DModel.forward
  (keyword inputs video_1BVC, audio_1BAC; returns (video, audio)) and saves per forward x, v, xa, va as npy for the
  non-warm clip. 0 of 3 device jobs used.
- Next: write drive_dump1517.py + run1517.sh (+ submit/chain), check mode, lint, submit one job, hand off waiting.

## State at 10:06 EST (run 5643, after the 5th compaction)
- Lane: yyz2-d35u08 has been held by task 1486's timing chain (chain1486) since 09:42 EST by the gate and since 10:00 EST by the
  lock; the dump goes to blx04 through its broker (arm O's own head 10155687b2b4, warm caches, same build as job 691).
- Files of the dump job (0 of 3 device jobs used so far):
  - `drive_dump1517.py`: task 1445's port driver plus a hook on `MiniMaxH3Transformer3DModel.forward` that keeps, per forward
    of a measured clip, the rows before the forward (`fNN-x.npy`, `fNN-xa.npy`) and the raw velocity (`fNN-v.npy`, `fNN-va.npy`)
    under `/home/smarton/fasth3/data/t1517/out/<label>/fwd/<clip>/` (float32; video rows [:32256] are the reference's rows
    [1008:], audio rows [:356]).
  - `run1517.sh`: task 1445's job script with that driver, output in `/home/smarton/fasth3/data/t1517/out/<label>`.
  - `blx04-submit.sh`: the template, names only. `chain1517.sh <name> <label> <plan> [max jobs]`: one broker job (TIMEOUT 450,
    budget 400), a second only on exit 7.
  - Input check passed: `run1517.sh 10155687b2b4... flasho1517 check wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42 -`.
- Launch: `ttp detach dump1517 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1517/chain1517.sh dump1517 flasho1517 wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42`
- The dump job's `flashO-ex4s-n107-f6-a-s42.json` latent sha must equal job 691's 9f1e0417b1171f9b (same tree, same noise).
- bf16 CPU forward 0 (`cpu1517`, pid 2692526) still in its forward at 10:05 EST; rc file `state/runs/5643/cpu1517.rc`.
- Authors' number format (step 4's citation, read at dc67ea77de77): `src/hyperflow_h3_flash/pipeline.py:123`, `:294`, `:306`
  (`torch.bfloat16`), `README.md:152` (`torch_dtype=torch.bfloat16`); task 1446's reference forced float32 (`t1446/ref1446.py:253`, `:358-359`).
- Next: collect mode, launch the chain, write `cmp1517.py` (per forward: cosine and PSNR of x, v, xa, va against
  `/home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42/forwardNN.pt`), then the bf16 forward against both.

## Hand-off state at 10:11 EST (run 5643 ends `waiting`)
- Device job 1 of at most 3: blx04 broker job 141 (chain `dump1517`, detached; rc file `tt-project/state/runs/5643/dump1517.rc`,
  chain log `tt-project/t1517/dump1517.log`, state `dump1517.state`, broker log `/var/log/tt-device-broker/2026-12-08_150700_141.log`).
  Queued at 10:07 EST behind jobs 138-140 (each at most 10 min). A relaunch of the same chain line adopts job 141.
- bf16 CPU forward 0 still running (`cpu1517`, rc file `tt-project/state/runs/5643/cpu1517.rc`; the float32 forward took 1383 s on
  the Beanfield host, so this one may take an hour at 8 threads, nice 19).
- blx04 change ledger: entry 8199 (the data folder, ends 12-12).
- `cmp1517.py` self-test on the reference's own rows: every row cosine 1.0, and the reference's next rows equal
  `x + (sigma_i - sigma_next) * v` with the sigma tables in the script (so the sign and the tables are right).
- `post1517.sh` writes `/home/smarton/fasth3/data/t1517/rows/dev-vs-ref.{jsonl,txt}` and `rows/bf16-fK.{jsonl,txt}`; the wake
  runs it by hand as its first step (it is not an `on_pass_cmd`: the wake must judge the rows), and it is safe to run again.

### The wake's steps
1. `cat tt-project/state/runs/5643/dump1517.rc; tail -3 tt-project/t1517/dump1517.log`; in the broker log
   `grep -a T1517` must say `6 forwards seen by the dump hook` (0 means the hook was not on the call path: then patch
   `__call__` instead and use device job 2); `flashO-ex4s-n107-f6-a-s42.json` under `/home/smarton/fasth3/data/t1517/out/flasho1517`
   must carry latent sha 9f1e0417b1171f9b (job 691's).
2. Step 2: read `rows/dev-vs-ref.txt` (run `post1517.sh` if it is missing). Forward 0's x row is the bf16 rounding of the same noise.
   Name the first forward whose velocity row (v) parts clearly more than forward 0's, or say the drift builds evenly
   (x rel grows with the sum of the `added_rms` rows and no forward jumps). The rows "device rows against the float32 step of
   its own previous rows" show what the bf16 in-place step itself adds. `ttp note` the step.
3. Step 3a: if the first parting forward is 0 (or the drift is even), forward 0's bf16 CPU run is the test: when
   `cpu1517.rc` is 0, `post1517.sh` writes `rows/bf16-f0.txt`: is the bf16 CPU error against float32 as large as the
   device's, and are the two errors correlated (`err_cos`)? If the first parting forward is K > 0:
   `ttp detach cpu1517k --cores 8 -- env FASTH3_CPU_THREAD_CAP=8 tt-project/harness/bin/fasth3-cpu bash tt-project/t1517/cpu1517.sh K`
   (it queues behind forward 0 inside fasth3-cpu).
4. Stop conditions (spec step 4), then 3b only if still needed: arm O already sets every accuracy switch the port has
   (list above); what has no switch: fp32 accumulation in the attention kernel, to_out / ff2 / adaLN matmuls at HiFi2,
   bf16 weights, activations and sampler state.
5. Hand-off: `message` for the chat (forward, cause, fix in reach or not, paths of rows and of the sway pair
   `/home/smarton/fasth3/data/t1446/look-s42/{stack-ref-s42.png,stack-hfa-s42.png,crops-sheet-s42.png}` and the clips
   `/home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s42/ref-s42.mp4` against
   `/home/smarton/fasth3/data/t1446/twins/hfa-ex4s-n107-f6-a-s42-raw.mp4`), cells dump-O, first-parting-forward,
   bf16-cpu-forward, accurate-defaults; `no_push`: a diagnostic read; rows and notes only.

## State at 10:47 EST (run 5677 ends `waiting` on the bf16 CPU forward 0)
- Step 1 done (cell dump-O): blx04 broker job 141 (device job 1 of at most 3), exit 0, `6 forwards seen by the dump hook`,
  latent sha 9f1e0417b1171f9b = job 691's. Dump: `/home/smarton/fasth3/data/t1517/out/flasho1517/fwd/flashO-ex4s-n107-f6-a-s42/`.
- Step 2 done (cell first-parting-forward): the device parts in forward 0 already. Rows: `/home/smarton/fasth3/data/t1517/rows/dev-vs-ref.txt`
  (`.jsonl` beside it) and `rows/dev-v-where.txt` (from `ana1517.py`).
  - Forward 0: same start noise (x cosine 0.999999, rel 0.0017 = bf16 rounding); velocity cosine 0.994157, PSNR 39.77 dB, rel 10.9 %.
  - Velocity rel per forward 0..5: 10.9, 18.1, 20.2, 21.8, 25.5, 32.6 % (cosine 0.9942, 0.9839, 0.9798, 0.9762, 0.9671, 0.9461).
    Rows entering forwards 1..5 (x rel): 0.37, 2.0, 11.0, 22.6, 27.2 %. No later forward jumps: the drift builds on forward 0's error.
  - Audio velocity rel: 11.0, 11.7, 28.3, 43.0, 48.8, 43.9 %.
  - The device's own sampler step equals the float32 step of its own rows (rel about 0.002): the step arithmetic is not the fault.
  - Forward 0's error by latent frame: 1.9 % next to the start picture, 10.8 % mid, 15.3 % last (worst 15.8 % at frame 30). Not a
    scale error (best-fit scale 1.0023). Noise-like: low-pass share of the error 0.119 against 0.381 for the reference velocity.
- Step 3a (cell bf16-cpu-forward) still runs: `cpu1517` at block 16 of 50 at 2279 s (10:37 EST), blx04 load 87-98; likely
  end 12:00-12:25 EST. Probe: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5643/cpu1517.rc`.
- Step 3b (cell accurate-defaults): job 141 is arm O, which already sets every accuracy switch the port has:
  `H3_SOL_ATTN=0 H3_VAE_DECODER_MM_FIDELITY=hifi4 MINIMAX_H3_ADALN_PRECOMPUTE=0 MINIMAX_H3_AGMM_MODE=accurate
  MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_PROMPT_REUSE=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi4
  MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0`; forward 0 still parts by 10.9 %.
  Not set by arm O and read in tree 10155687b2b4: `MINIMAX_H3_FOLD_NORM_WEIGHT` (default 1: norm weight folded, transformer_block_minimax_h3.py:243),
  `H3_VAE_ENCODER_BF16` (default float32 already, pipeline_minimax_h3.py:1246), `MINIMAX_H3_TOWER_HIFI4` (a test's switch only, default 1).
  Hard-coded, no switch: `attention_minimax_h3.py:253-259` (to_out: HiFi2, approx on), `:322-327` (attention kernel: HiFi2 default,
  `fp32_dest_acc_en=False`), `transformer_block_minimax_h3.py:181-187` (ff2 / adaLN: HiFi2, approx on); bf16 weights, activations
  and sampler state. A further device job would need a driver-level override of those (HiFi4, fp32 accumulation; cold kernel
  compiles inside 600 s are a risk).

### Decision rule for the wake
1. `bash tt-project/t1517/post1517.sh` (writes `rows/bf16-f0.txt`), then
   `OMP_NUM_THREADS=1 nice -n 19 /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I tt-project/t1517/ana1517.py /home/smarton/fasth3/data/t1517/out/flasho1517/fwd/flashO-ex4s-n107-f6-a-s42 /home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42 /home/smarton/fasth3/data/t1517/bf16-f0 0`
   (device v and bf16 CPU v against float32 for forward 0, by latent frame, and the cosine of the two errors).
2. Outcome A: the bf16 CPU velocity parts from float32 about as much as the device's (rel of the device's size, say 7 % or more,
   same growth toward the last latent frames): stop (spec step 4). Cause = the number format. The authors' own runs are bf16
   (`pipeline.py:123, :294, :306`, `README.md:152` at dc67ea77de77), so the float32 reference is the odd one out; a fix on the
   device would need float32 state and weights. Follow-up to offer: one full bf16 CPU clip of seed 42 with the authors' code,
   to see whether the authors' own format sways too.
3. Outcome B: the bf16 CPU error is much smaller (4 % or less): the device adds error beyond the format, and the accurate
   switches (job 141) do not remove it. Then device job 2 with the hard-coded configs overridden (HiFi4 / fp32 accumulation), or a
   follow-up for a per-block bisect of forward 0.
4. Final hand-off: `message` for the chat, all four cells, the sway pair paths (above), `no_push`.

## State at 12:10 EST (run 5721 ends `waiting` on device job 2)

### Step 3a read (bf16 CPU forward 0, authors' code, against the float32 reference)
- Velocity: cosine 0.999148, PSNR 48.2 dB, relative error 4.13 % (audio 2.57 %). Same profile as the device's error
  (0.8 % at the first latent frame, 4.5 % mid, 5.0 % last; noise-like, low-pass share 0.140 against the picture's 0.381;
  scale 0.9974), at 0.38 of the device's size (error rms 0.0599 against 0.1581, about 14 % of the error power).
- Device against the bf16 CPU forward: 10.92 % (cosine 0.994145). The two errors are close to uncorrelated: cosine 0.19.
- So: outcome B of the decision rule, with a caveat. The number format alone gives the same kind of parting at 0.38x the
  size; the device adds about 2.6x in rms on top, and the accurate switches of arm O (job 141) do not remove it.
- The authors' own runs are bf16: `src/hyperflow_h3_flash/pipeline.py:123`, `:294`, `:303-308` and `README.md:152` of
  Video-Rebirth/hyperflow-h3-flash at dc67ea77de77. Task 1446's reference forced float32 (`tt-project/t1446/ref1446.py:253`,
  `:358-359`). The float32 reference is the odd one out, not the device.
- Rows: /home/smarton/fasth3/data/t1517/rows/bf16-f0.txt, bf16-f0.jsonl, bf16-f0-where.txt.
- A bf16 forward on blx04's 8 CPU threads takes about 2 h: a whole bf16 clip (the test of whether the authors' own format
  sways on seed 42) does not fit this task; it is a follow-up on a Beanfield CPU host.

### Hard-coded compute configs in arm O's tree that no switch of the port changes
(/home/smarton/fasth3/data/t1445/port/tree-10155687b2b4/models/tt_dit/models/transformers/minimax_h3/)
- attention to_out matmul: HiFi2, approx on (attention_minimax_h3.py:253-258); qkv HiFi4 by switch but approx on (:261-265).
- SDPA kernel config: HiFi2, approx off, fp32 accumulation off (:322-326); its matmul fidelity is HiFi4 by switch.
- feed-forward second linear and AdaLN: HiFi2, approx on (transformer_block_minimax_h3.py:181-185); first linear HiFi4 by
  switch, approx on (:189-193). Token refiner: HiFi2, approx on (token_refiner_minimax_h3.py:97-101).
- layers/linear.py default: HiFi2 for bf16, approx off. Weights and activations are bf16 everywhere.

### Coordinator updates of this run
- 11:55 EST: yyz2-d35u08 takes no FastH3 job until task 1486's note 'FIRST: wrapper on yyz2-d35u08: ...' says it is fixed.
  Remaining device jobs (at most 2) go to blx04 through its broker, preemptable, at most 600 s. blx04 is held for users
  until sulphur removes its hold (at the latest 12:44 EST): rc 75 is no failed job; wait on
  `tt-project/harness/bin/fasth3-blx04-users-first`.
- 12:02 EST: commit every edited task file in the root with tp-commit as soon as the edit is complete.

### Device job 2 (of at most 3): arm O with every transformer compute config at HiFi4, approx off
- Label `flasho1517h4all` (run1517.sh sets `T1517_HIFI4_ALL=1` for a label with h4all). The driver wraps
  `ttnn.init_device_compute_kernel_config`: a config made while a frame of transformers/minimax_h3/ is on the stack gets
  HiFi4 and approx off; the fp32 accumulation flags, the VAE, the text encoder and the audio path stay as in job 141.
  The log line `T1517 hifi4-all True: N configs set: {site: count}` proves what was changed.
- The driver also keeps the request's prompt rows (f00-p.npy), start-picture rows (f00-cv.npy) and sources.json in the
  dump folder (hook on `prepare_static_sources`), to test whether part of the device's forward-0 error comes from its
  inputs (the bf16 CPU run reused the reference's text state and noise).
- Launched 12:04 EST: `ttp detach dump1517h --idle-ok "waits on the blx04 broker" -- env T1517_TIMEOUT=600 bash
  tt-project/t1517/gate1517.sh dump1517h flasho1517h4all wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42 2`. gate1517.sh waits
  (up to 90 min, exit 75 after that) until the users-first hold is gone, then runs chain1517.sh (limit 600 s: the arm's
  device time is not measured; a second job only on exit 7, that would be device job 3 of 3).
- Wait: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5721/dump1517h.rc`. Chain log
  tt-project/t1517/dump1517h.log, state dump1517h.state, output /home/smarton/fasth3/data/t1517/out/flasho1517h4all.

### The wake's steps
1. Read tt-project/t1517/dump1517h.log (last lines) and the rc file. rc 75 = the hold never lifted: nothing ran; hand off
   `done` with what is known and job 2 as a follow-up. A failed job: quote its last 20 log lines and first error line.
2. `bash tt-project/t1517/post1517h.sh` (cmp, where, sources and sway rows into /home/smarton/fasth3/data/t1517/rows/h4all-*).
3. Read: forward-0 velocity error against float32 (10.9 % in job 141; bf16 CPU 4.13 %).
   - falls to about 4-6 %: the HiFi2 / approx configs are the device's share; a fix is a switch (name the sites from the
     log line); say whether the clip still sways (h4all-bgshift.json, arm H against job 141's clip; track_max 6.27-6.64 px
     before, the reference 0.05-0.07 px).
   - stays near 10.9 %: the share lies elsewhere (SDPA fp32 accumulation off, bf16 activations between ops, the device's
     inputs if h4all-sources.txt shows a gap): follow-up for a per-block bisect of forward 0.
4. Hand off `done`: result.json with `message` (the chat answer), the four cells, `no_push`, the follow-ups (a whole bf16
   CPU clip of seed 42 with the authors' code on a Beanfield host; the bisect if needed). No speed number.

## State at 13:41 EST (run 5761 ends `waiting` on device job 3, the last)

Read of job 2 (blx04 broker job 185, 13:12-13:24 EST, exit 0, label flasho1517h4all, latent sha 7435d23f8eab9b13):
- HiFi4 + approx off on all 600 transformer compute configs: forward-0 velocity rel 10.51 % against the float32 reference
  (cosine 0.994587, PSNR 40.08 dB); job 141 had 10.9 %. Per forward 10.5, 15.8, 18.3, 19.8, 23.2, 30.1 %.
  So the HiFi2 and approx configs are not the device's share. Rows: rows/h4all-vs-ref.txt, h4all-v-where.txt.
- The clip still sways: text track 6.26 px at frame 106, leaves 5.80 px (job 141: 6.64 / 6.27 px at frame 88; reference
  0.05 / 0.07 px), in another direction (text dx +5.50 at frame 106 against -5.07 in job 141). rows/h4all-bgshift.txt.
- Start-picture VAE rows match the reference (cosine 0.999931, rel 1.37 %). rows/h4all-sources.txt.
- Prompt rows (rows/h4all-prompt-runs.txt, script src1517c.py; rows/h4all-prompt-rows.txt of src1517b.py has the tag
  labels the wrong way round): tag 1 = text, tag 0 = the vision block (packing.py). Runs: rows 0-5 text (the picture
  label), rows 6-1015 the vision block (vision_start, 1008 picture tokens 42x24, vision_end), rows 1016-1271 the prompt
  text. Text rows agree with the reference to 2.1-2.5 % (median). The vision block: rel median 5.05 %, p90 27 %, 144 rows
  over 20 %, all of the error power; rows with a huge norm (12,000-22,000 against a median of 276) sit at other
  positions: the reference has them at 0, 31, 58, 62, 82, the device at 0, 31, 58, 60, 107, 135.
  So the device's prompt encode (vision tower and LM in bf16 on the device) gives other picture rows than the float32
  reference. The bf16 CPU forward (4.13 %) used the reference's text state, so it carries none of this.

Job 3 (the last of 3 device jobs), label flasho1517refp: arm O as job 141, with the reference's 1272 prompt rows put on
the device in place of the device encode's (drive_dump1517.py REFP1517, switch T1517_REF_PROMPT set by run1517.sh for a
label with refp; input /home/smarton/fasth3/data/t1517/in/ref-prompt-s42.npz, rows sha b3759e633f105e6b).
- Pre-checks at 13:36 EST: fasth3-box-health blx04 "broker up, device not held", users-first gate rc 0, device-lint rc 0,
  the driver's CPU-only collect rc 0.
- Launched 13:38 EST: `ttp detach dump1517r --idle-ok "waits on the blx04 broker" -- env T1517_TIMEOUT=600 bash
  tt-project/t1517/gate1517.sh dump1517r flasho1517refp wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42 1` (max jobs 1, so a
  resume cannot become a 4th job). blx04 broker job 197, submitted 13:39 EST. rc file
  tt-project/state/runs/5761/dump1517r.rc.
- The rows follow by themselves: `ttp detach post1517r ... then1517r.sh` waits for that rc file and runs post1517r.sh on
  blx04's CPUs. rc file tt-project/state/runs/5761/post1517r.rc; log post1517r.log beside it.

Exact next step: read rows/refp-log.txt (the `T1517 ref-prompt on: 1272 of 1280 rows replaced ...` line must be there, for
the warm-up and for the clip), rows/refp-prompt-runs.txt (rel well under 1 %), rows/refp-vs-ref.txt (forward-0 rel) and
rows/refp-bgshift.txt (the sway). Then:
- forward-0 rel falls toward the bf16 CPU forward's 4.1 % and the sway shrinks: the device's picture rows of the prompt
  are the device's share: a fault every tree that encodes the prompt on the device in bf16 shares. Follow-up: a fix task
  on the prompt's vision path (the tree has encode_prompt_host; or the vision tower / the LM's picture rows at a higher
  precision), judged by the model accuracy method.
- stays near 10 %: the rest is the device transformer's own bf16 arithmetic; follow-up a per-block bisect of forward 0.
If job 197 failed (rc not 0): quote the last 20 lines and the first error line of out/flasho1517refp/run.log; no 4th job.
Then the hand-off: result.json with `message` (the chat answer), the four cells, `no_push`. No speed number.

## Run 5780, 14:20 EST: read of job 3, the common part of the device errors, the conclusion (task ends `done`)

Job 3 (blx04 broker job 197, label flasho1517refp, 13:39-14:11 EST, exit 0). The log has the `T1517 ref-prompt on` line
for the warm-up and the clip; the device's prompt rows are then 0.11 % from the reference's (rows/refp-prompt-runs.txt).
- rows/refp-vs-ref.txt: forward-0 velocity rel 11.9 % (cosine 0.993071, PSNR 39.0 dB); per forward 11.9, 19.1, 20.1, 21.6,
  24.7, 31.0 %. Job 141: 10.9 %. No fall toward the bf16 CPU forward's 4.1 %.
- rows/refp-bgshift.txt: the clip still sways: text track 6.27 px at frame 106 (dx +6.23), leaves track 7.46 px
  (dx -7.43): the two tracks go opposite ways, a roll or zoom, not job 141's pan (text 6.64 px, leaves 6.27 px).
  Reference 0.05 and 0.07 px.
- So the device's prompt encode (picture rows 5 % off at the median) is not the cause of the sway either.

The three device errors at forward 0 against float32 (err1517.py, rows/f0-errors.txt; run on blx04's CPUs through fasth3-cpu):
- pairwise cosine of the errors 0.79 (141/185), 0.62 (141/197), 0.72 (185/197); with the bf16 CPU forward's error 0.19,
  0.08, 0.005. The device jobs differ from one another by 7.0, 10.0 and 8.5 % of the velocity.
- the mean of the three errors is 9.9 % of the velocity (three independent errors of this size would leave about 6.4 %);
  taking it out leaves each job 5.0, 4.0 and 5.7 % of its own. Estimate: a part common to the device of about 9 %, and a
  part of about 5-6 % that reshuffles with any change of settings or input, the size of the bf16 CPU forward's 4.1 %.
- the common part grows along the clip as every error here does (1.7 % at the first latent frame, 14 % at the last), is
  lowest in token columns 15-23 (3.3-3.7 %) and highest at columns 7-13 and 27-33 (10-15 %), has no channel that stands
  out (median 9.0 %, 5.7-16.8 %) and no offset (per-channel mean 0.019 against 0.725).
- Caveat: a deterministic bf16 computation repeats part of its rounding when little changes, so a shared part alone
  does not prove a logic fault. But it survives HiFi4 with approx off on all 600 matmul configs and the swap of all 1272
  prompt rows, and the authors' code in bf16 on CPU does not have it.

Conclusion:
- Where: forward 0. Same start noise (0.17 %), same sampler arithmetic; the transformer's velocity is 10.9 % off, and the
  later forwards only build on it (no jump).
- Cause, known: the number format gives a share. The authors' code in bf16 parts from float32 by 4.1 % with the same
  shape (small beside the start picture, growing along the clip, noise-like). The authors' own runs are bf16
  (src/hyperflow_h3_flash/pipeline.py:123, :294, :303-308, README.md:152 at dc67ea77de77); the reference of task 1446
  forced float32 (tt-project/t1446/ref1446.py:253, :358-359).
- Cause, not known: the device adds about 9 % that every device job shares. Not the accuracy switches of arm O, not the
  matmul fidelity (job 185), not the prompt encode (job 197). Left without a switch: the SDPA kernel (HiFi2, no fp32
  accumulation, attention_minimax_h3.py:322-326), bf16 activations between ops, the norm and activation kernels.
- Not known either: whether the authors' own bf16 format moves the camera on seed 42. One bf16 forward is on disk
  (bf16-f0/forward00.pt); a whole bf16 clip is 6 forwards on a CPU host (cpu1517.sh does one forward and steps aside).
- Each small change gave another camera path (pan, pan the other way, roll or zoom; arm S a slow zoom): on this seed the
  camera follows forward-0 differences of 4-10 %, so any bf16 run may move it.
- A fix is not a switch away. Steps: (1) a whole bf16 CPU clip of seed 42 with the authors' code: it sets the bar; if it
  moves the camera the float32 reference is the wrong bar for this seed and there is nothing to fix on the device.
  (2) if it holds still: a per-block read of forward 0, device against CPU, with the reference's prompt rows on
  (T1517_REF_PROMPT), to find the op where the common 9 % arises, then that op at a higher precision, judged by the model
  accuracy method.

Sway pair: /home/smarton/fasth3/data/t1517/out/flasho1517/flashO-ex4s-n107-f6-a-s42.mp4 (arm O, job 141) against
/home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42/authors-export.mp4 (float32 reference); frames beside each; the stacks
of task 1446 in /home/smarton/fasth3/data/t1446/look-s42/.
Device jobs: 3 of 3 used, all on blx04 (broker jobs 141, 185, 197), each at most 600 s; none on yyz2-d35u08. No speed
number was read. Nothing of this task is still running.
