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
