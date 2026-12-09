# Task 1577: Flash seed 42, per-block read of forward 0, device against CPU

Order o569. Request: 4 s hedgehog ex4, 107 frames, 1344x768, seed 42, start noise of task 1445, 6 forwards.
Data folder: /home/smarton/fasth3/data/t1577 (blx04 change ledger entry 8428).

## Step 1 (done)
Task 1517 kept no per-block outputs (only whole-forward dumps), so both sides are new.

## Step 2, CPU (running since 23:02 EST 12-08)
- `ref1577.py` = `t1517/ref1517.py` + `--block-dump`: of forward 0 it keeps under `<out>/blocks/`
  `layout.pt` (the forward's index tensors, timesteps, text rows), `block-in.pt` (what enters the block list: hidden,
  temb, adaln_indices, rotary cos and sin), and per kept block NN (authors' numbering, 0-49, dropped ones skipped;
  `blocks.json` lists both): `blockNN.pt` (output), `blockNN-n1.pt` (norm1 with its AdaLN = attention input),
  `blockNN-attn.pt` (attention output before gate and residual), `blockNN-ares.pt` (residual + gate * attention =
  norm2 input), `blockNN-n2.pt` (norm2 with its AdaLN = feed-forward input), `blockNN-mod.pt` (the six AdaLN rows).
  All rows, float32.
- Launcher `cpu1577.sh`, started as
  `ttp detach cpu1577 --cores 8 -- env FASTH3_CPU_THREAD_CAP=8 OMP_NUM_THREADS=8 tt-project/harness/bin/fasth3-cpu bash tt-project/t1577/cpu1577.sh`
  (8 threads on CPUs 16-23 at nice 19, as task 1517 ran its forward for the same order).
- Output: /home/smarton/fasth3/data/t1577/f32-f0 (run.log, forward00.pt, blocks/). Done marker: the detach rc file
  `tt-project/state/runs/5976/cpu1577.rc` holds 0.
