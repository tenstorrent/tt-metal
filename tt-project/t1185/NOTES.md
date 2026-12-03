# Task 1185 notes (CPU pair with the authors' code at 1344x768)

## State at the hand-off of run 4338 (12-02 about 19:00 PST)

- Step 1 (rule first) is done: my dated lines start at line 62 of
  `/home/smarton/fasth3/private/hyperflow-8fwd/RULE-SIZE-LENGTH.txt`; sha256 of the file after them
  `644717ee89ccca51dc355d031f32d3233fd8b1ccadb85b47ac2de964c2fdc4ea`. Never rewrite them.
- 25 frames is not a length the official pipeline can lay out (lengths are 17 n + 5) and it refuses clips under 5 s
  (`before_denoise.py` l.401-405, `modular_pipeline.py` l.244 `min_duration` 5.0, both in
  `/home/smarton/fasth3/data/t1124/venv-ref/lib/python3.10/site-packages/diffusers/modular_pipelines/minimax_h3/`).
  The rule says so: this run renders 39 frames (17 x 2 + 5) with that one guard lifted (`--lift-min-duration`), the one
  departure from the authors' code. Say it in every table and conclusion.
- The render runs detached as `chain1185` (pid 1238798), started 18:47 PST 12-02 with 484 GB available and no other
  reference running:
  - log `/home/smarton/fasth3/tt-metal/tt-project/state/runs/4338/chain1185.log`
  - rc `/home/smarton/fasth3/tt-metal/tt-project/state/runs/4338/chain1185.rc`
  - probe `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4338/chain1185.rc`
    (0 ended with exit 0, 4 ended and failed, 1 running)
  - data `/home/smarton/fasth3/data/t1185/`: `cpu-lx/` and `cpu-hf/` (run.log, progress.jsonl, noise-*.pt,
    forwardNN.pt, final-latents.pt, frames/, record.json, DONE), `cpu-lx.log`, `cpu-hf.log`, `SIZING.json`,
    `notes.log` (the chain's own `ttp note` calls), `post.log`, `MEMORY-STOP.txt`
  - output folder `/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344/` (post1185.py fills it: clips/, frames/,
    latents/, records/, stills/, crops/, look/, numbers.json, rows.txt). TABLE.txt and CONCLUSION.txt are written by
    the wake, by hand, after the crops were opened.
- A second detached job, `oblig1185`, records progress on obligations o413 and o440 about every 100 minutes while the
  chain runs (coordinator update of 18:48 PST). It ends when the chain's rc file exists.
- Change ledger of blx04: #7051 (data folder, undo `rm -rf`, ends 12-16) and #7052 (result folder, no undo).

## What the chain does and its exit codes

1. LightX2V 4 forwards (`refrun1185.sh r3 cpu-lx`). At its first forward `sizing1185.py` judges the spec's stop
   condition and writes `SIZING.json`: projection = 12 x forward 1 + 2 x 2500 s (decode and export, #1124's 876 s
   scaled by pixels x frames) + 2 x 900 s (loads). Over 43200 s (forward 1 over about 3033 s), or MemAvailable under
   40 GB, stops the run: exit 3, nothing smaller is rendered. With no forward 4 h after the text stage it stops too
   (`forward_1_s_at_least`).
2. HyperFlow 8 forwards (`refrun1185.sh r1 cpu-hf`), same seed and size: the same start noise.
3. `post1185.py` (the read step, tested on made-up frames only).

Exits: 0 pair rendered and read; 3 the sizing stopped the run; 4 the memory floor ended an arm
(`MEMORY-STOP.txt`); 5 an arm ran past twice its projected time; 6 an arm failed twice; 7 the post step failed
(`post.log`); 75 an arm found no room to start in 8 h.

## Next step at the wake, by outcome

- Exit 3 or 4 ('not runnable at this size'): read `SIZING.json` (`forward_1_s` or `forward_1_s_at_least`,
  `memory_gb_at_forward_1`, `memory_gb_live`, `projection_h`). Write TABLE.txt and CONCLUSION.txt in the output
  folder with the sizing alone. Say which size or frame count would fit in 12 hours: fit seconds per forward
  t = a n + b n^2 over tokens n from #1124's 448x256, 124-frame forwards (1350-1713 s at 4 threads, n = 4256 video
  tokens; peak about 136 GB) and this run's forward 1 (read the true token count from `cpu-lx/run.log` or the saved
  forward input: 42 x 24 = 1008 a latent frame, 12 or 13 latent frames, check which), and say that device rows for
  that size do not exist. Cells unrunnable: cpu-lightx2v, cpu-hyperflow, read. Remove `home/` and what is left of
  `cpu-lx` that is not worth keeping. Propose the next step, start none.
- Exit 0: check `numbers.json` `pair.void` is false (same start noise), open the frame-24 stills and the three crops
  (start picture | HyperFlow | LightX2V), write the look line, then TABLE.txt (frames 0, 8, 24: whole frame, sign
  text, leaves, centre as shares of the start picture's own and LightX2V/HyperFlow, beside #1160's frame-24 device
  rows, copied from `/home/smarton/fasth3/private/hyperflow-8fwd/TABLE.txt` l.177-178, 204-205, 269-270, with the
  line that those are frame 24 of 124-frame and 10 s clips; the luma-fit row; crops here are cut from the lossless
  PNG frames, #1160's from the decoded served export) and CONCLUSION.txt (the rule's verdict; an AI read stills and
  crops, nobody watched motion; what was not checked; the sources below). Then `ttp notify --severity low` once
  with the pair's paths, `ttp obligation receipt` for o413 and o440 if the deliverable is checked, remove `home/` and
  `post-scratch/`, `tp-commit --check`, result.json with the `message` for the chat.
- Exit 5, 6, 7, 75: quote the last 20 lines and the first error line of the arm's log, fix or rerun within the rules
  (a rerun replays the forwards on disk: `ttp detach chain1185 --cores 4 --mem-gb 200 --resumable --
  tt-project/t1185/chain1185.sh`).

## Sources of each setting (for CONCLUSION.txt)

- Pipeline: the official Diffusers MiniMax-H3 modular pipeline, diffusers 0.40.0, torch 2.14.0+cpu, fp32 on CPU (the
  authors' examples load bf16 on a GPU), in #1124's venv-ref, unchanged. With a start frame the workflow is fl2va, as
  the authors' `examples/generate_fl2va.py` picks it. Attention backend "native" (`ref1185.py` l.279; the authors'
  `src/hyperflow_h3/examples/common.py` l.45 names it diffusers' default).
- HyperFlow (r1): the authors' repo github.com/Video-Rebirth/hyperflow at
  `/home/smarton/fasth3/data/t1124/src-gh-hyperflow/repo`: `hyperflow_blocks` (`src/hyperflow_h3/blocks.py` l.329) and
  `load_hyperflow_lora` (`src/hyperflow_h3/lora.py` l.228), called at `ref1185.py` l.144-146 and l.231. No step count
  is passed (`blocks.py` l.163-172: another count raises); the 9 sigma points come from the file's header
  (`lora.py` l.82 `hyperflow_sigmas`). Model card (`/home/smarton/fasth3/data/t1124/src-hf-hyperflow/README.md`):
  l.47 "8 forward passes on a fixed sigma grid stored in the file (video shift 12, audio shift 3)", l.103 "Do not
  pass `num_inference_steps`". Adapter strength: alpha 256 / rank 256 = 1.0, PEFT adapter left unmerged
  (`/home/smarton/fasth3/private/hyperflow-8fwd/RULE.txt` l.173-177). Used here: the same. Differences from the card:
  fp32 on CPU instead of bf16 on a GPU (no GPU; fp32 is the more exact), 39 frames at 1344x768 instead of 5 s or
  more (the sizing), nothing else.
- LightX2V (r3): the stock blocks of the same pipeline, the file
  `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors` as an unmerged PEFT adapter (`ref1185.py` l.236-271), rank
  128, alpha 8 from the file's header, so strength 8/128 = 0.0625; video shift 6 (`ref1185.py` l.272), audio shift 3
  (the pipeline's own), 5 sigma points = 4 forwards (`ref1185.py` l.273). The vendor's pages document shift 6/3 only
  for the v1.0 768p file and 12/3 for their alpha-8 files; the vendor's release post (Hugging Face discussion 57 of
  the LightX2V repo, found by task #1132) names video shift 6 for the fl2v 4-step v1.3 file
  (`/home/smarton/fasth3/private/hyperflow-8fwd/RULE.txt` l.151-177). LightX2V's authors publish no Diffusers runner
  for this file; #1124 ran it on the official pipeline and this run does the same.
- The exact sigma grids used are in each arm's `record.json` (`video_sigmas`, `audio_sigmas`, `recipe`).

## Device rows of #1160 to set beside (ex4, seed 44, 1344x768, lossless, LightX2V/HyperFlow whole frame)

ltx-rt 124 frames: frame 0 1.120, frame 24 1.364; ltx-rt 10 s: 1.064, 1.441; tt-metal main 10 s: 1.039, 1.553.
LightX2V's share of the start picture's own: 1.23 (frame 0) to 1.61 (frame 24) at 124 frames, 1.19 to 1.69 at 10 s;
HyperFlow 1.10 to 1.13-1.15. Luma on ltx-rt: HyperFlow 0.859 x + 13.8, LightX2V 0.878-0.884 x + 12.0-12.7 (faithful:
0.859 x + 16).

## Rules to keep in mind at the wake

- CPU only, base H3 only. No device job; a device twin is proposed, never started.
- Everything that reads the run's files runs with `-I` from another folder (`clean1185.sh <command>` gives the
  emptied environment with the device mask kept; a bare `env -i` is refused by the hook).
- Write only under `tt-project/t1185/`, `/home/smarton/fasth3/data/t1185/` and the output folder.
- Never signal a process this task did not start. `venv-ref` is never changed.

## Run 4352 (12-02 19:29-19:45 PST): a wake with nothing to judge yet

- The daemon's wake gate woke this run by its fallback ("Haiku gave no answer within a minute", daemon.log
  03:29:01 UTC); the probe still said running. The chain was healthy: forward 1 of LightX2V running since 18:56:41 PST,
  no forward row yet, arm pid 1253122, RSS 134 GB, VmHWM 196 GB, MemAvailable 193-235 GB.
- The cores are shared. fasth3-cpu puts the arm on CPUs 16-23 with 4 threads; since about 19:19 PST task #1190's fp32
  forward (`fwd1190.py`, 135 GB, also in venv-ref) runs there too, with pytest and checks of other tasks. Measured:
  2.95 cores on average over the arm's life to 19:29 PST (7368 CPU-s in 2493 s), 2.75 of 4 threads over 10 s at
  19:30 PST, 1.86 over the minute to 19:33 PST with CPUs 16-23 together 7.6 of 8 busy. So forward 1's wall time is
  longer than it would be alone, by up to about 2x. The rule's sizing line is on wall time and is not rewritten:
  say the contention beside the verdict, with the cores line of `sizeonly1185.py`.
- New, model-free: `cpushare1185.sh` runs detached as `cpushare1185` (run 4352; rows once a minute in
  `/home/smarton/fasth3/data/t1185/cpushare.tsv`; ends with the chain's rc file).
- New, for an exit 3 or 4: `sizeonly1185.py` prints the sizing numbers, the cores the arm had and the table of
  which size or frame count fits 12 h by a two-point fit (tested on made-up numbers only):
  `cd /tmp && /usr/bin/python3 -I /home/smarton/fasth3/tt-metal/tt-project/t1185/sizeonly1185.py
  /home/smarton/fasth3/data/t1185/SIZING.json /home/smarton/fasth3/data/t1185/cpushare.tsv`
- Token counts, read from the noise shapes: this run 13 latent frames (12 + the condition frame) x 1008 = 13104
  video tokens, 130 audio rows; task #1124's 448x256, 124 frames: 38 x 112 = 4256, 414 audio rows. Its LightX2V
  forwards took 1151.5, 1363.8, 1347.3 and 1393.0 s (`/home/smarton/fasth3/data/t1124/ref-ex4-lx/progress.jsonl`).
  By tokens alone (3.08x) forward 1 here is 3545-4290 s if time were linear in tokens and about 12000 s if quadratic:
  over the 3033 s a forward that the 12 h line allows either way, so expect exit 3.
- For the 'which size fits' line: device rows exist at 1344x768 (124 frames, 10 s: task #1160) and at 448x256,
  124 frames (task #1124's device twins, `/home/smarton/fasth3/private/hyperflow-8fwd/TABLE.txt` l.70, l.109); check
  the table before saying none exist for the size the fit names (896x512, 1120x640: none known). No device clip of
  39 frames exists at any size.
- Detached jobs to keep until the chain ends: chain1185 and oblig1185 (run 4338), cpushare1185 (run 4352).

## Run 4357 (12-02 19:40-19:55 PST): a second wake with nothing to judge; the wait now holds model-free

- Woken again by the wake gate's fallback (daemon.log 03:40:26 UTC "wake (fallback: Haiku gave no answer within a
  minute)"); the probe still said running. Cause, read in `harness/runtime/ttp/waitgate.py`: the gate holds a wake
  model-free only when the probe is a plain `ttp detach --check <rc>` (the composed probe of runs 4338 and 4352, and the
  daemon's own rewrite of it at 03:36:43 UTC, are not recognised) and the job's log advanced in the last 30 minutes
  (chain1185 prints only at each arm's start: last line 18:47 PST). Else it asks a model, whose timeout wakes the task.
- The way around it: `wait1185.sh` (this folder) runs detached as `wait1185` (run 4357, pid 17253; log and rc
  `tt-project/state/runs/4357/wait1185.{log,rc}`). It looks once a minute, prints a line every 10 minutes only when the
  running arm's CPU time or the stage rows grew, and exits 0 the minute `chain1185.rc` exists (or after 16 h). The
  hand-off's probe is `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4357/wait1185.rc`.
  A wake with wait1185 ended and chain1185 still running means the 16 h bound: look at the chain, do not restart it.
- The sizing verdict is already set by the rule, and SIZING.json does not exist yet: forward 1 of LightX2V (start
  18:56:41 PST, unix 1796266601) was still running at 19:47:22 PST, 3041 s in. The 12 h line allows 3033 s a forward
  (12 forwards + 2 x 2500 s + 2 x 900 s = 43200 s), so the chain will stop with exit 3 when forward 1 ends, or at its
  4 h cap (22:54 PST) with a lower bound. Only the memory floor (exit 4) or a crash (exit 6) can come first.
  The chain runs on so the forward's true wall time is measured for the 'which size fits' fit.
- The arm did not have its 4 threads: 2.71 of 4 over the 900 s to 19:46 PST (cpushare.tsv), 2.89 over the arm's life
  to then (10193 CPU-s in 3527 s since its start, unix 1796266079), CPUs 16-23 together 7.6 of 8 busy (task #1190's
  fp32 forward and other tasks' tests). Say in the conclusion that the verdict is on wall time under shared cores,
  give forward 1's CPU seconds / 4 as the estimate of the same forward alone on its 4 threads (last cpushare row's
  jiffies / 100, less the about 0.5 x 522 s the text stage and load used before forward 1: an estimate, say so), and
  what 12 of those + decodes + loads come to. If that is under 12 h, the proposed next step is the same pair again
  when CPUs 16-23 are free, not a smaller size: `ref1185.py` reads forward 1 back from `cpu-lx/forward00.pt`, so a
  rerun in the same data folder does not pay forward 1 again (keep `/home/smarton/fasth3/data/t1185/cpu-lx/`).
  Propose it; start nothing (the spec: end the task with the sizing alone).
- sizeonly1185.py at the bound (3004 s, 19:46 PST): linear fit, 896x512 at 39 frames about 1335 s a forward, 5.6 h;
  1120x640 about 2086 s, 8.4 h. `/home/smarton/fasth3/private/hyperflow-8fwd/TABLE.txt` names only 1344x768 and
  448x256: no device rows at 896x512 or 1120x640.
- Detached jobs to keep until the chain ends: chain1185 and oblig1185 (run 4338), cpushare1185 (run 4352), wait1185
  (run 4357). Each ends by itself with the chain's rc file.

## Run 4363 (12-02 20:10-20:20 PST): the chain ended with exit 3; the task ends with the sizing alone

- chain1185 ended 20:09 PST with exit 3 ("stop: time"): LightX2V's forward 1 at 1344x768, 39 frames took 4301.4 s of
  wall time (18:56:41 to 20:08:22 PST); 12 forwards + decodes + loads project to 16.23 h against 12 h. Peak memory of
  the process 186.8 GB (VmHWM); MemAvailable lowest 106.6 GB (task #1190's forward ran beside it). The arm had 2.86 of
  its 4 threads over the sampled half; alone the pair is still estimated at 12.2 to 15.1 h (forward 1's 12430-13770
  CPU-s / 4, HyperFlow 22% slower as in #1124 for the upper end). Nothing of this task runs any more.
- Conclusion 'not runnable at this size'. No frame was rendered, read or opened; no `ttp notify` (no clips).
  Written: `/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344/TABLE.txt` and `CONCLUSION.txt`, with `records/`
  (SIZING.json, logs, cpushare.tsv) and `latents/` (the start noise).
- Kept for a rerun: `/home/smarton/fasth3/data/t1185/cpu-lx/` (forward00.pt, text-state.pt, noise; 45 MB; change
  #7051 ends 12-16). The scratch `home/` is removed. A rerun needs SIZING.json moved aside and LIMIT_S
  (sizing1185.py l.20) raised in a copy: the chain refuses to start while SIZING.json says stop.
- Proposed, not started (a follow-up in the hand-off; needs a word on the 12 h cap): finish the same pair from the
  forward on disk (15 to 17 h more on shared cores, 11.4 to 14.1 h alone), then 39-frame device twins from the saved start noise. A smaller
  size is the weaker choice: at 448x256 the pair read level on CPU and device (#1124), the gap comes with size.
- Obligations o413 and o440: a milestone receipt each (the sizing), which leaves them open: the CPU comparison at
  1344x768 does not exist.
- Wake gate: filed as one `upstream:` follow-up in the hand-off, as the coordinator's update of 19:55 PST ordered;
  nothing in the harness runtime was changed.
